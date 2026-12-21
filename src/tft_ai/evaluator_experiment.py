"""Fixed-budget CPU comparison on validated train and validation combat panels."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from itertools import batched
import json
from pathlib import Path
import platform
from statistics import fmean

import torch

from . import combat_evaluator as ev
from .corpus import _json_bytes
from .generalization_corpus import roster_key
from .native_api import state_hash
from .positioning_generalization import merge_seed_mapping
from .runtime import file_hash, verify_installed

BATCH_SIZE = 128
LEARNING_RATE = 0.001
METHODS = ("model", "constant")
RANK_METRICS = ("pairwise_accuracy", "top1_regret", "shortlist_regret")


def _board(value):
    if set(value) != {"schema", "own", "opponent"} or value["schema"] != ev.SCHEMA:
        raise ValueError("invalid board schema")

    def team(rows):
        units = []
        for row in rows:
            if (not isinstance(row, (list, tuple)) or len(row) != 4
                    or not isinstance(row[0], str) or not row[0].startswith("set19:")
                    or any(type(x) is not int for x in row[1:]) or row[1] not in (1, 2)):
                raise ValueError("invalid board unit")
            units.append(ev.Unit(*row))
        if units != sorted(units) or len({(u.x, u.y) for u in units}) != len(units):
            raise ValueError("noncanonical units or duplicate board cell")
        return tuple(units)

    board = ev.Board(team(value["own"]), team(value["opponent"]))
    if not 3 <= len(board.own) == len(board.opponent) <= 5:
        raise ValueError("unsupported board size")
    return board


def _prepare(data):
    """Check folds and reservations without consulting validation outcomes."""
    if data.get("schema") != "tft.ai.combat_dataset.v1" or not data.get("provenance"):
        raise ValueError("expected a validated combat dataset with provenance")
    pool, cases = data["pool"], data["cases"]
    if not 2 <= len(cases) <= 256:
        raise ValueError("expected 2..256 development cases")
    if {case["spec"]["split"] for case in cases} != {"train", "validation"}:
        raise ValueError("expected train and validation cases only")
    names = pool["champions"]
    training = {c for r in pool["rosters"] if r["split"] == "train" for c in r["champions"]}
    if set(names) != training or len(names) != len(training):
        raise ValueError("vocabulary differs from training partition")
    rosters = {roster_key(r["champions"]): r["id"] for r in pool["rosters"]}

    mapping = data["seed_mapping"]
    if not isinstance(mapping, dict) or any(str(int(r)) != r for r in mapping):
        raise ValueError("expected canonical string root keys")
    merge_seed_mapping({}, mapping)
    ledger = {int(r): n for r, n in mapping.items()}
    reserved, panels, owners = set(), {}, {}
    expected = {"train": [], "validation": [], "test": []}
    boards = []
    combats = 0
    for case in cases:
        spec, roots, candidates = case["spec"], case["reference_roots"], case["candidates"]
        key = spec["id"]
        if not isinstance(key, str) or not key or key in panels:
            raise ValueError("missing or duplicate case id")
        reservations = [*roots, case["admission_root"]] if "admission_root" in case else roots
        if (not roots or any(type(r) is not int or r not in ledger for r in reservations)
                or len(set(reservations)) != len(reservations) or reserved.intersection(reservations)):
            raise ValueError("missing, duplicate or reused root")
        reserved.update(reservations)
        combats += len(roots) * len(candidates)
        if not 2 <= len(candidates) <= 32 or combats > 4096:
            raise ValueError("expected 2..32 candidates and at most 4096 combats")
        hashes = [c["layout_hash"] for c in candidates]
        panel = tuple(_board(c["board"]) for c in candidates)
        if (any(not isinstance(h, str) or not h for h in hashes)
                or len(set(hashes)) != len(panel) or len(set(panel)) != len(panel)):
            raise ValueError("duplicate board or invalid layout hashes")
        if len({(tuple(u[:2] for u in b.own), b.opponent) for b in panel}) != 1:
            raise ValueError("candidates differ in matchup")
        for field, team in (("own_roster", panel[0].own), ("opponent_roster", panel[0].opponent)):
            actual = rosters.get(roster_key(u.champion for u in team))
            if actual is None or spec.get(field, actual) != actual:
                raise ValueError("board differs from scheduled roster")
            if field == "own_roster":
                owners[key] = actual
        panels[key] = panel
        expected[spec["split"]].extend(range(len(boards), len(boards) + len(panel)))
        boards.extend(panel)
    if ev.split_indices(boards, pool["rosters"]) != expected:
        raise ValueError("board differs from scheduled split")
    return ledger, panels, owners


def _training_sample(cases, panels, ledger):
    examples, counts, censored = [], Counter(), 0
    for case in cases:
        spec = case["spec"]
        if spec["split"] != "train":
            continue
        for board, candidate in zip(panels[spec["id"]], case["candidates"], strict=True):
            for root, row in zip(case["reference_roots"], candidate["outcomes"], strict=True):
                label = ev.outcome_label(row)
                if row["seed"] != root or ledger[root] != row["native_seed"]:
                    raise ValueError("mismatched training seed")
                if label is None:
                    censored += 1
                else:
                    examples.append((board, label))
                    counts[ev.CLASSES[label]] += 1
    if not examples:
        raise ValueError("no completed training combats")
    frequencies = [(counts[c] + 1) / (len(examples) + len(ev.CLASSES)) for c in ev.CLASSES]
    return tuple(examples), frequencies, {
        "counts": {c: counts[c] for c in ev.CLASSES}, "censored": censored,
        "completed": len(examples), "combats": len(examples) + censored,
    }


def _finite(tensors):
    if any(not torch.isfinite(t).all() for t in tensors):
        raise FloatingPointError("nonfinite evaluator training or prediction")


def _fit(champions, examples, seed, epochs):
    torch.default_generator.manual_seed(seed)
    order = torch.Generator(device="cpu").manual_seed(seed)
    model = ev.CombatEvaluator(champions)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    losses = []
    for _ in range(epochs):
        total = 0.0
        for indices in batched(torch.randperm(len(examples), generator=order).tolist(), BATCH_SIZE):
            boards, labels = zip(*(examples[i] for i in indices))
            optimizer.zero_grad(set_to_none=True)
            logits = model(boards)
            loss = torch.nn.functional.cross_entropy(logits, torch.tensor(labels))
            _finite([logits, loss])
            loss.backward()
            _finite(p.grad for p in model.parameters())
            optimizer.step()
            _finite(model.parameters())
            _finite(t for state in optimizer.state.values() for t in state.values())
            total += loss.item() * len(indices)
        losses.append(total / len(examples))
    return model.eval().requires_grad_(False), losses


def _freeze(out, champions, examples, validation, seed, epochs):
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.device("cpu"), torch.random.fork_rng(devices=[]):
            model, losses = _fit(champions, examples, seed, epochs)
            with (out / "model.pt").open("xb") as stream:
                torch.save({"champions": champions, "classes": ev.CLASSES,
                            "state_dict": model.state_dict()}, stream)
            predictions = {}
            with torch.inference_mode():
                for key, boards in validation.items():
                    logits = model(boards)
                    probabilities = logits.softmax(-1)
                    _finite([logits, probabilities])
                    predictions[key] = probabilities.tolist()
            return predictions, losses, sum(p.numel() for p in model.parameters())
    finally:
        torch.set_num_threads(threads)


def _means(rows):
    return {metric: fmean(r[metric] for r in rows) if rows else None for metric in RANK_METRICS}


def _ranking_summary(cases, method):
    by_roster = defaultdict(list)
    for case in cases:
        by_roster[case["own_roster"]].append(case[method]["ranking"])
    rows = [r for group in by_roster.values() for r in group]
    comparable = [r for r in rows if r["comparable_pairs"]]
    roster_means = []
    flat_rosters = undefined_rosters = 0
    for group in by_roster.values():
        scored = [r for r in group if r["comparable_pairs"]]
        if scored:
            roster_means.append(_means(scored))
        elif any(r["completed_roots"] for r in group):
            flat_rosters += 1
        else:
            undefined_rosters += 1
    return {
        "cases": len(rows), "comparable_cases": len(comparable),
        "flat_cases": sum(bool(r["completed_roots"]) and not r["comparable_pairs"] for r in rows),
        "undefined_cases": sum(not r["completed_roots"] for r in rows),
        "rosters": len(by_roster), "comparable_rosters": len(roster_means),
        "flat_rosters": flat_rosters, "undefined_rosters": undefined_rosters,
        **{k: sum(r[k] for r in rows) for k in ("candidates", "completed_roots", "excluded_roots",
                                              "comparable_pairs", "reference_ties", "prediction_ties")},
        "macro_case": _means(comparable), "macro_roster": _means(roster_means),
    }


def _score(cases, panels, owners, ledger, predictions, constant):
    results, receipts = [], []
    pooled = {method: [] for method in METHODS}
    for case in cases:
        key = case["spec"]["id"]
        boards = panels[key]
        reference = {r: ledger[r] for r in case["reference_roots"]}
        prior = {r: n for r, n in ledger.items() if r not in reference}
        rows = {b: c["outcomes"] for b, c in zip(boards, case["candidates"], strict=True)}
        observed = [row for group in rows.values() for row in group]
        receipts.extend(observed)
        result = {"id": key, "own_roster": owners[key]}
        for method, probs in (("model", predictions[key]), ("constant", [constant] * len(boards))):
            estimates = dict(zip(boards, probs, strict=True))
            ranking = ev.ranking_metrics(estimates, rows, used_seeds=prior,
                                         reference_seeds=reference, k=2)
            repeated = [estimates[b] for b in boards for _ in rows[b]]
            pooled[method].extend(repeated)
            result[method] = {"ranking": ranking, "probability": ev.probability_metrics(repeated, observed)}
        results.append(result)
    scores = {"cases": results}
    for method in METHODS:
        scores[method] = {"probability": ev.probability_metrics(pooled[method], receipts),
                          "ranking": _ranking_summary(results, method)}
    return scores


def _worse_than_constant(scores):
    model, baseline = scores["model"], scores["constant"]
    worse = []
    for metric in ("brier", "log_loss"):
        value = model["probability"][metric]
        if value is not None and value > baseline["probability"][metric]:
            worse.append(metric)
    for level in ("macro_case", "macro_roster"):
        for metric in RANK_METRICS:
            value = model["ranking"][level][metric]
            if value is None:
                continue
            other = baseline["ranking"][level][metric]
            worse_score = value < other if metric == "pairwise_accuracy" else value > other
            if worse_score:
                worse.append(f"{level}.{metric}")
    return worse


def run_experiment(data, out, *, seed, epochs):
    """Run on the validated dictionary returned by combat_dataset.load_dataset."""
    if type(seed) is not int or not 0 <= seed < 2**64 or type(epochs) is not int or not 1 <= epochs <= 100:
        raise ValueError("expected uint64 seed and 1..100 epochs")
    ledger, panels, owners = _prepare(data)
    examples, constant, train = _training_sample(data["cases"], panels, ledger)
    validation = [c for c in data["cases"] if c["spec"]["split"] == "validation"]
    inputs = {c["spec"]["id"]: panels[c["spec"]["id"]] for c in validation}
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    champions = data["pool"]["champions"]
    predictions, losses, parameters = _freeze(out, champions, examples, inputs, seed, epochs)
    with (out / "predictions.json").open("xb") as stream:
        stream.write(_json_bytes({"classes": ev.CLASSES, "constant": constant, "model": predictions}))

    scores = _score(validation, panels, owners, ledger, predictions, constant)
    # Keep the collector's compact encoding so the snapshot fits its loader's byte limit.
    with (out / "dataset.json").open("x", encoding="utf-8") as stream:
        json.dump(data, stream, sort_keys=True, separators=(",", ":"), allow_nan=False)
        stream.write("\n")
    source = Path(__file__).parent
    report = {
        "schema": "tft.ai.evaluator_experiment.v1",
        "artifacts_sha256": {name: file_hash(out / name)
                             for name in ("dataset.json", "predictions.json", "model.pt")},
        "dataset_sha256": state_hash({k: v for k, v in data.items() if k != "dataset_sha256"}),
        "plan_sha256": data.get("plan_sha256"), "pool_sha256": state_hash(data["pool"]),
        "implementation": {"python": platform.python_version(), "torch": str(torch.__version__),
                           "files_sha256": {p.name: file_hash(p) for p in
                                            [*source.glob("*.py"), source / "engine-lock.json"]}},
        "config": {"seed": seed, "epochs": epochs, "batch_size": BATCH_SIZE, "threads": 1,
                   "device": "cpu", "optimizer": "Adam", "lr": LEARNING_RATE, "k": 2,
                   "model": "CombatEvaluator", "parameters": parameters, "constant_pseudocount": 1},
        "training": {**train, "cases": len(data["cases"]) - len(validation),
                     "optimizer_steps": epochs * ((len(examples) + BATCH_SIZE - 1) // BATCH_SIZE),
                     "epoch_cross_entropy": losses, "constant": constant},
        "validation": scores, "worse_than_constant": _worse_than_constant(scores),
        "ready_for_search": False,
    }
    if "dataset_sha256" in data and report["dataset_sha256"] != data["dataset_sha256"]:
        raise ValueError("dataset checksum changed")
    with (out / "report.json").open("xb") as stream:
        stream.write(_json_bytes(report))
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--epochs", type=int, required=True)
    args = parser.parse_args(argv)
    from .combat_dataset import load_dataset

    verify_installed()
    report = run_experiment(load_dataset(args.dataset), args.out, seed=args.seed, epochs=args.epochs)
    print(json.dumps({**{m: report["validation"][m] for m in METHODS},
                      "ready_for_search": report["ready_for_search"],
                      "worse_than_constant": report["worse_than_constant"]}, allow_nan=False))


if __name__ == "__main__":
    main()
