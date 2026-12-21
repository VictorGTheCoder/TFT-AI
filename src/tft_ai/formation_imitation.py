"""Freeze matched authored and search imitation policies without running combat."""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
from dataclasses import dataclass
from itertools import batched
import json
from pathlib import Path
import platform

import torch

from . import combat_dataset as ds, positioning_stress, ranking_experiment, teacher_benchmark
from .evaluator_ablation import _write
from .evaluator_experiment import LEARNING_RATE, _finite
from .formation_policy import FormationPolicy, decode_layout, encode_formation
from .native_api import state_hash
from .positioning_generalization import merge_seed_mapping
from .positioning_task import layout_hash
from .runtime import file_hash, verify_installed

SCHEMA = "tft.ai.formation_imitation.freeze.v1"
METHODS = ("authored_imitation", "search_imitation")
MODEL_CONFIG = dict(width=32, layers=1, heads=4, ff=64)
BATCH_SIZE = 16


@dataclass(frozen=True)
class _Example:
    encoded: dict
    authored: tuple[int, ...]
    search: tuple[int, ...]


def _admit(factory, case, ledger):
    """Replay native admission and all boards without reserving new fights."""
    task, _ = positioning_stress._admit(factory, {**case, "reference_roots": []}, ledger)
    return encode_formation(*task.policy_inputs())


def _choices(encoded, board):
    target = ds._layout(board)
    indices = tuple(encoded["cells"].index([row["col"], row["row"]]) for row in target)
    if decode_layout(encoded, indices) != target:
        raise ValueError("target differs from admitted roster")
    return indices


def _screen(panel):
    # prepare_panel records every strict comparison on the same >=2 complete
    # roots. Most wins gives the top score, with ties broken by dataset order.
    wins = Counter(winner for winner, _ in panel.pairs)
    return max(range(len(panel.boards)), key=lambda i: wins[i])


def _adaptive(path, dataset, extras, sources, ledger):
    mapping = ledger.copy()
    if path is None:
        return {}, None, state_hash(mapping)

    from .adaptive_training import load_adaptive

    data = load_adaptive(path, dataset, extra_train_datasets=extras)
    if (data["schema"] != "tft.ai.adaptive_training.v1" or data["sources"] != sources
            or not mapping.items() <= data["seed_mapping"].items()):
        raise ValueError("adaptive sources or seed reservations differ")
    merge_seed_mapping(mapping, data["seed_mapping"])
    replacements = {}
    for case in data["cases"]:
        key = case["source_dataset_sha256"], case["spec"]["id"]
        if case["spec"]["split"] != "train" or key in replacements:
            raise ValueError("duplicate or non-training adaptive case")
        replacements[key] = case
    return replacements, data["dataset_sha256"], state_hash(mapping)


def _replacement(case, panel, record):
    """Selection is certified by load_adaptive. Bind it to this exact source panel."""
    for key in ("spec", "admission_root", "scenario_sha256", "fixed_sha256",
                "runtime_sha256", "cells"):
        if state_hash(record[key]) != state_hash(case[key]):
            raise ValueError("adaptive case identity changed")
    candidates = record["candidates"]
    index = record["selected_index"]
    if index is None:
        return None
    if type(index) is not int or not 0 <= index < len(candidates):
        raise ValueError("invalid adaptive selection")
    selected = candidates[index]
    board = ds.board_from_dict(selected["board"])
    if board not in panel.boards or layout_hash(ds._layout(board)) != selected["layout_hash"]:
        raise ValueError("adaptive selection outside original screening panel")
    return panel.boards.index(board)


def _prepare(dataset, extras, adaptive):
    champions, panels, validation, evidence = ranking_experiment._load_sources(dataset, extras)
    ledger = {str(root): native for root, native in validation.ledger.items()}
    replacements, digest, ledger_hash = _adaptive(
        adaptive, dataset, extras, evidence["sources"], ledger)
    evidence.update(adaptive_dataset_sha256=digest, seed_mapping_sha256=ledger_hash)
    examples, inputs, labels = [], {}, []
    counts = dict.fromkeys(("weak", "confirmed", "authored_fallback", "excluded"), 0)
    offset = 0
    for source in evidence["sources"]:
        # Ranking panels omit admission identity and native cells. Read those
        # from the same validated snapshot and reject changes between reads.
        data = ds.load_dataset(source["path"])
        if data["dataset_sha256"] != source["dataset_sha256"]:
            raise ValueError("source changed after validation")
        factory = ds.MatchupFactory(source["pool"])
        train = [case for case in data["cases"] if case["spec"]["split"] == "train"]
        group = panels[offset:offset + len(train)]
        offset += len(train)
        for case, panel, cid in zip(train, group, source["train_case_ids"], strict=True):
            if cid != case["spec"]["id"]:
                raise ValueError("training case order changed")
            encoded = _admit(factory, case, ledger)
            record = replacements.pop((source["dataset_sha256"], cid), None)
            index = _screen(panel) if record is None else _replacement(case, panel, record)
            if index is None:
                kind = "excluded"
            else:
                kind = "weak" if record is None else "confirmed"
                if index == 0:
                    kind = "authored_fallback"
                examples.append(_Example(encoded, _choices(encoded, panel.boards[0]),
                                         _choices(encoded, panel.boards[index])))
            counts[kind] += 1
            labels.append({"source_dataset_sha256": source["dataset_sha256"], "case_id": cid,
                           "kind": kind, "index": index, "completed_roots": panel.completed_roots,
                           "adaptive": record is not None})
        if source["role"] == "primary":
            for case in validation.cases:
                cid = case["spec"]["id"]
                inputs[cid] = _admit(factory, case, ledger)
    if replacements or offset != len(panels) or not examples:
        raise ValueError("unmatched adaptive case, missing panels or empty training set")
    evidence["labels"] = labels
    training = {"cases": len(panels), "examples": len(examples), "labels": counts,
                "excluded_roots": sum(p.excluded_roots for p in panels),
                "active_units_per_epoch": sum(e.encoded["own_count"] for e in examples)}
    return champions, examples, inputs, evidence, training


class _CheckLogits(torch.overrides.TorchFunctionMode):
    """Check pointer scores before FormationPolicy inserts intentional -inf masks."""

    def __torch_function__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        if func is torch.einsum:
            _finite([result])
        return result


def _forward(model, inputs, choices=None):
    if any(u["championId"] not in model.champion_index or u["itemIds"]
           for encoded in inputs for u in encoded["units"]):
        raise ValueError("unknown champion or item in formation vocabulary")
    batch = model.tensorize(inputs)
    with _CheckLogits():
        picks, logp, entropy, values = model(batch, choices=choices, greedy=choices is None)
    _finite([logp, entropy, values])
    return picks[:, 0], logp


def _loss(model, examples, method):
    if method not in METHODS:
        raise ValueError("unknown imitation method")
    inputs = [e.encoded for e in examples]
    targets = [e.authored if method == METHODS[0] else e.search for e in examples]
    steps = max(e["own_count"] for e in inputs)
    padded = []
    for encoded, target in zip(inputs, targets, strict=True):
        decode_layout(encoded, target)
        padded.append([list(target) + [-1] * (steps - len(target))])
    choices = torch.tensor(padded, dtype=torch.long)
    picks, logp = _forward(model, inputs, choices)
    if not torch.equal(picks, choices[:, 0]):
        raise ValueError("forced choices changed")
    # FormationPolicy sums log probabilities and zeroes padded steps.
    units = sum(map(len, targets))
    loss = -logp.sum() / units
    _finite([loss])
    return loss, units


def _fit(model, examples, orders, method):
    model.train()
    model.value_head.requires_grad_(False)
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(parameters, lr=LEARNING_RATE)
    history, steps = [], 0
    for order in orders:
        total, units = 0.0, 0
        for indices in batched(order, BATCH_SIZE):
            optimizer.zero_grad(set_to_none=True)
            loss, active = _loss(model, [examples[i] for i in indices], method)
            loss.backward()
            _finite(p.grad for p in parameters)
            optimizer.step()
            _finite(model.parameters())
            _finite(t for state in optimizer.state.values() for t in state.values())
            total += loss.item() * active
            units += active
            steps += 1
        history.append(total / units)
    model.eval().requires_grad_(False)
    return {"epoch_nll_per_unit": history, "optimizer_steps": steps}


@torch.inference_mode()
def _predict(model, inputs):
    layouts = {}
    for keys in batched(inputs, BATCH_SIZE):
        picks, _ = _forward(model, [inputs[key] for key in keys])
        for key, row in zip(keys, picks.tolist(), strict=True):
            encoded = inputs[key]
            n = encoded["own_count"]
            if any(i != -1 for i in row[n:]):
                raise ValueError("unexpected greedy padding")
            layouts[key] = decode_layout(encoded, row[:n])
    return layouts


def _freeze(out, champions, examples, inputs, training, seed, epochs):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    orders = [torch.randperm(len(examples), generator=generator).tolist() for _ in range(epochs)]
    torch.default_generator.manual_seed(seed)
    initial = FormationPolicy(champions, [], None, **MODEL_CONFIG)
    training["initial_weights_sha256"] = state_hash(
        {k: t.tolist() for k, t in initial.state_dict().items()})
    training["epoch_orders_sha256"] = state_hash(orders)
    training["methods"] = {}
    runs = []
    for method in METHODS:
        model = deepcopy(initial)
        training["methods"][method] = _fit(model, examples, orders, method)
        identity = {"method": method, "seed": seed}
        checkpoint, predictions = f"{method}-{seed}.pt", f"{method}-{seed}.json"
        with (out / checkpoint).open("xb") as stream:
            model.save(stream, {**identity, "model_config": model.config})
        layouts = _predict(model, inputs)
        _write(out / predictions, {**identity, "layouts": layouts, "layout_hashes": {
            key: layout_hash(layout) for key, layout in layouts.items()}})
        runs.append({**identity, "checkpoint": checkpoint, "predictions": predictions})
    return runs


def run_experiment(dataset, out, *, extra_train_datasets=(), adaptive=None, seed=21, epochs=20):
    teacher_benchmark._count("seed", seed, 0, 2**64 - 1)
    teacher_benchmark._count("epochs", epochs, 1, 100)
    out = Path(out)
    if out.exists():
        raise FileExistsError(out)
    verify_installed()
    champions, examples, inputs, evidence, training = _prepare(
        dataset, tuple(extra_train_datasets), adaptive)
    out.mkdir(parents=True, exist_ok=False)
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.device("cpu"), torch.random.fork_rng(devices=[]):
            runs = _freeze(out, champions, examples, inputs, training, seed, epochs)
    finally:
        torch.set_num_threads(threads)

    source = Path(__file__).parent
    files = [run[k] for run in runs for k in ("checkpoint", "predictions")]
    manifest = {
        "schema": SCHEMA, **evidence, "runs": runs, "training": training,
        "artifacts_sha256": {name: file_hash(out / name) for name in files},
        "implementation": {"python": platform.python_version(), "torch": str(torch.__version__),
                           "files_sha256": {p.name: file_hash(p) for p in
                                            [*source.glob("*.py"), source / "engine-lock.json"]}},
        "config": {"seed": seed, "epochs": epochs, "batch_size": BATCH_SIZE,
                   "model_config": MODEL_CONFIG, "methods": METHODS, "device": "cpu",
                   "threads": 1, "optimizer": "Adam", "lr": LEARNING_RATE,
                   "selection": "last epoch", "prediction": "greedy"},
    }
    _write(out / "manifest.json", manifest)
    report = {"schema": "tft.ai.formation_imitation.v1",
              "manifest_sha256": file_hash(out / "manifest.json"),
              "dataset_sha256": evidence["sources"][0]["dataset_sha256"],
              "training": training, "validation_cases": len(inputs), "ready_for_search": False}
    _write(out / "report.json", report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--extra-train-dataset", type=Path, action="append", default=[])
    parser.add_argument("--adaptive", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=21)
    parser.add_argument("--epochs", type=int, default=20)
    args = parser.parse_args(argv)
    report = run_experiment(args.dataset, args.out, extra_train_datasets=args.extra_train_dataset,
                            adaptive=args.adaptive, seed=args.seed, epochs=args.epochs)
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
