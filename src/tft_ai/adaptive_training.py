"""Collect a bounded follow-up to original training panels on fresh paired roots."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
from itertools import combinations
import json
from pathlib import Path
import random

from . import combat_dataset as ds, combat_evaluator as ev
from . import positioning_stress as stress, ranking_experiment, teacher_benchmark as teacher
from .formation_policy import decode_layout, encode_formation
from .formation_pool import MatchupFactory
from .native_api import state_hash
from .positioning_generalization import seed_for
from .positioning_task import layout_hash
from .ranking_objectives import prepare_panel
from .runtime import file_hash, verify_installed

SCHEMA = "tft.ai.adaptive_training.v1"
MAX_COMBATS = 768
MAX_PANELS = 24
ORIGINALS = 4
MAX_CANDIDATES = ORIGINALS + 2


def _implementation():
    files = ("adaptive_training.py", "positioning_stress.py", "ranking_experiment.py",
             "ranking_objectives.py", "evaluator_experiment.py")
    return {name: file_hash(Path(__file__).with_name(name)) for name in files}


def _training(sources, ledger):
    # The ranking loader returns aggregated training targets. Recover receipts
    # only from the exact same checked documents for paired comparisons.
    training = {}
    screening = []
    for index, source in enumerate(sources):
        path = Path(source["path"])
        data = ds._read(path / "dataset.json" if path.is_dir() else path)
        digest = source["dataset_sha256"]
        if data.pop("dataset_sha256", None) != digest or state_hash(data) != digest:
            raise ValueError("source changed after pooled admission")
        for case in data["cases"]:
            spec = case["spec"]
            if spec["split"] != "train":
                continue
            key = (digest, spec["id"])
            if key in training or len(case["candidates"]) != ORIGINALS:
                raise ValueError("expected unique train panels with four original candidates")
            training[key] = case
            stats = stress._panel(case["reference_roots"], case["candidates"], ledger)
            screening.append({
                "source_index": index, "source_dataset_sha256": digest, "id": spec["id"],
                "team_size": case["team_size"], "variant": spec["variant"], **stats,
                "eligible": stats["completed_roots"] >= 2 and stats["spread"] > 0,
            })
    return training, screening


def _stream(row):
    # The dataset checksum covers validation receipts. Never seed or break
    # ties with that digest, even though it is part of the case identity.
    return f'{row["source_index"]}/{row["id"]}'


def _select(screening, panels, seed):
    """Target the largest spreads, then fill from distinct stratified cases."""
    available = {_stream(row): row for row in screening}
    limit = min(panels, len(available))
    selected = []
    for arm, quota in (("targeted", limit // 2), ("exploration", limit)):
        strata, sources, sizes, styles = Counter(), Counter(), Counter(), Counter()

        def priority(row):
            src, size, style = row["source_index"], row["team_size"], row["variant"]
            spread = row["spread"] if arm == "targeted" else 0
            return (-spread, strata[src, size, style],
                    sources[src] + sizes[size] + styles[style], sources[src],
                    seed_for(seed, _stream(row), "adaptive-" + arm), _stream(row))

        while len(selected) < quota:
            options = (r for r in available.values() if arm == "exploration" or r["eligible"])
            row = min(options, key=priority, default=None)
            if row is None:
                break
            del available[_stream(row)]
            selected.append((arm, row))
            src, size, style = row["source_index"], row["team_size"], row["variant"]
            strata[src, size, style] += 1
            sources[src] += 1
            sizes[size] += 1
            styles[style] += 1
    return selected


def _local(choices, cells):
    for i, j in combinations(range(len(choices)), 2):
        swapped = choices.copy()
        swapped[i], swapped[j] = swapped[j], swapped[i]
        yield "authored_swap", swapped
    for i in range(len(choices)):
        for dest in cells:
            if dest not in choices:
                moved = choices.copy()
                moved[i] = dest
                yield "authored_move", moved


def _extend(task, targets, case):
    obs, mask = task.policy_inputs()
    encoded = encode_formation(obs, mask)
    cells = range(len(encoded["cells"]))
    authored = {u["signature"][0]: encoded["cells"].index([u["col"], u["row"]])
                for u in targets[0]}
    choices = [authored[s[0]] for s in encoded["signatures"]]
    seen = {c["layout_hash"] for c in case["candidates"]}
    families = ["authored"] + ["original_random"] * (ORIGINALS - 1)
    rng = random.Random(case["proposal_seed"])
    draws = (("independent_random", rng.sample(cells, len(choices))) for _ in range(64))
    for proposals in (_local(choices, cells), draws):
        for family, assignment in proposals:
            target = decode_layout(encoded, assignment)
            digest = layout_hash(target)
            if digest in seen:
                continue
            board = ev.encode_candidate(obs, mask, target)
            case["candidates"].append({"layout_hash": digest,
                                       "board": json.loads(json.dumps(asdict(board)))})
            families.append(family)
            seen.add(digest)
            targets.append(target)
            break
    case["proposal_families"] = families


def _comparisons(candidates):
    reference = candidates[0]["outcomes"]
    return [teacher.paired_difference(c["outcomes"], reference) for c in candidates]


def _plan(dataset, extras, *, panels, seeds, seed):
    teacher._count("panels", panels, 1, MAX_PANELS)
    teacher._count("seeds", seeds, 1, MAX_COMBATS // MAX_CANDIDATES)
    teacher._count("seed", seed, 0, 2**64 - 1)
    verify_installed()
    _, _, validation, evidence = ranking_experiment._load_sources(dataset, extras)
    ledger = {str(root): native for root, native in validation.ledger.items()}
    sources = evidence["sources"]
    training, screening = _training(sources, ledger)
    selected = _select(screening, panels, seed)
    if len(selected) * MAX_CANDIDATES * seeds > MAX_COMBATS:
        raise ValueError("adaptive request exceeds 768-combat budget")

    factories, tasks, cases = {}, [], []
    for arm, row in selected:
        index, digest = row["source_index"], row["source_dataset_sha256"]
        if index not in factories:
            factories[index] = MatchupFactory(sources[index]["pool"])
        original = training[digest, row["id"]]
        prior = original["candidates"]
        case = {
            **original, "source_dataset_sha256": digest, "source_index": index, "arm": arm,
            "screening_roots": original["reference_roots"],
            "screening_vs_authored": _comparisons(prior),
            "proposal_seed": seed_for(seed, _stream(row), "adaptive-proposal"),
            "reference_roots": [seed_for(seed, _stream(row), "adaptive-reference", i)
                                for i in range(seeds)],
            "candidates": [{"board": c["board"], "layout_hash": c["layout_hash"]} for c in prior],
        }
        # Re-admit every original board, including authored index zero.
        # This also reserves fresh native seeds against the entire ledger.
        task, targets = stress._admit(factories[index], case, ledger)
        _extend(task, targets, case)
        tasks.append((task, targets))
        cases.append(case)

    plan = {"schema": SCHEMA, **evidence, "implementation": _implementation(),
            "config": dict(panels=panels, seeds=seeds, seed=seed),
            "screening": screening, "cases": cases, "seed_mapping": ledger,
            "planned_combats": seeds * sum(len(c["candidates"]) for c in cases)}
    plan["plan_sha256"] = state_hash(plan)
    return plan, tasks


def _teacher(screening, fresh):
    """Require a complete two-phase comparison for the same original layout."""
    def complete(row):
        return row["completed_pairs"] >= 2 and row["excluded_pairs"] == 0

    if not all(complete(phase[0]) for phase in (screening, fresh)):
        return None, "unscorable"
    # Freeze preference by original improvement, then original position.
    eligible = [i for i in range(1, len(screening))
                if all(complete(phase[i]) and phase[i]["mean_score_delta"] > 0
                       for phase in (screening, fresh))]
    if not eligible:
        return 0, "authored_fallback"
    return max(eligible, key=lambda i: screening[i]["mean_score_delta"]), "confirmed"


def _yield(cases):
    reasons = Counter(c["selection_reason"] for c in cases)
    return {"panels": len(cases), "confirmed": reasons["confirmed"],
            "authored_fallback": reasons["authored_fallback"], "unscorable": reasons["unscorable"],
            "ranking_panels": sum(c["ranking_pairs"] > 0 for c in cases),
            "ranking_pairs": sum(c["ranking_pairs"] for c in cases)}


def _finish(plan, outcomes):
    """Rebuild all derived fields solely from a replayed plan and raw receipts."""
    cases = []
    for case, groups in zip(plan["cases"], outcomes, strict=True):
        candidates = [{**c, "outcomes": rows}
                      for c, rows in zip(case["candidates"], groups, strict=True)]
        labeled = {**case, "candidates": candidates}
        panel = prepare_panel(labeled)
        fresh = _comparisons(candidates)
        index, reason = _teacher(case["screening_vs_authored"], fresh)
        cases.append({**labeled, "fresh_vs_authored": fresh, "selected_index": index,
                      "selection_reason": reason, "ranking_pairs": len(panel.pairs)})

    # Collector diagnostics additionally check every receipt against the
    # reserved native seed, including timeouts and flat panels.
    summary = ds._summary(cases, {"candidates": MAX_CANDIDATES}, plan["seed_mapping"])
    if summary["combats"] != plan["planned_combats"]:
        raise ValueError("adaptive fight count differs from plan")
    summary.update(
        screened=len(plan["screening"]), eligible=sum(r["eligible"] for r in plan["screening"]),
        teachers=_yield(cases),
        by_arm={arm: _yield([c for c in cases if c["arm"] == arm])
                for arm in ("targeted", "exploration")},
        by_source=[_yield([c for c in cases if c["source_index"] == i])
                   for i in range(len(plan["sources"]))],
        proposals=dict(Counter(family for c in cases for family in c["proposal_families"])),
    )
    data = {**plan, "cases": cases, "actual_combats": summary["combats"], "summary": summary}
    return {**data, "dataset_sha256": state_hash(data)}


def load_adaptive(path, dataset, extra_train_datasets=()):
    """Replay admission and all decisions without fighting. Require original source order."""
    path = Path(path)
    try:
        data = ds._read(path / "dataset.json" if path.is_dir() else path)
        digest = data.pop("dataset_sha256")
        if data["schema"] != SCHEMA or digest != state_hash(data):
            raise ValueError("unknown adaptive schema or checksum mismatch")
        plan, _ = _plan(dataset, extra_train_datasets, **data["config"])
        if data["plan_sha256"] != plan["plan_sha256"]:
            raise ValueError("adaptive sources, schedule or admission changed")
        if path.is_dir() and state_hash(ds._read(path / "plan.json")) != state_hash(plan):
            raise ValueError("saved plan changed")
        outcomes = [[c["outcomes"] for c in case["candidates"]] for case in data["cases"]]
        expected = _finish(plan, outcomes)
        if digest != expected["dataset_sha256"]:
            raise ValueError("adaptive plan, targets or diagnostics changed")
        return expected
    except (KeyError, IndexError, TypeError, AttributeError, RecursionError, OverflowError) as exc:
        raise ValueError("malformed adaptive training artifact") from exc


def run(dataset, out, *, seed, extra_train_datasets=(), panels=24, seeds=4, consent=False):
    if consent is not True:
        raise ValueError("explicit provisional numeric consent required")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    plan, tasks = _plan(dataset, extra_train_datasets, panels=panels, seeds=seeds, seed=seed)
    ds._write(out / "plan.json", plan)
    outcomes = [[teacher._outcomes(task, target, case["reference_roots"], plan["seed_mapping"])
                 for target in targets]
                for case, (task, targets) in zip(plan["cases"], tasks, strict=True)]
    actual = sum(task.combat_calls for task, _ in tasks)
    if (actual != plan["planned_combats"] or actual > MAX_COMBATS
            or state_hash(ds._read(out / "plan.json")) != state_hash(plan)
            or _implementation() != plan["implementation"]
            or ds._implementation() != plan["collector_implementation"]):
        raise RuntimeError("adaptive count, frozen plan or implementation changed")
    data = _finish(plan, outcomes)
    ds._write(out / "dataset.json", data)
    return data


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--extra-train-dataset", type=Path, action="append", default=[],
                        dest="extra_train_datasets")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--panels", type=int, default=24)
    parser.add_argument("--seeds", type=int, default=4)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--allow-provisional-numeric", dest="consent", action="store_true")
    data = run(**vars(parser.parse_args(argv)))
    print(json.dumps({k: data[k] for k in ("schema", "plan_sha256", "dataset_sha256",
                                           "actual_combats", "summary")}, allow_nan=False))


if __name__ == "__main__":
    main()
