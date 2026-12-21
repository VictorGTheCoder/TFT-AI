"""Confirm outcome-screened development panels on fresh paired combat roots."""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
from statistics import fmean

from . import combat_dataset as ds
from . import combat_evaluator as ev
from . import teacher_benchmark as teacher
from .formation_policy import encode_formation
from .formation_pool import MatchupFactory
from .native_api import state_hash
from .positioning_generalization import merge_seed_mapping, seed_for
from .positioning_task import FixedMatchup, layout_hash
from .runtime import file_hash, verify_installed

SCHEMA = "tft.ai.positioning_stress.v1"
MAX_COMBATS = 256
MAX_PANELS = 16
MIN_COMPLETED = 2
MIN_SPREAD = .25


def _panel(roots, candidates, ledger):
    """Compare means on exactly the same completed roots for every layout."""
    groups = [c["outcomes"] for c in candidates]
    totals = [0.0] * len(groups)
    completed = 0
    for root, *rows in zip(roots, *groups, strict=True):
        for row in rows:
            ev.outcome_label(row)
            if (set(row) != {"seed", "native_seed", "winner", "reward", "time_limit"}
                    or row["seed"] != root or row["native_seed"] != ledger[str(root)]):
                raise ValueError("unpaired stress receipt")
        if any(r["time_limit"] for r in rows):
            continue
        completed += 1
        for i, row in enumerate(rows):
            totals[i] += teacher.SCORES[row["winner"]]
    spread = (max(totals) - min(totals)) / completed if completed else None
    status = "undefined" if not completed else ("comparable" if spread else "flat")
    return {"completed_roots": completed, "excluded_roots": len(roots) - completed,
            "spread": spread, "status": status}


def _plan(dataset, *, max_panels, seeds, seed):
    teacher._count("max_panels", max_panels, 1, MAX_PANELS)
    teacher._count("seeds", seeds, 1, MAX_COMBATS // 2)
    teacher._count("seed", seed, 0, 2**64 - 1)
    if (dataset["schema"] != ds.SCHEMA
            or {c["spec"]["split"] for c in dataset["cases"]} != set(ds.SPLITS)
            or dataset["dataset_sha256"] != state_hash(
                {k: v for k, v in dataset.items() if k != "dataset_sha256"})):
        raise ValueError("expected unchanged train and validation dataset")

    ledger = dataset["seed_mapping"].copy()
    validation = {c["spec"]["id"]: c for c in dataset["cases"]
                  if c["spec"]["split"] == "validation"}
    screening = []
    for cid, case in validation.items():
        stats = _panel(case["reference_roots"], case["candidates"], ledger)
        eligible = stats["completed_roots"] >= MIN_COMPLETED and stats["spread"] >= MIN_SPREAD
        screening.append({"id": cid, **stats, "eligible": eligible, "selected": False})
    ranked = sorted((s for s in screening if s["eligible"]), key=lambda s: (-s["spread"], s["id"]))
    cases, requested = [], set(ledger)
    for row in ranked[:max_panels]:
        row["selected"] = True
        cid = row["id"]
        case = deepcopy(validation[cid])
        for candidate in case["candidates"]:
            del candidate["outcomes"]
        roots = [seed_for(seed, cid, "positioning-stress", i) for i in range(seeds)]
        for root in roots:
            if str(root) in requested:
                raise ValueError("stress root reused")
            requested.add(str(root))
        cases.append({**case, "reference_roots": roots})
    budget = seeds * sum(len(c["candidates"]) for c in cases)
    if budget > MAX_COMBATS:
        raise ValueError("stress exceeds 256-combat budget")
    return {"schema": SCHEMA, "scope": "outcome-conditioned development validation",
            "dataset_sha256": dataset["dataset_sha256"], "source_sha256": file_hash(__file__),
            "config": dict(max_panels=max_panels, seeds=seeds, seed=seed),
            "selection": {"min_completed_roots": MIN_COMPLETED, "min_spread": MIN_SPREAD,
                          "order": "descending spread, ascending case ID"},
            "screening": screening, "cases": cases, "seed_mapping": ledger,
            "planned_combats": budget}


def _admit(factory, case, ledger):
    scenario = factory.scenario(case["spec"])
    if state_hash(scenario) != case["scenario_sha256"]:
        raise RuntimeError("stress scenario changed")
    root = case["admission_root"]
    task = FixedMatchup(scenario, allow_provisional_numeric=True, admission_seed=root)
    teacher._reserve(task, case["reference_roots"], ledger)
    task.reset(root)
    if (task.fixed != case["fixed_sha256"] or state_hash(task.runtime) != case["runtime_sha256"]
            or task.seed_mapping[root] != ledger[str(root)]
            or layout_hash(task.original_layout) != case["candidates"][0]["layout_hash"]):
        raise RuntimeError("stress admission changed")
    obs, mask = task.policy_inputs()
    if encode_formation(obs, mask)["cells"] != case["cells"]:
        raise RuntimeError("stress admission cells changed")
    targets = []
    for candidate in case["candidates"]:
        board = ds.board_from_dict(candidate["board"])
        target = ds._layout(board)
        if (layout_hash(target) != candidate["layout_hash"]
                or ev.encode_candidate(obs, mask, target) != board):
            raise RuntimeError("stress candidate changed")
        targets.append(target)
    return task, targets


def _report(plan, results):
    rows, cases = [], []
    for case, result in zip(plan["cases"], results, strict=True):
        candidates = result["candidates"]
        expected = [c["layout_hash"] for c in case["candidates"]]
        if (result["id"] != case["spec"]["id"] or type(candidates) is not list
                or any(set(c) != {"layout_hash", "outcomes"} or type(c["outcomes"]) is not list
                       for c in candidates)
                or [c["layout_hash"] for c in candidates] != expected):
            raise ValueError("stress panel identity or order changed")
        stats = _panel(case["reference_roots"], candidates, plan["seed_mapping"])
        rows.extend(r for c in candidates for r in c["outcomes"])
        cases.append({"id": result["id"], "candidates": candidates, **stats})
    counts = {s: sum(c["status"] == s for c in cases) for s in ("comparable", "flat", "undefined")}
    summary = {**teacher.summarize(rows), **counts, "selected": len(cases),
               "eligible": sum(s["eligible"] for s in plan["screening"])}
    report = {"plan": plan, "cases": cases, "actual_combats": len(rows), "summary": summary,
              "status": "complete" if cases else "no_eligible_panels", "ready_for_search": False}
    return {**report, "report_sha256": state_hash(report)}


def run(dataset, output, *, seed, max_panels=6, seeds=6, consent=False):
    """Collect from an unchanged combat_dataset.load_dataset dictionary."""
    if consent is not True:
        raise ValueError("explicit provisional numeric consent required")
    plan = _plan(dataset, max_panels=max_panels, seeds=seeds, seed=seed)
    out = Path(output)
    out.mkdir(parents=True, exist_ok=False)
    ledger = plan["seed_mapping"]
    tasks = []
    if plan["cases"]:
        factory = MatchupFactory(dataset["pool"])
        tasks = [_admit(factory, case, ledger) for case in plan["cases"]]
    plan["plan_sha256"] = state_hash(plan)
    ds._write(out / "plan.json", plan)

    results = []
    for case, (task, targets) in zip(plan["cases"], tasks, strict=True):
        candidates = [{"layout_hash": layout_hash(target),
                       "outcomes": teacher._outcomes(task, target, case["reference_roots"], ledger)}
                      for target in targets]
        results.append({"id": case["spec"]["id"], "candidates": candidates})
    actual = sum(task.combat_calls for task, _ in tasks)
    report = _report(plan, results)
    if (actual != plan["planned_combats"] or actual != report["actual_combats"]
            or state_hash({k: v for k, v in plan.items() if k != "plan_sha256"}) != plan["plan_sha256"]
            or file_hash(__file__) != plan["source_sha256"]
            or ds._implementation() != dataset["provenance"]["implementation"]):
        raise RuntimeError("stress count, plan or implementation changed")
    ds._write(out / "report.json", report)
    return report


def _verify(dataset, report):
    saved = report["plan"]
    plan = _plan(dataset, **saved["config"])
    ledger = plan["seed_mapping"]
    for case in plan["cases"]:
        merge_seed_mapping(ledger, {r: saved["seed_mapping"][str(r)] for r in case["reference_roots"]})
    plan["plan_sha256"] = state_hash(plan)
    if state_hash(plan) != state_hash(saved):
        raise ValueError("stress plan or seed mapping changed")
    expected = _report(plan, report["cases"])
    if state_hash(expected) != state_hash(report):
        raise ValueError("stress report changed")
    return plan


def score_frozen_predictions(dataset, stress_report, predictions_by_case):
    """Score previously frozen win/draw/loss vectors in original candidate order."""
    try:
        plan = _verify(dataset, stress_report)
        ledger = {int(r): n for r, n in plan["seed_mapping"].items()}
        scores = []
        for case, result in zip(plan["cases"], stress_report["cases"], strict=True):
            boards = [ds.board_from_dict(c["board"]) for c in case["candidates"]]
            predictions = dict(zip(boards, predictions_by_case[result["id"]], strict=True))
            rows = {b: c["outcomes"] for b, c in zip(boards, result["candidates"], strict=True)}
            reference = {r: ledger[r] for r in case["reference_roots"]}
            prior = {r: n for r, n in ledger.items() if r not in reference}
            ranking = ev.ranking_metrics(predictions, rows, used_seeds=prior,
                                         reference_seeds=reference, k=2)
            probability = ev.probability_metrics([predictions[b] for b in boards for _ in rows[b]],
                                                 [r for b in boards for r in rows[b]])
            scores.append({"id": result["id"], "status": result["status"],
                           "ranking": ranking, "probability": probability})
    except (KeyError, TypeError, IndexError, AttributeError, OverflowError) as exc:
        raise ValueError("malformed stress report or predictions") from exc
    comparable = [c["ranking"] for c in scores if c["status"] == "comparable"]
    macro = {k: fmean(r[k] for r in comparable) if comparable else None
             for k in ("pairwise_accuracy", "top1_regret", "shortlist_regret")}
    completed = [c["probability"] for c in scores if c["probability"]["completed"]]
    probability_macro = {k: fmean(r[k] for r in completed) if completed else None
                         for k in ("brier", "log_loss")}
    return {"report_sha256": stress_report["report_sha256"], "cases": scores,
            "summary": stress_report["summary"].copy(), "macro_case": macro,
            "probability_macro_case": probability_macro}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--seeds", type=int, default=6)
    parser.add_argument("--max-panels", type=int, default=6)
    parser.add_argument("--allow-provisional-numeric", dest="consent", action="store_true")
    args = vars(parser.parse_args(argv))
    verify_installed()
    report = run(ds.load_dataset(args.pop("dataset")), args.pop("out"), **args)
    print(json.dumps({"plan_sha256": report["plan"]["plan_sha256"],
                      **{k: report[k] for k in ("status", "report_sha256", "actual_combats", "summary")}}))


if __name__ == "__main__":
    main()
