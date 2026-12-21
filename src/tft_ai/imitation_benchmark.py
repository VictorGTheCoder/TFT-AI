"""Compare frozen constructive policies and native search on fresh development roots."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
from statistics import fmean

from . import combat_dataset as ds, combat_evaluator as ev
from . import positioning_decisions as decisions, positioning_stress as stress
from . import ranking_experiment, teacher_benchmark as teacher
from .formation_pool import MatchupFactory
from .native_api import state_hash
from .positioning_generalization import merge_seed_mapping, seed_for
from .positioning_task import layout_hash
from .runtime import file_hash, verify_installed

SCHEMA = "tft.ai.imitation_benchmark.v1"
FREEZE = "tft.ai.formation_imitation.freeze.v1"
MODELS = ("authored_imitation", "search_imitation")
PAID = ("native_uniform", "native_random_shortlist")
METHODS = ("authored", "random", *MODELS, *PAID)
REFERENCES = ("authored", "native_uniform")
MAX_COMBATS = 1024


def _check_sources(saved, sources):
    for record, source in zip(saved, sources, strict=True):
        # Allow relocating an unchanged input, preserving source order and role.
        if (type(record["path"]) is not str
                or state_hash({**record, "path": source["path"]}) != state_hash(source)):
            raise ValueError("source provenance mismatch")


def _sources(dataset, extras, adaptive):
    _, _, validation, evidence = ranking_experiment._load_sources(dataset, extras)
    ledger = {str(root): native for root, native in validation.ledger.items()}
    digest = None
    if adaptive is not None:
        from .adaptive_training import load_adaptive

        data = load_adaptive(adaptive, dataset, extra_train_datasets=extras)
        if data["schema"] != "tft.ai.adaptive_training.v1":
            raise ValueError("unexpected adaptive schema")
        _check_sources(data["sources"], evidence["sources"])
        combined = data["seed_mapping"]
        if not ledger.items() <= combined.items():
            raise ValueError("adaptive ledger missing original reservations")
        merge_seed_mapping(ledger, combined)
        digest = data["dataset_sha256"]
    return validation, ledger, {**evidence, "adaptive_dataset_sha256": digest,
                                "seed_mapping_sha256": state_hash(ledger)}


def _predictions(directory, manifest, ids):
    config = manifest["config"]
    seed = config["seed"]
    teacher._count("model seed", seed, 0, 2**64 - 1)
    if (config.get("methods", list(MODELS)) != list(MODELS)
            or config.get("prediction", "greedy") != "greedy"):
        raise ValueError("unexpected imitation methods or decoding")
    hashes, used, predictions = manifest["artifacts_sha256"], set(), {}
    for run in manifest["runs"]:
        method = run["method"]
        if (method not in MODELS or method in predictions
                or type(run["seed"]) is not int or run["seed"] != seed):
            raise ValueError("unexpected, repeated or mismatched model run")
        for field in ("checkpoint", "predictions"):
            name = run[field]
            if (not name or Path(name).name != name or name in used
                    or name in ("..", "manifest.json", "report.json")):
                raise ValueError("invalid or reused artifact name")
            used.add(name)
        checkpoint, name = run["checkpoint"], run["predictions"]
        value, digest = decisions._json(directory / name)
        if digest != hashes[name] or file_hash(directory / checkpoint) != hashes[checkpoint]:
            raise ValueError("model artifact changed")
        if (set(value) != {"method", "seed", "layouts", "layout_hashes"}
                or value["method"] != method or type(value["seed"]) is not int
                or value["seed"] != seed or value["layouts"].keys() != ids
                or value["layout_hashes"].keys() != ids):
            raise ValueError("prediction identity or validation coverage changed")
        for cid, target in value["layouts"].items():
            if (type(target) is not list or layout_hash(target) != value["layout_hashes"][cid]
                    or state_hash(target) != value["layout_hashes"][cid]):
                raise ValueError("noncanonical or changed predicted layout")
        predictions[method] = value["layouts"]
    if used != hashes.keys() or predictions.keys() != set(MODELS):
        raise ValueError("incomplete model inventory")
    return predictions


def _models(directory, evidence, ids):
    manifest, digest = decisions._json(directory / "manifest.json")
    report, report_digest = decisions._json(directory / "report.json")
    try:
        if (manifest["schema"] != FREEZE or report["manifest_sha256"] != digest
                or report.get("schema", "tft.ai.formation_imitation.v1") != "tft.ai.formation_imitation.v1"
                or report.get("validation_cases", len(ids)) != len(ids)
                or report["dataset_sha256"] != evidence["sources"][0]["dataset_sha256"]
                or manifest["adaptive_dataset_sha256"] != evidence["adaptive_dataset_sha256"]
                or manifest["seed_mapping_sha256"] != evidence["seed_mapping_sha256"]):
            raise ValueError("model manifest, dataset or ledger mismatch")
        _check_sources(manifest["sources"], evidence["sources"])
        for field in ("collector_implementation", "runtimes"):
            if field in manifest and state_hash(manifest[field]) != state_hash(evidence[field]):
                raise ValueError("model collector or runtime mismatch")
        predictions = _predictions(directory, manifest, ids)
    except (KeyError, TypeError, AttributeError, IndexError, OverflowError) as exc:
        raise ValueError("malformed frozen model evidence") from exc
    return predictions, {"path": str(directory), "manifest_sha256": digest,
                         "report_sha256": report_digest, "config": manifest["config"],
                         "runs": manifest["runs"], "artifacts_sha256": manifest["artifacts_sha256"]}


def _propose(case, predictions, seed, evaluation_seeds):
    cid = case["spec"]["id"]
    candidates = [{"layout_hash": c["layout_hash"], "board": c["board"]}
                  for c in case["candidates"]]
    proposal_seed = seed_for(seed, cid, "imitation-shortlist")
    direct = {"authored": candidates[0]["layout_hash"], "random": candidates[1]["layout_hash"]}
    direct.update({m: layout_hash(predictions[m][cid]) for m in MODELS})
    return {**case, "candidates": candidates, "screening_roots": case["reference_roots"][:2],
            "reference_roots": [seed_for(seed, cid, "imitation-evaluation", i)
                                for i in range(evaluation_seeds)],
            "proposal": {"seed": proposal_seed, "direct": direct,
                         "shortlists": {"native_uniform": list(range(4)),
                                        "native_random_shortlist":
                                            random.Random(proposal_seed).sample(range(4), 2)}}}


def _select(case, original):
    screening = {m: decisions._screen(original["candidates"], indices)
                 for m, indices in case["proposal"]["shortlists"].items()}
    methods = {**case["proposal"]["direct"],
               **{m: case["candidates"][s["selected"]]["layout_hash"]
                  for m, s in screening.items()}}
    case.update(screening=screening, methods=methods, evaluation_hashes=sorted(set(methods.values())))


def _admit(factory, validation, cases, predictions, ledger):
    """Check the entire prediction domain. Only the chosen prefix gets fresh roots."""
    tasks = []
    for i, original in enumerate(validation.cases):
        selected = i < len(cases)
        case = cases[i] if selected else {**original, "reference_roots": []}
        task, targets = stress._admit(factory, case, ledger)
        obs, mask = task.policy_inputs()
        layouts = {layout_hash(t): t for t in targets}
        for method in MODELS:
            target = predictions[method][case["spec"]["id"]]
            board = ev.encode_candidate(obs, mask, target)
            if state_hash(ds._layout(board)) != state_hash(target):
                raise ValueError("prediction differs from native canonical layout")
            layouts[layout_hash(target)] = target
        if selected:
            case["layouts"] = {h: layouts[h] for h in case["evaluation_hashes"]}
            tasks.append(task)
    return tasks


def _plan(validation, evidence, ledger, models, cases, evaluation_seeds, seed):
    if cases > len(validation.cases) or any(
        c["spec"]["split"] != "validation" or len(c["candidates"]) != 4
        or len(c["reference_roots"]) < 2 for c in validation.cases
    ):
        raise ValueError("need sufficient validation cases, four candidates and at least two roots")
    predictions, provenance = _models(Path(models), evidence, validation.boards.keys())
    sample = validation.cases[:cases]
    selected = [_propose(c, predictions, seed, evaluation_seeds) for c in sample]
    for case, original in zip(selected, sample, strict=True):
        _select(case, original)
    budget = sum(len(c["evaluation_hashes"]) for c in selected) * evaluation_seeds
    if budget > MAX_COMBATS:
        raise ValueError("fresh evaluation exceeds 1024-combat budget")
    factory = MatchupFactory(evidence["sources"][0]["pool"])
    tasks = _admit(factory, validation, selected, predictions, ledger)
    return {"schema": SCHEMA, "scope": "primary development validation prefix",
            "config": dict(cases=cases, evaluation_seeds=evaluation_seeds, seed=seed),
            "implementation": decisions._implementation(), **evidence, "models": provenance,
            "dataset_sha256": evidence["sources"][0]["dataset_sha256"],
            "input_seed_mapping_sha256": evidence["seed_mapping_sha256"],
            "seed_mapping": ledger, "seed_mapping_sha256": state_hash(ledger), "cases": selected,
            "selection": "replay of stored screening receipts", "actual_selection_combats": 0,
            "logical_selection_combats_per_case": {m: 4 if m in PAID else 0 for m in METHODS},
            "logical_evaluation_combats": cases * len(METHODS) * evaluation_seeds,
            "planned_combats": budget}, tasks


def _evaluate(case, task, ledger):
    roots = case["reference_roots"]
    outcomes = {}
    for digest in case["evaluation_hashes"]:
        target = case["layouts"][digest]
        if layout_hash(target) != digest:
            raise RuntimeError("frozen layout changed")
        rows = teacher._outcomes(task, target, roots, ledger)
        if any(set(r) != {"seed", "native_seed", "winner", "reward", "time_limit"} for r in rows):
            raise RuntimeError("unexpected native receipt fields")
        outcomes[digest] = rows

    records = {m: outcomes[case["methods"][m]] for m in METHODS}
    joint = [i for i in range(len(roots)) if all(not rows[i]["time_limit"] for rows in outcomes.values())]
    scores = {m: teacher.summarize([rows[i] for i in joint])["score"] for m, rows in records.items()}
    paired = {ref: {m: teacher.paired_difference(rows, records[ref])
                    for m, rows in records.items() if m != ref} for ref in REFERENCES}
    return {"id": case["spec"]["id"], "outcomes": outcomes, "completed_roots": len(joint),
            "excluded_roots": len(roots) - len(joint), "scores": scores, "paired_vs": paired,
            "summaries": {m: teacher.summarize(rows) for m, rows in records.items()}}


def _summary(results):
    scored = [c for c in results if c["completed_roots"]]
    paired = {ref: {m: decisions._macro_delta([c["paired_vs"][ref][m] for c in results])
                    for m in METHODS if m != ref} for ref in REFERENCES}
    return {"cases": len(results), "scored_cases": len(scored),
            "flat_cases": sum(len(set(c["scores"].values())) == 1 for c in scored),
            "undefined_cases": len(results) - len(scored),
            "completed_roots": sum(c["completed_roots"] for c in results),
            "excluded_roots": sum(c["excluded_roots"] for c in results),
            "macro_case_scores": {m: fmean(c["scores"][m] for c in scored) if scored else None
                                  for m in METHODS}, "paired_vs": paired}


def run(dataset, models, out, *, seed, extra_train_datasets=(), adaptive=None, cases=36,
        evaluation_seeds=4, consent=False):
    if consent is not True:
        raise ValueError("explicit provisional numeric consent required")
    teacher._count("seed", seed, 0, 2**64 - 1)
    teacher._count("cases", cases, 1, 128)
    teacher._count("evaluation_seeds", evaluation_seeds, 1, MAX_COMBATS)
    verify_installed()
    validation, ledger, evidence = _sources(dataset, extra_train_datasets, adaptive)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    plan, tasks = _plan(validation, evidence, ledger, models, cases, evaluation_seeds, seed)
    plan["plan_sha256"] = state_hash(plan)
    ds._write(out / "plan.json", plan)

    results = [_evaluate(case, task, ledger) for case, task in zip(plan["cases"], tasks, strict=True)]
    actual = sum(task.combat_calls for task in tasks)
    rows = [r for c in results for group in c["outcomes"].values() for r in group]
    if (actual != plan["planned_combats"] or actual != len(rows)
            or state_hash({k: v for k, v in plan.items() if k != "plan_sha256"}) != plan["plan_sha256"]
            or plan != ds._read(out / "plan.json") or decisions._implementation() != plan["implementation"]
            or ds._implementation() != plan["collector_implementation"]):
        raise RuntimeError("combat count, frozen plan or implementation changed")
    report = {"schema": SCHEMA, "plan": plan, "actual_combats": actual,
              "censored_combats": sum(r["time_limit"] for r in rows),
              "cases": results, "summary": _summary(results), "ready_for_search": False}
    report["report_sha256"] = state_hash(report)
    ds._write(out / "report.json", report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--extra-train-dataset", type=Path, action="append", default=[],
                        dest="extra_train_datasets")
    parser.add_argument("--adaptive", type=Path)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cases", type=int, default=36)
    parser.add_argument("--evaluation-seeds", type=int, default=4)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--allow-provisional-numeric", dest="consent", action="store_true")
    report = run(**vars(parser.parse_args(argv)))
    print(json.dumps({"plan_sha256": report["plan"]["plan_sha256"],
                      "logical_evaluation_combats": report["plan"]["logical_evaluation_combats"],
                      **{k: report[k] for k in ("report_sha256", "actual_combats", "summary",
                                                "ready_for_search")}}, allow_nan=False))


if __name__ == "__main__":
    main()
