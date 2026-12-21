"""Compare frozen positioning decisions on paired fresh development combats."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import platform
import random
from statistics import fmean

from . import combat_dataset as ds, combat_evaluator as ev
from . import positioning_stress as stress, ranking_experiment, teacher_benchmark as teacher
from .evaluator_ablation import _check_budget
from .formation_pool import MatchupFactory
from .native_api import state_hash
from .positioning_generalization import seed_for
from .positioning_task import layout_hash
from .runtime import file_hash, verify_installed

SCHEMA = "tft.ai.positioning_decisions.v1"
FREEZE = "tft.ai.dual_head_experiment.freeze.v1"
MODEL_REPORT = "tft.ai.dual_head_experiment.v1"
MAX_COMBATS = 384
OBJECTIVES = ("prediction", "coupled", "separate")
PAID = ("native_uniform", "native_random_shortlist", "native_learned_shortlist")
METHODS = ("authored", "random", "learned_direct", *PAID)
REFERENCES = ("authored", "native_uniform", "native_random_shortlist")


def _json(path):
    """Digest the same bounded bytes we decode."""
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"expected regular file {path}")
    with path.open("rb") as stream:
        raw = stream.read(ds.MAX_BYTES + 1)
    if len(raw) > ds.MAX_BYTES:
        raise ValueError("model JSON exceeds size limit")
    return json.loads(raw.decode("utf-8"), object_pairs_hook=ds._unique), sha256(raw).hexdigest()


def _scores(prediction, run, boards):
    scores, model = prediction["ranking_scores"], prediction["model"]
    if (prediction["objective"] != run["objective"] or type(prediction["seed"]) is not int
            or prediction["seed"] != run["seed"] or prediction["classes"] != list(ev.CLASSES)
            or scores.keys() != boards.keys() or model.keys() != boards.keys()):
        raise ValueError("prediction identity or validation coverage changed")
    for cid, candidates in boards.items():
        values, probabilities = scores[cid], model[cid]
        if (type(values) is not list or len(values) != len(candidates)
                or type(probabilities) is not list or len(probabilities) != len(candidates)
                or any(type(v) not in (int, float) or not math.isfinite(v) for v in values)):
            raise ValueError("expected finite ranking scores and probabilities in candidate order")
        for row in probabilities:
            ev._probabilities(row)
    return scores


def _model_manifest(directory, evidence):
    report, report_digest = _json(directory / "report.json")
    manifest, digest = _json(directory / "manifest.json")
    if (manifest["schema"] != FREEZE or report.get("schema", MODEL_REPORT) != MODEL_REPORT
            or report["manifest_sha256"] != digest
            or report["dataset_sha256"] != evidence["sources"][0]["dataset_sha256"]):
        raise ValueError("model manifest or primary dataset mismatch")
    for saved, source in zip(manifest["sources"], evidence["sources"], strict=True):
        # Copies can move. All identities, pools, training IDs and ledgers must agree.
        if (type(saved["path"]) is not str
                or state_hash({**saved, "path": source["path"]}) != state_hash(source)):
            raise ValueError("model source provenance mismatch")
    for field in ("collector_implementation", "runtimes"):
        if field in manifest and state_hash(manifest[field]) != state_hash(evidence[field]):
            raise ValueError("model collector or runtime mismatch")

    config = manifest["config"]
    seeds = config.get("seeds", [21, 22, 23])
    _check_budget(seeds, config.get("epochs", 1))
    if config.get("classes", list(ev.CLASSES)) != list(ev.CLASSES):
        raise ValueError("model class order mismatch")
    provenance = {"path": str(directory), "manifest_sha256": digest, "report_sha256": report_digest,
                  "artifacts_sha256": manifest["artifacts_sha256"], "config": config,
                  "ensemble_seeds": seeds, "objective": "separate"}
    return manifest["runs"], provenance


def _models(directory, evidence, boards):
    runs, provenance = _model_manifest(directory, evidence)
    hashes, seeds = provenance["artifacts_sha256"], provenance["ensemble_seeds"]
    used, seen, separate = set(), set(), {}
    for run in runs:
        objective, seed = run["objective"], run["seed"]
        if (objective not in OBJECTIVES or type(seed) is not int or seed not in seeds
                or (objective, seed) in seen):
            raise ValueError("unexpected or repeated model run")
        seen.add((objective, seed))
        for field in ("checkpoint", "predictions"):
            name = run[field]
            if (not name or Path(name).name != name or name in used
                    or name in ("manifest.json", "report.json", "..")):
                raise ValueError("invalid or reused artifact name")
            used.add(name)
        checkpoint, name = run["checkpoint"], run["predictions"]
        if file_hash(directory / checkpoint) != hashes[checkpoint]:
            raise ValueError(f"model artifact changed: {checkpoint}")
        prediction, actual = _json(directory / name)
        if actual != hashes[name]:
            raise ValueError(f"model artifact changed: {name}")
        scores = _scores(prediction, run, boards)
        if objective == "separate":
            separate[seed] = scores

    if used != hashes.keys() or separate.keys() != set(seeds):
        raise ValueError("incomplete artifact inventory or separate ensemble")
    config = provenance["config"]
    if "objectives" in config and seen != {(o, s) for o in config["objectives"] for s in seeds}:
        raise ValueError("model runs differ from predeclared objectives")
    return [separate[s] for s in seeds], provenance


def _mean_ranks(vectors):
    """One-based descending midranks. Resolve ties only after averaging."""
    ranks = [[1 + sum(y > x for y in row) + (row.count(x) - 1) / 2 for x in row]
             for row in vectors]
    return [fmean(column) for column in zip(*ranks, strict=True)]


def _propose(cid, vectors, seed):
    ranks = _mean_ranks(vectors)
    order = sorted(range(4), key=lambda i: (ranks[i], i))
    proposal_seed = seed_for(seed, cid, "decision-proposal")
    random_pair = random.Random(proposal_seed).sample(range(4), 2)
    return {"mean_ranks": ranks, "proposal_seed": proposal_seed,
            "direct": {"authored": 0, "random": 1, "learned_direct": order[0]},
            "shortlists": {"native_uniform": list(range(4)),
                           "native_random_shortlist": random_pair,
                           "native_learned_shortlist": order[:2]}}


def _screen(candidates, indices):
    """Restrict each replay to exactly four logical selection combats."""
    if len(indices) not in (2, 4) or len(set(indices)) != len(indices):
        raise ValueError("expected two or four distinct screening indices")
    depth = 4 // len(indices)
    receipts, eligible = [], {}
    for i in indices:
        rows = candidates[i]["outcomes"][:depth]
        if len(rows) != depth:
            raise ValueError("incomplete screening budget")
        summary = teacher.summarize(rows)
        if not summary["censored"]:
            eligible[i] = summary["score"]
        receipts.append({"index": i, "outcomes": rows, "eligible_score": eligible.get(i)})
    selected = max(eligible, key=lambda i: (eligible[i], -i)) if eligible else 0
    return {"receipts": receipts, "fallback": not eligible, "selected": selected}


def _decide(case, proposal, seed, evaluation_seeds):
    candidates = case["candidates"]
    screening = {name: _screen(candidates, indices)
                 for name, indices in proposal["shortlists"].items()}
    methods = {**proposal["direct"], **{name: row["selected"] for name, row in screening.items()}}
    cid = case["spec"]["id"]
    roots = [seed_for(seed, cid, "decision-evaluation", i) for i in range(evaluation_seeds)]
    return {**case, "candidates": [{"layout_hash": c["layout_hash"], "board": c["board"]}
                                   for c in candidates],
            "screening_roots": case["reference_roots"][:2], "reference_roots": roots,
            "proposal": proposal, "screening": screening, "methods": methods,
            "evaluation_indices": sorted(set(methods.values()))}


def _implementation():
    source = Path(__file__).parent
    return {"python": platform.python_version(),
            "files_sha256": {p.name: file_hash(p) for p in
                             [*source.glob("*.py"), source / "engine-lock.json"]}}


def _plan(validation, evidence, models, cases, evaluation_seeds, seed):
    if cases > len(validation.cases) or any(
        c["spec"]["split"] != "validation" or len(c["candidates"]) != 4
        or len(c["reference_roots"]) < 2 for c in validation.cases
    ):
        raise ValueError("need sufficient validation cases, four layouts and at least two roots")
    try:
        ensemble, provenance = _models(Path(models), evidence, validation.boards)
    except (KeyError, TypeError, AttributeError, IndexError, OverflowError) as exc:
        raise ValueError("malformed frozen model evidence") from exc

    # Finish every proposal using only case identities and frozen score vectors.
    sample = validation.cases[:cases]
    proposals = [_propose(c["spec"]["id"], [s[c["spec"]["id"]] for s in ensemble], seed)
                 for c in sample]
    decisions = [_decide(c, p, seed, evaluation_seeds)
                 for c, p in zip(sample, proposals, strict=True)]
    budget = sum(len(c["evaluation_indices"]) for c in decisions) * evaluation_seeds
    if budget > MAX_COMBATS:
        raise ValueError("fresh evaluation exceeds 384-combat budget")
    return {"schema": SCHEMA, "scope": "primary development validation prefix",
            "config": dict(cases=cases, evaluation_seeds=evaluation_seeds, seed=seed),
            "implementation": _implementation(), **evidence, "models": provenance,
            "dataset_sha256": evidence["sources"][0]["dataset_sha256"],
            "seed_mapping": {str(r): n for r, n in validation.ledger.items()},
            "logical_selection_combats_per_case": {m: 4 if m in PAID else 0 for m in METHODS},
            "selection": "replay of stored screening receipts", "actual_selection_combats": 0,
            "logical_evaluation_combats": cases * len(METHODS) * evaluation_seeds,
            "planned_combats": budget, "cases": decisions}


def _evaluate(case, task, targets, ledger):
    roots = case["reference_roots"]
    outcomes, raw = {}, []
    for index in case["evaluation_indices"]:
        target = targets[index]
        digest = layout_hash(target)
        if digest != case["candidates"][index]["layout_hash"]:
            raise RuntimeError("frozen decision layout changed")
        rows = teacher._outcomes(task, target, roots, ledger)
        if any(set(r) != {"seed", "native_seed", "winner", "reward", "time_limit"} for r in rows):
            raise RuntimeError("unexpected native receipt fields")
        outcomes[index] = rows
        raw.append({"index": index, "layout_hash": digest, "outcomes": rows})

    records = {m: outcomes[case["methods"][m]] for m in METHODS}
    joint = [i for i in range(len(roots)) if all(not rows[i]["time_limit"] for rows in outcomes.values())]
    scores = {m: teacher.summarize([rows[i] for i in joint])["score"] for m, rows in records.items()}
    deltas = {ref: {m: teacher.paired_difference(rows, records[ref])
                    for m, rows in records.items() if m != ref} for ref in REFERENCES}
    return {"id": case["spec"]["id"], "candidates": raw, "completed_roots": len(joint),
            "excluded_roots": len(roots) - len(joint), "scores": scores, "paired_vs": deltas,
            "summaries": {m: teacher.summarize(rows) for m, rows in records.items()}}


def _macro_delta(pairs):
    values = [p["mean_score_delta"] for p in pairs if p["completed_pairs"]]
    return {"scored_cases": len(values), "mean_case_delta": fmean(values) if values else None,
            "better_cases": sum(v > 0 for v in values), "tied_cases": values.count(0),
            "worse_cases": sum(v < 0 for v in values),
            "completed_pairs": sum(p["completed_pairs"] for p in pairs),
            "excluded_pairs": sum(p["excluded_pairs"] for p in pairs)}


def _summary(results):
    scored = [c for c in results if c["completed_roots"]]
    macro = {m: fmean(c["scores"][m] for c in scored) if scored else None for m in METHODS}
    paired = {ref: {m: _macro_delta([c["paired_vs"][ref][m] for c in results])
                    for m in METHODS if m != ref} for ref in REFERENCES}
    return {"cases": len(results), "scored_cases": len(scored),
            "flat_cases": sum(len(set(c["scores"].values())) == 1 for c in scored),
            "undefined_cases": len(results) - len(scored),
            "completed_roots": sum(c["completed_roots"] for c in results),
            "excluded_roots": sum(c["excluded_roots"] for c in results),
            "macro_case_scores": macro, "paired_vs": paired}


def run(dataset, models, out, *, seed, extra_train_datasets=(), cases=12, evaluation_seeds=4,
        consent=False):
    if consent is not True:
        raise ValueError("explicit provisional numeric consent required")
    teacher._count("seed", seed, 0, 2**64 - 1)
    teacher._count("cases", cases, 1, 128)
    teacher._count("evaluation_seeds", evaluation_seeds, 1, MAX_COMBATS)
    verify_installed()
    _, _, validation, evidence = ranking_experiment._load_sources(dataset, extra_train_datasets)
    plan = _plan(validation, evidence, models, cases, evaluation_seeds, seed)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    factory = MatchupFactory(plan["sources"][0]["pool"])
    ledger = plan["seed_mapping"]
    tasks = [stress._admit(factory, case, ledger) for case in plan["cases"]]
    plan["plan_sha256"] = state_hash(plan)
    ds._write(out / "plan.json", plan)

    results = [_evaluate(case, task, targets, ledger)
               for case, (task, targets) in zip(plan["cases"], tasks, strict=True)]
    actual = sum(task.combat_calls for task, _ in tasks)
    rows = [r for c in results for candidate in c["candidates"] for r in candidate["outcomes"]]
    if (actual != plan["planned_combats"] or actual != len(rows)
            or state_hash({k: v for k, v in plan.items() if k != "plan_sha256"}) != plan["plan_sha256"]
            or plan != ds._read(out / "plan.json") or _implementation() != plan["implementation"]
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
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cases", type=int, default=12)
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
