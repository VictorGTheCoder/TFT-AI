"""Development-only sampled formation teacher audit using native combat.

No policy training, game mechanics, or held-out test-fold access. Selection
uses screening and confirmation only; final evaluation never changes it.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import random
import time

from .formation_pool import MatchupFactory
from .native_api import state_hash
from .positioning_generalization import identity, merge_seed_mapping, seed_for
from .positioning_task import FixedMatchup, layout_hash, random_layout, write_json

SCHEMA = "tft.ai.sampled_teacher_benchmark.v1"
PHASES = ("screening", "confirmation", "evaluation")
SCORES = {1: 1.0, 0: 0.5, 2: 0.0}
REWARDS = {1: 1, 0: 0, 2: -1}


def _count(name, value, lo, hi):
    if type(value) is not int or not lo <= value <= hi:
        raise ValueError(f"{name} must be an integer in [{lo}, {hi}]")


def _roots(namespace, case_id, screening, confirmation, evaluation):
    result = {phase: [seed_for(namespace, case_id, "teacher-" + phase, i)
                      for i in range(n)]
              for phase, n in zip(PHASES, (screening, confirmation, evaluation))}
    flat = [r for roots in result.values() for r in roots]
    if len(set(flat)) != len(flat):
        raise ValueError("teacher phase root collision")
    return result


def _reserve(task, roots, ledger):
    """Reserve effective seeds before observing rewards, across all cases."""
    for root in roots:
        if str(root) in ledger:
            raise ValueError("root reused between teacher phases or cases")
        task.reset(root)
        merge_seed_mapping(ledger, {root: task.seed_mapping[root]})


def _outcomes(task, target, roots, ledger):
    rows = task.evaluate_layout(target, roots)
    if not isinstance(rows, list) or len(rows) != len(roots):
        raise RuntimeError("incomplete teacher combat group")
    for root, row in zip(roots, rows):
        winner = row.get("winner")
        if (type(row.get("seed")) is not int or row["seed"] != root
                or type(row.get("native_seed")) is not int
                or row["native_seed"] != ledger[str(root)]
                or type(winner) is not int or winner not in SCORES
                or type(row.get("reward")) not in (int, float)
                or row["reward"] != REWARDS[winner]
                or type(row.get("time_limit")) is not bool):
            raise RuntimeError("invalid or unpaired native teacher outcome")
    return rows


def summarize(rows):
    """Keep time limits visible; do not silently label them as draws/losses."""
    completed = [r for r in rows if not r["time_limit"]]
    wins = sum(r["winner"] == 1 for r in completed)
    draws = sum(r["winner"] == 0 for r in completed)
    losses = sum(r["winner"] == 2 for r in completed)
    return {"combats": len(rows), "completed": len(completed),
            "censored": len(rows) - len(completed), "wins": wins,
            "draws": draws, "losses": losses,
            "score": (wins + .5 * draws) / len(completed) if completed else None}


def paired_difference(candidate, reference):
    """Descriptive differences only on jointly completed paired fights."""
    if not candidate or len(candidate) != len(reference):
        raise ValueError("paired teacher rows must have equal nonzero size")
    deltas = []
    seen = set()
    for a, b in zip(candidate, reference):
        key = (a["seed"], a["native_seed"])
        if key != (b["seed"], b["native_seed"]) or key in seen:
            raise ValueError("teacher evaluation pairs do not match")
        seen.add(key)
        if not a["time_limit"] and not b["time_limit"]:
            deltas.append(SCORES[a["winner"]] - SCORES[b["winner"]])
    return {"pairs": len(candidate), "completed_pairs": len(deltas),
            "excluded_pairs": len(candidate) - len(deltas),
            "mean_score_delta": sum(deltas) / len(deltas) if deltas else None,
            "better": sum(x > 0 for x in deltas),
            "equal": sum(x == 0 for x in deltas),
            "worse": sum(x < 0 for x in deltas)}


def _proposals(task, candidates, proposal_seed):
    obs, mask = task.policy_inputs()
    layouts = [deepcopy(task.original_layout)]
    seen = {layout_hash(layouts[0])}
    rng = random.Random(proposal_seed)
    for _ in range(candidates * 64):
        if len(layouts) == candidates:
            break
        proposed = random_layout(obs, mask, rng)
        key = layout_hash(proposed)
        if key not in seen:
            seen.add(key)
            layouts.append(proposed)
    # A limited search space is evidence, not a reason to invent more moves.
    if len(layouts) < 2:
        raise ValueError("could not sample an alternative native layout")
    return layouts


def select_teacher(task, *, roots, admission_root, candidates, proposal_seed, ledger):
    """Freeze the selected teacher without any evaluation fights.

    Always keep the authored layout available. Censored screening candidates
    cannot win selection; confirmation must be fully paired and improve on
    the authored reference. Ties and uncertainty retain the reference.
    """
    _count("candidates", candidates, 2, 32)
    if set(roots) != set(PHASES) or any(not roots[p] for p in PHASES):
        raise ValueError("expected three nonempty teacher seed phases")
    all_roots = [admission_root] + [r for p in PHASES for r in roots[p]]
    if len(set(all_roots)) != len(all_roots):
        raise ValueError("teacher phase roots must be disjoint")
    _reserve(task, all_roots, ledger)
    task.reset(admission_root)
    layouts = _proposals(task, candidates, proposal_seed)
    screening = [_outcomes(task, target, roots["screening"], ledger)
                 for target in layouts]
    summaries = [summarize(rows) for rows in screening]
    eligible = [i for i in range(1, len(layouts))
                if not summaries[i]["censored"]]
    challenger = (max(eligible, key=lambda i: (summaries[i]["score"], -i))
                  if eligible else None)
    confirmation = {"authored": [], "challenger": []}
    selected = 0
    reason = "no-uncensored-alternative"
    if challenger is not None:
        confirmation["authored"] = _outcomes(
            task, layouts[0], roots["confirmation"], ledger)
        confirmation["challenger"] = _outcomes(
            task, layouts[challenger], roots["confirmation"], ledger)
        a, b = summarize(confirmation["authored"]), summarize(confirmation["challenger"])
        if summaries[0]["censored"] or a["censored"] or b["censored"]:
            reason = "censored-reference-or-confirmation"
        elif (summaries[challenger]["score"] > summaries[0]["score"]
              and b["score"] > a["score"]):
            selected = challenger
            reason = "improved-in-both-development-phases"
        else:
            reason = "no-confirmed-improvement"
    return {
        "roots": deepcopy(roots), "admission_root": admission_root,
        "proposal_seed": proposal_seed, "requested_candidates": candidates,
        "layouts": layouts, "layout_hashes": [layout_hash(x) for x in layouts],
        "screening": screening, "screening_summaries": summaries,
        "challenger_index": challenger, "confirmation": confirmation,
        "selected_index": selected, "selection_reason": reason,
        # Random baseline was frozen before the first reward, not chosen by score.
        "methods": {"authored": 0, "random": 1, "sampled_teacher": selected},
        "selection_combats": sum(map(len, screening)) + sum(map(len, confirmation.values())),
    }


def evaluate_frozen(task, plan, ledger):
    """Evaluate all frozen methods on the same fresh effective combat seeds."""
    if [layout_hash(x) for x in plan["layouts"]] != plan["layout_hashes"]:
        raise ValueError("frozen teacher layouts changed")
    indices = plan["methods"]
    if indices != {"authored": 0, "random": 1, "sampled_teacher": plan["selected_index"]}:
        raise ValueError("frozen teacher method mapping changed")
    roots = plan["roots"]["evaluation"]
    outcomes = {}
    for index in dict.fromkeys(indices.values()):
        outcomes[index] = _outcomes(task, plan["layouts"][index], roots, ledger)
    records = {method: outcomes[index] for method, index in indices.items()}
    return {
        "records": records, "summaries": {k: summarize(v) for k, v in records.items()},
        "teacher_vs_authored": paired_difference(records["sampled_teacher"], records["authored"]),
        "teacher_vs_random": paired_difference(records["sampled_teacher"], records["random"]),
        "actual_combats": sum(map(len, outcomes.values())),
    }


def _macro(cases, field):
    values = [c["evaluation"][field]["mean_score_delta"] for c in cases]
    valid = [v for v in values if v is not None]
    return {"cases": len(cases), "scored_cases": len(valid),
            "mean_case_delta": sum(valid) / len(valid) if valid else None,
            "better_cases": sum(v > 0 for v in valid),
            "tied_cases": sum(v == 0 for v in valid),
            "worse_cases": sum(v < 0 for v in valid)}


def run(pool, output, *, consent=False, groups=4, candidates=8,
        screening=4, confirmation=8, evaluation=16, seed=20261221):
    if consent is not True:
        raise ValueError("explicit provisional numeric consent required")
    for name, value, lo, hi in (
        ("groups", groups, 1, 16), ("candidates", candidates, 2, 32),
        ("screening", screening, 1, 32), ("confirmation", confirmation, 1, 64),
        ("evaluation", evaluation, 1, 128), ("seed", seed, 0, (1 << 64)-1),
    ):
        _count(name, value, lo, hi)
    budget = groups * (candidates * screening + 2 * confirmation + 3 * evaluation)
    if budget > 8192:
        raise ValueError("teacher pilot exceeds the 8192-combat budget")
    factory = MatchupFactory(pool)
    if groups > pool["counts"]["train"]:
        raise ValueError("groups exceed unique scheduled training rosters")
    impl = identity()
    source_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    out = Path(output).resolve()
    out.mkdir(parents=True, exist_ok=False)
    config = {"schema": SCHEMA, "scope": "train-fold development audit only",
              "pool_sha256": state_hash(pool), "implementation": impl,
              "teacher_source_sha256": source_sha, "seed": seed, "groups": groups,
              "requested_candidates": candidates, "screening": screening,
              "confirmation": confirmation, "evaluation": evaluation,
              "combat_budget_upper_bound": budget,
              "baseline": "native-admitted authored role layout",
              "selection": "strict improvement on screening and confirmation; no censored selection"}
    write_json(out / "config.json", config)
    write_json(out / "pool.json", pool)
    ledger, frozen = {}, []
    started = time.monotonic()
    # All decisions are frozen before the first evaluation fight on any case.
    for index in range(groups):
        spec = factory.spec("train", index)
        scenario = factory.scenario(spec)
        cid = spec["id"]
        admission = seed_for(seed, cid, "teacher-admission")
        task = FixedMatchup(scenario, allow_provisional_numeric=True, admission_seed=admission)
        selection = select_teacher(
            task, roots=_roots(seed, cid, screening, confirmation, evaluation),
            admission_root=admission, candidates=candidates,
            proposal_seed=seed_for(seed, cid, "teacher-proposal"), ledger=ledger)
        frozen.append({"spec": spec, "scenario_sha256": state_hash(scenario),
                       "fixed_sha256": task.fixed, "runtime_sha256": state_hash(task.runtime),
                       "selection": selection})
    frozen_sha = state_hash(frozen)
    write_json(out / "frozen-selection.json", frozen)
    write_json(out / "seed-receipts.json", ledger)
    cases = []
    for record in frozen:
        spec, plan = record["spec"], record["selection"]
        scenario = factory.scenario(spec)
        if state_hash(scenario) != record["scenario_sha256"]:
            raise RuntimeError("scenario changed after teacher selection")
        task = FixedMatchup(scenario, allow_provisional_numeric=True,
                            admission_seed=plan["admission_root"])
        if task.fixed != record["fixed_sha256"] or state_hash(task.runtime) != record["runtime_sha256"]:
            raise RuntimeError("runtime or fixed matchup changed after selection")
        result = evaluate_frozen(task, plan, ledger)
        cases.append({**record, "evaluation": result})
    current = identity()
    if (current["files_sha256"] != impl["files_sha256"]
            or current["engine_implementation"] != impl["engine_implementation"]
            or hashlib.sha256(Path(__file__).read_bytes()).hexdigest() != source_sha
            or state_hash(frozen) != frozen_sha):
        raise RuntimeError("teacher implementation or frozen selection changed")
    actual = sum(c["selection"]["selection_combats"] + c["evaluation"]["actual_combats"]
                 for c in cases)
    if actual > budget:
        raise RuntimeError("teacher exceeded its predeclared combat budget")
    report = {"schema": SCHEMA, "config_sha256": state_hash(config),
              "frozen_selection_sha256": frozen_sha, "seed_receipts_sha256": state_hash(ledger),
              "actual_combats": actual, "combat_budget_upper_bound": budget,
              "teacher_vs_authored": _macro(cases, "teacher_vs_authored"),
              "teacher_vs_random": _macro(cases, "teacher_vs_random"),
              "cases": cases, "seconds": time.monotonic() - started,
              "limitations": "Descriptive development scores, not unseen-roster or live TFT performance."}
    write_json(out / "results.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", type=Path, required=True, help="Frozen pool; train fold only")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--allow-provisional-numeric", action="store_true")
    for name, default in (("groups", 4), ("candidates", 8), ("screening", 4),
                          ("confirmation", 8), ("evaluation", 16), ("seed", 20261221)):
        parser.add_argument("--" + name, type=int, default=default)
    args = vars(parser.parse_args())
    pool = json.loads(args.pop("pool").read_text())
    args["consent"] = args.pop("allow_provisional_numeric")
    report = run(pool, args.pop("out"), **args)
    print(json.dumps({k: report[k] for k in (
        "schema", "actual_combats", "teacher_vs_authored", "teacher_vs_random")}, allow_nan=False))


if __name__ == "__main__":
    main()
