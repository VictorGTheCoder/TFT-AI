"""Collect small, frozen train and validation panels with serial native combat."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict, deque
from dataclasses import asdict
import hashlib
from itertools import islice, zip_longest
import json
from pathlib import Path
import re

from . import teacher_benchmark as teacher
from .combat_evaluator import Board, Unit, encode_candidate, outcome_label, split_indices
from .formation_policy import encode_formation
from .formation_pool import MatchupFactory
from .native_api import state_hash
from .positioning_generalization import identity, merge_seed_mapping, seed_for
from .positioning_task import FixedMatchup, layout_hash

SCHEMA = "tft.ai.combat_dataset.v1"
SPLITS = ("train", "validation")
MAX_BYTES = 16 * 1024 * 1024
MAX_COMBATS = 4096
PLAN_FIELDS = {"schema", "pool", "config", "provenance", "seed_mapping", "cases"}


def _unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate JSON key")
    return result


def _read(path):
    with Path(path).open("rb") as stream:
        raw = stream.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise ValueError("artifact exceeds size limit")
    return json.loads(raw.decode("utf-8"), object_pairs_hook=_unique)


def _write(path, value):
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    if len(raw) + 1 > MAX_BYTES:
        raise ValueError("artifact exceeds size limit")
    with path.open("x", encoding="utf-8") as stream:
        stream.write(raw + "\n")


def _implementation():
    measured = identity()
    files = measured["files_sha256"]
    for name in ("combat_dataset", "combat_evaluator", "teacher_benchmark", "formation_pool",
                 "formation_policy", "corpus", "_synthetic_scenarios", "generalization_corpus"):
        path = Path(__file__).with_name(name + ".py")
        files[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return {"files_sha256": files, "engine_implementation": measured["engine_implementation"]}


def _config(train_cases, validation_cases, candidates, seeds, seed):
    for name, value, lo, hi in (
        ("train_cases", train_cases, 1, 128), ("validation_cases", validation_cases, 1, 128),
        ("candidates", candidates, 2, 32), ("seeds", seeds, 1, 128), ("seed", seed, 0, 2**64 - 1),
    ):
        teacher._count(name, value, lo, hi)
    budget = (train_cases + validation_cases) * candidates * seeds
    if budget > MAX_COMBATS:
        raise ValueError("dataset exceeds 4096-combat budget")
    return dict(train_cases=train_cases, validation_cases=validation_cases, candidates=candidates,
                seeds=seeds, seed=seed, combat_budget_upper_bound=budget)


def _training(factory, count):
    buckets = defaultdict(deque)
    for index in range(len(factory.folds["train"])):
        spec = factory.spec("train", index)
        size = len(factory.rosters[spec["own_roster"]]["champions"])
        buckets[size, spec["variant"]].append(spec)
        if len(buckets) == 6 and min(map(len, buckets.values())) >= count:
            break

    used, sizes, variants = Counter(), Counter(), Counter()
    for _ in range(count):
        key = min((k for k in buckets if buckets[k]),
                  key=lambda k: (used[k], sizes[k[0]], variants[k[1]], k))
        used[key] += 1
        sizes[key[0]] += 1
        variants[key[1]] += 1
        yield key[0], buckets[key].popleft()


def _validation(factory):
    # Alternate opponent styles by size and roster, then invert on the second pass.
    buckets = defaultdict(list)
    for index, roster in enumerate(factory.folds["validation"]):
        buckets[len(roster["champions"])].append(index)
    sizes = sorted(buckets)
    for repeat in (0, 1):
        for offset, indices in enumerate(zip_longest(*(buckets[k] for k in sizes))):
            for size, index in zip(sizes, indices):
                if index is not None:
                    variant = (size + offset + repeat) % 2
                    yield size, factory.spec("validation", 2 * index + variant)


def _schedule(factory, config):
    train, validation = config["train_cases"], config["validation_cases"]
    if train > len(factory.folds["train"]) or validation > 2 * len(factory.folds["validation"]):
        raise ValueError("insufficient development schedule")
    for stream in (_training(factory, train), islice(_validation(factory), validation)):
        for size, spec in stream:
            cid, seed = spec["id"], config["seed"]
            yield {"spec": spec, "team_size": size,
                   "admission_root": seed_for(seed, cid, "dataset-admission"),
                   "proposal_seed": seed_for(seed, cid, "dataset-proposal"),
                   "reference_roots": [seed_for(seed, cid, "dataset-reference", i)
                                       for i in range(config["seeds"])]}


def _layout(board):
    return [{"signature": [u.champion, u.star, []], "col": u.x, "row": u.y} for u in board.own]


def board_from_dict(value):
    """Recover a hashable Board from the JSON form of asdict(Board)."""
    teams = []
    for side in ("own", "opponent"):
        rows = value[side]
        if type(rows) is not list or not 3 <= len(rows) <= 5:
            raise ValueError("invalid board size")
        team = tuple(Unit(*row) for row in rows)
        if (any(type(u.champion) is not str or not u.champion.startswith("set19:")
                or type(u.star) is not int or u.star not in (1, 2)
                or type(u.x) is not int or type(u.y) is not int for u in team)
                or team != tuple(sorted(team))
                or len({u.champion for u in team}) != len(team)
                or len({(u.x, u.y) for u in team}) != len(team)):
            raise ValueError("noncanonical board units")
        teams.append(team)
    board = Board(*teams)
    if len(board.own) != len(board.opponent) or state_hash(value) != state_hash(asdict(board)):
        raise ValueError("invalid board schema or fields")
    return board


def _admit(factory, entry, config, ledger, runtimes):
    scenario = factory.scenario(entry["spec"])
    root = entry["admission_root"]
    task = FixedMatchup(scenario, allow_provisional_numeric=True, admission_seed=root)
    # Reserve admission last so the proposals use the pre-pass admission observation.
    teacher._reserve(task, [*entry["reference_roots"], root], ledger)
    layouts = teacher._proposals(task, config["candidates"], entry["proposal_seed"])
    obs, mask = task.policy_inputs()
    candidates = []
    for target in layouts:
        board = encode_candidate(obs, mask, target)
        candidates.append({"board": json.loads(json.dumps(asdict(board))),
                           "layout_hash": layout_hash(target)})
    runtime = state_hash(task.runtime)
    runtimes[runtime] = task.runtime
    return {**entry, "scenario_sha256": state_hash(scenario), "fixed_sha256": task.fixed,
            "runtime_sha256": runtime, "cells": encode_formation(obs, mask)["cells"],
            "candidates": candidates}


def _case_boards(case, scenario, limit, *, labeled):
    own, enemy = (team["units"] for team in scenario["teams"])
    signatures = sorted((u["champion"], u["star"]) for u in own)
    opponent = tuple(sorted(Unit(u["champion"], u["star"], u["position"]["x"],
                                 u["position"]["y"]) for u in enemy))
    cells = case["cells"]
    if (type(cells) is not list or any(type(cell) is not list or len(cell) != 2 for cell in cells)
            or any(type(v) is not int or v < 0 for cell in cells for v in cell)
            or cells != sorted(cells) or len(set(map(tuple, cells))) != len(cells)):
        raise ValueError("invalid frozen candidate cells")
    candidates = case["candidates"]
    if type(candidates) is not list or not 2 <= len(candidates) <= limit:
        raise ValueError("invalid candidate count")
    seen = set()
    fields = {"board", "layout_hash", "outcomes"} if labeled else {"board", "layout_hash"}
    for candidate in candidates:
        if set(candidate) != fields:
            raise ValueError("unexpected candidate fields")
        board = board_from_dict(candidate["board"])
        digest = layout_hash(_layout(board))
        if (digest != candidate["layout_hash"] or digest in seen
                or [(u.champion, u.star) for u in board.own] != signatures
                or board.opponent != opponent
                or any([u.x, u.y] not in case["cells"] for u in board.own)):
            raise ValueError("duplicate or mismatched candidate layout or matchup")
        seen.add(digest)
        yield board


def _validate_plan(plan, factory, schedule, *, labeled=False):
    cases, ledger, provenance = plan["cases"], plan["seed_mapping"], plan["provenance"]
    if (plan["schema"] != SCHEMA or type(cases) is not list or len(cases) != len(schedule)
            or set(provenance) != {"pool_sha256", "implementation", "runtimes"}
            or provenance["pool_sha256"] != state_hash(plan["pool"])
            or provenance["implementation"] != _implementation()):
        raise ValueError("dataset schema, schedule length, pool or implementation changed")
    if set(provenance["runtimes"]) != {case["runtime_sha256"] for case in cases}:
        raise ValueError("runtime coverage changed")
    for digest, runtime in provenance["runtimes"].items():
        if state_hash(runtime) != digest or not isinstance(runtime["data"], dict):
            raise ValueError("invalid runtime identity")

    boards, roots = [], []
    expected = {"train": [], "validation": [], "test": []}
    for case, entry in zip(cases, schedule, strict=True):
        fields = entry.keys() | {"scenario_sha256", "fixed_sha256", "runtime_sha256",
                                 "cells", "candidates"}
        if set(case) != fields or state_hash({k: case[k] for k in entry}) != state_hash(entry):
            raise ValueError("case differs from frozen schedule or seed streams")
        roots.extend([entry["admission_root"], *entry["reference_roots"]])
        scenario = factory.scenario(entry["spec"])
        if state_hash(scenario) != case["scenario_sha256"]:
            raise ValueError("scheduled scenario changed")
        if not re.fullmatch("[0-9a-f]{64}", case["fixed_sha256"]):
            raise ValueError("invalid native fixed input hash")
        for board in _case_boards(case, scenario, plan["config"]["candidates"], labeled=labeled):
            expected[entry["spec"]["split"]].append(len(boards))
            boards.append(board)
    if split_indices(boards, plan["pool"]["rosters"]) != expected:
        raise ValueError("board partitions differ from schedule")
    if len(set(roots)) != len(roots) or set(ledger) != {str(root) for root in roots}:
        raise ValueError("missing, extra or reused seed roots")
    merge_seed_mapping({}, {root: ledger[str(root)] for root in roots})


def _fight(factory, case, ledger):
    scenario = factory.scenario(case["spec"])
    root = case["admission_root"]
    task = FixedMatchup(scenario, allow_provisional_numeric=True, admission_seed=root)
    task.reset(root)
    if (state_hash(scenario) != case["scenario_sha256"] or task.fixed != case["fixed_sha256"]
            or state_hash(task.runtime) != case["runtime_sha256"]
            or task.seed_mapping[root] != ledger[str(root)]):
        raise RuntimeError("native admission changed after freeze")
    for candidate in case["candidates"]:
        target = _layout(board_from_dict(candidate["board"]))
        candidate["outcomes"] = teacher._outcomes(task, target, case["reference_roots"], ledger)
    return task.combat_calls


def _summary(cases, config, ledger):
    rows, coverage, panels = [], Counter(), Counter()
    excluded = candidates = 0
    for case in cases:
        coverage[f'{case["team_size"]}-{case["spec"]["variant"]}'] += 1
        roots = case["reference_roots"]
        groups = [candidate["outcomes"] for candidate in case["candidates"]]
        candidates += len(groups)
        totals = [0.0] * len(groups)
        completed = 0
        for root, *paired in zip(roots, *groups, strict=True):
            for row in paired:
                outcome_label(row)
                if (set(row) != {"seed", "native_seed", "winner", "reward", "time_limit"}
                        or row["seed"] != root or row["native_seed"] != ledger[str(root)]):
                    raise ValueError("unpaired or unknown receipt")
                rows.append(row)
            if any(row["time_limit"] for row in paired):
                excluded += 1
                continue
            completed += 1
            for i, row in enumerate(paired):
                totals[i] += teacher.SCORES[row["winner"]]
        if not completed:
            panels["unscorable"] += 1
        elif max(totals) == min(totals):
            panels["flat"] += 1
        else:
            panels["informative"] += 1
    return {**teacher.summarize(rows), "cases": len(cases), "candidates": candidates,
            "candidate_shortfall": config["candidates"] * len(cases) - candidates,
            "coverage": dict(coverage), "excluded_roots": excluded,
            "informative": panels["informative"], "flat": panels["flat"],
            "unscorable": panels["unscorable"]}


def _report(data):
    return {split: _summary([case for case in data["cases"] if case["spec"]["split"] == split],
                            data["config"], data["seed_mapping"]) for split in SPLITS}


def _plan_hash(data):
    plan = {k: data[k] for k in PLAN_FIELDS}
    plan["cases"] = [{**case, "candidates": [
        {k: v for k, v in candidate.items() if k != "outcomes"} for candidate in case["candidates"]
    ]} for case in data["cases"]]
    return state_hash(plan)


def load_dataset(path):
    """Validate a self-contained dataset.json or its run directory without combat."""
    path = Path(path)
    try:
        data = _read(path / "dataset.json" if path.is_dir() else path)
        digest = data.pop("dataset_sha256")
        if (set(data) != PLAN_FIELDS | {"plan_sha256", "actual_combats", "summary"}
                or data["schema"] != SCHEMA or digest != state_hash(data)):
            raise ValueError("unknown dataset schema or checksum mismatch")
        config = data["config"]
        request = config.copy()
        budget = request.pop("combat_budget_upper_bound")
        if type(budget) is not int or budget != _config(**request)["combat_budget_upper_bound"]:
            raise ValueError("invalid combat budget")
        if path.is_dir():
            frozen = _read(path / "plan.json")
            if (frozen.pop("plan_sha256") != data["plan_sha256"]
                    or state_hash(frozen) != data["plan_sha256"]):
                raise ValueError("saved plan changed")
        factory = MatchupFactory(data["pool"])
        _validate_plan(data, factory, list(_schedule(factory, config)), labeled=True)
        if data["plan_sha256"] != _plan_hash(data):
            raise ValueError("frozen plan changed")
        summary = _report(data)
        actual = sum(s["combats"] for s in summary.values())
        if (state_hash(summary) != state_hash(data["summary"]) or type(data["actual_combats"]) is not int
                or data["actual_combats"] != actual or actual > budget):
            raise ValueError("incorrect combat counts or diagnostics")
        return {**data, "dataset_sha256": digest}
    except (KeyError, IndexError, TypeError, AttributeError, RecursionError, OverflowError) as exc:
        raise ValueError("malformed combat dataset") from exc


def run(pool, output, *, train_cases=3, validation_cases=3, candidates=4, seeds=2,
        seed=20261221, consent=False):
    if consent is not True:
        raise ValueError("explicit provisional numeric consent required")
    config = _config(train_cases, validation_cases, candidates, seeds, seed)
    factory = MatchupFactory(pool)
    schedule = list(_schedule(factory, config))
    out = Path(output)
    out.mkdir(parents=True, exist_ok=False)
    provenance = {"pool_sha256": state_hash(pool), "implementation": _implementation(),
                  "runtimes": {}}
    ledger, cases = {}, []
    data = {"schema": SCHEMA, "config": config, "pool": pool, "provenance": provenance,
            "seed_mapping": ledger, "cases": cases}
    for entry in schedule:
        try:
            cases.append(_admit(factory, entry, config, ledger, provenance["runtimes"]))
        except (ValueError, RuntimeError) as exc:
            _write(out / "rejection.json", {"spec": entry["spec"], "reason": str(exc),
                                            "actual_combats": 0})
            raise
    _validate_plan(data, factory, schedule)
    data["plan_sha256"] = state_hash(data)
    _write(out / "plan.json", data)
    actual = sum(_fight(factory, case, ledger) for case in cases)
    summary = _report(data)
    if (actual > config["combat_budget_upper_bound"]
            or actual != sum(s["combats"] for s in summary.values())
            or _plan_hash(data) != data["plan_sha256"]
            or provenance["implementation"] != _implementation()):
        raise RuntimeError("combat count, frozen plan or implementation changed")
    data.update(actual_combats=actual, summary=summary)
    data["dataset_sha256"] = state_hash(data)
    _write(out / "dataset.json", data)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--allow-provisional-numeric", dest="consent", action="store_true")
    for name, default in (("train-cases", 3), ("validation-cases", 3), ("candidates", 4),
                          ("seeds", 2), ("seed", 20261221)):
        parser.add_argument("--" + name, type=int, default=default)
    args = vars(parser.parse_args())
    data = run(_read(args.pop("pool")), args.pop("out"), **args)
    print(json.dumps({k: data[k] for k in ("schema", "plan_sha256", "dataset_sha256",
                                          "actual_combats", "summary")}, allow_nan=False))


if __name__ == "__main__":
    main()
