"""Controlled fixed-matchup positioning task over the authoritative native facade.

Only A's placement varies. Source scenarios, native results and hidden seeds never
enter model features. This is an experimental simulator task, not game fidelity.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import random

from .positioning_benchmark import _apply, _board_hash, _reset
from .search import _non_position_hash
from .native_api import _training_mask, _training_observation, state_hash
from ._positioning_report import _implementation_identity

TASK_SCHEMA = "tft.fixed-matchup-positioning.v1"


def write_json(path, value):
    """Create new evidence, never overwrite an earlier experiment."""
    with Path(path).open("x", encoding="utf-8") as output:
        json.dump(value, output, indent=2, sort_keys=True, allow_nan=False)
        output.write("\n")


def fixed_hash(scenario):
    value = deepcopy(scenario)
    value.get("metadata", {}).pop("combatSeed", None)
    return _non_position_hash(value)


def roster(observation):
    own = next(p for p in observation["players"]
               if p["playerId"] == observation["observerPlayerId"])
    board = {(u["x"], u["y"]): u for u in own["publicBoard"]}
    result = []
    for ref in observation["positioning"]["units"]:
        unit = board[ref["x"], ref["y"]]
        signature = [unit["championId"], unit["star"], sorted(unit["itemIds"])]
        result.append({"signature": signature, "unitId": ref["unitId"],
                       "col": ref["col"], "row": ref["row"]})
    signatures = [json.dumps(row["signature"]) for row in result]
    if len(signatures) != len(set(signatures)):
        raise ValueError("first fixed-matchup task requires distinguishable owned units")
    return sorted(result, key=lambda row: json.dumps(row["signature"]))


def layout(observation):
    return [{k: v for k, v in row.items() if k != "unitId"}
            for row in roster(observation)]


def layout_hash(value):
    return state_hash(sorted(value, key=lambda row: json.dumps(row["signature"])))


def teacher_action(observation, mask, target):
    current = roster(observation)
    goals = {json.dumps(row["signature"]): (row["col"], row["row"]) for row in target}
    if (len(goals) != len(target)
            or len(set(goals.values())) != len(target)
            or set(goals) != {json.dumps(row["signature"]) for row in current}):
        raise ValueError("target layout does not match the observed roster")
    actions = {tuple(entry["action"]) for entry in mask["entries"] if entry["legal"] is True}
    for row in current:
        col, board_row = goals[json.dumps(row["signature"])]
        if (row["col"], row["row"]) != (col, board_row):
            action = [5, row["unitId"], 1, 0, col, board_row]
            if tuple(action) not in actions:
                raise ValueError("target is not reachable through a native legal move")
            return action
    if (0,) not in actions:
        raise ValueError("native pass is unavailable")
    return [0]


def random_layout(observation, mask, rng):
    units = roster(observation)
    legal = [entry["action"] for entry in mask["entries"] if entry["legal"] is True]
    destinations = []
    for unit in units:
        destinations.append({tuple(a[4:]) for a in legal
                             if len(a) == 6 and a[:4] == [5, unit["unitId"], 1, 0]}
                            | {(unit["col"], unit["row"])})
    # The native mask, rather than a second board geometry, defines the cells.
    cells = sorted(set.intersection(*destinations)) if destinations else []
    if len(cells) < len(units):
        raise ValueError("native mask has insufficient shared legal destination cells")
    selected = rng.sample(cells, len(units))
    return [{"signature": row["signature"], "col": cell[0], "row": cell[1]}
            for row, cell in zip(units, selected)]


def summary(records):
    n = len(records)
    if not n:
        raise ValueError("cannot summarize empty evaluation")
    wins = sum(row["winner"] == 1 for row in records)
    draws = sum(row["winner"] == 0 for row in records)
    p, z = wins / n, 1.959963984540054
    denominator = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denominator
    radius = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return {"episodes": n, "wins": wins, "draws": draws, "losses": n - wins - draws,
            "win_rate": p, "win_rate_wilson95": [max(0.0, center - radius), min(1.0, center + radius)],
            "mean_moves": sum(row["moves"] for row in records) / n if all("moves" in r for r in records) else None,
            "forced_pass_rate": (sum(row["forced_pass"] for row in records) / n
                                 if all("forced_pass" in r for r in records) else None),
            "target_restoration_rate": (sum(row["target_restored"] for row in records) / n
                                        if all("target_restored" in r for r in records) else None),
            "time_limits": sum(row.get("time_limit", False) for row in records)}


class FixedMatchup:
    def __init__(self, scenario, *, allow_provisional_numeric=False, admission_seed=100000):
        from . import CombatScenarioConfig, PositioningEnvironment
        if scenario.get("ruleset", {}).get("set") != 19:
            raise ValueError("controlled positioning requires an explicit Set 19 scenario")
        config = CombatScenarioConfig()
        config.ruleset_set = scenario["ruleset"]["set"]
        config.ruleset_patch = scenario["ruleset"]["patch"]
        self.env = PositioningEnvironment(config, allow_provisional_numeric=allow_provisional_numeric)
        initial = _reset(self.env, admission_seed, scenario)
        self.scenario = deepcopy(initial["scenario"])
        self.runtime = deepcopy(initial["runtime_identity"])
        self.fixed = fixed_hash(self.scenario)
        self.original_layout = layout(initial["observation"])
        self.seed_mapping = {}
        self.reverse_seeds = {}
        self.reset_calls = 1
        self.combat_calls = 0

    def reset(self, seed, placement=None):
        initial = _reset(self.env, seed, self.scenario, self.runtime)
        self.reset_calls += 1
        native = initial["scenario"]["metadata"]["combatSeed"]
        previous = self.reverse_seeds.get(native)
        if previous is not None and previous != seed:
            raise ValueError("root seeds collide in the native combat stream")
        self.seed_mapping[seed] = native
        self.reverse_seeds[native] = seed
        if placement is not None:
            self.place(placement)
        return self.env.observe(1)

    def check_fixed(self):
        if fixed_hash(self.env.scenario) != self.fixed:
            raise RuntimeError("positioning changed B or a non-position input")

    def place(self, target):
        if len({(r["col"], r["row"]) for r in target}) != len(target):
            raise ValueError("target contains overlapping positions")
        for _ in range(len(target) + 1):
            action = teacher_action(self.env.observe(1), self.env.legal_actions(1), target)
            if action == [0]:
                self.check_fixed()
                return _
            if _apply(self.env, action).get("done") is not False:
                raise RuntimeError("native move unexpectedly terminated planning")
        raise RuntimeError("target-restoration move bound exceeded")

    def finish(self, seed):
        self.check_fixed()
        result = _apply(self.env, [0])
        self.combat_calls += 1
        combat = result.get("combat") or {}
        winner = combat.get("winningTeam")
        if (result.get("done") is not True or type(winner) is not int
                or winner not in (0, 1, 2) or combat.get("seed") != self.seed_mapping[seed]
                or result.get("reward") != {0: 0, 1: 1, 2: -1}[winner]):
            raise RuntimeError("invalid native terminal reward or combat identity")
        return {"seed": seed, "native_seed": combat["seed"], "winner": winner,
                "reward": result["reward"], "time_limit": combat.get("timeLimitReached", False)}

    def evaluate_layout(self, placement, seeds):
        records = []
        for seed in seeds:
            self.reset(seed, placement)
            records.append(self.finish(seed))
        return records

    def policy_inputs(self):
        return (_training_observation(self.env.observe(1)),
                _training_mask(self.env.legal_actions(1)))


def calibrate(paths, output, *, layouts=48, screening_seeds=5, confirmation_seeds=40,
              random_evaluation=80, seed=601, min_target=.90, min_gap=.20,
              allow_provisional_numeric=False):
    """Select using development evidence only; final evaluation is a later phase."""
    counts = (layouts, screening_seeds, confirmation_seeds, random_evaluation)
    if any(type(value) is not int or not 1 <= value <= 9000 for value in counts):
        raise ValueError("calibration counts must be integers in [1, 9000] (disjoint seed ranges)")
    if not 0 <= min_target <= 1 or not 0 <= min_gap <= 1:
        raise ValueError("calibration thresholds must be probabilities in [0, 1]")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    plan = {"schema": TASK_SCHEMA, "stage": "calibration", "paths": [str(p) for p in paths],
            "layouts": layouts, "screening_seeds": list(range(110000, 110000 + screening_seeds)),
            "confirmation_seeds": list(range(120000, 120000 + confirmation_seeds)),
            "random_evaluation_seeds": list(range(130000, 130000 + random_evaluation)),
            "layout_seed": seed, "min_target_win_rate": min_target, "min_gap": min_gap}
    write_json(output / "plan.json", plan)
    implementation = _implementation_identity()
    candidates, failures, seen = [], [], set()
    for index, path in enumerate(paths):
        source_bytes = Path(path).read_bytes()
        source = json.loads(source_bytes)
        try:
            task = FixedMatchup(source, allow_provisional_numeric=allow_provisional_numeric)
        except (ValueError, RuntimeError) as error:
            failures.append({"path": str(path), "error": str(error)})
            continue
        if task.fixed in seen:
            continue
        seen.add(task.fixed)
        rng = random.Random(seed + index)
        task.reset(100000)
        obs, mask = task.policy_inputs()
        proposals = [task.original_layout]
        keys = {layout_hash(proposals[0])}
        for _ in range(layouts * 10):
            if len(proposals) == layouts:
                break
            proposed = random_layout(obs, mask, rng)
            key = layout_hash(proposed)
            if key not in keys:
                keys.add(key)
                proposals.append(proposed)
        if len(proposals) != layouts:
            raise RuntimeError("could not sample requested unique calibration layouts")
        screened = []
        for i, proposed in enumerate(proposals):
            records = task.evaluate_layout(proposed, plan["screening_seeds"])
            screened.append({"layout": proposed, "summary": summary(records), "records": records})
            if (i + 1) % 12 == 0:
                print(json.dumps({"stage": "screen", "case": Path(path).stem,
                                  "layouts_done": i + 1, "layouts_total": layouts}), flush=True)
        ranked = sorted(range(len(screened)), key=lambda i: (-screened[i]["summary"]["win_rate"], i))[:3]
        confirmed = []
        for i in ranked:
            records = task.evaluate_layout(proposals[i], plan["confirmation_seeds"])
            confirmed.append({"screening_index": i, "layout": proposals[i],
                              "summary": summary(records), "records": records})
        best = max(confirmed, key=lambda row: row["summary"]["win_rate"])
        random_records = []
        for root in plan["random_evaluation_seeds"]:
            proposed = random_layout(obs, mask, rng)
            random_records.extend(task.evaluate_layout(proposed, [root]))
        baseline = summary(random_records)
        gap = best["summary"]["win_rate"] - baseline["win_rate"]
        report = {"path": str(path), "source_sha256": hashlib.sha256(source_bytes).hexdigest(),
                  "fixed_input_hash": task.fixed, "screened": screened, "confirmed": confirmed,
                  "random": {"summary": baseline, "records": random_records}, "gap": gap,
                  "qualifies": best["summary"]["win_rate"] >= min_target and gap >= min_gap,
                  "target": best, "scenario": task.scenario, "runtime_identity": task.runtime,
                  "seed_mapping": task.seed_mapping, "native_combats": task.combat_calls}
        write_json(output / ("case-" + str(index) + ".json"), report)
        candidates.append(report)
        print(json.dumps({"stage": "calibrated", "case": Path(path).stem,
                          "target_win_rate": best["summary"]["win_rate"],
                          "random_win_rate": baseline["win_rate"], "gap": gap,
                          "qualifies": report["qualifies"]}), flush=True)
    qualifying = [row for row in candidates if row["qualifies"]]
    if not qualifying:
        write_json(output / "selection.json", {"schema": TASK_SCHEMA, "selected": None,
                   "failures": failures, "reason": "No matchup met the declared target/gap thresholds."})
        raise RuntimeError("no sufficiently positioning-sensitive matchup found")
    chosen = max(qualifying, key=lambda row: (row["gap"], row["target"]["summary"]["win_rate"]))
    selection = {"schema": TASK_SCHEMA, "selected": chosen["path"], "source_sha256": chosen["source_sha256"],
                 "scenario": chosen["scenario"], "target_layout": chosen["target"]["layout"],
                 "runtime_identity": chosen["runtime_identity"], "fixed_input_hash": chosen["fixed_input_hash"],
                 "calibration_target": chosen["target"]["summary"],
                 "calibration_random": chosen["random"]["summary"], "gap": chosen["gap"],
                 "seed_mapping": chosen["seed_mapping"], "rejected_sources": failures,
                 "engine_implementation": implementation,
                 "note": "Selected on development outcomes; not a final held-out performance estimate."}
    write_json(output / "selection.json", selection)
    return selection


def confirm_selection(selection_path, output, *, allow_provisional_numeric=False, count=64):
    """Reconfirm a frozen target under measured loaded engine bytes on new dev seeds."""
    if type(count) is not int or not 1 <= count <= 9000:
        raise ValueError("confirmation count must be in [1, 9000]")
    original = json.loads(Path(selection_path).read_text())
    if original.get("schema") != TASK_SCHEMA or not original.get("selected"):
        raise ValueError("expected a selected calibrated matchup")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    implementation = _implementation_identity()
    task = FixedMatchup(original["scenario"], allow_provisional_numeric=allow_provisional_numeric)
    if (task.fixed != original["fixed_input_hash"]
            or state_hash(task.runtime) != state_hash(original["runtime_identity"])):
        raise ValueError("calibration data or fixed inputs changed")
    for root, native in original["seed_mapping"].items():
        task.seed_mapping[int(root)], task.reverse_seeds[native] = native, int(root)
    roots_target, roots_random = list(range(140000, 140000 + count)), list(range(150000, 150000 + count))
    if set(roots_target + roots_random) & set(task.seed_mapping):
        raise ValueError("confirmation roots were already used")
    write_json(output / "plan.json", {"schema": TASK_SCHEMA, "source_selection_sha256": state_hash(original),
               "target_roots": roots_target, "random_roots": roots_random,
               "engine_implementation": implementation, "random_layout_seed": 7733})
    task.reset(100000)
    obs, mask = task.policy_inputs()
    rng = random.Random(7733)
    target_records = task.evaluate_layout(original["target_layout"], roots_target)
    random_records = []
    for root in roots_random:
        random_records.extend(task.evaluate_layout(random_layout(obs, mask, rng), [root]))
    report = {"target": summary(target_records), "random": summary(random_records),
              "target_records": target_records, "random_records": random_records}
    write_json(output / "confirmation.json", report)
    if report["target"]["win_rate"] < .90 or report["target"]["win_rate"] - report["random"]["win_rate"] < .20:
        raise RuntimeError("frozen target failed independent development confirmation")
    selection = {**original, "engine_implementation": implementation,
                 "seed_mapping": task.seed_mapping, "confirmation": report,
                 "prior_selection_sha256": state_hash(original)}
    write_json(output / "selection.json", selection)
    return selection
