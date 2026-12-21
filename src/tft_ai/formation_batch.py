"""Verified complete-formation transport; native code owns legality and combat."""
from __future__ import annotations

from copy import deepcopy
import json
import math
import re
import time

from .native_api import native_package, state_hash

MODES = ("individual", "native-batch")
_HASH = re.compile(r"[0-9a-f]{64}\Z")
_NATIVE_PHASES = {
    "binding_decode", "runtime_lock_wait", "group_admission", "placement",
    "combat_setup", "combat_simulation", "terminal_capture", "native_total",
    "binding_encode", "binding_total",
}


def require_batch_api():
    package = native_package()
    for name in ("evaluate_formations", "formation_digest"):
        if not callable(getattr(package.PositioningEnvironment, name, None)):
            raise RuntimeError(
                "native-batch requires a verified engine wheel with "
                "PositioningEnvironment." + name
                + "; the current engine lock is unchanged and no fallback is performed")
    return package


def admission_receipt(task, units):
    """Record both existing trajectory and native JSON identities before rewards."""
    digest = require_batch_api().PositioningEnvironment.formation_digest
    fixed = deepcopy(task.scenario)
    fixed.get("metadata", {}).pop("combatSeed", None)
    # This is the documented fixed-input receipt projection, not move geometry.
    for unit in fixed["teams"][0]["units"]:
        for key in ("position", "pos", "x", "y", "col", "row"):
            unit.pop(key, None)
    return {
        "schema": "tft.ai.formation_batch_admission.v1",
        "normalized_scenario_sha256": state_hash(task.scenario),
        "units": deepcopy(units),
        "scenario_sha256": digest(task.scenario),
        "runtime_sha256": digest(task.runtime),
        "fixed_sha256": digest(fixed),
    }


def formation_targets(units, layouts):
    """Resolve public signatures using admitted native IDs, preserving move order."""
    keys = [json.dumps(unit["signature"]) for unit in units]
    if not keys or len(set(keys)) != len(keys):
        raise ValueError("admission contains ambiguous unit signatures")
    ids = [unit["unitId"] for unit in units]
    if any(type(uid) is not int or uid < 0 for uid in ids) or len(set(ids)) != len(ids):
        raise ValueError("admission contains invalid native unit identities")
    result = []
    for layout in layouts:
        goals = {json.dumps(row["signature"]): row for row in layout}
        if len(goals) != len(layout) or set(goals) != set(keys):
            raise ValueError("complete formation does not match the admitted roster")
        targets = []
        for key, uid in sorted(zip(keys, ids)):
            row = goals[key]
            if type(row["col"]) is not int or type(row["row"]) is not int:
                raise ValueError("formation coordinates must be integers")
            targets.append([uid, row["col"], row["row"]])
        # Overlaps, board bounds and move legality remain native decisions.
        result.append(targets)
    if not result:
        raise ValueError("expected a nonempty formation group")
    return result


def _hash(value):
    return isinstance(value, str) and _HASH.fullmatch(value) is not None


def validate_result(result, admitted, task, count, collect_timings):
    expected = admitted["native_batch"]
    if (not isinstance(result, dict)
            or result.get("schema") != "tft.formation_batch.v1"
            or type(result.get("root")) is not int or result["root"] != admitted["root"]
            or type(result.get("native_seed")) is not int
            or result["native_seed"] != admitted["native_seed"]
            or any(result.get(key) != expected[key]
                   for key in ("scenario_sha256", "fixed_sha256", "runtime_sha256"))
            or state_hash(result.get("runtime_identity")) != state_hash(task.runtime)):
        raise RuntimeError("native batch input, runtime or root receipt changed")
    lanes = result.get("lanes")
    if not isinstance(lanes, list) or len(lanes) != count:
        raise RuntimeError("native batch returned an incomplete formation group")
    records = []
    failures = []
    for index, lane in enumerate(lanes):
        if not isinstance(lane, dict) or type(lane.get("index")) is not int or lane["index"] != index:
            raise RuntimeError("native batch reordered or duplicated a formation lane")
        if lane.get("ok") is not True:
            failures.append(f"lane {index}: {lane.get('error', 'missing successful outcome')}")
            continue
        winner, reward = lane.get("winner"), lane.get("reward")
        if (type(winner) is not int or winner not in (0, 1, 2)
                or type(reward) not in (int, float) or not math.isfinite(reward)
                or reward != {0: 0, 1: 1, 2: -1}[winner]
                or type(lane.get("native_seed")) is not int
                or lane["native_seed"] != admitted["native_seed"]
                or type(lane.get("time_limit")) is not bool
                or type(lane.get("moves")) is not int or lane["moves"] < 0
                or not _hash(lane.get("replay_sha256")) or lane.get("backend") != "cpu"):
            raise RuntimeError(f"invalid native terminal receipt in lane {index}")
        records.append({
            "seed": admitted["root"], "native_seed": lane["native_seed"],
            "winner": winner, "reward": reward, "time_limit": lane["time_limit"],
            "moves": lane["moves"], "native_replay_sha256": lane["replay_sha256"],
            "combat_backend": lane["backend"], "combat_mode": "native-batch",
        })
    if failures:
        raise RuntimeError("native formation group failed; no rewards accepted: " + "; ".join(failures))
    counters = result.get("profile", {})
    if (type(counters.get("combat_calls")) is not int or counters["combat_calls"] != count
            or type(counters.get("applied_moves")) is not int
            or counters["applied_moves"] != sum(row["moves"] for row in records)):
        raise RuntimeError("native batch combat/move counters disagree with its outcomes")
    if collect_timings:
        diagnostic = result.get("diagnostics", {})
        seconds = diagnostic.get("seconds", {})
        if (diagnostic.get("schema") != "tft.formation_phase_diagnostics.v1"
                or diagnostic.get("kind") != "diagnostic"
                or set(seconds) != _NATIVE_PHASES
                or any(type(v) not in (int, float) or not math.isfinite(v) or v < 0
                       for v in seconds.values())):
            raise RuntimeError("requested native phase diagnostics are missing or invalid")
    return records


def evaluate_group(task, admitted, layouts, consent, collect_timings=False):
    package = require_batch_api()
    expected = admitted.get("native_batch")
    if not expected or state_hash(task.scenario) != expected["normalized_scenario_sha256"]:
        raise RuntimeError("native batch requires the unchanged pre-reward admission receipt")
    start = time.monotonic()
    targets = formation_targets(expected["units"], layouts)
    config = package.CombatScenarioConfig()
    config.ruleset_set = task.scenario["ruleset"]["set"]
    config.ruleset_patch = task.scenario["ruleset"]["patch"]
    prepared = time.monotonic()
    result = package.PositioningEnvironment.evaluate_formations(
        admitted["root"], task.scenario, targets, config=config,
        reward_mode=package.PositioningRewardMode.WIN_LOSS,
        allow_provisional_numeric=consent, collect_timings=collect_timings)
    returned = time.monotonic()
    records = validate_result(result, admitted, task, len(layouts), collect_timings)
    if state_hash(task.scenario) != expected["normalized_scenario_sha256"]:
        raise RuntimeError("native batch mutated the frozen supplied scenario")
    checked = time.monotonic()
    diagnostics = None
    if collect_timings:
        diagnostics = {
            "seconds": {"layout_preparation": prepared-start, "native_batch_call": returned-prepared,
                        "receipt_validation": checked-returned},
            "calls": {"evaluate_formations": 1, "combats": len(layouts)},
            "native": result["diagnostics"],
        }
    return records, diagnostics
