"""Held-out fixed-board positioning benchmarks against the native simulator.

All decisions are frozen before held-out combat runs. This measures the supplied
Set 19 boards in the simulator, not live-game fidelity or unseen compositions.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
import math
import os
import platform
from pathlib import Path
import sys
import time
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence

from .policies import RandomLegalPolicy
from ._positioning_report import _file_hash, _implementation_identity, paired_comparisons
from .search import _non_position_hash, search_positioning
from .native_api import state_hash

BENCHMARK_SCHEMA = "tft.positioning-benchmark.v1"
_UINT64_MAX = (1 << 64) - 1


def _copy(value: Any) -> Any:
    try:
        return json.loads(json.dumps(value, allow_nan=False))
    except (TypeError, ValueError) as error:
        raise ValueError("benchmark inputs must contain finite JSON values") from error


def _integer(value: Any, name: str, minimum: int = 0, maximum: int = _UINT64_MAX) -> int:
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError("{} must be an integer in [{}, {}]".format(name, minimum, maximum))
    return value


def _seeds(values: Iterable[int], name: str) -> List[int]:
    seeds = list(values)
    if not seeds:
        raise ValueError(name + " must contain at least one seed")
    for seed in seeds:
        _integer(seed, name)
    if len(seeds) != len(set(seeds)):
        raise ValueError(name + " must not contain duplicate seeds")
    return seeds


def parse_seed_spec(value: str) -> List[int]:
    """Parse comma-separated roots or inclusive START:END[:STEP] ranges."""
    result: List[int] = []
    try:
        for piece in value.split(","):
            parts = piece.strip().split(":")
            if len(parts) == 1:
                result.append(int(parts[0], 0))
                continue
            if len(parts) not in (2, 3):
                raise ValueError("invalid range")
            start, end = int(parts[0], 0), int(parts[1], 0)
            step = int(parts[2], 0) if len(parts) == 3 else 1
            if step <= 0 or end < start:
                raise ValueError("ranges need END >= START and positive STEP")
            if (end - start) // step + 1 + len(result) > 1_000_000:
                raise ValueError("seed specification exceeds one million entries")
            result.extend(range(start, end + 1, step))
        return _seeds(result, "seed specification")
    except (ValueError, TypeError) as error:
        raise argparse.ArgumentTypeError(
            "expected unsigned seeds such as 1,2,3 or inclusive 100:115:1: {}".format(error)
        ) from error


def _proposal_seed(seed: int, case_id: str, stream: str) -> int:
    encoded = json.dumps([seed, case_id, stream], separators=(",", ":")).encode("utf-8")
    return int.from_bytes(hashlib.sha256(encoded).digest()[:8], "big")


def _legal_actions(environment: Any) -> List[List[int]]:
    mask = environment.legal_actions(1)
    if mask.get("schemaVersion") != 2 or mask.get("error") != "None":
        raise RuntimeError("benchmark requires a successful native action mask version 2")
    return [list(entry["action"]) for entry in mask.get("entries", [])
            if entry.get("legal") is True]


def _apply(environment: Any, action: Sequence[int]) -> Mapping[str, Any]:
    if not isinstance(action, (list, tuple)) or not action or any(type(x) is not int for x in action):
        raise ValueError("action plans require nonempty canonical integer vectors")
    if list(action) not in _legal_actions(environment):
        raise ValueError("frozen action plan contains a native-illegal action")
    result = environment.step_action(list(action))
    if result.get("action", {}).get("applied") is not True or result.get("action", {}).get("error") != "None":
        raise RuntimeError("native environment rejected a legal benchmark action")
    return result


def _actions(value: Any) -> List[List[int]]:
    if not isinstance(value, list) or not value or value[-1] != [0] or [0] in value[:-1]:
        raise ValueError("action plan must end in exactly one pass")
    if any(not isinstance(action, list) or not action or any(type(x) is not int for x in action)
           for action in value):
        raise ValueError("action plans require nonempty canonical integer vectors")
    return _copy(value)


def _board_hash(scenario: Mapping[str, Any]) -> str:
    # Supplied-scenario reset replaces only this combat RNG field. All roster,
    # opponent, item, trait, generator and admission inputs must stay fixed.
    value = _copy(scenario)
    value.get("metadata", {}).pop("combatSeed", None)
    return state_hash(value)


def _reset(environment: Any, seed: int, scenario: Mapping[str, Any],
           expected_identity: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    result = environment.reset(seed, _copy(scenario))
    runtime = result.get("runtime_identity")
    if not isinstance(runtime, Mapping) or not isinstance(runtime.get("data"), Mapping):
        raise RuntimeError("native reset must supply runtime_identity with data provenance")
    if expected_identity is not None and state_hash(runtime) != state_hash(expected_identity):
        raise RuntimeError("native runtime identity changed during the benchmark")
    if type(result.get("seed")) is not int or result["seed"] != seed:
        raise RuntimeError("native reset did not retain the requested root seed")
    if result.get("scenario", {}).get("ruleset") != scenario.get("ruleset"):
        raise RuntimeError("native reset changed the supplied ruleset")
    if expected_identity is not None and _board_hash(result["scenario"]) != _board_hash(scenario):
        raise RuntimeError("native reset changed the supplied fixed board")
    if result.get("observation", {}).get("schemaId") != "tft.observation.combat.v1":
        raise RuntimeError("benchmark requires the native combat observation schema")
    return result


def _random_plan(environment_factory: Callable[[], Any], scenario: Mapping[str, Any],
                 reset_seed: int, policy_seed: int, moves: int,
                 runtime: Mapping[str, Any]) -> Dict[str, Any]:
    environment = environment_factory()
    _reset(environment, reset_seed, scenario, runtime)
    policy = RandomLegalPolicy(policy_seed, pass_probability=0.0)
    actions = []
    for _ in range(moves):
        observation = environment.observe(1)
        positions = {
            unit["unitId"]: (unit["col"], unit["row"])
            for unit in observation.get("positioning", {}).get("units", [])
        }
        legal = [
            action for action in _legal_actions(environment)
            if len(action) == 6 and action[0] == 5 and action[2:4] == [1, 0] and
            positions.get(action[1]) != (action[4], action[5])
        ]
        if not legal:
            break
        filtered = {"schemaVersion": 2, "error": "None",
                    "entries": [{"action": action, "legal": True} for action in legal]}
        action = policy.select_action(observation, filtered)
        fixed_inputs = _non_position_hash(environment.scenario)
        result = _apply(environment, action)
        if _non_position_hash(environment.scenario) != fixed_inputs:
            raise RuntimeError("native random move changed non-position inputs")
        if result.get("done") is not False:
            raise RuntimeError("positioning move unexpectedly ended the episode")
        actions.append(action)
    return {"actions": actions + [[0]], "scenario": _copy(environment.scenario)}


def _combat_seed(outcome: Mapping[str, Any]) -> int:
    return _integer(outcome.get("combat", {}).get("seed"), "native combat seed", maximum=(1 << 32) - 1)


def _seed_mapping(outcomes: Sequence[Mapping[str, Any]], roots: Sequence[int]) -> Dict[int, int]:
    if [record.get("seed") for record in outcomes] != list(roots):
        raise RuntimeError("combat outcomes do not match the requested ordered root seeds")
    mapping = {record["seed"]: _combat_seed(record) for record in outcomes}
    if len(set(mapping.values())) != len(mapping):
        raise ValueError("different root seeds collide in the native 32-bit combat seed stream")
    return mapping


def _evaluate_plan(environment_factory: Callable[[], Any], scenario: Mapping[str, Any],
                   actions: Sequence[Sequence[int]], roots: Sequence[int],
                   runtime: Mapping[str, Any], final_scenario: Mapping[str, Any]) -> List[Dict[str, Any]]:
    outcomes = []
    for seed in roots:
        environment = environment_factory()
        _reset(environment, seed, scenario, runtime)
        terminal = None
        for index, action in enumerate(actions):
            if index == len(actions) - 1 and _board_hash(environment.scenario) != _board_hash(final_scenario):
                raise RuntimeError("held-out action replay changed the frozen placement")
            terminal = _apply(environment, action)
            if terminal.get("done") is True and index != len(actions) - 1:
                raise RuntimeError("action plan terminated before its final pass")
        if terminal is None or terminal.get("done") is not True or not isinstance(terminal.get("combat"), Mapping):
            raise RuntimeError("frozen plan did not return a complete native combat")
        combat = terminal["combat"]
        winner = combat.get("winningTeam")
        if type(winner) is not int or winner not in (0, 1, 2):
            raise RuntimeError("native combat returned an unsupported winning team")
        reward = terminal.get("reward")
        if type(reward) not in (int, float) or not math.isfinite(reward):
            raise RuntimeError("native positioning environment must return a finite terminal reward")
        outcomes.append({
            "seed": seed, "combat": _copy(combat), "reward": reward,
            "reward_mode": terminal.get("reward_mode"), "done": True,
            "win_score": 1.0 if winner == 1 else 0.0 if winner == 2 else 0.5,
        })
    return outcomes


def _summary(outcomes: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    count = len(outcomes)
    wins = sum(record["combat"]["winningTeam"] == 1 for record in outcomes)
    losses = sum(record["combat"]["winningTeam"] == 2 for record in outcomes)
    draws = count - wins - losses
    return {
        "combats": count, "wins": wins, "draws": draws, "losses": losses,
        "win_rate": wins / count, "score": (wins + 0.5 * draws) / count,
        "mean_native_reward": sum(record["reward"] for record in outcomes) / count,
        "time_limit_reached": sum(record["combat"].get("timeLimitReached") is True for record in outcomes),
    }


def _freeze_search(environment_factory: Callable[[], Any], canonical: Mapping[str, Any],
                   roots: Sequence[int], runtime: Mapping[str, Any], max_candidates: int,
                   proposal_seed: int, options: Mapping[str, Any]) -> Any:
    searched = _copy(search_positioning(
        environment_factory, _copy(canonical), list(roots),
        max_candidates=max_candidates, proposal_seed=proposal_seed, **options))
    timing = searched.pop("timing", {})
    native_seeds = _seed_mapping(searched["baseline"]["outcomes"], roots)
    if state_hash(searched.get("runtime_identity")) != state_hash(runtime):
        raise RuntimeError("search used a different native runtime identity")
    actions = _actions(searched["actions"])
    replay = environment_factory()
    _reset(replay, roots[0], canonical, runtime)
    for action in actions[:-1]:
        if _apply(replay, action).get("done") is not False:
            raise RuntimeError("search plan ended before its frozen placement was captured")
    if state_hash(replay.scenario) != state_hash(searched["scenario"]):
        raise RuntimeError("search actions do not reproduce the reported selected scenario")
    return {"actions": actions, "scenario": _copy(replay.scenario)}, searched, native_seeds, timing


def benchmark_positioning(
    environment_factory: Callable[[], Any],
    scenarios: Mapping[str, Mapping[str, Any]],
    search_seeds: Iterable[int],
    evaluation_seeds: Iterable[int],
    *,
    build_identity: str,
    max_candidates: int = 32,
    proposal_seed: int = 0,
    random_moves: int = 8,
    compare_search: bool = False,
    beam_width: int = 4,
    beam_branching: int = 4,
) -> Dict[str, Any]:
    """Freeze all plans per board, then evaluate on paired held-out roots.

    The factory supplies a PositioningEnvironment for the Set 19 ruleset and
    explicitly authorized provisional content. Roots never regenerate boards.
    With compare_search=True, original/random/greedy/beam share the same boards
    and evaluation roots. Greedy and beam have equal configured candidate and
    search-root limits; early stopping may consume different amounts. Each
    algorithm starts an isolated proposal RNG with the same board-derived seed.
    The default retains the original/random/search report contract.
    """
    search_roots = _seeds(search_seeds, "search seeds")
    evaluation_roots = _seeds(evaluation_seeds, "evaluation seeds")
    if set(search_roots) & set(evaluation_roots):
        raise ValueError("search and evaluation roots must be disjoint")
    _integer(max_candidates, "max_candidates", minimum=1)
    _integer(proposal_seed, "proposal_seed")
    _integer(random_moves, "random_moves")
    if type(compare_search) is not bool:
        raise ValueError("compare_search must be a boolean")
    _integer(beam_width, "beam_width", minimum=1)
    _integer(beam_branching, "beam_branching", minimum=1)
    search_options = ({
        "greedy": {"strategy": "greedy"},
        "beam": {"strategy": "beam", "beam_width": beam_width, "beam_branching": beam_branching},
    } if compare_search else {"search": {"strategy": "greedy"}})
    strategies = ("original", "random", *search_options)
    if not isinstance(build_identity, str) or not build_identity.strip():
        raise ValueError("build_identity must be a nonempty declared build label")
    if not isinstance(scenarios, Mapping) or not scenarios:
        raise ValueError("at least one named Set 19 scenario is required")
    if any(not isinstance(name, str) or not name for name in scenarios):
        raise ValueError("scenario names must be nonempty strings")
    inputs = {name: _copy(scenarios[name]) for name in sorted(scenarios)}
    rulesets = []
    for scenario in inputs.values():
        ruleset = scenario.get("ruleset", {}) if isinstance(scenario, dict) else {}
        if not isinstance(ruleset, dict) or type(ruleset.get("set")) is not int or ruleset["set"] != 19:
            raise ValueError("positioning benchmark accepts only explicit Set 19 scenarios")
        if not isinstance(ruleset.get("patch"), str) or not ruleset["patch"]:
            raise ValueError("each Set 19 scenario must declare its patch")
        rulesets.append(ruleset)
    if any(ruleset != rulesets[0] for ruleset in rulesets):
        raise ValueError("one benchmark must use one explicit set/patch ruleset")

    started = time.perf_counter()
    implementation = _implementation_identity()
    prepared = []
    search_timings = {}
    for name, scenario in inputs.items():
        environment = environment_factory()
        initial = _reset(environment, search_roots[0], scenario)
        runtime = _copy(initial["runtime_identity"])
        canonical = _copy(initial["scenario"])
        random_seed = _proposal_seed(proposal_seed, name, "random")
        search_seed = _proposal_seed(proposal_seed, name, "search")
        random_plan = _random_plan(environment_factory, canonical, search_roots[0],
                                   random_seed, random_moves, runtime)
        plans = {
            "original": {"actions": [[0]], "scenario": canonical},
            "random": random_plan,
        }
        searches, timings = {}, {}
        search_native_seeds = None
        for strategy, options in search_options.items():
            plan, searched, native_seeds, timing = _freeze_search(
                environment_factory, canonical, search_roots, runtime,
                max_candidates, search_seed, options)
            if search_native_seeds is not None and native_seeds != search_native_seeds:
                raise RuntimeError("compared searches did not use the same native combat seeds")
            search_native_seeds = native_seeds
            plans[strategy], searches[strategy], timings[strategy] = plan, searched, timing
        for plan in plans.values():
            plan["scenario_sha256"] = state_hash(plan["scenario"])
        case = {
            "id": name, "input_sha256": state_hash(scenario),
            "initial_scenario": canonical, "runtime_identity": runtime,
            "runtime_identity_sha256": state_hash(runtime),
            "proposal_seeds": {"random": random_seed, **{key: search_seed for key in search_options}},
            "plans": plans, "search_combat_seeds": search_native_seeds,
        }
        case["searches" if compare_search else "search"] = searches if compare_search else searches["search"]
        search_timings[name] = timings if compare_search else timings["search"]
        prepared.append(case)
    preparation_seconds = time.perf_counter() - started

    # Every plan for every board is frozen before the first held-out combat.
    evaluation_started = time.perf_counter()
    combined = {name: [] for name in strategies}
    for case in prepared:
        evaluations = {}
        paired_seeds = None
        for strategy in strategies:
            outcomes = _evaluate_plan(
                environment_factory, case["initial_scenario"], case["plans"][strategy]["actions"],
                evaluation_roots, case["runtime_identity"], case["plans"][strategy]["scenario"])
            native_seeds = _seed_mapping(outcomes, evaluation_roots)
            if set(native_seeds.values()) & set(case["search_combat_seeds"].values()):
                raise ValueError("held-out roots collide with search in the native 32-bit combat seed stream")
            if paired_seeds is not None and native_seeds != paired_seeds:
                raise RuntimeError("paired strategies did not use the same native combat seeds")
            paired_seeds = native_seeds
            evaluations[strategy] = {"metrics": _summary(outcomes), "outcomes": outcomes}
            combined[strategy].extend(outcomes)
        case["evaluation_combat_seeds"] = paired_seeds
        case["evaluation"] = evaluations
        original = evaluations["original"]["metrics"]["score"]
        case["score_delta_vs_original"] = {
            name: evaluations[name]["metrics"]["score"] - original for name in strategies if name != "original"
        }
        case["paired_comparisons"] = paired_comparisons([case], strategies)
    evaluation_seconds = time.perf_counter() - evaluation_started
    total_combats = sum(len(outcomes) for outcomes in combined.values())
    return {
        "schemaId": BENCHMARK_SCHEMA,
        "metadata": {
            "ruleset": rulesets[0], "declared_build_identity": build_identity,
            "implementation": implementation, "action_schema": "tft.game_action.v2",
            "python_version": platform.python_version(),
            "platform": platform.platform(), "machine": platform.machine(),
            "observation_schema": "tft.observation.combat.v1",
            "evaluation_scope": "fixed supplied boards; held-out combat randomness; no live-game fidelity or unseen-board claim",
        },
        "configuration": {
            "search_seeds": search_roots, "evaluation_seeds": evaluation_roots,
            "max_candidates": max_candidates, "proposal_seed": proposal_seed, "random_moves": random_moves,
            "compare_search": compare_search, "search_strategies": search_options,
            "strategies": list(strategies),
            "search_budget_comparison": "equal configured candidate and root limits; early stopping may use less",
            "search_proposals": "isolated RNG per algorithm, same board-derived search seed; random stream is separate",
            "proposal_seed_derivation": "first 8 SHA256 bytes of JSON [base_seed, scenario_id, stream], big endian",
            "score": "(wins + 0.5 * draws) / combats",
            "effective_seed_validation": "unique roots and native combat seeds; search/evaluation disjoint; evaluation paired",
            "paired_comparison_scope": "descriptive paired differences on supplied cases; no independence, significance or unseen-board claim",
        },
        "metrics": {name: _summary(combined[name]) for name in strategies},
        "paired_comparisons": paired_comparisons(prepared, strategies),
        "cases": prepared,
        "timing": {
            "wall_seconds": time.perf_counter() - started,
            "preparation_seconds": preparation_seconds, "search": search_timings,
            "evaluation_seconds": evaluation_seconds,
            "evaluation_combats_per_second": total_combats / evaluation_seconds if evaluation_seconds > 0 else 0.0,
            "evaluation_includes": "fresh environments, reset/provenance, frozen actions, native combat and serialization",
        },
    }


@contextmanager
def _silence_native_stdout():
    """Silence native diagnostics only within this call, including on failure."""
    sys.stdout.flush()
    saved_fd = os.dup(1)
    try:
        null_fd = os.open(os.devnull, os.O_WRONLY)
        try:
            os.dup2(null_fd, 1)
        finally:
            os.close(null_fd)
        yield
    finally:
        try:
            sys.stdout.flush()
            os.dup2(saved_fd, 1)
        finally:
            os.close(saved_fd)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", action="append", required=True, metavar="FILE",
                        help="supplied Set 19 board; repeat for distinct named files")
    parser.add_argument("--search-seeds", required=True, type=parse_seed_spec,
                        help="comma list or inclusive START:END[:STEP], decimal or 0x hexadecimal")
    parser.add_argument("--evaluation-seeds", required=True, type=parse_seed_spec,
                        help="held-out roots, disjoint from search roots")
    parser.add_argument("--max-candidates", type=int, default=32)
    parser.add_argument("--proposal-seed", type=lambda value: int(value, 0), default=0)
    parser.add_argument("--random-moves", type=int, default=8)
    parser.add_argument("--compare-search", action="store_true",
                        help="compare greedy and beam with equal limits and paired held-out fights")
    parser.add_argument("--beam-width", type=int, default=4)
    parser.add_argument("--beam-branching", type=int, default=4)
    parser.add_argument("--allow-provisional-numeric", action="store_true",
                        help="explicitly permit provisional numeric content; no production admission")
    parser.add_argument("--build-identity", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    try:
        scenarios = {}
        input_files = {}
        for filename in args.scenario:
            path = Path(filename)
            if path.name in scenarios:
                raise ValueError("scenario filenames must be distinct: " + path.name)
            raw = path.read_bytes()
            scenarios[path.name] = json.loads(raw)
            input_files[path.name] = {"sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}
        first = next(iter(scenarios.values()))
        ruleset = first.get("ruleset", {}) if isinstance(first, dict) else {}
        from . import CombatScenarioConfig, PositioningEnvironment, PositioningRewardMode
        config = CombatScenarioConfig()
        config.ruleset_set = ruleset.get("set", 0) if isinstance(ruleset, dict) else 0
        config.ruleset_patch = ruleset.get("patch", "") if isinstance(ruleset, dict) else ""
        factory = lambda: PositioningEnvironment(
            config, PositioningRewardMode.WIN_LOSS,
            allow_provisional_numeric=args.allow_provisional_numeric)
        # C++ diagnostics use stdout directly; this CLI writes results to a file.
        with _silence_native_stdout():
            result = benchmark_positioning(
                factory, scenarios, args.search_seeds, args.evaluation_seeds,
                build_identity=args.build_identity, max_candidates=args.max_candidates,
                proposal_seed=args.proposal_seed, random_moves=args.random_moves,
                compare_search=args.compare_search, beam_width=args.beam_width,
                beam_branching=args.beam_branching)
        result["metadata"]["input_files"] = input_files
        result["configuration"]["allow_provisional_numeric"] = args.allow_provisional_numeric
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("w", encoding="utf-8") as stream:
            json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
        return 0
    except (ValueError, RuntimeError, OSError) as error:
        parser.exit(2, "positioning benchmark: {}\n".format(error))


if __name__ == "__main__":
    raise SystemExit(main())
