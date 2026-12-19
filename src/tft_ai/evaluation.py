"""Fixed-seed evaluation for native observation/action environments."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional

from .policies import BaselinePolicy, make_policy


EVALUATION_SCHEMA = "tft.baseline-evaluation.v1"
SEED_SUITE_ID = "tft.baseline-seeds.v1"
DEFAULT_SEED_START = 0x29700000
ACTION_SCHEMA = "tft.game_action.v2"


def _suppress_native_stdout() -> None:
    """Discard C++ stdout for the file-oriented CLI, keeping JSON off stdout."""
    sys.stdout.flush()
    null_fd = os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(null_fd, 1)
    finally:
        os.close(null_fd)


def fixed_seed_suite(count: int = 2000, seed_start: int = DEFAULT_SEED_START) -> List[int]:
    """Return the versioned contiguous 64-bit seed suite used by this benchmark."""
    if count <= 0:
        raise ValueError("episode count must be positive")
    if seed_start < 0 or seed_start + count - 1 > 0xFFFFFFFFFFFFFFFF:
        raise ValueError("seed suite exceeds the supported unsigned 64-bit range")
    return list(range(seed_start, seed_start + count))


def discover_data_snapshot(data_root: Path, ruleset: Mapping[str, Any]) -> Dict[str, Any]:
    """Report the selected Set 19 or explicit historical manifest identity.

    The manifest's declared aggregate identity is included as metadata. This
    helper does not claim to revalidate every file in an arbitrary override
    data directory; the `content_verified` field stays false.
    """
    if ruleset == {"set": 19, "patch": "provisional-combat-v1"}:
        manifest_path = data_root / "set19_provisional_combat_pilot_manifest.json"
        return {"identity": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
                "manifest": manifest_path.name, "content_verified": False,
                "identity_kind": "manifest_content_hash"}
    manifest_path = data_root / "set18_live_18_3b_manifest.json"
    if ruleset == {"set": 18, "patch": "18.3b"} and manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            snapshot = manifest["snapshot"]
            return {
                "identity": snapshot["snapshotSha256"],
                "manifest": manifest_path.name,
                "content_verified": False,
                "identity_kind": "manifest_declared",
            }
        except (KeyError, TypeError, ValueError, OSError):
            pass
    return {
        "identity": "unversioned-data-for-set-{}-{}".format(ruleset.get("set"), ruleset.get("patch")),
        "manifest": None,
        "content_verified": False,
        "identity_kind": "compatibility_label",
    }


def _margin(combat: Mapping[str, Any]) -> int:
    survivors = combat.get("survivors", [])
    team_counts = {1: 0, 2: 0}
    if isinstance(survivors, list):
        for survivor in survivors:
            if isinstance(survivor, Mapping) and survivor.get("team") in team_counts:
                team_counts[survivor["team"]] += 1
    return team_counts[1] - team_counts[2]


def _run_episode(environment_factory: Callable[[], Any], policy: BaselinePolicy,
                 seed: int, max_actions: int) -> Dict[str, Any]:
    environment = environment_factory()
    reset_result = environment.reset(seed)
    scenario = reset_result.get("scenario", {})
    ruleset = scenario.get("ruleset", {})
    actions: List[List[int]] = []
    invalid_count = 0
    terminal_combat = None
    for _ in range(max_actions):
        observation = environment.observe(1)
        action_mask = environment.legal_actions(1)
        selected = list(policy.select_action(observation, action_mask))
        canonical_legal = [entry["action"] for entry in action_mask.get("entries", [])
                           if entry.get("legal") is True]
        selected_is_legal = selected in canonical_legal
        actions.append(selected)
        step = environment.step_action(selected)
        action_result = step.get("action", {})
        native_rejected = action_result.get("error") != "None" or action_result.get("applied") is not True
        if not selected_is_legal or native_rejected:
            invalid_count += 1
        if step.get("done"):
            terminal_combat = step.get("combat")
            break
    if terminal_combat is None:
        raise RuntimeError("baseline episode did not terminate within {} actions".format(max_actions))
    if not isinstance(terminal_combat, Mapping):
        raise RuntimeError("native environment completed without a terminal combat result")
    winner = terminal_combat.get("winningTeam", 0)
    if winner not in (0, 1, 2):
        raise RuntimeError("native combat returned an unsupported winning team")
    return {
        "seed": seed,
        "actions": actions,
        "result": {
            "winning_team": winner,
            "combat_margin": _margin(terminal_combat),
            "combat_seed": terminal_combat.get("seed"),
        },
        "episode_length": len(actions),
        "invalid_action_count": invalid_count,
        "ruleset": dict(ruleset),
        "observation_schema": observation.get("schemaId"),
        "action_schema_version": action_mask.get("schemaVersion"),
    }


def evaluate_policy(environment_factory: Callable[[], Any],
                    policy_factory: Callable[[int], BaselinePolicy],
                    seeds: Iterable[int], environment_name: str,
                    build_identity: str, data_snapshot: Mapping[str, Any],
                    policy_name: str = "custom", policy_seed: int = 0,
                    max_actions: int = 512) -> Dict[str, Any]:
    """Run one policy across fixed seeds and emit logical records plus timing."""
    seed_list = list(seeds)
    if not seed_list:
        raise ValueError("evaluation requires at least one episode seed")
    if max_actions <= 0:
        raise ValueError("max_actions must be positive")
    started = time.perf_counter()
    episode_results = []
    for seed in seed_list:
        if not 0 <= seed <= 0xFFFFFFFFFFFFFFFF:
            raise ValueError("episode seeds must be unsigned 64-bit integers")
        per_episode_policy_seed = policy_seed ^ seed
        policy = policy_factory(per_episode_policy_seed)
        episode_results.append(_run_episode(environment_factory, policy, seed, max_actions))
    elapsed = time.perf_counter() - started

    rulesets = {json.dumps(result["ruleset"], sort_keys=True) for result in episode_results}
    if len(rulesets) != 1:
        raise RuntimeError("one evaluation run produced multiple native rulesets")
    observation_schemas = {result["observation_schema"] for result in episode_results}
    action_versions = {result["action_schema_version"] for result in episode_results}
    if len(observation_schemas) != 1 or None in observation_schemas:
        raise RuntimeError("one evaluation run produced inconsistent observation schemas")
    if action_versions != {2}:
        raise RuntimeError("baseline evaluation requires the canonical action mask schema version 2")

    count = len(episode_results)
    wins = sum(result["result"]["winning_team"] == 1 for result in episode_results)
    losses = sum(result["result"]["winning_team"] == 2 for result in episode_results)
    draws = count - wins - losses
    total_steps = sum(result["episode_length"] for result in episode_results)
    invalid_count = sum(result["invalid_action_count"] for result in episode_results)
    metrics = {
        "episodes": count,
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "win_rate": (wins + 0.5 * draws) / count,
        "mean_combat_margin": sum(result["result"]["combat_margin"] for result in episode_results) / count,
        "mean_episode_length": total_steps / count,
        "invalid_action_count": invalid_count,
        "action_steps": total_steps,
    }
    return {
        "schemaId": EVALUATION_SCHEMA,
        "suite": {"id": (
            SEED_SUITE_ID if seed_list == fixed_seed_suite(len(seed_list)) else
            "tft.baseline-seeds.custom.v1.sha256:" + hashlib.sha256(
                json.dumps(seed_list, separators=(",", ":")).encode("ascii")
            ).hexdigest()
        ), "seeds": seed_list},
        "policy": {"name": policy_name, "seed": policy_seed,
                   "per_episode_seed_derivation": "policy_seed XOR episode_seed"},
        "metadata": {
            "environment": environment_name,
            "build_identity": build_identity,
            "ruleset": json.loads(next(iter(rulesets))),
            "data_snapshot": dict(data_snapshot),
            "action_schema": ACTION_SCHEMA,
            "observation_schema": next(iter(observation_schemas)),
            "python_version": platform.python_version(),
        },
        "metrics": metrics,
        "timing": {
            "wall_seconds": elapsed,
            "action_steps_per_second": total_steps / elapsed if elapsed > 0 else 0.0,
        },
        "episodes": episode_results,
    }


def _make_environment_factory(environment_name: str, ruleset_set: int,
                              ruleset_patch: str, units_per_team: int,
                              champion_cost: Optional[int] = None) -> Callable[[], Any]:
    from . import CombatScenarioConfig, EnvironmentCore, PositioningEnvironment, PositioningRewardMode

    config = CombatScenarioConfig()
    config.ruleset_set = ruleset_set
    config.ruleset_patch = ruleset_patch
    config.units_per_team = units_per_team
    config.champion_cost = champion_cost
    if environment_name == "combat":
        return lambda: EnvironmentCore(config)
    if environment_name == "positioning":
        return lambda: PositioningEnvironment(config, PositioningRewardMode.WIN_LOSS)
    raise ValueError("unsupported environment: " + environment_name)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run reproducible native TFT baseline episodes")
    parser.add_argument("--environment", choices=("combat", "positioning"), default="positioning")
    parser.add_argument("--policy", choices=("random_legal", "noop", "frontline"), default="frontline")
    parser.add_argument("--episodes", type=int, default=2000)
    parser.add_argument("--seed-start", type=int, default=DEFAULT_SEED_START)
    parser.add_argument("--policy-seed", type=int, default=297)
    parser.add_argument("--ruleset-set", type=int, default=19)
    parser.add_argument("--ruleset-patch", default="provisional-combat-v1")
    parser.add_argument("--units-per-team", type=int, default=1)
    parser.add_argument("--champion-cost", type=int, choices=range(1, 6), default=None,
                        metavar="{1,2,3,4,5}", help="optional explicit cost band for random scenario generation")
    parser.add_argument("--build-identity", required=True,
                        help="explicit caller-provided simulator build identity")
    parser.add_argument("--data-snapshot-id", default=None,
                        help="optional explicit data snapshot identity override")
    parser.add_argument("--output", required=True, help="write machine-readable results to this JSON file")
    parser.add_argument("--scenario", type=Path, help="explicit supplied Set 19 scenario JSON")
    parser.add_argument("--allow-provisional-numeric", action="store_true")
    args = parser.parse_args(argv)
    if args.ruleset_set == 19 and not args.scenario:
        parser.error("Set 19 evaluation requires --scenario and explicit numeric consent")
    if args.ruleset_set not in (18, 19):
        parser.error("evaluation supports explicit Set 19 or qualified historical Set 18")
    if args.ruleset_set == 18:
        from .native_api import native_package
        if not native_package()._native.build_info()["capabilities"].get("set18"):
            parser.error("the pinned runtime disables Set 18; select a separately qualified legacy lock")

    # Native combat code may print diagnostics directly through std::cout.
    # The CLI's contract is file output, so silence the process stdout before
    # any environment is constructed or stepped.
    _suppress_native_stdout()

    seeds = fixed_seed_suite(args.episodes, args.seed_start)
    if args.ruleset_set == 18:
        environment_factory = _make_environment_factory(
            args.environment, args.ruleset_set, args.ruleset_patch, args.units_per_team, args.champion_cost)
    else:
        scenario = json.loads(args.scenario.read_text()) if args.scenario else None
        if scenario and scenario.get("ruleset") != {"set": args.ruleset_set, "patch": args.ruleset_patch}:
            parser.error("scenario ruleset differs from the requested ruleset")
        from . import CombatScenarioConfig, PositioningEnvironment
        if args.environment != "positioning":
            parser.error("supplied Set 19 evaluation requires --environment positioning")
        config = CombatScenarioConfig()
        config.ruleset_set, config.ruleset_patch = args.ruleset_set, args.ruleset_patch
        class SuppliedPositioning:
            def __init__(self):
                self.env = PositioningEnvironment(config, allow_provisional_numeric=args.allow_provisional_numeric)
            def reset(self, seed):
                return self.env.reset(seed, scenario)
            def __getattr__(self, name):
                return getattr(self.env, name)
        environment_factory = SuppliedPositioning
    ruleset = {"set": args.ruleset_set, "patch": args.ruleset_patch}
    from .native_api import package_root
    data_root = package_root() / "data"
    data_snapshot = discover_data_snapshot(data_root, ruleset)
    if args.data_snapshot_id:
        data_snapshot = {"identity": args.data_snapshot_id, "content_verified": False,
                         "identity_kind": "caller_provided"}
    result = evaluate_policy(
        environment_factory=environment_factory,
        policy_factory=lambda seed: make_policy(args.policy, seed),
        seeds=seeds, environment_name=args.environment,
        build_identity=args.build_identity, data_snapshot=data_snapshot,
        policy_name=args.policy, policy_seed=args.policy_seed)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
