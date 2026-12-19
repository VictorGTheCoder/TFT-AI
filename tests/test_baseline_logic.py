#!/usr/bin/env python3
"""Behavior tests for observation-only baseline policies and evaluation."""

import importlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import types


REPO_ROOT = Path(__file__).resolve().parents[1]
PACKAGE_DIR = REPO_ROOT / "src" / "tft_ai"


def load_package_modules():
    # Load pure Python modules without requiring the optional native extension.
    package = types.ModuleType("_tft_baseline_contract_tests")
    package.__path__ = [str(PACKAGE_DIR)]
    sys.modules["_tft_baseline_contract_tests"] = package
    return (importlib.import_module("_tft_baseline_contract_tests.policies"),
            importlib.import_module("_tft_baseline_contract_tests.evaluation"))


def entry(action, legal=True):
    return {"action": action, "legal": legal}


def mask(*entries):
    return {"schemaVersion": 2, "entries": list(entries)}


def test_random_policy_uses_only_canonical_legal_actions_and_replays():
    policies, _ = load_package_modules()
    actions = mask(entry([0]), entry([5, 7, 1, 0, 2, 0]),
                   entry([5, 7, 1, 0, 2, 1], legal=False))
    first = policies.RandomLegalPolicy(seed=90210)
    second = policies.RandomLegalPolicy(seed=90210)
    first_trace = [first.select_action({}, actions) for _ in range(20)]
    second_trace = [second.select_action({}, actions) for _ in range(20)]
    assert first_trace == second_trace
    allowed = [item["action"] for item in actions["entries"] if item["legal"]]
    assert all(action in allowed for action in first_trace)


def test_noop_policy_passes_when_native_mask_allows_it():
    policies, _ = load_package_modules()
    policy = policies.NoOpPolicy()
    assert policy.select_action({}, mask(entry([0]), entry([5, 1, 1, 0, 1, 0]))) == [0]
    assert policy.select_action({}, mask(entry([5, 1, 1, 0, 1, 0]))) == [5, 1, 1, 0, 1, 0]


def test_frontline_policy_uses_observation_and_moves_only_forward():
    policies, _ = load_package_modules()
    policy = policies.FrontlinePolicy()
    observation = {"positioning": {"schemaId": "tft.observation.positioning.v1",
                                   "units": [{"unitId": 4, "col": 1, "row": 2}]}}
    actions = mask(entry([0]), entry([5, 4, 1, 0, 3, 1]),
                   entry([5, 4, 1, 0, 3, 0], legal=False))
    assert policy.select_action(observation, actions) == [5, 4, 1, 0, 3, 1]
    front_observation = {"positioning": {"units": [{"unitId": 4, "col": 3, "row": 0}]}}
    assert policy.select_action(front_observation, actions) == [0]


def test_evaluator_records_logical_results_separately_from_timing():
    policies, evaluation = load_package_modules()

    class FakeEnvironment:
        def __init__(self):
            self.hidden_future = "must not be passed to policy"
            self.actions = []
            self.done = False

        def reset(self, seed):
            self.seed = seed
            return {"scenario": {"ruleset": {"set": 18, "patch": "18.3b"}},
                    "observation": {"schemaId": "tft.observation.combat.v1"}}

        def observe(self, player_id):
            assert player_id == 1
            return {"schemaId": "tft.observation.combat.v1"}

        def legal_actions(self, player_id):
            assert player_id == 1
            return mask(entry([0]))

        def step_action(self, action):
            self.actions.append(action)
            self.done = True
            return {"action": {"error": "None", "applied": True}, "done": True,
                    "combat": {"winningTeam": 1, "survivors": [{"team": 1}, {"team": 2}]}}

    def run(seeds=(101, 102)):
        return evaluation.evaluate_policy(
            environment_factory=FakeEnvironment,
            policy_factory=lambda seed: policies.NoOpPolicy(),
            seeds=seeds, environment_name="positioning",
            build_identity="test-build", data_snapshot={"identity": "fixture", "verified": False})

    first, second = run(), run()
    assert first["suite"]["id"] == second["suite"]["id"]
    assert first["suite"]["id"].startswith("tft.baseline-seeds.custom.v1.sha256:")
    assert run((102, 103))["suite"]["id"] != first["suite"]["id"]
    assert run((102, 101))["suite"]["id"] != first["suite"]["id"]
    assert run(evaluation.fixed_seed_suite(2))["suite"]["id"] == evaluation.SEED_SUITE_ID
    assert first["episodes"] == second["episodes"]
    assert first["metrics"]["wins"] == 2
    assert first["metrics"]["invalid_action_count"] == 0
    assert first["metadata"]["ruleset"] == {"set": 18, "patch": "18.3b"}
    assert first["metadata"]["observation_schema"] == "tft.observation.combat.v1"
    assert first["metadata"]["action_schema"] == "tft.game_action.v2"
    assert "steps_per_second" not in first["metrics"]
    assert "action_steps_per_second" in first["timing"]
    invalid = evaluation.evaluate_policy(
        environment_factory=FakeEnvironment,
        policy_factory=lambda seed: type("InvalidPolicy", (), {
            "select_action": lambda self, observation, legal_actions: [9]
        })(),
        seeds=[103], environment_name="positioning", build_identity="test-build",
        data_snapshot={"identity": "fixture", "verified": False})
    assert invalid["metrics"]["invalid_action_count"] == 1


def test_versioned_seed_suite_is_explicit_and_boundary_checked():
    _, evaluation = load_package_modules()
    assert evaluation.fixed_seed_suite(3) == [0x29700000, 0x29700001, 0x29700002]
    smoke_seeds = evaluation.fixed_seed_suite(2000)
    assert len(smoke_seeds) == 2000
    assert smoke_seeds[0] == 0x29700000 and smoke_seeds[-1] == 0x297007CF
    # Exercise the compatibility metadata contract without loading production data.
    with TemporaryDirectory() as temporary:
        data_root = Path(temporary)
        manifest_path = data_root / "set18_live_18_3b_manifest.json"
        manifest = {"snapshot": {"snapshotSha256": "a" * 64}}
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        snapshot = evaluation.discover_data_snapshot(
            data_root, {"set": 18, "patch": "18.3b"})
        assert snapshot["identity"] == manifest["snapshot"]["snapshotSha256"]
        assert snapshot["manifest"] == manifest_path.name
        assert snapshot["identity_kind"] == "manifest_declared"
        assert snapshot["content_verified"] is False
    try:
        evaluation.fixed_seed_suite(2, 0xFFFFFFFFFFFFFFFF)
    except ValueError:
        pass
    else:
        raise AssertionError("seed suites must reject unsigned 64-bit overflow")


def main():
    test_random_policy_uses_only_canonical_legal_actions_and_replays()
    test_noop_policy_passes_when_native_mask_allows_it()
    test_frontline_policy_uses_observation_and_moves_only_forward()
    test_evaluator_records_logical_results_separately_from_timing()
    test_versioned_seed_suite_is_explicit_and_boundary_checked()


if __name__ == "__main__":
    main()
