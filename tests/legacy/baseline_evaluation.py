#!/usr/bin/env python3
"""Native integration smoke tests for reproducible baseline evaluation."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from tft_ai import (CombatScenarioConfig, EnvironmentCore,
                           PositioningEnvironment, PositioningRewardMode)
from tft_ai.evaluation import evaluate_policy
from tft_ai.policies import FrontlinePolicy, RandomLegalPolicy


def config():
    value = CombatScenarioConfig()
    value.ruleset_set = 18
    value.ruleset_patch = "18.3b"
    value.units_per_team = 1
    value.champion_cost = 1  # Evaluate policy plumbing with the executable Set 18 one-cost cohort.
    return value


def test_random_legal_replays_in_each_native_environment():
    for name, factory in (
        ("combat", lambda: EnvironmentCore(config())),
        ("positioning", lambda: PositioningEnvironment(config(), PositioningRewardMode.WIN_LOSS)),
    ):
        def run():
            return evaluate_policy(
                environment_factory=factory,
                policy_factory=lambda seed: RandomLegalPolicy(seed),
                seeds=[0x29700001, 0x29700002], environment_name=name,
                build_identity="native-integration-test",
                data_snapshot={"identity": "Set18 current content", "content_verified": False},
                policy_name="random_legal", policy_seed=811)

        first, replay = run(), run()
        assert first["episodes"] == replay["episodes"]
        assert first["metrics"]["invalid_action_count"] == 0
        assert first["metrics"]["episodes"] == 2
        assert first["metadata"]["ruleset"] == {"set": 18, "patch": "18.3b"}
        assert first["metadata"]["action_schema"] == "tft.game_action.v2"
        assert first["metadata"]["observation_schema"] == "tft.observation.combat.v1"


def test_frontline_policy_completes_a_native_positioning_episode():
    result = evaluate_policy(
        environment_factory=lambda: PositioningEnvironment(config(), PositioningRewardMode.WIN_LOSS),
        policy_factory=lambda _seed: FrontlinePolicy(), seeds=[0x29700011],
        environment_name="positioning", build_identity="native-integration-test",
        data_snapshot={"identity": "Set18 current content", "content_verified": False},
        policy_name="frontline")
    episode = result["episodes"][0]
    assert episode["actions"][-1] == [0]
    assert result["metrics"]["invalid_action_count"] == 0
    assert episode["result"]["winning_team"] in (0, 1, 2)


def test_frontline_avoids_occupied_swaps_and_finishes_multi_unit_positioning():
    config_value = config()
    config_value.units_per_team = 2
    environment = PositioningEnvironment(config_value, PositioningRewardMode.WIN_LOSS)
    initial = environment.reset(817)
    scenario = initial["scenario"]
    # Keep this policy/legality regression independent of unimplemented
    # Set 18 trait synergies in randomly selected two-unit rosters.
    scenario["teams"][0]["units"][0]["champion"] = "DA_18_Camille"
    scenario["teams"][0]["units"][1]["champion"] = "DA_18_Leona"
    scenario["teams"][1]["units"][0]["champion"] = "DA_18_Varus"
    scenario["teams"][1]["units"][1]["champion"] = "DA_18_Kobuko"
    # The replaced roster no longer owns the generated Blackthorn selection.
    for team in scenario["teams"]:
        team.pop("traitSelections", None)
    scenario["teams"][0]["units"][0]["position"] = {"x": 2, "y": 1}
    scenario["teams"][0]["units"][1]["position"] = {"x": 3, "y": 3}
    environment.reset(817, scenario)
    policy = FrontlinePolicy()
    actions = []
    for _ in range(16):
        observation = environment.observe(1)
        mask = environment.legal_actions(1)
        action = policy.select_action(observation, mask)
        legal_actions = [entry["action"] for entry in mask["entries"] if entry["legal"]]
        assert action in legal_actions
        actions.append(action)
        if action[0] == 5:
            occupied = {
                (unit["col"], unit["row"]): unit["unitId"]
                for unit in observation["positioning"]["units"]
            }
            destination = (action[4], action[5])
            assert destination not in occupied or occupied[destination] == action[1], \
                "frontline policy must not swap with another owned unit"
        result = environment.step_action(action)
        assert result["action"]["applied"] is True
        if result["done"]:
            break
    assert actions[-1] == [0], "frontline policy must terminate within the bounded multi-unit episode"
    assert environment.done is True


def test_cli_writes_machine_output_to_file():
    with tempfile.TemporaryDirectory() as directory:
        output = Path(directory) / "report.json"
        env = {**os.environ, "TFT_DATA_DIR": os.environ["TFT_DATA_DIR"]}
        result = subprocess.run(
            [sys.executable, "-m", "tft_ai.evaluation",
             "--environment", "positioning", "--policy", "noop", "--episodes", "1",
             "--ruleset-set", "18", "--ruleset-patch", "18.3b", "--units-per-team", "1",
             "--champion-cost", "1",
             "--build-identity", "test-build", "--output", str(output)],
            check=True, capture_output=True, text=True, env=env)
        assert result.stdout == ""
        report = json.loads(output.read_text(encoding="utf-8"))
        assert report["schemaId"] == "tft.baseline-evaluation.v1"
        assert report["suite"]["id"] == "tft.baseline-seeds.v1"
        assert report["metadata"]["build_identity"] == "test-build"
        assert report["metrics"]["invalid_action_count"] == 0
        assert "action_steps_per_second" in report["timing"]


def main():
    test_random_legal_replays_in_each_native_environment()
    test_frontline_policy_completes_a_native_positioning_episode()
    test_frontline_avoids_occupied_swaps_and_finishes_multi_unit_positioning()
    test_cli_writes_machine_output_to_file()


if __name__ == "__main__":
    main()
