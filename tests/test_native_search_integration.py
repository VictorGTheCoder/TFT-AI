"""Real native AI search contracts moved intact from simulator PR #1020's base.

Run by tools/native_smoke.py against the installed, verified runtime.
"""
from copy import deepcopy
import unittest
import json
from pathlib import Path
import subprocess
import sys
import tempfile


def environment():
    from tft_ai import CombatScenarioConfig, PositioningEnvironment
    config = CombatScenarioConfig()
    config.ruleset_set, config.ruleset_patch = 19, "provisional-combat-v1"
    return PositioningEnvironment(config, allow_provisional_numeric=True)


class NativeSearchIntegrationTests(unittest.TestCase):
    def setUp(self):
        from tft_ai._synthetic_scenarios import fresh_pilot_scenario
        from tft_ai.native_api import package_root
        self.board = fresh_pilot_scenario(package_root())

    def test_native_search_and_held_out_benchmark_replay(self):
        from tft_ai.positioning_benchmark import benchmark_positioning

        original = deepcopy(self.board)
        search_roots = [18001, 18002]
        evaluation_roots = [18101, 18102]
        options = {
            "build_identity": "native-positioning-integration-test",
            "max_candidates": 3, "proposal_seed": 42, "random_moves": 1,
        }
        first = benchmark_positioning(
            environment, {"pilot": self.board}, search_roots, evaluation_roots, **options)
        second = benchmark_positioning(
            environment, {"pilot": self.board}, search_roots, evaluation_roots, **options)
        self.assertEqual(self.board, original)
        first_logical, second_logical = deepcopy(first), deepcopy(second)
        first_logical.pop("timing")
        second_logical.pop("timing")
        self.assertEqual(first_logical, second_logical,
                         "real native search decisions and held-out outcomes must replay")

        self.assertEqual(len(first["cases"]), 1)
        case = first["cases"][0]
        searched = case["search"]
        self.assertLessEqual(searched["budget"]["evaluated_candidates"], 3)
        self.assertEqual(searched["budget"]["combat_simulations"],
                         len(searched["candidates"]) * len(search_roots))
        self.assertGreaterEqual(searched["selected"]["score"], searched["baseline"]["score"])
        for candidate in searched["candidates"]:
            self.assertEqual([row["seed"] for row in candidate["outcomes"]], search_roots)
        for strategy in ("original", "random", "search"):
            self.assertEqual(first["metrics"][strategy]["combats"], 2)
            outcomes = case["evaluation"][strategy]["outcomes"]
            self.assertEqual([row["seed"] for row in outcomes], evaluation_roots)
            self.assertTrue(all(row["done"] for row in outcomes))
        self.assertFalse(set(case["search_combat_seeds"].values()) &
                         set(case["evaluation_combat_seeds"].values()))

        plan = case["plans"]["search"]
        self.assertEqual(plan["actions"][-1], [0])
        self.assertNotIn([0], plan["actions"][:-1])
        replay = environment()
        replay.reset(evaluation_roots[0], case["initial_scenario"])
        for action in plan["actions"][:-1]:
            legal = [entry["action"] for entry in replay.legal_actions()["entries"]
                     if entry["legal"]]
            self.assertIn(action, legal)
            self.assertFalse(replay.step_action(action)["done"])
        actual, expected = replay.scenario, deepcopy(plan["scenario"])
        actual["metadata"].pop("combatSeed")
        expected["metadata"].pop("combatSeed")
        self.assertEqual(actual, expected)
        self.assertEqual(actual["teams"][1], case["initial_scenario"]["teams"][1])
        terminal = replay.step_action([0])
        self.assertEqual(terminal["combat"], case["evaluation"]["search"]["outcomes"][0]["combat"])

    def test_native_beam_and_greedy_comparison_replays_coordinated_candidates(self):
        from tft_ai.positioning_benchmark import benchmark_positioning

        original = deepcopy(self.board)
        search_roots, heldout_roots = [101, 102, 103, 104], [19101]
        report = benchmark_positioning(
            environment, {"pilot": self.board}, search_roots, heldout_roots,
            build_identity="native-positioning-comparison-test", max_candidates=3,
            proposal_seed=42, random_moves=1, compare_search=True,
            beam_width=1, beam_branching=1)
        self.assertEqual(self.board, original)
        case = report["cases"][0]
        self.assertEqual(set(case["plans"]), {"original", "random", "greedy", "beam"})
        self.assertEqual(case["proposal_seeds"]["greedy"], case["proposal_seeds"]["beam"])
        self.assertEqual(set(case["searches"]), {"greedy", "beam"})
        for searched in case["searches"].values():
            self.assertLessEqual(searched["budget"]["evaluated_candidates"], 3)
            self.assertEqual(searched["budget"]["combat_simulations"],
                             len(searched["candidates"]) * len(search_roots))
            self.assertGreaterEqual(searched["selected"]["score"], searched["baseline"]["score"])
            for candidate in searched["candidates"]:
                self.assertEqual([row["seed"] for row in candidate["outcomes"]], search_roots)
        beam = case["searches"]["beam"]
        # The pinned mirrored fixture stays below all-win on these search roots,
        # so this native regression exercises a second beam layer before stopping.
        self.assertGreaterEqual(beam["beam"]["max_depth"], 2)
        coordinated = next(candidate for candidate in beam["candidates"]
                           if len(candidate["actions"][:-1]) >= 2)
        replay = environment()
        replay.reset(search_roots[0], case["initial_scenario"])
        for action in coordinated["actions"][:-1]:
            self.assertIn(action, [entry["action"] for entry in replay.legal_actions()["entries"]
                                   if entry["legal"]])
            self.assertFalse(replay.step_action(action)["done"])
        self.assertEqual(replay.scenario["teams"][1], case["initial_scenario"]["teams"][1])
        self.assertEqual(replay.step_action([0])["combat"], coordinated["outcomes"][0]["combat"])
        for strategy in ("original", "random", "greedy", "beam"):
            self.assertEqual(report["metrics"][strategy]["combats"], len(heldout_roots))
            self.assertEqual([row["seed"] for row in case["evaluation"][strategy]["outcomes"]],
                             heldout_roots)
        comparison = report["paired_comparisons"]["beam_vs_greedy"]
        self.assertEqual(comparison["paired_combats"], len(heldout_roots))
        self.assertEqual(comparison["mean_score_delta"],
                         report["metrics"]["beam"]["score"] - report["metrics"]["greedy"]["score"])
        self.assertFalse(set(case["search_combat_seeds"].values()) &
                         set(case["evaluation_combat_seeds"].values()))

    def test_set19_evaluation_cli_runs_the_supplied_board(self):
        with tempfile.TemporaryDirectory(prefix="tft-ai-evaluation-") as temporary:
            directory = Path(temporary)
            scenario = directory / "scenario.json"
            output = directory / "report.json"
            scenario.write_text(json.dumps(self.board))
            result = subprocess.run(
                [sys.executable, "-I", "-m", "tft_ai.evaluation", "--scenario", str(scenario),
                 "--allow-provisional-numeric", "--policy", "noop", "--episodes", "1",
                 "--build-identity", "locked-native-smoke", "--output", str(output)],
                cwd=directory, text=True, capture_output=True, timeout=90, check=True)
            self.assertEqual(result.stdout, "")
            report = json.loads(output.read_text())
            self.assertEqual(report["metadata"]["ruleset"], self.board["ruleset"])
            self.assertEqual(report["metadata"]["data_snapshot"]["identity_kind"], "manifest_content_hash")
            self.assertEqual(report["metrics"]["episodes"], 1)
            self.assertEqual(report["metrics"]["invalid_action_count"], 0)
