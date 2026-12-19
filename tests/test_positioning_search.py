#!/usr/bin/env python3
"""Behavioral search tests using a small, instrumented native-interface double."""

from copy import deepcopy
import importlib
from pathlib import Path
import random
import sys
import types
import unittest


REPO_ROOT = Path(__file__).resolve().parents[1]
PACKAGE_NAME = "_tft_search_contract_tests"
package = types.ModuleType(PACKAGE_NAME)
package.__path__ = [str(REPO_ROOT / "src" / "tft_ai")]
sys.modules[PACKAGE_NAME] = package
search = importlib.import_module(PACKAGE_NAME + ".search")


def board():
    return {
        "schemaVersion": 1,
        "ruleset": {"set": 19, "patch": "fixture-only"},
        "metadata": {"generatorSeed": 999, "combatSeed": 0, "note": "preserve"},
        "teams": [
            {"units": [
                {"id": "tank", "champion": "fixture-tank", "star": 2,
                 "items": ["fixture-shield"], "position": {"x": 0, "y": 1}},
                {"id": "carry", "champion": "fixture-carry", "star": 1,
                 "items": [], "position": {"x": 0, "y": 0}},
            ], "augments": ["fixture-augment"]},
            {"units": [
                {"id": "opponent", "champion": "fixture-enemy", "star": 3,
                 "items": ["fixture-item"], "position": {"x": 0, "y": 3}},
            ]},
        ],
    }


class Harness:
    def __init__(self, columns=1, rows=2, winner=None):
        self.columns = columns
        self.rows = rows
        self.winner = winner or (lambda scenario, seed: 2)
        self.reset_seeds = []
        self.combats = []
        self.moves = []
        self.reverse_mask = False
        self.time_limit = False
        self.drift_after_reset = None
        self.reject_moves = False
        self.mutate_on_move = None
        self.derive_seed = lambda seed: seed & 0xFFFFFFFF

    def factory(self):
        return FakeEnvironment(self)


class FakeEnvironment:
    """Only the native interface is doubled; production search has no game rules."""

    def __init__(self, harness):
        self.harness = harness
        self.state = None
        self.done = True

    def reset(self, seed, scenario):
        self.harness.reset_seeds.append(seed)
        # Deliberately retain/mutate the received mapping, testing caller isolation.
        self.state = scenario
        self.root_seed = seed
        self.state["metadata"]["combatSeed"] = self.harness.derive_seed(seed)
        self.done = False
        identity = {"data": {"resources": [{"path": "fixture", "sha256": "unchanged"}]},
                    "config": {"ruleset_set": 19, "ruleset_patch": "fixture-only"}}
        if (self.harness.drift_after_reset is not None and
                len(self.harness.reset_seeds) > self.harness.drift_after_reset):
            identity["data"]["resources"][0]["sha256"] = "changed"
        return {"seed": seed, "scenario": deepcopy(self.state),
                "observation": self.observe(1), "runtime_identity": identity}

    @property
    def scenario(self):
        return deepcopy(self.state)

    def observe(self, player_id):
        assert player_id == 1
        observation = {"schemaId": "tft.observation.combat.v1"}
        if not self.done:
            observation["positioning"] = {
                "schemaId": "tft.observation.positioning.v1",
                "units": [{"unitId": index + 1, "col": unit["position"]["x"],
                           "row": unit["position"]["y"]}
                          for index, unit in enumerate(self.state["teams"][0]["units"])],
            }
        return observation

    def legal_actions(self, player_id):
        assert player_id == 1 and not self.done
        entries = [{"action": [0], "legal": True},
                   {"action": [9], "legal": True},  # Outside positioning; must be ignored.
                   {"action": [5, 1, 1, 0, 99, 99], "legal": False}]
        for unit_id, _ in enumerate(self.state["teams"][0]["units"], 1):
            for column in range(self.harness.columns):
                for row in range(self.harness.rows):
                    entries.append({"action": [5, unit_id, 1, 0, column, row], "legal": True})
        if self.harness.reverse_mask:
            entries.reverse()
        return {"schemaVersion": 2, "error": "None", "entries": entries}

    def step_action(self, action):
        assert not self.done
        legal = [entry["action"] for entry in self.legal_actions(1)["entries"] if entry["legal"]]
        if action not in legal or (action != [0] and self.harness.reject_moves):
            return {"done": False, "action": {"error": "InvalidAction", "applied": False},
                    "combat": None, "reward": None}
        if action == [0]:
            self.done = True
            winner = self.harness.winner(self.state, self.root_seed)
            combat = {"winningTeam": winner, "seed": self.harness.derive_seed(self.root_seed),
                      "timeLimitReached": self.harness.time_limit,
                      "survivors": [{"team": winner}] if winner else []}
            self.harness.combats.append({"root_seed": self.root_seed,
                                         "scenario": deepcopy(self.state),
                                         "combat": deepcopy(combat)})
            return {"done": True, "action": {"error": "None", "applied": True},
                    "combat": combat, "reward": {0: 0.0, 1: 1.0, 2: -1.0}[winner]}
        assert len(action) == 6 and action[0] == 5 and action[2:4] == [1, 0]
        unit_id, column, row = action[1], action[4], action[5]
        units = self.state["teams"][0]["units"]
        mover = units[unit_id - 1]
        original = deepcopy(mover["position"])
        destination = {"x": column, "y": row}
        occupant = next((unit for unit in units if unit["position"] == destination), None)
        if occupant is not None:
            occupant["position"] = original
        mover["position"] = destination
        self.harness.moves.append(list(action))
        if self.harness.mutate_on_move is not None:
            self.harness.mutate_on_move(self.state)
        return {"done": False, "action": {"error": "None", "applied": True},
                "combat": None, "reward": None}


def logical(report):
    result = deepcopy(report)
    result.pop("timing")
    return result


class PositioningSearchTests(unittest.TestCase):
    def test_native_swap_improves_and_replays_without_changing_roster(self):
        original = board()
        before = deepcopy(original)
        harness = Harness(winner=lambda scenario, seed:
                          1 if scenario["teams"][0]["units"][0]["position"]["y"] == 0 else 2)
        result = search.search_positioning(harness.factory, original, [11, 12, 13],
                                           max_candidates=8, proposal_seed=123)
        self.assertEqual(result["baseline"]["score"], 0.0)
        self.assertEqual(result["selected"]["score"], 1.0)
        self.assertEqual(result["budget"]["evaluated_candidates"], 2)
        self.assertEqual(result["budget"]["combat_simulations"], 6)
        self.assertEqual(len(harness.combats), 6)
        self.assertEqual(result["termination_reason"], "maximum_search_score")
        self.assertEqual(result["scenario"]["teams"][1], original["teams"][1])
        self.assertEqual(original, before)
        for previous, final in zip(original["teams"][0]["units"], result["scenario"]["teams"][0]["units"]):
            self.assertEqual({key: value for key, value in previous.items() if key != "position"},
                             {key: value for key, value in final.items() if key != "position"})
        self.assertEqual(result["scenario"]["teams"][0]["augments"], ["fixture-augment"])
        replay = harness.factory()
        replay.reset(11, deepcopy(original))
        for action in result["actions"]:
            replay.step_action(action)
        self.assertEqual(replay.scenario, result["scenario"])
        self.assertEqual(result["actions"][-1], [0])
        self.assertNotIn([0], result["actions"][:-1])

    def test_budget_includes_baseline_and_counts_only_actual_combats(self):
        for limit in [1, 2, 4, 7]:
            with self.subTest(limit=limit):
                harness = Harness(columns=3, rows=2)
                result = search.search_positioning(harness.factory, board(), [101, 103],
                                                   max_candidates=limit, proposal_seed=5)
                self.assertEqual(result["budget"]["evaluated_candidates"], limit)
                self.assertEqual(len(result["candidates"]), limit)
                self.assertEqual(result["budget"]["combat_simulations"], limit * 2)
                self.assertEqual(len(harness.combats), limit * 2)
                self.assertEqual(result["budget"]["native_resets"], len(harness.reset_seeds))
                self.assertEqual(result["budget"]["native_move_actions"], len(harness.moves))
                self.assertEqual(result["actions"], [[0]])
                self.assertEqual(result["selected"]["candidate_index"], 0)
                self.assertGreaterEqual(result["selected"]["score"], result["baseline"]["score"])

    def test_ties_keep_baseline_and_visited_swaps_do_not_repeat_combat(self):
        harness = Harness(winner=lambda scenario, seed: 0)
        result = search.search_positioning(harness.factory, board(), [1, 2], max_candidates=10)
        self.assertEqual(result["selected"]["score"], 0.5)
        self.assertEqual(result["actions"], [[0]])
        self.assertEqual(result["budget"]["evaluated_candidates"], 2)
        self.assertEqual(result["budget"]["repeated_placements"], 1)
        self.assertEqual(result["termination_reason"], "neighborhood_exhausted")
        self.assertEqual(len(harness.combats), 4)

    def test_search_seed_suite_is_paired_and_no_other_seeds_are_used(self):
        harness = Harness(columns=2, rows=2)
        seeds = [0, 3, 0xFFFFFFFFFFFFFFFF]
        result = search.search_positioning(harness.factory, board(), iter(seeds),
                                           max_candidates=4, proposal_seed=29)
        self.assertEqual(set(harness.reset_seeds), set(seeds))
        self.assertEqual([combat["root_seed"] for combat in harness.combats], seeds * 4)
        for candidate in result["candidates"]:
            self.assertEqual([entry["seed"] for entry in candidate["outcomes"]], seeds)
            self.assertEqual([entry["combat"]["seed"] for entry in candidate["outcomes"]],
                             result["effective_combat_seeds"])

    def test_proposals_are_reproducible_and_independent_of_global_rng_and_mask_order(self):
        first = Harness(columns=3, rows=2)
        second = Harness(columns=3, rows=2)
        second.reverse_mask = True
        random.seed(91)
        one = search.search_positioning(first.factory, board(), [7, 8],
                                        max_candidates=5, proposal_seed=281)
        random.seed(8472)
        two = search.search_positioning(second.factory, board(), [7, 8],
                                        max_candidates=5, proposal_seed=281)
        self.assertEqual(logical(one), logical(two))
        self.assertEqual(first.moves, second.moves)

    def test_time_limit_draw_remains_a_draw_with_raw_result_retained(self):
        harness = Harness(winner=lambda scenario, seed: 0)
        harness.time_limit = True
        result = search.search_positioning(harness.factory, board(), [5], max_candidates=1)
        self.assertEqual(result["selected"]["wins"], 0)
        self.assertEqual(result["selected"]["draws"], 1)
        self.assertEqual(result["selected"]["score"], 0.5)
        self.assertTrue(result["selected"]["outcomes"][0]["combat"]["timeLimitReached"])
        self.assertEqual(result["selected"]["outcomes"][0]["reward"], 0.0)

    def test_search_rejects_invalid_configuration_before_native_work(self):
        def forbidden_factory():
            self.fail("invalid search configuration reached native environment construction")
        for seeds in ([], [True], [1.0], [-1], [2 ** 64], [2, 2], None, "123"):
            with self.subTest(seeds=seeds), self.assertRaises(ValueError):
                search.search_positioning(forbidden_factory, board(), seeds)
        for count in (True, 0, -1, 2.0, "2"):
            with self.subTest(count=count), self.assertRaises(ValueError):
                search.search_positioning(forbidden_factory, board(), [1], max_candidates=count)
        for seed in (True, -1, 1.5, 2 ** 64):
            with self.subTest(proposal_seed=seed), self.assertRaises(ValueError):
                search.search_positioning(forbidden_factory, board(), [1], proposal_seed=seed)
        for scenario in ([], None, {"value": float("nan")}):
            with self.subTest(scenario=scenario), self.assertRaises(ValueError):
                search.search_positioning(forbidden_factory, scenario, [1])

    def test_search_rejects_runtime_identity_drift(self):
        harness = Harness()
        harness.drift_after_reset = 1
        with self.assertRaisesRegex(RuntimeError, "runtime identity changed"):
            search.search_positioning(harness.factory, board(), [1, 2])

    def test_search_rejects_derived_seed_collisions(self):
        harness = Harness()
        harness.derive_seed = lambda seed: seed % 2
        with self.assertRaisesRegex(ValueError, "collide"):
            search.search_positioning(harness.factory, board(), [1, 3])

    def test_search_rejects_candidate_dependent_native_seed_changes(self):
        harness = Harness()
        harness.derive_seed = lambda seed: seed + len(harness.moves)
        with self.assertRaisesRegex(RuntimeError, "seed derivation changed"):
            search.search_positioning(harness.factory, board(), [1], max_candidates=2)

    def test_native_rejection_is_a_failure_not_a_silently_scored_candidate(self):
        harness = Harness()
        harness.reject_moves = True
        with self.assertRaisesRegex(RuntimeError, "rejected positioning search action"):
            search.search_positioning(harness.factory, board(), [1], max_candidates=2)

    def test_native_moves_must_preserve_all_non_position_state(self):
        mutations = {
            "source_id": lambda state: state["teams"][0]["units"][0].update(id="changed"),
            "star": lambda state: state["teams"][0]["units"][0].update(star=3),
            "item": lambda state: state["teams"][0]["units"][0]["items"].clear(),
            "opponent_position": lambda state: state["teams"][1]["units"][0]["position"].update(x=2),
            "metadata": lambda state: state["metadata"].update(note="changed"),
        }
        for name, mutate in mutations.items():
            with self.subTest(field=name):
                harness = Harness()
                harness.mutate_on_move = mutate
                with self.assertRaisesRegex(RuntimeError, "changed non-position"):
                    search.search_positioning(harness.factory, board(), [1], max_candidates=2)

    def test_all_win_baseline_returns_without_unnecessary_search(self):
        harness = Harness(winner=lambda scenario, seed: 1)
        result = search.search_positioning(harness.factory, board(), [1, 2], max_candidates=32)
        self.assertEqual(result["actions"], [[0]])
        self.assertEqual(result["budget"]["combat_simulations"], 2)
        self.assertEqual(result["budget"]["proposal_attempts"], 0)
        self.assertEqual(result["termination_reason"], "maximum_search_score")

    def test_no_movable_units_stops_at_neighborhood_boundary(self):
        harness = Harness(columns=1, rows=1)
        scenario = board()
        scenario["teams"][0]["units"] = [scenario["teams"][0]["units"][1]]
        result = search.search_positioning(harness.factory, scenario, [1], max_candidates=4)
        self.assertEqual(result["termination_reason"], "neighborhood_exhausted")
        self.assertEqual(result["budget"]["evaluated_candidates"], 1)
        self.assertEqual(result["budget"]["proposal_attempts"], 0)

    def test_beam_crosses_neutral_plateau_with_two_coordinated_moves(self):
        original = board()
        before = deepcopy(original)

        def winner(scenario, seed):
            positions = [unit["position"] for unit in scenario["teams"][0]["units"]]
            return 1 if positions == [{"x": 1, "y": 1}, {"x": 1, "y": 0}] else 2

        greedy = Harness(columns=2, rows=2, winner=winner)
        beam = Harness(columns=2, rows=2, winner=winner)
        options = dict(max_candidates=12, proposal_seed=7)
        trapped = search.search_positioning(greedy.factory, original, [11, 12], **options)
        result = search.search_positioning(beam.factory, original, [11, 12],
                                           strategy="beam", **options)
        self.assertEqual(trapped["selected"]["score"], 0.0)
        self.assertEqual(trapped["actions"], [[0]])
        self.assertEqual(result["baseline"]["score"], 0.0)
        self.assertEqual(result["selected"]["score"], 1.0)
        self.assertEqual(result["selected"]["depth"], 2)
        self.assertEqual(len(result["actions"]), 3)
        parent = result["candidates"][result["selected"]["parent_index"]]
        self.assertEqual(parent["score"], result["baseline"]["score"])
        self.assertTrue(all(candidate["score"] == 0.0 for candidate in result["candidates"]
                            if candidate["depth"] == 1))
        self.assertEqual(result["actions"][:len(parent["actions"]) - 1], parent["actions"][:-1])
        self.assertEqual(result["termination_reason"], "maximum_search_score")
        replay = beam.factory()
        replay.reset(11, deepcopy(original))
        for action in result["actions"]:
            terminal = replay.step_action(action)
        self.assertEqual(replay.scenario, result["scenario"])
        self.assertEqual(terminal["combat"]["winningTeam"], 1)
        self.assertEqual(original, before)

    def test_beam_budget_includes_baseline_and_ties_do_not_replace_it(self):
        seeds = [101, 103]
        for limit in (1, 2, 5, 9, 20):
            with self.subTest(limit=limit):
                harness = Harness(columns=4, rows=2)
                result = search.search_positioning(
                    harness.factory, board(), seeds, strategy="beam", max_candidates=limit,
                    proposal_seed=5, beam_width=3, beam_branching=2)
                self.assertEqual(result["budget"]["evaluated_candidates"], limit)
                self.assertEqual(result["budget"]["max_combat_simulations"], limit * len(seeds))
                self.assertEqual(result["budget"]["combat_simulations"], limit * len(seeds))
                self.assertEqual(len(harness.combats), limit * len(seeds))
                self.assertEqual(result["budget"]["native_resets"], len(harness.reset_seeds))
                self.assertEqual(result["budget"]["native_move_actions"], len(harness.moves))
                self.assertEqual(result["actions"], [[0]])
                self.assertEqual(result["selected"]["candidate_index"], 0)
                placements = [tuple((unit["position"]["x"], unit["position"]["y"])
                                    for unit in combat["scenario"]["teams"][0]["units"])
                              for combat in harness.combats[::len(seeds)]]
                self.assertEqual(len(set(placements)), limit)
                for candidate in result["candidates"]:
                    self.assertEqual([outcome["seed"] for outcome in candidate["outcomes"]], seeds)
                    self.assertEqual(candidate["depth"], len(candidate["actions"]) - 1)
                if limit >= 5:
                    self.assertGreaterEqual(result["beam"]["max_depth"], 2)

    def test_beam_spreads_tight_second_layer_budget_across_parents(self):
        harness = Harness(columns=4, rows=2)
        result = search.search_positioning(
            harness.factory, board(), [3], strategy="beam", max_candidates=7,
            proposal_seed=5, beam_width=3, beam_branching=3)
        depth_two = [candidate for candidate in result["candidates"] if candidate["depth"] == 2]
        self.assertEqual([candidate["parent_index"] for candidate in depth_two], [1, 2, 3])
        self.assertEqual(result["termination_reason"], "budget_exhausted")

    def test_beam_deduplicates_swaps_and_reports_frontier_exhaustion(self):
        harness = Harness(winner=lambda scenario, seed: 0)
        result = search.search_positioning(harness.factory, board(), [1, 2], strategy="beam",
                                           max_candidates=10)
        self.assertEqual(result["budget"]["evaluated_candidates"], 2)
        self.assertEqual(result["budget"]["combat_simulations"], 4)
        self.assertGreater(result["budget"]["repeated_placements"], 0)
        self.assertEqual(result["actions"], [[0]])
        self.assertEqual(result["termination_reason"], "frontier_exhausted")

    def test_beam_is_reproducible_and_search_seeds_remain_paired_at_depth(self):
        first = Harness(columns=3, rows=2)
        second = Harness(columns=3, rows=2)
        second.reverse_mask = True
        seeds = [0, 3, 0xFFFFFFFFFFFFFFFF]
        options = dict(strategy="beam", max_candidates=16, proposal_seed=281,
                       beam_width=3, beam_branching=2)
        random.seed(91)
        one = search.search_positioning(first.factory, board(), seeds, **options)
        random.seed(8472)
        two = search.search_positioning(second.factory, board(), seeds, **options)
        self.assertEqual(logical(one), logical(two))
        self.assertEqual(first.moves, second.moves)
        self.assertEqual(set(first.reset_seeds), set(seeds))
        self.assertEqual([combat["root_seed"] for combat in first.combats],
                         seeds * one["budget"]["evaluated_candidates"])
        self.assertGreater(one["beam"]["max_depth"], 1)
        for candidate in one["candidates"]:
            self.assertEqual([outcome["combat"]["seed"] for outcome in candidate["outcomes"]],
                             one["effective_combat_seeds"])

    def test_beam_options_reject_invalid_values_before_native_work(self):
        def forbidden_factory():
            self.fail("invalid search options reached native environment construction")
        for strategy in (True, None, [], "", "exhaustive"):
            with self.subTest(strategy=strategy), self.assertRaises(ValueError):
                search.search_positioning(forbidden_factory, board(), [1], strategy=strategy)
        for key in ("beam_width", "beam_branching"):
            for value in (True, 0, -1, 2.0, "2", None):
                with self.subTest(option=key, value=value), self.assertRaises(ValueError):
                    search.search_positioning(forbidden_factory, board(), [1],
                                               strategy="beam", **{key: value})

    def test_beam_stops_without_expansion_for_maximum_score_or_no_moves(self):
        harness = Harness(winner=lambda scenario, seed: 1)
        result = search.search_positioning(harness.factory, board(), [1, 2], strategy="beam")
        self.assertEqual(result["budget"]["combat_simulations"], 2)
        self.assertEqual(result["budget"]["proposal_attempts"], 0)
        self.assertEqual(result["termination_reason"], "maximum_search_score")
        harness = Harness(columns=1, rows=1)
        scenario = board()
        scenario["teams"][0]["units"] = [scenario["teams"][0]["units"][1]]
        result = search.search_positioning(harness.factory, scenario, [1], strategy="beam")
        self.assertEqual(result["budget"]["evaluated_candidates"], 1)
        self.assertEqual(result["budget"]["proposal_attempts"], 0)
        self.assertEqual(result["termination_reason"], "frontier_exhausted")


if __name__ == "__main__":
    unittest.main(verbosity=2)
