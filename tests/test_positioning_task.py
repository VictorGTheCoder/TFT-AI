"""Controlled-task contracts; the fake below models transport, not TFT combat.

Set TFT_POSITIONING_SELECTION to an admitted selection.json to additionally run
the small native reset/move/swap/replay integration test with the built package.
"""
from copy import deepcopy
import importlib
import json
import os
from pathlib import Path
import random
import sys
import tempfile
import types
import unittest
from unittest.mock import patch


SOURCE = Path(__file__).resolve().parents[1] / "src" / "tft_ai"
PACKAGE = "_positioning_task_contract_tests"
package = types.ModuleType(PACKAGE)
package.__path__ = [str(SOURCE)]
sys.modules[PACKAGE] = package
task_module = importlib.import_module(PACKAGE + ".positioning_task")
experiment = importlib.import_module(PACKAGE + ".positioning_experiment")


def scenario():
    def unit(uid, champion, col, row):
        return {"unitId": uid, "championId": champion, "star": 2,
                "itemIds": ["sword", "bow"] if champion == "alpha" else [],
                "col": col, "row": row, "persistentStacks": 7}
    return {"ruleset": {"set": 19, "patch": "fixture"},
            "metadata": {"combatSeed": 0, "generatorSeed": 51},
            "teams": [{"units": [unit(10, "alpha", 0, 0),
                                    unit(20, "beta", 1, 0), unit(30, "gamma", 2, 0)]},
                      {"units": [unit(40, "enemy", 5, 7)]}],
            "traits": {"opaqueFixedContext": [1, 2, 3]}}


class FakeEnvironment:
    """Tiny legal action transport with swaps; no damage or game mechanics."""
    cells = ((0, 0), (1, 0), (2, 0), (0, 1), (1, 1))

    def __init__(self, config, *, allow_provisional_numeric=False):
        self.allowed_provisional = allow_provisional_numeric
        self.seed_transform = lambda value: value
        self.reject_moves = False
        self.omit_self_moves = False
        self.moves = []

    def reset(self, seed, supplied):
        self.scenario = deepcopy(supplied)
        self.scenario["metadata"]["combatSeed"] = self.seed_transform(seed)
        self.done = False
        return {"seed": seed, "scenario": deepcopy(self.scenario),
                "runtime_identity": {"data": {"fixture": "unchanging"}},
                "observation": self.observe(1)}

    def observe(self, player):
        assert player == 1
        players = []
        for index, team in enumerate(self.scenario["teams"], 1):
            board = [{"championId": u["championId"], "star": u["star"],
                      "itemIds": list(u["itemIds"]), "x": u["col"], "y": u["row"],
                      "health": 100, "mana": 0} for u in team["units"]]
            players.append({"playerId": "player-" + str(index),
                            "publicBoard": board, "privateBench": []})
        refs = [{"unitId": u["unitId"], "championId": u["championId"],
                 "col": u["col"], "row": u["row"], "x": u["col"], "y": u["row"]}
                for u in self.scenario["teams"][0]["units"]]
        return {"schemaId": "tft.observation.combat.v1", "schemaVersion": 1,
                "globalRulesetId": "fixture", "observerPlayerId": "player-1",
                "players": players,
                "positioning": {"schemaId": "tft.observation.positioning.v1",
                                "playerId": "player-1", "units": refs}}

    def legal_actions(self, player):
        assert player == 1
        actions = [[0]]
        for unit in self.scenario["teams"][0]["units"]:
            for col, row in self.cells:
                if self.omit_self_moves and (col, row) == (unit["col"], unit["row"]):
                    continue
                actions.append([5, unit["unitId"], 1, 0, col, row])
        return {"schemaVersion": 2, "error": "None", "entries": [
            {"id": i, "action": action, "legal": True} for i, action in enumerate(actions)]}

    def step_action(self, action):
        assert not self.done
        if action == [0]:
            self.done = True
            return {"action": {"applied": True, "error": "None"}, "done": True,
                    "reward": 1, "combat": {"winningTeam": 1,
                    "seed": self.scenario["metadata"]["combatSeed"], "timeLimitReached": False}}
        if self.reject_moves:
            return {"action": {"applied": False, "error": "FixtureRejection"}, "done": False}
        units = self.scenario["teams"][0]["units"]
        source = next(u for u in units if u["unitId"] == action[1])
        destination = tuple(action[4:])
        occupant = next((u for u in units if (u["col"], u["row"]) == destination), None)
        if occupant is not None:
            occupant["col"], occupant["row"] = source["col"], source["row"]
        source["col"], source["row"] = destination
        self.moves.append(list(action))
        return {"action": {"applied": True, "error": "None"}, "done": False, "combat": None}


class RecordingActor:
    """Choose legal moves until the wrapper ends the episode, or pass at once."""
    def __init__(self, pass_immediately=False):
        self.pass_immediately = pass_immediately
        self.calls = []

    def act(self, observation, mask, remaining, maximum, *, deterministic):
        self.calls.append(deepcopy((observation, mask, remaining, maximum, deterministic)))
        positions = {u["unitId"]: (u["col"], u["row"])
                     for u in observation["positioning"]["units"]}
        actions = [e["action"] for e in mask["entries"] if e["legal"] is True]
        if self.pass_immediately:
            action = [0]
        else:
            action = next(a for a in actions if len(a) == 6 and a[0] == 5
                          and tuple(a[4:]) != positions[a[1]])
        return {"action": action, "log_prob": -0.5, "value": 0.25}


class PositioningTaskTests(unittest.TestCase):
    def setUp(self):
        self.context = patch.multiple(package, create=True,
                                      CombatScenarioConfig=types.SimpleNamespace,
                                      PositioningEnvironment=FakeEnvironment)
        self.context.start()
        self.addCleanup(self.context.stop)
        self.source = scenario()
        self.task = task_module.FixedMatchup(self.source, allow_provisional_numeric=True)
        self.task.reset(101)

    def test_restoration_handles_cycles_without_changing_fixed_inputs(self):
        target = deepcopy(self.task.original_layout)
        for row, cell in zip(target, ((1, 0), (2, 0), (0, 0))):
            row["col"], row["row"] = cell
        before = deepcopy(self.task.env.scenario)
        self.task.place(target)
        self.assertEqual(task_module.layout(self.task.env.observe(1)), target)
        self.assertLessEqual(len(self.task.env.moves), len(target))
        self.assertEqual(self.task.env.scenario["teams"][1], before["teams"][1])
        self.assertEqual(task_module.fixed_hash(self.task.env.scenario), task_module.fixed_hash(before))
        self.assertEqual(self.source, scenario())
        self.assertFalse(self.task.env.done)

    def test_teacher_and_layout_identity_ignore_transport_ids_and_order(self):
        obs, mask = self.task.env.observe(1), self.task.env.legal_actions(1)
        target = deepcopy(task_module.layout(obs))
        target[0].update(col=0, row=1)
        expected = task_module.teacher_action(obs, mask, target)
        changed, changed_mask = deepcopy(obs), deepcopy(mask)
        remap = {10: 907, 20: 104, 30: 203}
        changed["players"].reverse()
        for player in changed["players"]:
            player["publicBoard"].reverse()
            for unit in player["publicBoard"]:
                unit["itemIds"].reverse()
        changed["positioning"]["units"].reverse()
        for ref in changed["positioning"]["units"]:
            ref["unitId"] = remap[ref["unitId"]]
        changed_mask["entries"].reverse()
        for entry in changed_mask["entries"]:
            if entry["action"][0] == 5:
                entry["action"][1] = remap[entry["action"][1]]
        expected[1] = remap[expected[1]]
        self.assertEqual(task_module.teacher_action(changed, changed_mask, target[::-1]), expected)
        self.assertEqual(task_module.layout_hash(task_module.layout(changed)),
                         task_module.layout_hash(task_module.layout(obs)))

    def test_randomization_is_reproducible_unique_and_native_legal(self):
        obs, mask = self.task.env.observe(1), self.task.env.legal_actions(1)
        mask["entries"].append({"id": 9999, "action": [5, 10, 1, 0, 99, 99], "legal": False})
        untouched = deepcopy((obs, mask))
        first = task_module.random_layout(obs, mask, random.Random(78))
        second = task_module.random_layout(obs, mask, random.Random(78))
        self.assertEqual(first, second)
        for seed in range(24):
            target = task_module.random_layout(obs, mask, random.Random(seed))
            cells = {(row["col"], row["row"]) for row in target}
            self.assertEqual(len(cells), len(target))
            self.assertTrue(cells <= set(FakeEnvironment.cells))
            self.task.place(target)
            self.assertEqual(task_module.layout(self.task.env.observe(1)), target)
        self.assertEqual((obs, mask), untouched)

    def test_randomization_can_retain_cells_when_noop_moves_are_absent(self):
        self.task.env.omit_self_moves = True
        obs, mask = self.task.env.observe(1), self.task.env.legal_actions(1)
        seen = set()
        for seed in range(30):
            target = task_module.random_layout(obs, mask, random.Random(seed))
            seen.update((row["col"], row["row"]) for row in target)
        self.assertEqual(seen, set(FakeEnvironment.cells))

    def test_target_errors_are_rejected_before_moving(self):
        valid = deepcopy(self.task.original_layout)
        overlap = deepcopy(valid)
        overlap[1].update(col=overlap[0]["col"], row=overlap[0]["row"])
        with self.assertRaisesRegex(ValueError, "overlap"):
            self.task.place(overlap)
        self.assertEqual(self.task.env.moves, [])
        wrong_roster = deepcopy(valid)
        wrong_roster[0]["signature"][0] = "unobserved"
        with self.assertRaises(ValueError):
            self.task.place(wrong_roster)
        duplicates = valid + [dict(valid[0], col=0, row=1)]
        with self.assertRaises(ValueError):
            self.task.place(duplicates)
        self.assertEqual(self.task.env.moves, [])

    def test_teacher_respects_mask_and_native_rejections(self):
        obs, mask = self.task.env.observe(1), self.task.env.legal_actions(1)
        target = deepcopy(self.task.original_layout)
        target[0].update(col=0, row=1)
        desired = task_module.teacher_action(obs, mask, target)
        for entry in mask["entries"]:
            if entry["action"] == desired:
                entry["legal"] = False
        with self.assertRaisesRegex(ValueError, "native legal"):
            task_module.teacher_action(obs, mask, target)
        self.task.env.reject_moves = True
        with self.assertRaisesRegex(RuntimeError, "rejected"):
            self.task.place(target)

    def test_fixed_input_guard_catches_opponent_and_equipment_changes(self):
        for kind in ("opponent", "equipment", "trait"):
            with self.subTest(kind=kind):
                self.task.reset(102)
                if kind == "opponent":
                    self.task.env.scenario["teams"][1]["units"][0]["col"] += 1
                elif kind == "equipment":
                    self.task.env.scenario["teams"][0]["units"][0]["itemIds"].append("new-item")
                else:
                    self.task.env.scenario["traits"]["opaqueFixedContext"].append(4)
                with self.assertRaisesRegex(RuntimeError, "non-position"):
                    self.task.check_fixed()

    def test_native_seed_collision_and_terminal_identity_are_checked(self):
        self.task.env.seed_transform = lambda seed: 555
        self.task.reset(105)
        with self.assertRaisesRegex(ValueError, "collide"):
            self.task.reset(106)
        self.task.env.seed_transform = lambda seed: seed
        self.task.reset(107)
        record = self.task.finish(107)
        self.assertEqual((record["seed"], record["native_seed"], record["winner"]), (107, 107, 1))
        self.task.reset(108)
        self.task.env.scenario["metadata"]["combatSeed"] += 1
        with self.assertRaisesRegex(RuntimeError, "identity"):
            self.task.finish(108)

    def test_evidence_files_are_not_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "result.json"
            task_module.write_json(path, {"value": 1})
            with self.assertRaises(FileExistsError):
                task_module.write_json(path, {"value": 2})
            self.assertEqual(json.loads(path.read_text()), {"value": 1})

    def test_calibration_rejects_seed_overlap_and_invalid_thresholds_before_writing(self):
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "calibration"
            for options in ({"screening_seeds": 10001}, {"confirmation_seeds": 10001},
                            {"random_evaluation": 0}, {"layouts": True},
                            {"min_target": 1.1}, {"min_gap": -0.1}):
                with self.subTest(options=options):
                    with self.assertRaises(ValueError):
                        task_module.calibrate([], destination, **options)
                    self.assertFalse(destination.exists())

    def test_observation_projection_drops_replay_and_private_debug_context(self):
        raw = self.task.env.observe(1)
        raw["debug_replay"] = self.task.env.scenario
        raw["target_layout"] = self.task.original_layout
        raw["players"][0]["publicBoard"][0]["private_seed"] = 777
        projected = task_module._training_observation(raw)
        self.assertNotIn("debug_replay", projected)
        self.assertNotIn("target_layout", projected)
        self.assertNotIn("private_seed", projected["players"][0]["publicBoard"][0])
        self.assertEqual(task_module.layout(projected), task_module.layout(raw))

    def test_summary_counts_draws_separately_and_retains_finite_uncertainty(self):
        result = task_module.summary([{"winner": 1}, {"winner": 0}, {"winner": 2}])
        self.assertEqual((result["wins"], result["draws"], result["losses"]), (1, 1, 1))
        self.assertEqual(result["win_rate"], 1 / 3)
        perfect = task_module.summary([{"winner": 1}] * 10)
        self.assertLess(perfect["win_rate_wilson95"][0], 1)
        with self.assertRaises(ValueError):
            task_module.summary([])

    def test_initial_layout_splits_are_disjoint_and_reproducible(self):
        inputs = lambda: (self.task.env.observe(1), self.task.env.legal_actions(1))
        excluded = {task_module.layout_hash(self.task.original_layout)}
        counts = {"train": 4, "validation": 3, "test": 4}
        with patch.object(self.task, "policy_inputs", inputs):
            first = experiment.split_layouts(self.task, counts, 21, excluded)
            second = experiment.split_layouts(self.task, counts, 21, excluded)
        self.assertEqual(first, second)
        used = set(excluded)
        for name, entries in first.items():
            hashes = {task_module.layout_hash(value) for value in entries}
            self.assertEqual(len(hashes), counts[name])
            self.assertTrue(used.isdisjoint(hashes))
            used.update(hashes)

    def test_episode_forced_horizon_rewards_last_sampled_move_once(self):
        inputs = lambda: (self.task.env.observe(1), self.task.env.legal_actions(1))
        actor = RecordingActor()
        with patch.object(self.task, "policy_inputs", inputs):
            rows, record = experiment.episode(self.task, self.task.original_layout, 501,
                                             self.task.original_layout, 2, actor,
                                             deterministic=False)
        self.assertEqual(len(rows), 2)
        self.assertEqual([row["terminal"] for row in rows], [False, True])
        self.assertEqual([row["reward"] for row in rows], [0.0, record["reward"]])
        self.assertTrue(all(row["action"] != [0] for row in rows))
        self.assertEqual(record["actions"], [row["action"] for row in rows] + [[0]])
        self.assertEqual(record["actions"].count([0]), 1)
        self.assertEqual(self.task.combat_calls, 1)
        self.assertTrue(record["forced_pass"])
        self.assertEqual(record["moves"], 2)
        self.assertEqual([call[2] for call in actor.calls], [2, 1])
        self.assertEqual([row["old_log_prob"] for row in rows], [-0.5, -0.5])

    def test_policy_pass_is_a_terminal_sample_with_no_extra_forced_pass(self):
        inputs = lambda: (self.task.env.observe(1), self.task.env.legal_actions(1))
        with patch.object(self.task, "policy_inputs", inputs):
            rows, record = experiment.episode(self.task, self.task.original_layout, 502,
                                             self.task.original_layout, 2,
                                             RecordingActor(pass_immediately=True))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["action"], [0])
        self.assertTrue(rows[0]["terminal"])
        self.assertEqual(rows[0]["reward"], record["reward"])
        self.assertEqual(record["actions"], [[0]])
        self.assertFalse(record["forced_pass"])
        self.assertEqual(record["moves"], 0)
        self.assertEqual(self.task.combat_calls, 1)

    def test_evaluation_rejects_repeated_or_misaligned_combat_roots(self):
        starts = [self.task.original_layout] * 2
        for roots in ([501], [501, 501]):
            with self.assertRaisesRegex(ValueError, "unique combat root"):
                experiment.evaluate(self.task, starts, roots, self.task.original_layout, 2)
        self.assertEqual(self.task.combat_calls, 0)


@unittest.skipUnless(os.environ.get("TFT_POSITIONING_SELECTION"), "native selection fixture not supplied")
class NativeFixedMatchupTests(unittest.TestCase):
    def test_shuffled_reset_restores_target_and_replays_with_fixed_opponent(self):
        from tft_ai import positioning_task as native_task
        selected = json.loads(Path(os.environ["TFT_POSITIONING_SELECTION"]).read_text())
        target = selected["target_layout"]
        task = native_task.FixedMatchup(selected["scenario"], allow_provisional_numeric=True)
        task.reset(910001)
        initial, mask = task.policy_inputs()
        shuffled = native_task.random_layout(initial, mask, random.Random(91))
        task.reset(910001, shuffled)
        task.place(target)
        self.assertEqual(native_task.layout_hash(native_task.layout(task.env.observe(1))),
                         native_task.layout_hash(target))
        first = task.finish(910001)
        task.reset(910001, target)
        second = task.finish(910001)
        self.assertEqual(first, second)
        self.assertEqual(native_task.fixed_hash(task.env.scenario), task.fixed)

    def test_native_episode_horizon_and_policy_pass_each_run_exactly_one_combat(self):
        from tft_ai import positioning_experiment as native_experiment
        from tft_ai import positioning_task as native_task
        selected = json.loads(Path(os.environ["TFT_POSITIONING_SELECTION"]).read_text())
        task = native_task.FixedMatchup(selected["scenario"], allow_provisional_numeric=True)
        target = selected["target_layout"]
        for index, pass_now in enumerate((False, True)):
            with self.subTest(pass_immediately=pass_now):
                actor = RecordingActor(pass_immediately=pass_now)
                rows, result = native_experiment.episode(task, target, 910003 + index,
                                                        target, 2, actor, deterministic=False)
                self.assertEqual(sum(row["terminal"] for row in rows), 1)
                self.assertTrue(rows[-1]["terminal"])
                self.assertEqual(rows[-1]["reward"], result["reward"])
                self.assertTrue(all(row["reward"] == 0 for row in rows[:-1]))
                self.assertEqual(result["actions"].count([0]), 1)
                self.assertEqual(result["forced_pass"], not pass_now)
                self.assertEqual(len(rows), 1 if pass_now else 2)
                self.assertEqual(task.combat_calls, index + 1)
                self.assertEqual(result["actions"], [row["action"] for row in rows]
                                 + ([] if pass_now else [[0]]))
                for observation, mask, remaining, maximum, deterministic in actor.calls:
                    self.assertEqual(set(observation), {"schemaId", "schemaVersion", "globalRulesetId",
                                                       "observerPlayerId", "players", "positioning"})
                    self.assertEqual(set(mask), {"schemaVersion", "error", "entries"})
                    self.assertNotIn("target_layout", observation)
                    self.assertNotIn("metadata", observation)
                    self.assertEqual(maximum, 2)
                    self.assertFalse(deterministic)


if __name__ == "__main__":
    unittest.main()
