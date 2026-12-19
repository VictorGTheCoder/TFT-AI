#!/usr/bin/env python3
"""Behavior contracts for held-out positioning benchmarks; no native build needed."""

from copy import deepcopy
import importlib
import hashlib
import io
import os
import json
from pathlib import Path
import sys
import subprocess
import tempfile
import types
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = types.ModuleType("_tft_benchmark_contract_tests")
PACKAGE.__path__ = [str(ROOT / "src" / "tft_ai")]
sys.modules["_tft_benchmark_contract_tests"] = PACKAGE
benchmark = importlib.import_module("_tft_benchmark_contract_tests.positioning_benchmark")


def board():
    return {
        "schemaVersion": 1,
        "ruleset": {"set": 19, "patch": "provisional-combat-v1"},
        "metadata": {"combatSeed": 0, "generatorSeed": 12},
        "teams": [
            {"units": [{"id": "owned", "champion": "set19:test", "star": 2,
                        "items": ["kept"], "position": {"x": 0, "y": 3}}]},
            {"units": [{"id": "opponent", "champion": "set19:other", "star": 1,
                        "items": [], "position": {"x": 2, "y": 4}}]},
        ],
    }


class FakeEnvironment:
    """Three legal cells; only the rightmost wins, the middle draws at timeout."""

    def __init__(self, events, *, data_drift=False, mutate_heldout=False,
                 seed_bias=False, invalid_mask=False):
        self.events = events
        self.data_drift = data_drift
        self.mutate_heldout = mutate_heldout
        self.seed_bias = seed_bias
        self.invalid_mask = invalid_mask
        self.done = True

    def reset(self, seed, scenario):
        self.seed = seed
        self.done = False
        self.scenario = deepcopy(scenario)
        self.scenario["metadata"]["combatSeed"] = seed % (1 << 32)
        if self.mutate_heldout and seed >= 100:
            self.scenario["teams"][1]["units"][0]["champion"] = "set19:changed"
        self.events.append(("reset", seed))
        runtime = {
            "data": {"snapshot_sha256": "changed" if self.data_drift and seed >= 100 else "fixture",
                     "resources": [{"path": "fixture.json", "sha256": "measured-test-hash"}]},
            "config": {"ruleset_set": 19, "ruleset_patch": "provisional-combat-v1"},
            "reward_policy_version": "native:win_loss",
        }
        return {"seed": seed, "scenario": deepcopy(self.scenario),
                "observation": self.observe(1), "runtime_identity": runtime}

    def observe(self, player):
        assert player == 1
        position = self.scenario["teams"][0]["units"][0]["position"]
        return {"schemaId": "tft.observation.combat.v1",
                "positioning": {"schemaId": "tft.observation.positioning.v1",
                                "units": [{"unitId": 1, "col": position["x"], "row": 3 - position["y"]}]}}

    def legal_actions(self, player):
        assert player == 1
        actions = [[0]] + [[5, 1, 1, 0, col, 0] for col in range(3)]
        return {"schemaVersion": 1 if self.invalid_mask else 2, "error": "None",
                "entries": [{"action": action, "legal": True} for action in actions] +
                           [{"action": [5, 1, 1, 0, 9, 0], "legal": False}]}

    def step_action(self, action):
        assert not self.done
        assert action in [[0]] + [[5, 1, 1, 0, col, 0] for col in range(3)]
        if action != [0]:
            self.scenario["teams"][0]["units"][0]["position"] = {"x": action[4], "y": 3 - action[5]}
            self.events.append(("move", self.seed, list(action)))
            return {"action": {"error": "None", "applied": True}, "done": False, "combat": None}
        position = self.scenario["teams"][0]["units"][0]["position"]["x"]
        winner = {0: 2, 1: 0, 2: 1}[position]
        effective_seed = self.seed % (1 << 32)
        if self.seed_bias and self.seed >= 100:
            effective_seed += position
        self.done = True
        self.events.append(("combat", self.seed, position))
        return {"action": {"error": "None", "applied": True}, "done": True,
                "reward": {0: 0.0, 1: 1.0, 2: -1.0}[winner], "reward_mode": "win_loss",
                "combat": {"winningTeam": winner, "seed": effective_seed,
                           "timeLimitReached": winner == 0,
                           "survivors": [{"team": winner}] if winner else [],
                           "nativeDiagnostic": "retained"}}


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.events = []

    def run_benchmark(self, *, factory=None, **overrides):
        values = dict(environment_factory=factory or (lambda: FakeEnvironment(self.events)),
                      scenarios={"board-a": board()}, search_seeds=[1, 2],
                      evaluation_seeds=[101, 102], build_identity="declared-test-build",
                      max_candidates=3, proposal_seed=41, random_moves=2)
        values.update(overrides)
        with mock.patch.object(benchmark, "_implementation_identity", return_value={
                "native_extension_sha256": "test-double", "coverage": "unit-test fake"}):
            return benchmark.benchmark_positioning(**values)

    def test_all_decisions_are_frozen_before_held_out_combat(self):
        actual_search = benchmark.search_positioning

        def spy(factory, scenario, seeds, **kwargs):
            self.events.append(("search", tuple(seeds)))
            self.assertEqual(seeds, [1, 2])
            return actual_search(factory, scenario, seeds, **kwargs)

        inputs = {"board-a": board(), "board-b": board()}
        unchanged = deepcopy(inputs)
        with mock.patch.object(benchmark, "search_positioning", side_effect=spy):
            report = self.run_benchmark(scenarios=inputs)
        last_search = max(index for index, event in enumerate(self.events) if event[0] == "search")
        first_heldout = min(index for index, event in enumerate(self.events)
                           if event[0] == "combat" and event[1] in (101, 102))
        self.assertLess(last_search, first_heldout)
        self.assertEqual(inputs, unchanged)
        for case in report["cases"]:
            for strategy in ("original", "random", "search"):
                outcomes = case["evaluation"][strategy]["outcomes"]
                self.assertEqual([row["seed"] for row in outcomes], [101, 102])
                self.assertEqual([row["combat"]["seed"] for row in outcomes], [101, 102])
                self.assertTrue(all(row["combat"]["nativeDiagnostic"] == "retained" for row in outcomes))
            self.assertEqual(case["evaluation"]["original"]["metrics"]["score"], 0.0)
            self.assertEqual(case["evaluation"]["search"]["metrics"]["score"], 1.0)

    def test_logical_report_and_seeded_random_plan_replay_exactly(self):
        first = self.run_benchmark()
        second = self.run_benchmark()
        self.assertIn("timing", first)
        first.pop("timing")
        second.pop("timing")
        self.assertEqual(first, second)
        actions = first["cases"][0]["plans"]["random"]["actions"]
        self.assertEqual(actions[-1], [0])
        self.assertEqual(len(actions), 3)
        self.assertTrue(all(action == [0] or action[4] in (0, 1, 2) for action in actions))
        self.assertNotEqual(first["cases"][0]["proposal_seeds"]["random"],
                            first["cases"][0]["proposal_seeds"]["search"])

    def test_comparison_freezes_both_searches_for_every_case_before_evaluation(self):
        actual_search = benchmark.search_positioning
        calls = []

        def spy(factory, scenario, seeds, **kwargs):
            result = actual_search(factory, scenario, seeds, **kwargs)
            calls.append((tuple(seeds), dict(kwargs)))
            self.events.append(("search_frozen", kwargs["strategy"]))
            return result

        inputs = {"board-b": board(), "board-a": board()}
        unchanged = deepcopy(inputs)
        with mock.patch.object(benchmark, "search_positioning", side_effect=spy):
            report = self.run_benchmark(scenarios=inputs, compare_search=True,
                                        beam_width=2, beam_branching=2)
        last_frozen = max(index for index, event in enumerate(self.events) if event[0] == "search_frozen")
        first_heldout = min(index for index, event in enumerate(self.events)
                           if event[0] == "combat" and event[1] in (101, 102))
        self.assertLess(last_frozen, first_heldout)
        self.assertEqual([options["strategy"] for _, options in calls], ["greedy", "beam"] * 2)
        self.assertTrue(all(roots == (1, 2) and options["max_candidates"] == 3 for roots, options in calls))
        self.assertEqual(inputs, unchanged)
        for case in report["cases"]:
            self.assertEqual(set(case["plans"]), {"original", "random", "greedy", "beam"})
            self.assertEqual(set(case["evaluation"]), set(case["plans"]))
            self.assertEqual(set(case["searches"]), {"greedy", "beam"})
            self.assertEqual(case["proposal_seeds"]["greedy"], case["proposal_seeds"]["beam"])
            self.assertNotEqual(case["proposal_seeds"]["random"], case["proposal_seeds"]["beam"])
            for strategy in ("greedy", "beam"):
                self.assertEqual(case["searches"][strategy]["budget"]["max_candidates"], 3)
                self.assertLessEqual(case["searches"][strategy]["budget"]["combat_simulations"], 6)
                self.assertNotIn("timing", case["searches"][strategy])
                self.assertIn(strategy, report["timing"]["search"][case["id"]])
            for evaluation in case["evaluation"].values():
                self.assertEqual([row["seed"] for row in evaluation["outcomes"]], [101, 102])
                self.assertEqual([row["combat"]["seed"] for row in evaluation["outcomes"]], [101, 102])
                self.assertTrue(all(row["combat"]["nativeDiagnostic"] == "retained"
                                    for row in evaluation["outcomes"]))

    def test_comparison_is_deterministic_and_held_out_seeds_do_not_select_plans(self):
        first = self.run_benchmark(compare_search=True)
        repeated = self.run_benchmark(compare_search=True)
        first.pop("timing")
        repeated.pop("timing")
        self.assertEqual(first, repeated)
        different = self.run_benchmark(compare_search=True, evaluation_seeds=[201, 202])
        for field in ("plans", "searches", "proposal_seeds"):
            self.assertEqual(first["cases"][0][field], different["cases"][0][field])

    def test_compared_searches_receive_isolated_inputs_and_seed_lists(self):
        actual_search = benchmark.search_positioning
        seen = []

        def mutating_caller(factory, scenario, seeds, **kwargs):
            seen.append((deepcopy(scenario), list(seeds)))
            result = actual_search(factory, scenario, seeds, **kwargs)
            scenario["teams"][0]["units"][0]["star"] = 99
            seeds[:] = [999]
            return result

        with mock.patch.object(benchmark, "search_positioning", side_effect=mutating_caller):
            report = self.run_benchmark(compare_search=True)
        self.assertEqual(len(seen), 2)
        self.assertTrue(all(scenario["teams"][0]["units"][0]["star"] == 2 and seeds == [1, 2]
                            for scenario, seeds in seen))
        self.assertEqual(report["configuration"]["search_seeds"], [1, 2])
        self.assertEqual(report["cases"][0]["initial_scenario"]["teams"][0]["units"][0]["star"], 2)

    def test_compared_searches_must_use_identical_native_search_seeds(self):
        actual_search = benchmark.search_positioning

        def drift(*args, **kwargs):
            result = actual_search(*args, **kwargs)
            if kwargs["strategy"] == "beam":
                result["baseline"]["outcomes"][0]["combat"]["seed"] = 555
            return result

        with mock.patch.object(benchmark, "search_positioning", side_effect=drift):
            with self.assertRaisesRegex(RuntimeError, "compared searches.*same native combat seeds"):
                self.run_benchmark(compare_search=True)
        self.assertFalse(any(event[0] == "combat" and event[1] >= 100 for event in self.events))

    def test_paired_comparisons_join_out_of_order_rows_and_preserve_negative_results(self):
        winners = {
            "a": {"original": [2, 0, 1], "greedy": [0, 1, 1], "beam": [1, 2, 0]},
            "b": {"original": [1, 2, 0], "greedy": [2, 0, 1], "beam": [2, 1, 0]},
        }
        cases = []
        for name, strategies in winners.items():
            evaluations = {strategy: {"outcomes": [
                {"seed": 11 + index, "combat": {"seed": 1011 + index, "winningTeam": winner}}
                for index, winner in enumerate(rows)]} for strategy, rows in strategies.items()}
            evaluations["beam"]["outcomes"].reverse()
            cases.append({"id": name, "input_sha256": name * 64, "evaluation": evaluations})
        comparisons = benchmark.paired_comparisons(cases, ("original", "greedy", "beam"))
        against_original = comparisons["beam_vs_original"]
        self.assertEqual(against_original["case_count"], 2)
        self.assertEqual(against_original["paired_combats"], 6)
        self.assertEqual(against_original["mean_score_delta"], 0.0)
        self.assertEqual(against_original["win_count_delta"], 0)
        self.assertEqual([against_original[key] for key in ("improved", "unchanged", "worsened")], [2, 1, 3])
        self.assertEqual([(row["case_id"], row["root_seed"], row["combat_seed"], row["score_delta"])
                          for row in against_original["pairs"]], [
            ("a", 11, 1011, 1.0), ("a", 12, 1012, -0.5), ("a", 13, 1013, -0.5),
            ("b", 11, 1011, -1.0), ("b", 12, 1012, 1.0), ("b", 13, 1013, 0.0),
        ])
        self.assertAlmostEqual(comparisons["beam_vs_greedy"]["mean_score_delta"], -1 / 6)
        self.assertAlmostEqual(comparisons["beam_vs_greedy"]["win_rate_delta"], -1 / 6)

    def test_paired_comparisons_reject_missing_duplicate_or_different_seed_pairs(self):
        case = self.run_benchmark(compare_search=True)["cases"][0]
        changed = deepcopy(case)
        changed["evaluation"]["beam"]["outcomes"][0]["combat"]["seed"] = 999
        missing = deepcopy(case)
        missing["evaluation"]["beam"]["outcomes"].pop()
        for altered in (changed, missing):
            with self.assertRaisesRegex(RuntimeError, "cases, roots or native combat seeds do not match"):
                benchmark.paired_comparisons([altered], ("original", "greedy", "beam"))
        repeated = deepcopy(case)
        repeated["evaluation"]["beam"]["outcomes"].append(repeated["evaluation"]["beam"]["outcomes"][0])
        with self.assertRaisesRegex(ValueError, "duplicate case/root"):
            benchmark.paired_comparisons([repeated], ("original", "greedy", "beam"))
        with self.assertRaisesRegex(ValueError, "unique nonempty case identities"):
            benchmark.paired_comparisons([case, deepcopy(case)], ("original", "greedy", "beam"))

    def test_invalid_inputs_fail_before_constructing_an_environment(self):
        factory = mock.Mock(side_effect=AssertionError("must reject before environment construction"))
        bad = [
            {"search_seeds": []}, {"search_seeds": [True]}, {"search_seeds": [1.2]},
            {"search_seeds": [-1]}, {"search_seeds": [1, 1]}, {"search_seeds": [1 << 64]},
            {"evaluation_seeds": [1]}, {"evaluation_seeds": [101, 101]},
            {"evaluation_seeds": [False]}, {"evaluation_seeds": []},
            {"max_candidates": True}, {"max_candidates": 0}, {"max_candidates": -1},
            {"compare_search": 1}, {"compare_search": "beam"}, {"beam_width": 0},
            {"beam_width": True}, {"beam_branching": -1}, {"beam_branching": 1.5},
            {"proposal_seed": True}, {"proposal_seed": -1}, {"random_moves": True},
            {"random_moves": -1}, {"build_identity": ""}, {"scenarios": {}},
            {"scenarios": {"legacy": {"ruleset": {"set": 18, "patch": "18.3b"}}}},
            {"scenarios": {"bad": {"ruleset": None}}},
            {"scenarios": {"bad": {"ruleset": {"set": 19, "patch": ""}}}},
        ]
        for arguments in bad:
            with self.subTest(arguments=arguments), self.assertRaises(ValueError):
                self.run_benchmark(factory=factory, **arguments)
        factory.assert_not_called()

    def test_native_seed_collisions_fail_even_for_disjoint_uint64_roots(self):
        cases = [
            {"search_seeds": [1, (1 << 32) + 1], "evaluation_seeds": [101]},
            {"search_seeds": [1], "evaluation_seeds": [101, (1 << 32) + 101]},
            {"search_seeds": [1], "evaluation_seeds": [(1 << 32) + 1]},
        ]
        for arguments in cases:
            with self.subTest(arguments=arguments), self.assertRaisesRegex(ValueError, "collid"):
                self.run_benchmark(**arguments)

    def test_pairing_rejects_position_dependent_effective_seeds(self):
        with self.assertRaisesRegex(RuntimeError, "same native combat seeds"):
            self.run_benchmark(factory=lambda: FakeEnvironment(self.events, seed_bias=True), random_moves=0)

    def test_runtime_drift_is_rejected_before_held_out_combat(self):
        with self.assertRaisesRegex(RuntimeError, "runtime identity changed"):
            self.run_benchmark(factory=lambda: FakeEnvironment(self.events, data_drift=True))
        self.assertFalse(any(event[0] == "combat" and event[1] >= 100 for event in self.events))

    def test_supplied_boards_cannot_be_regenerated_for_held_out_roots(self):
        with self.assertRaisesRegex(RuntimeError, "supplied fixed board"):
            self.run_benchmark(factory=lambda: FakeEnvironment(self.events, mutate_heldout=True))

    def test_reported_search_scenario_must_match_its_replayed_actions(self):
        actual_search = benchmark.search_positioning

        def dishonest(*args, **kwargs):
            result = actual_search(*args, **kwargs)
            result["scenario"]["teams"][0]["units"][0]["star"] = 3
            return result

        with mock.patch.object(benchmark, "search_positioning", side_effect=dishonest):
            with self.assertRaisesRegex(RuntimeError, "reported selected scenario"):
                self.run_benchmark()

    def test_random_moves_preserve_all_non_position_inputs(self):
        class MutatingEnvironment(FakeEnvironment):
            def step_action(self, action):
                result = super().step_action(action)
                if action != [0]:
                    self.scenario["teams"][1]["units"][0]["star"] += 1
                return result

        with self.assertRaisesRegex(RuntimeError, "random move changed non-position inputs"):
            self.run_benchmark(factory=lambda: MutatingEnvironment(self.events), random_moves=1)

    def test_native_mask_contract_is_required(self):
        with self.assertRaisesRegex(RuntimeError, "action mask"):
            self.run_benchmark(factory=lambda: FakeEnvironment(self.events, invalid_mask=True))

    def test_raw_timeout_status_and_draw_score_are_retained(self):
        initial = board()
        initial["teams"][0]["units"][0]["position"]["x"] = 1
        report = self.run_benchmark(scenarios={"draw": initial}, random_moves=0, max_candidates=1)
        for strategy in ("original", "random", "search"):
            metrics = report["metrics"][strategy]
            self.assertEqual(metrics["wins"], 0)
            self.assertEqual(metrics["draws"], 2)
            self.assertEqual(metrics["score"], 0.5)
            self.assertEqual(metrics["win_rate"], 0.0)
            self.assertEqual(metrics["time_limit_reached"], 2)

    def test_seed_spec_is_explicit_bounded_and_inclusive(self):
        self.assertEqual(benchmark.parse_seed_spec("0x10,20:24:2"), [16, 20, 22, 24])
        self.assertEqual(benchmark.parse_seed_spec("7:7"), [7])
        for value in ("", "1,1", "-1", "5:3", "1:5:0", "1:5:-1", "true",
                      str(1 << 64), "0:1000001"):
            with self.subTest(value=value), self.assertRaises(benchmark.argparse.ArgumentTypeError):
                benchmark.parse_seed_spec(value)

    def test_shared_tft_library_hashes_are_included_in_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = [Path(directory) / name for name in
                     ("_native.so", "libtft_combat.so", "libtft_training.so", "libc.so.6")]
            lines = []
            for index, path in enumerate(paths):
                path.write_bytes(path.name.encode("ascii"))
                stat = path.stat()
                lines.append("100-200 r-xp 0 {:02x}:{:02x} {} {}".format(
                    os.major(stat.st_dev), os.minor(stat.st_dev), stat.st_ino, path))
            maps = "\n".join(lines + [lines[1]])
            native = types.SimpleNamespace(__file__=str(paths[0]))
            with mock.patch.object(PACKAGE, "_native", native, create=True), \
                    mock.patch.object(benchmark.sys, "platform", "linux"), \
                    mock.patch.object(Path, "is_file", return_value=True), \
                    mock.patch.object(Path, "read_text", return_value=maps):
                identity = benchmark._implementation_identity()
        self.assertEqual(identity["native_extension_sha256"], hashlib.sha256(b"_native.so").hexdigest())
        self.assertEqual(identity["loaded_tft_libraries"], [
            {"name": "libtft_combat.so", "sha256": hashlib.sha256(b"libtft_combat.so").hexdigest()},
            {"name": "libtft_training.so", "sha256": hashlib.sha256(b"libtft_training.so").hexdigest()},
        ])
        self.assertIn("_positioning_report.py", identity["python_sha256"])

    def test_relinked_or_deleted_native_extension_cannot_be_misattributed(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "_native.so"
            path.write_bytes(b"replacement-extension")
            stat = path.stat()
            for deleted in (False, True):
                maps = "100-200 r-xp 0 {:02x}:{:02x} {} {}{}".format(
                    os.major(stat.st_dev), os.minor(stat.st_dev),
                    stat.st_ino if deleted else stat.st_ino + 1, path, " (deleted)" if deleted else "")
                native = types.SimpleNamespace(__file__=str(path))
                with self.subTest(deleted=deleted), \
                        mock.patch.object(PACKAGE, "_native", native, create=True), \
                        mock.patch.object(benchmark.sys, "platform", "linux"), \
                        mock.patch.object(Path, "is_file", return_value=True), \
                        mock.patch.object(Path, "read_text", return_value=maps):
                    with self.assertRaisesRegex(RuntimeError, "deleted|mapping does not match"):
                        benchmark._implementation_identity()

    def test_cli_writes_replayable_report_with_measured_input_hash(self):
        created = []

        def factory(config, mode, *, allow_provisional_numeric):
            os.write(1, b"native diagnostic must be suppressed\n")
            created.append((config.ruleset_set, config.ruleset_patch, mode, allow_provisional_numeric))
            return FakeEnvironment(self.events)

        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "board.json"
            source.write_text(json.dumps(board()), encoding="utf-8")
            output = Path(directory) / "report.json"
            with mock.patch.object(PACKAGE, "CombatScenarioConfig", types.SimpleNamespace, create=True), \
                    mock.patch.object(PACKAGE, "PositioningEnvironment", factory, create=True), \
                    mock.patch.object(PACKAGE, "PositioningRewardMode",
                                      types.SimpleNamespace(WIN_LOSS="win_loss"), create=True), \
                    mock.patch.object(benchmark, "_implementation_identity", return_value={"coverage": "test"}):
                self.assertEqual(benchmark.main([
                    "--scenario", str(source), "--search-seeds", "1:2",
                    "--evaluation-seeds", "101:102", "--max-candidates", "3",
                    "--random-moves", "1", "--allow-provisional-numeric",
                    "--build-identity", "declared-test", "--output", str(output),
                ]), 0)
            report = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(report["schemaId"], "tft.positioning-benchmark.v1")
            self.assertEqual(report["metadata"]["input_files"]["board.json"]["sha256"],
                             benchmark._file_hash(source))
            self.assertTrue(created and all(row == (19, "provisional-combat-v1", "win_loss", True)
                                            for row in created))
            self.assertEqual(report["configuration"]["evaluation_seeds"], [101, 102])


    def test_cli_error_unwinds_stdout_redirection(self):
        def fail(*args, **kwargs):
            os.write(1, b"native diagnostic before error\n")
            raise ValueError("forced benchmark error")

        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "board.json"
            source.write_text(json.dumps(board()), encoding="utf-8")
            with mock.patch.object(PACKAGE, "CombatScenarioConfig", types.SimpleNamespace, create=True), \
                    mock.patch.object(PACKAGE, "PositioningEnvironment", FakeEnvironment, create=True), \
                    mock.patch.object(PACKAGE, "PositioningRewardMode",
                                      types.SimpleNamespace(WIN_LOSS="win_loss"), create=True), \
                    mock.patch.object(benchmark, "benchmark_positioning", side_effect=fail), \
                    mock.patch.object(sys, "stderr", io.StringIO()):
                with self.assertRaises(SystemExit) as raised:
                    benchmark.main([
                        "--scenario", str(source), "--search-seeds", "1",
                        "--evaluation-seeds", "101", "--allow-provisional-numeric",
                        "--build-identity", "test", "--output", str(Path(directory) / "out.json"),
                    ])
                self.assertEqual(raised.exception.code, 2)

    def test_cli_can_request_controlled_search_comparison(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "board.json"
            source.write_text(json.dumps(board()), encoding="utf-8")
            output = Path(directory) / "comparison.json"
            with mock.patch.object(PACKAGE, "CombatScenarioConfig", types.SimpleNamespace, create=True), \
                    mock.patch.object(PACKAGE, "PositioningEnvironment",
                                      lambda *args, **kwargs: FakeEnvironment(self.events), create=True), \
                    mock.patch.object(PACKAGE, "PositioningRewardMode",
                                      types.SimpleNamespace(WIN_LOSS="win_loss"), create=True), \
                    mock.patch.object(benchmark, "_implementation_identity", return_value={"coverage": "test"}):
                self.assertEqual(benchmark.main([
                    "--scenario", str(source), "--search-seeds", "1:2", "--evaluation-seeds", "101:102",
                    "--max-candidates", "3", "--compare-search", "--beam-width", "2", "--beam-branching", "2",
                    "--allow-provisional-numeric", "--build-identity", "test", "--output", str(output),
                ]), 0)
            report = json.loads(output.read_text(encoding="utf-8"))
        self.assertEqual(report["configuration"]["strategies"], ["original", "random", "greedy", "beam"])
        self.assertEqual(report["configuration"]["search_strategies"]["beam"],
                         {"strategy": "beam", "beam_width": 2, "beam_branching": 2})
        self.assertIn("beam_vs_greedy", report["paired_comparisons"])

    def test_cli_restores_stdout_in_child_process_on_success_and_failure(self):
        code = ("import runpy, sys; namespace=runpy.run_path(sys.argv[1], run_name='probe'); "
                "case=namespace['BenchmarkTests'](sys.argv[2]); case.setUp(); "
                "getattr(case,sys.argv[2])(); print('stdout-restored')")
        for method in ("test_cli_writes_replayable_report_with_measured_input_hash",
                       "test_cli_error_unwinds_stdout_redirection"):
            with self.subTest(method=method):
                completed = subprocess.run([sys.executable, "-B", "-c", code, str(Path(__file__)), method],
                                           text=True, capture_output=True, check=True)
                self.assertEqual(completed.stdout, "stdout-restored\n")


if __name__ == "__main__":
    unittest.main()
