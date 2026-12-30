"""Group holdout, provenance, pairing and teaching boundaries; optional native smoke.

The only stand-ins below provide preparation state and declared outcome records;
they do not implement TFT mechanics. Native admission remains a separate gate.
"""
from copy import deepcopy
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
PACKAGE = "_positioning_generalization_contract_tests"
package = types.ModuleType(PACKAGE)
package.__path__ = [str(ROOT / "src" / "tft_ai")]
sys.modules[PACKAGE] = package
module = importlib.import_module(PACKAGE + ".positioning_generalization")


def json_bytes(value):
    return (json.dumps(value, sort_keys=True, indent=2) + "\n").encode()


def corpus_fixture():
    """All held-out identities are known, but neither team's roster is reused."""
    compositions = {
        "train": (("a", "b", "c"), ("d", "e", "f")),
        "validation": (("a", "d", "e"), ("b", "c", "f")),
        "test": (("a", "b", "f"), ("c", "d", "e")),
    }
    corpus = {"schema": module.CORPUS_SCHEMA,
              "ruleset": {"set": 19, "patch": "provisional-combat-v1"},
              "bundleSha256": "a" * 64, "rosters": [], "scenarios": []}
    scenarios = {}
    for split, teams in compositions.items():
        rosters = []
        for i, names in enumerate(teams):
            roster = {"id": split + "-roster-" + str(i), "split": split,
                      "champions": ["set19:" + name for name in names]}
            corpus["rosters"].append(roster)
            rosters.append(roster)
        for side in (0, 1):
            own, opponent = rosters[side], rosters[1 - side]
            for variant in ("structured", "random"):
                cid = split + "-" + str(side) + "-" + variant
                scenario = {"ruleset": deepcopy(corpus["ruleset"]),
                            "bundleSha256": corpus["bundleSha256"],
                            "metadata": {"generatorSeed": 19, "combatSeed": 0},
                            "teams": []}
                for team_index, roster in enumerate((own, opponent)):
                    units = [{"id": cid + "-" + str(team_index) + "-" + str(i),
                              "champion": name, "star": 1 + i % 2,
                              "position": {"x": i, "y": 3 if team_index == 0 else 4}}
                             for i, name in enumerate(roster["champions"])]
                    if team_index == 1 and variant == "random":
                        for unit in units:
                            unit["position"]["x"] = 6 - unit["position"]["x"]
                            unit["position"]["y"] = 7
                    scenario["teams"].append({"units": units})
                scenarios[cid] = scenario
                corpus["scenarios"].append({
                    "id": cid, "file": cid + ".json", "split": split,
                    "own_roster": own["id"], "opponent_roster": opponent["id"],
                    "variant": variant, "teamSizes": [3, 3],
                    "sha256": hashlib.sha256(json_bytes(scenario)).hexdigest(),
                })
    return corpus, scenarios


def record(roster, case, seed, winner, **changes):
    result = {"case_id": case, "own_roster": roster, "opponent_roster": "opponent-" + roster,
              "variant": "structured", "seed": seed, "native_seed": seed + 100,
              "start_layout_hash": "layout-" + str(seed), "winner": winner,
              "moves": 2, "forced_pass": False, "repeated_states": 0}
    result.update(changes)
    return result


class GeneralizationPartitionTests(unittest.TestCase):
    def setUp(self):
        self.corpus, self.scenarios = corpus_fixture()

    def test_actual_roster_partitions_cover_known_champions_on_both_sides(self):
        before = deepcopy((self.corpus, self.scenarios))
        coverage = module.validate_corpus(self.corpus, self.scenarios)
        self.assertEqual(coverage["rosters"], {"train": 2, "validation": 2, "test": 2})
        self.assertEqual(coverage["scenarios"], {"train": 4, "validation": 4, "test": 4})
        self.assertEqual(coverage["champions"], ["set19:" + x for x in "abcdef"])
        self.assertEqual(coverage["unknown_validation_test_champions"], [])
        self.assertEqual((self.corpus, self.scenarios), before)

    def test_order_ids_stars_and_mirrors_do_not_create_new_roster_groups(self):
        expected = module.validate_corpus(self.corpus, self.scenarios)
        for scenario in self.scenarios.values():
            for team in scenario["teams"]:
                team["units"].reverse()
                for unit in team["units"]:
                    unit["id"] = "renamed-" + unit["id"]
                    unit["star"] = 3 - unit["star"]
                    unit["position"]["x"] = 6 - unit["position"]["x"]
        self.assertEqual(module.validate_corpus(self.corpus, self.scenarios), expected)

    def test_star_variant_cannot_hide_a_training_roster_in_test(self):
        training = self.corpus["rosters"][0]
        held_out = next(row for row in self.corpus["rosters"] if row["split"] == "test")
        held_out["champions"] = list(reversed(training["champions"]))
        with self.assertRaisesRegex(ValueError, "overlapping roster"):
            module.validate_corpus(self.corpus, self.scenarios)

    def test_forged_split_metadata_does_not_override_actual_board_roster(self):
        train_case = next(c for c in self.corpus["scenarios"] if c["split"] == "train")
        test_case = next(c for c in self.corpus["scenarios"] if c["split"] == "test")
        for side in (0, 1):
            with self.subTest(side=side):
                scenarios = deepcopy(self.scenarios)
                scenarios[test_case["id"]]["teams"][side] = deepcopy(
                    scenarios[train_case["id"]]["teams"][side])
                with self.assertRaisesRegex(ValueError, "actual scenario roster"):
                    module.validate_corpus(self.corpus, scenarios)

    def test_opponent_roster_cannot_cross_the_fold_boundary(self):
        train_case = next(c for c in self.corpus["scenarios"] if c["split"] == "train")
        val_case = next(c for c in self.corpus["scenarios"] if c["split"] == "validation")
        val_case["opponent_roster"] = train_case["opponent_roster"]
        self.scenarios[val_case["id"]]["teams"][1] = deepcopy(
            self.scenarios[train_case["id"]]["teams"][1])
        with self.assertRaisesRegex(ValueError, "declared split"):
            module.validate_corpus(self.corpus, self.scenarios)

    def test_missing_cases_and_duplicate_manifest_cases_are_rejected(self):
        missing = deepcopy(self.scenarios)
        missing.pop(next(iter(missing)))
        with self.assertRaisesRegex(ValueError, "missing"):
            module.validate_corpus(self.corpus, missing)
        self.corpus["scenarios"].append(deepcopy(self.corpus["scenarios"][0]))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            module.validate_corpus(self.corpus, self.scenarios)

    def test_legacy_set_or_changed_bundle_cannot_enter_the_corpus(self):
        cid = next(iter(self.scenarios))
        for field, value in (("ruleset", {"set": 18, "patch": "legacy"}),
                             ("bundleSha256", "b" * 64)):
            with self.subTest(field=field):
                scenarios = deepcopy(self.scenarios)
                scenarios[cid][field] = value
                with self.assertRaisesRegex(ValueError, "Set 19 identity"):
                    module.validate_corpus(self.corpus, scenarios)

    def test_unobserved_equipment_or_stat_overrides_are_not_silently_accepted(self):
        cid = next(iter(self.scenarios))
        for extra in ({"items": ["new-item"]}, {"attackDamage": 1000}):
            with self.subTest(extra=extra):
                scenarios = deepcopy(self.scenarios)
                scenarios[cid]["teams"][0]["units"][0].update(extra)
                with self.assertRaisesRegex(ValueError, "excludes equipment"):
                    module.validate_corpus(self.corpus, scenarios)

    def test_loader_authenticates_bytes_and_then_validates_actual_rosters(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for case in self.corpus["scenarios"]:
                (root / case["file"]).write_bytes(json_bytes(self.scenarios[case["id"]]))
            (root / "corpus.json").write_bytes(json_bytes(self.corpus))
            _, coverage = module.load_corpus(root)
            self.assertEqual(coverage["rosters"]["test"], 2)
            case = next(c for c in self.corpus["scenarios"] if c["split"] == "test")
            path = root / case["file"]
            path.write_bytes(path.read_bytes() + b"\n")
            with self.assertRaisesRegex(ValueError, "scenario hash changed"):
                module.load_corpus(root)
            wrong = deepcopy(self.scenarios[case["id"]])
            wrong["teams"][0]["units"][0]["champion"] = "set19:forged"
            path.write_bytes(json_bytes(wrong))
            case["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
            (root / "corpus.json").write_bytes(json_bytes(self.corpus))
            with self.assertRaisesRegex(ValueError, "actual scenario roster"):
                module.load_corpus(root)


class GeneralizationSeedTests(unittest.TestCase):
    def test_seed_streams_are_stable_uint64_and_separate_cases_purposes_indices(self):
        expected = module.seed_for(3001, "case-a", "test", 7)
        self.assertEqual(expected, module.seed_for(3001, "case-a", "test", 7))
        streams = {(namespace, case, purpose, index): module.seed_for(namespace, case, purpose, index)
                   for namespace in (3001, 3002) for case in ("case-a", "case-b")
                   for purpose in ("teacher-screen", "teacher-confirm", "demonstration", "ppo", "validation", "test")
                   for index in range(4)}
        self.assertEqual(len(set(streams.values())), len(streams))
        self.assertTrue(all(type(value) is int and 0 <= value < 2 ** 64 for value in streams.values()))
        self.assertEqual(streams, {key: module.seed_for(*key) for key in reversed(list(streams))})

    def test_invalid_seed_stream_configuration_is_rejected(self):
        for arguments in ((True, "case", "test", 0), (-1, "case", "test", 0),
                          (1, "", "test", 0), (1, "case", "", 0),
                          (1, "case", "test", -1), (1, "case", "test", True)):
            with self.subTest(arguments=arguments):
                with self.assertRaises(ValueError):
                    module.seed_for(*arguments)

    def test_seed_ledger_supports_paired_reuse_but_rejects_collisions_and_drift(self):
        ledger = {}
        module.merge_seed_mapping(ledger, {"100": 999, "200": 1000})
        module.merge_seed_mapping(ledger, {"100": 999})
        self.assertEqual(ledger, {"100": 999, "200": 1000})
        for mapping in ({"300": 999}, {"100": 998}, {"400": -1}, {"400": 2 ** 32}):
            with self.subTest(mapping=mapping):
                with self.assertRaises(ValueError):
                    module.merge_seed_mapping(ledger, mapping)


class GeneralizationMetricTests(unittest.TestCase):
    def test_macro_score_weights_cases_then_rosters_instead_of_episode_counts(self):
        records = [record("a", "a-easy", i, 1) for i in range(1, 10)]
        records += [record("a", "a-hard", 10, 2), record("b", "b-only", 11, 2)]
        result = module.aggregate(records)
        self.assertEqual(result["episodes"], 11)
        self.assertEqual(result["roster_groups"], 2)
        self.assertEqual(result["win_rate"], 9 / 11)
        self.assertEqual(result["groups"]["a"]["score"], .5)
        self.assertEqual(result["macro_roster_score"], .25)
        self.assertEqual(result["macro_roster_win_rate"], .25)

    def test_draws_affect_score_without_becoming_wins(self):
        result = module.aggregate([record("a", "a", 1, 0), record("b", "b", 2, 1)])
        self.assertEqual((result["wins"], result["draws"], result["losses"]), (1, 1, 0))
        self.assertEqual(result["macro_roster_score"], .75)
        self.assertEqual(result["macro_roster_win_rate"], .5)

    def test_paired_metrics_join_immutable_episode_identity_not_row_order(self):
        measured = [record("a", "a", 1, 1), record("a", "a", 2, 1),
                    record("b", "b", 3, 2)]
        baseline = [dict(row, winner=2 if row["own_roster"] == "a" else 1) for row in measured]
        first = module.aggregate(measured, baseline, bootstrap_seed=4)
        second = module.aggregate(list(reversed(measured)), list(reversed(baseline)), bootstrap_seed=4)
        self.assertEqual(first, second)
        self.assertEqual(first["macro_roster_score_delta"], 0)
        self.assertEqual((first["paired_wins_gained"], first["paired_wins_lost"]), (2, 1))

    def test_pairing_rejects_duplicates_and_different_roots_native_seeds_or_starts(self):
        measured = [record("a", "a", 1, 1), record("b", "b", 2, 2)]
        for field, value in (("seed", 90), ("native_seed", 91),
                             ("start_layout_hash", "different-start"), ("case_id", "different-case")):
            with self.subTest(field=field):
                baseline = deepcopy(measured)
                baseline[0][field] = value
                with self.assertRaisesRegex(ValueError, "paired evaluation"):
                    module.aggregate(measured, baseline)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            module.aggregate(measured + [measured[0]])
        with self.assertRaises(ValueError):
            module.aggregate(measured, measured + [measured[0]])
        with self.assertRaises(ValueError):
            module.aggregate([])

    def test_uncertainty_resamples_rosters_not_repeated_fights(self):
        small = [record("a", "a", 1, 1), record("b", "b", 2, 2)]
        repeated = [record("a", "a", i + 10, 1) for i in range(30)]
        repeated += [record("b", "b", 99, 2)]
        first = module.aggregate(small, bootstrap_seed=7)
        second = module.aggregate(repeated, bootstrap_seed=7)
        self.assertEqual(first["macro_roster_score"], second["macro_roster_score"])
        self.assertEqual(first["macro_roster_score_cluster95"], second["macro_roster_score_cluster95"])
        self.assertEqual(first["macro_roster_score_cluster95"], [0, 1])


class PreparationState:
    """Only tracks planning/terminal state, not legal actions or TFT rules."""
    def __init__(self):
        self.original_layout = [{"signature": ["set19:a", 1, []], "col": 0, "row": 0}]
        self.fixed = "fixed-input-hash"
        self.runtime = {"data": {"fixture": True}}
        self.seed_mapping = {}
        self.combat_calls = 0
        self.planning = True
        self.resets = []

    def reset(self, root):
        self.planning = True
        self.resets.append(root)


class GeneralizationTeachingTests(unittest.TestCase):
    def job(self, split):
        return {"corpus": "/not-opened", "case": {"id": split + "-case", "split": split},
                "consent": True, "config": {"seed": 10, "candidates": 3, "screening": 3,
                "confirmation": 4, "train_starts": 4, "validation_starts": 2, "test_starts": 8}}

    def _prepared_result_with_large_roots(self):
        task = PreparationState()
        roots = [81549920547826752, 2031066083929327340, 15731608685000000000]
        task.seed_mapping = {root: 100 + index for index, root in enumerate(roots)}
        alternatives = []
        for index in range(1, 12):
            value = deepcopy(task.original_layout)
            value[0].update(col=index % 7, row=index // 7)
            alternatives.append(value)
        def outcomes(placement, combat_roots):
            index = placement[0]["row"] * 7 + placement[0]["col"]
            return [{"seed": root, "winner": 1 if index == 11 else 2} for root in combat_roots]
        task.evaluate_layout = outcomes
        job = self.job("train")
        job["config"]["candidates"] = 12
        def starts(task, count, seed, excluded=()):
            return deepcopy(alternatives[:count])
        with patch.object(module, "_task", return_value=task), \
                patch.object(module, "_unique_layouts", side_effect=starts):
            result = module._prepare_case(job)
        # Serialization must not replace the native task's integer-key ledger;
        # finish/reset still resolve that internal mapping by integer root.
        self.assertEqual(set(task.seed_mapping), set(roots))
        return result

    def test_prepare_case_result_hash_survives_json_roundtrip(self):
        result = self._prepared_result_with_large_roots()
        self.assertTrue(all(type(key) is str for key in result["seed_mapping"]))
        self.assertEqual(set(result["teacher"]["confirmation"]), {"0", "11"})
        restored = json.loads(json.dumps(result))
        self.assertEqual(result, restored)
        self.assertEqual(module.state_hash(result), module.state_hash(restored))
        receipt = {"plan_sha256": "fixture-plan", "result_sha256": module.state_hash(result),
                   "result": result}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "case-progress.json"
            module.write_json(path, receipt)
            reloaded = json.loads(path.read_text())
            self.assertEqual(reloaded["result_sha256"], module.state_hash(reloaded["result"]))

    def test_prepared_evidence_roundtrip_preserves_hashes_and_still_rejects_edits(self):
        result = self._prepared_result_with_large_roots()
        corpus, scenarios = corpus_fixture()
        with tempfile.TemporaryDirectory() as directory:
            root, run = Path(directory) / "corpus", Path(directory) / "prepared"
            root.mkdir()
            run.mkdir()
            for case in corpus["scenarios"]:
                (root / case["file"]).write_bytes(json_bytes(scenarios[case["id"]]))
            (root / "corpus.json").write_bytes(json_bytes(corpus))
            coverage = module.validate_corpus(corpus, scenarios)
            cases = [{**deepcopy(result), **case} for case in corpus["scenarios"]]
            plan = {"schema": module.SCHEMA, "corpus": str(root),
                    "corpus_sha256": module.state_hash(corpus), "coverage": coverage,
                    "implementation": {"fixture": "unchanged"}}
            prepared = {"schema": module.SCHEMA, "plan_sha256": module.state_hash(plan),
                        "cases_sha256": module.state_hash(cases),
                        "seed_mapping": result["seed_mapping"], "native_combats": 0}
            module.write_json(run / "prepare-plan.json", plan)
            module.write_json(run / "cases.json", cases)
            module.write_json(run / "prepared.json", prepared)
            with patch.object(module, "_same_implementation", return_value=plan["implementation"]):
                actual_plan, actual_prepared, actual_cases = module._load_prepared(run)
            self.assertEqual(actual_plan, plan)
            self.assertEqual(actual_prepared, prepared)
            self.assertEqual(actual_cases, cases)
            self.assertEqual(actual_prepared["cases_sha256"], module.state_hash(actual_cases))
            actual_cases[0]["seed_mapping"][next(iter(result["seed_mapping"]))] += 1
            (run / "cases.json").write_bytes(json_bytes(actual_cases))
            with patch.object(module, "_same_implementation", return_value=plan["implementation"]):
                with self.assertRaisesRegex(ValueError, "prepared plan or cases changed"):
                    module._load_prepared(run)

    def test_holdout_preparation_never_searches_or_runs_a_combat(self):
        for split, count in (("validation", 2), ("test", 8)):
            with self.subTest(split=split):
                task = PreparationState()
                with patch.object(module, "_task", return_value=task), \
                        patch.object(module, "_search_target") as search, \
                        patch.object(module, "_unique_layouts", return_value=["layout"] * count) as starts:
                    result = module._prepare_case(self.job(split))
                search.assert_not_called()
                self.assertEqual(starts.call_args.args[1], count)
                self.assertEqual(result["native_combats"], 0)
                self.assertIsNone(result["target"])
                self.assertIsNone(result["teacher"])

    def test_training_preparation_resets_after_search_before_sampling_starts(self):
        task = PreparationState()
        target = deepcopy(task.original_layout)
        target[0]["row"] = 3
        def search(*args):
            task.planning = False
            task.combat_calls = 17
            return target, {"fixture_search": True}
        def starts(*args):
            if not task.planning:
                raise RuntimeError("terminal observation cannot supply a positioning mask")
            return [deepcopy(task.original_layout)]
        with patch.object(module, "_task", return_value=task), \
                patch.object(module, "_search_target", side_effect=search), \
                patch.object(module, "_unique_layouts", side_effect=starts):
            result = module._prepare_case(self.job("train"))
        self.assertTrue(task.resets)
        self.assertEqual(result["target"], target)
        self.assertEqual(result["native_combats"], 17)

    def test_confirmation_keeps_authored_baseline_even_after_poor_screening(self):
        task = PreparationState()
        alternatives = []
        for col in (1, 2):
            candidate = deepcopy(task.original_layout)
            candidate[0]["col"] = col
            alternatives.append(candidate)
        calls = []
        def outcomes(placement, roots):
            col = placement[0]["col"]
            calls.append((col, list(roots)))
            # Authored loses screening, but wins fresh confirmation. A teacher
            # that removes it during screening would train the wrong target.
            winner = (1 if col == 1 else 2) if len(roots) == 3 else (1 if col == 0 else 2)
            return [{"winner": winner} for _ in roots]
        task.evaluate_layout = outcomes
        with patch.object(module, "_unique_layouts", return_value=alternatives):
            target, report = module._search_target(task, 10, "train-case", 3, 3, 4)
        self.assertEqual(target, task.original_layout)
        self.assertEqual(report["selected_index"], 0)
        self.assertEqual([col for col, roots in calls if len(roots) == 4], [0, 1])
        screening = {root for _, roots in calls if len(roots) == 3 for root in roots}
        confirmation = {root for _, roots in calls if len(roots) == 4 for root in roots}
        self.assertTrue(screening.isdisjoint(confirmation))

    def test_rollout_cannot_use_a_searched_teacher_on_holdouts(self):
        case = {"id": "test-case", "split": "test"}
        job = {"mode": "teacher", "weights": None, "corpus": "/not-opened", "consent": True,
               "namespace": 10, "deterministic": True, "max_moves": 8, "collect": True,
               "specs": [{"case": case, "start": [], "root": 10, "index": 0}]}
        with patch.object(module, "_task", return_value=PreparationState()), \
                patch.object(module, "episode") as episode:
            with self.assertRaisesRegex(ValueError, "training-only"):
                module._rollout(job)
        episode.assert_not_called()


@unittest.skipUnless(os.environ.get("TFT_GENERALIZATION_CORPUS"), "native generalization corpus not supplied")
class NativeGeneralizationWorkersTests(unittest.TestCase):
    def test_two_workers_prepare_train_cases_and_collect_complete_on_policy_episodes(self):
        """Exercise spawn, native resets, checkpoint transport and PPO together."""
        import torch
        from tft_ai import positioning_generalization as native
        from tft_ai.positioning_ppo import PositioningActorCritic, ppo_update

        directory = str(Path(os.environ["TFT_GENERALIZATION_CORPUS"]).resolve())
        corpus, coverage = native.load_corpus(directory)
        cases = [case for case in corpus["scenarios"] if case["split"] == "train"][:2]
        self.assertEqual(len(cases), 2)
        namespace = 2026121892
        config = {"seed": namespace, "candidates": 2, "screening": 1, "confirmation": 1,
                  "train_starts": 1, "validation_starts": 1, "test_starts": 1}
        plan, ledger = {"corpus": directory, "config": config}, {}
        torch.set_num_threads(1)
        torch.manual_seed(namespace)
        model = PositioningActorCritic(coverage["champions"], [])
        with native._pool(2) as pool:
            jobs = [{"kind": "prepare", "corpus": directory, "case": case,
                     "config": config, "consent": True} for case in cases]
            prepared = native._jobs(pool, jobs, "native-contract-test")
            self.assertEqual([case["id"] for case in prepared], [case["id"] for case in cases])
            self.assertEqual([case["native_combats"] for case in prepared], [4, 4])
            # Preparation evidence crosses JSON storage before training, unlike
            # the worker pickle transport; large integer mapping keys must not
            # change its canonical digest at that boundary.
            reloaded = json.loads(json.dumps(prepared))
            self.assertEqual(native.state_hash(prepared), native.state_hash(reloaded))
            prepared = reloaded
            for case in prepared:
                self.assertEqual(case["split"], "train")
                self.assertIsNotNone(case["target"])
                self.assertEqual(len(case["starts"]), 1)
                native.merge_seed_mapping(ledger, case["seed_mapping"])
            teacher_records, teacher_episodes = native._collect(
                pool, 2, plan, native._specs(prepared, namespace, "integration-demonstration"),
                "teacher", 8, ledger, collect=True, consent=True)
            self.assertEqual(len(teacher_records), 2)
            self.assertTrue(all(record["target_restored"] and not record["forced_pass"]
                                for record in teacher_records))
            fresh = [{"case": case, "root": native.seed_for(namespace, case["id"],
                                                           "integration-ppo", 500 + i),
                      "index": 500 + i} for i, case in enumerate(prepared)]
            sampled_records, sampled_episodes = native._collect(
                pool, 2, plan, fresh, "model", 8, ledger, model=model,
                deterministic=False, collect=True, consent=True)
            from tft_ai.positioning_transformer import make_model, catalog_semantics
            attention = make_model("transformer-semantic", coverage["champions"], [],
                                   catalog_semantics(coverage["champions"]),
                                   width=32, layers=2, heads=4, ff=64)
            attention_records, attention_episodes = native._collect(
                pool, 2, plan, fresh, "model", 8, ledger, model=attention,
                deterministic=False, collect=True, consent=True)
        self.assertEqual(len(attention_records), 2)
        attention_metrics = ppo_update(
            attention, torch.optim.Adam(attention.parameters(), lr=.0001),
            attention_episodes, epochs=1, minibatch_size=4, seed=namespace)
        self.assertGreater(attention_metrics["optimizer_steps"], 0)
        for record, rows in zip(attention_records, attention_episodes):
            self.assertTrue(rows[-1]["terminal"])
            self.assertEqual(record["reward"], rows[-1]["reward"])
            self.assertTrue(all(row["action"] in [e["action"] for e in row["legal_action_mask"]["entries"]
                                                 if e["legal"]] for row in rows))
        self.assertEqual(len(sampled_records), 2)
        self.assertEqual(len(ledger), len(set(ledger.values())))
        for records, episodes in ((teacher_records, teacher_episodes),
                                  (sampled_records, sampled_episodes)):
            self.assertEqual(len(records), len(episodes))
            for record, rows in zip(records, episodes):
                self.assertGreater(len(rows), 0)
                self.assertEqual(sum(row["terminal"] for row in rows), 1)
                self.assertTrue(rows[-1]["terminal"])
                self.assertEqual(rows[-1]["reward"], record["reward"])
                self.assertEqual(record["actions"].count([0]), 1)
                self.assertEqual(ledger[str(record["seed"])], record["native_seed"])
                for row in rows:
                    legal = [entry["action"] for entry in row["legal_action_mask"]["entries"]
                             if entry["legal"] is True]
                    self.assertIn(row["action"], legal)
                    self.assertNotIn("target_layout", row["observation"])
                    self.assertNotIn("debug_replay", row["observation"])
        for rows in sampled_episodes:
            self.assertTrue(all(math.isfinite(row["old_log_prob"]) and row["old_log_prob"] <= 0
                                and math.isfinite(row["old_value"]) for row in rows))
        optimizer = torch.optim.Adam(model.parameters(), lr=.0001)
        metrics = ppo_update(model, optimizer, sampled_episodes, epochs=1,
                             minibatch_size=4, seed=namespace)
        self.assertGreater(metrics["optimizer_steps"], 0)
        self.assertEqual(metrics["episodes"], 2)
        for key in ("policy_loss", "value_loss", "entropy", "approx_kl", "grad_norm"):
            self.assertTrue(math.isfinite(metrics[key]), key)
        print(json.dumps({"native_integration": "passed", "training_cases": 2,
                          "preparation_combats": 8, "demonstration_combats": 2,
                          "on_policy_combats": 2, "ppo_optimizer_steps": metrics["optimizer_steps"],
                          "transformer_on_policy_combats": 2,
                          "transformer_ppo_optimizer_steps": attention_metrics["optimizer_steps"]}), flush=True)


if __name__ == "__main__":
    unittest.main()
