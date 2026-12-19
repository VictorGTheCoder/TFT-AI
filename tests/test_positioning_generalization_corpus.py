"""Data-independent checks for leakage-resistant synthetic scenario generation."""
from collections import Counter
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
from tft_ai import generalization_corpus as module


def catalog():
    roles = ["Tank"] * 4 + ["Caster"] * 4 + ["Fighter"] * 2 + ["Marksman"] * 2
    return {"set19:test-" + str(index): {"combatRole": role, "cost": 1 + index % 2,
                                      "traits": ["trait-" + str(index % 3)]}
            for index, role in enumerate(roles)}


class GeneralizationCorpusTests(unittest.TestCase):
    def setUp(self):
        self.catalog = catalog()
        self.counts = {"train": 80, "validation": 20, "test": 20}
        self.rosters = module.partition_rosters(self.catalog, self.counts, 73)

    def test_deterministic_partitions_cover_identities_and_hold_out_rosters(self):
        self.assertEqual(self.rosters, module.partition_rosters(self.catalog, self.counts, 73))
        self.assertNotEqual(self.rosters, module.partition_rosters(self.catalog, self.counts, 74))
        groups = {split: {module.roster_key(row["champions"]) for row in self.rosters
                          if row["split"] == split} for split in module.SPLITS}
        self.assertEqual({split: len(values) for split, values in groups.items()}, self.counts)
        self.assertFalse(groups["train"] & groups["validation"])
        self.assertFalse(groups["train"] & groups["test"])
        self.assertFalse(groups["validation"] & groups["test"])
        self.assertEqual(set(self.catalog), set().union(*(set(group) for group in groups["train"])))
        self.assertEqual({3, 4, 5}, {len(row["champions"]) for row in self.rosters})

    def test_fresh_corpus_excludes_all_previous_rosters(self):
        forbidden = {module.roster_key(r["champions"]) for r in self.rosters}
        fresh = module.partition_rosters(self.catalog, self.counts, 73, forbidden)
        self.assertFalse(forbidden & {module.roster_key(r["champions"]) for r in fresh})
        self.assertEqual(len(fresh), sum(self.counts.values()))

    def test_partition_validation_rejects_reordered_roster_reuse(self):
        bad = deepcopy(self.rosters)
        target = next(row for row in bad if row["split"] == "test")
        target["champions"] = list(reversed(bad[0]["champions"]))
        with self.assertRaisesRegex(ValueError, "composition"):
            module.validate_partitions(bad)

    def test_partition_validation_rejects_unseen_identity(self):
        bad = deepcopy(self.rosters)
        next(row for row in bad if row["split"] == "test")["champions"][0] = "set19:unseen"
        with self.assertRaisesRegex(ValueError, "absent from training"):
            module.validate_partitions(bad)

    def test_opponent_pairing_is_bijective_per_slot_and_stays_in_partition(self):
        pairs = module.opponent_pairs(self.rosters, self.catalog)
        self.assertEqual(len(pairs), 240)
        own_count, opponent_count = Counter(), Counter()
        for own, opponent, slot in pairs:
            self.assertEqual(own["split"], opponent["split"])
            self.assertNotEqual(own["id"], opponent["id"])
            self.assertEqual(len(own["champions"]), len(opponent["champions"]))
            self.assertIn(slot, (0, 1))
            own_count[own["id"]] += 1
            opponent_count[opponent["id"]] += 1
        self.assertEqual(set(own_count.values()), {2})
        self.assertEqual(own_count, opponent_count)
        self.assertEqual(len({(a["id"], b["id"]) for a, b, _ in pairs}), len(pairs))

    def test_case_validation_checks_both_sides_and_ids(self):
        train = next(row for row in self.rosters if row["split"] == "train")
        validation = next(row for row in self.rosters if row["split"] == "validation")
        case = {"id": "bad", "split": "train", "own_roster": train["id"],
                "opponent_roster": validation["id"]}
        with self.assertRaisesRegex(ValueError, "different partitions"):
            module.validate_partitions(self.rosters, [case])
        case["opponent_roster"] = "nonexistent"
        with self.assertRaisesRegex(ValueError, "different partitions"):
            module.validate_partitions(self.rosters, [case])
        case["opponent_roster"] = train["id"]
        with self.assertRaisesRegex(ValueError, "distinct composition"):
            module.validate_partitions(self.rosters, [case])

    def test_fixture_coordinates_do_not_overlap_and_use_correct_team_half(self):
        roster = self.rosters[2]["champions"]
        for team in (1, 2):
            for randomized in (False, True):
                positions = module.fixture_positions(roster, self.catalog, team,
                                                     random.Random(9), randomized)
                self.assertEqual(len(positions), len(set(positions)))
                self.assertTrue(all(0 <= x < 7 for x, _ in positions))
                self.assertTrue(all((0 <= y < 4 if team == 1 else 4 <= y < 8)
                                    for _, y in positions))
        a = module.fixture_positions(roster, self.catalog, 1, random.Random(9))
        b = module.fixture_positions(roster, self.catalog, 2, random.Random(9))
        self.assertEqual(a, [(x, 7 - y) for x, y in b])

    def test_invalid_configuration_fails_explicitly(self):
        with self.assertRaisesRegex(ValueError, "nine"):
            module.partition_rosters(self.catalog, {**self.counts, "test": 2}, 73)
        with self.assertRaisesRegex(ValueError, "distinct opponents"):
            module.opponent_pairs(self.rosters, self.catalog, 20)
        with self.assertRaisesRegex(ValueError, "positive integer"):
            module.opponent_pairs(self.rosters, self.catalog, 0)
        with self.assertRaisesRegex(ValueError, "tanks"):
            module.partition_rosters({name: row for name, row in self.catalog.items()
                                      if row["combatRole"] != "Tank"}, self.counts, 73)

    def test_source_owned_augment_layers_excluded_before_splitting_without_mutation(self):
        champions = deepcopy(self.catalog)
        champions["set19:test-0"]["traits"] = ["owned-effect", "ordinary"]
        champions["set19:test-1"]["traits"] = ["owned-anchor"]
        champions["set19:test-2"]["traits"] = ["persistent-only"]
        source = {"augmentLayers": [
            {"id": "layer-a", "effects": [{"trait": "owned-effect"}]},
            {"id": "layer-b", "anchors": [{"trait": "owned-anchor"}]}],
            "persistentOwners": [{"trait": "persistent-only"}]}
        frozen = deepcopy(source)
        pool, excluded, layers = module.scoped_champions(champions, champions, source)
        self.assertEqual(set(champions) - set(pool), {"set19:test-0", "set19:test-1"})
        self.assertIn("set19:test-2", pool)
        self.assertEqual(source, frozen)
        self.assertEqual(layers, {"owned-anchor": ["layer-b"], "owned-effect": ["layer-a"]})
        self.assertEqual(excluded[0]["augment_layers"], ["layer-a"])
        self.assertEqual(excluded[1]["traits"], ["owned-anchor"])
        self.assertTrue(all("projection contract" in row["reason"] for row in excluded))

    def test_complete_source_traits_stars_variants_and_scenario_hashes(self):
        digest = "a" * 64
        manifest = {"runtimeBundle": {}}
        base = {"ruleset": {"set": 19, "patch": "provisional-combat-v1"},
                "bundleSha256": digest, "numericDataPolicy": "allow_provisional_numeric",
                "traitExecution": {"mode": "experimental", "overrides": []}}
        trait = {"provenance": {"sourceDefinitionsSha256": digest},
                 "persistentOwners": [{"native-owned": True}],
                 "definitions": {"value": "unmodified complete native projection"}}
        bindings = {name: {"championApiName": name} for name in self.catalog}
        def resource(source, relative, expected=None):
            return json.dumps(manifest).encode(), {"path": relative, "sha256": digest}
        with patch.object(module, "_resource", side_effect=resource), \
                patch.object(module, "fresh_pilot_scenario", return_value=base), \
                patch.object(module, "_champion_catalog", return_value=(self.catalog, bindings, [])), \
                patch.object(module, "_native_pilot_traits", return_value=trait):
            scenarios, corpus = module.build_corpus(ROOT, seed=73)
        self.assertEqual(len(scenarios), 480)
        self.assertEqual(Counter(c["split"] for c in corpus["scenarios"]),
                         {"train": 320, "validation": 80, "test": 80})
        self.assertEqual(len(corpus["rosters"]), 120)
        self.assertEqual(corpus["schema"], module.SCHEMA)
        for case in corpus["scenarios"]:
            scenario = scenarios[case["id"]]
            self.assertEqual(case["sha256"], module._sha256(module._json_bytes(scenario)))
            self.assertEqual(scenario["combatTraits"], trait)
            self.assertEqual(scenario["bundleSha256"], digest)
            teams = scenario["teams"]
            self.assertEqual([sum(u["star"] == 2 for u in t["units"]) for t in teams],
                             [case["twoStarsPerTeam"]] * 2)
            self.assertTrue(all("items" not in unit for team in teams for unit in team["units"]))
        first = scenarios[corpus["scenarios"][0]["id"]]
        second = scenarios[corpus["scenarios"][1]["id"]]
        self.assertEqual(first["teams"][0], second["teams"][0])
        self.assertNotEqual(first["teams"][1], second["teams"][1])
        first["combatTraits"]["persistentOwners"].clear()
        self.assertEqual(second["combatTraits"], trait)
        self.assertNotIn("schemaVersion", base)

    def test_freeze_writer_preserves_existing_outputs_and_checksums(self):
        scenarios = {"case": {"teams": [{"units": []}]}}
        corpus = {"schema": module.SCHEMA}
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "corpus"
            with patch.object(module, "build_corpus", return_value=(scenarios, corpus)):
                module.write_corpus(ROOT, path)
                original = (path / "case.json").read_bytes()
                with self.assertRaises(FileExistsError):
                    module.write_corpus(ROOT, path)
            self.assertEqual((path / "case.json").read_bytes(), original)
            lines = (path / "SHA256SUMS").read_text().splitlines()
            self.assertEqual(len(lines), 2)
            self.assertIn(module._sha256(original) + "  case.json", lines)


if __name__ == "__main__":
    unittest.main()
