#!/usr/bin/env python3
"""Contracts for the fixed, source-pinned Set 19 positioning experiment corpus."""

from copy import deepcopy
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]
from tft_ai.native_api import package_root
SOURCE_ROOT = package_root()
from tft_ai import corpus

EXPECTED_CASES = {
    "marksman-screen-protected", "marksman-screen-exposed",
    "caster-screen-protected", "caster-screen-exposed",
    "line-pressure-grouped", "line-pressure-split",
    "beach-anchor-near", "beach-anchor-distant",
}


def read_json(path):
    return json.loads(path.read_bytes())


def copied_source(destination):
    """Copy only source inputs consumed by this generator for corruption tests."""
    manifest = read_json(SOURCE_ROOT / corpus.MANIFEST_PATH)
    names = [corpus.MANIFEST_PATH, corpus.TRAIT_PATH]
    names.extend("data/" + row["path"]
                 for row in manifest["runtimeBundle"]["resources"]["champions"])
    for name in names:
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(SOURCE_ROOT / name, target)
    return destination


class PositioningCorpusTests(unittest.TestCase):
    def setUp(self):
        self.scenarios, self.manifest = corpus.build_corpus(SOURCE_ROOT)

    def test_fixed_eight_case_design_and_four_families(self):
        self.assertEqual(set(self.scenarios), EXPECTED_CASES)
        self.assertEqual(self.manifest["schemaId"], "tft.positioning-corpus.v1")
        self.assertEqual(self.manifest["design"]["familyCount"], 4)
        families = {}
        for case in self.manifest["scenarios"]:
            families.setdefault(case["family"], []).append(case)
        self.assertEqual(sorted(len(cases) for cases in families.values()), [2, 2, 2, 2])
        self.assertEqual({tuple(row["teamSizes"]) for row in self.manifest["scenarios"]},
                         {(2, 2), (3, 3), (4, 4)})
        self.assertIn("retain every case", self.manifest["design"]["selection"])

    def test_families_differ_only_in_owned_positions(self):
        grouped = {}
        for case in self.manifest["scenarios"]:
            grouped.setdefault(case["family"], []).append(self.scenarios[case["id"]])
        own_rosters = set()
        for left, right in grouped.values():
            self.assertNotEqual(left, right)
            self.assertEqual(left["teams"][1], right["teams"][1])
            own_rosters.add(tuple(unit["champion"] for unit in left["teams"][0]["units"]))
            without_positions = []
            for scenario in (left, right):
                value = deepcopy(scenario)
                for unit in value["teams"][0]["units"]:
                    del unit["position"]
                without_positions.append(value)
            self.assertEqual(*without_positions)
        self.assertEqual(len(own_rosters), 4)

    def test_supplied_geometry_and_stars_are_well_formed(self):
        stars = set()
        for scenario in self.scenarios.values():
            for team_index, team in enumerate(scenario["teams"]):
                positions, identities = set(), set()
                for unit in team["units"]:
                    self.assertEqual(set(unit), {"id", "champion", "star", "position"})
                    self.assertNotIn(unit["id"], identities)
                    identities.add(unit["id"])
                    x, y = unit["position"]["x"], unit["position"]["y"]
                    self.assertIn(x, range(7))
                    self.assertIn(y, range(4 * team_index, 4 * team_index + 4))
                    self.assertNotIn((x, y), positions)
                    positions.add((x, y))
                    self.assertIn(unit["star"], (1, 2))
                    stars.add(unit["star"])
        self.assertEqual(stars, {1, 2})

    def test_every_champion_uses_current_declared_mechanic_enrollment(self):
        source_manifest = read_json(SOURCE_ROOT / corpus.MANIFEST_PATH)
        bindings = {row["championApiName"]: row
                    for row in source_manifest["runtimeBundle"]["mechanicBindings"]}
        champions = {}
        for row in source_manifest["runtimeBundle"]["resources"]["champions"]:
            champions.update({unit["apiName"]: unit
                              for unit in read_json(SOURCE_ROOT / "data" / row["path"])})
        used = {unit["champion"] for scenario in self.scenarios.values()
                for team in scenario["teams"] for unit in team["units"]}
        self.assertEqual(used, {row["id"] for row in self.manifest["champions"]})
        for row in self.manifest["champions"]:
            self.assertEqual(row["mechanicBinding"], bindings[row["id"]])
            self.assertEqual(row["role"], champions[row["id"]]["combatRole"])
            self.assertEqual(row["traits"], champions[row["id"]]["traits"])
            self.assertGreater(champions[row["id"]]["cost"], 0)

    def test_complete_trait_rows_are_preserved_even_when_inactive(self):
        authored = read_json(SOURCE_ROOT / corpus.TRAIT_PATH)
        definitions = {row["name"]: row for row in authored["definitions"]["value"]}
        registry = {row["displayName"]: row for row in authored["registry"]["value"]["traits"]}
        champion_traits = {row["id"]: row["traits"] for row in self.manifest["champions"]}
        for scenario in self.scenarios.values():
            names = {trait for team in scenario["teams"] for unit in team["units"]
                     for trait in champion_traits[unit["champion"]]}
            projection = scenario["combatTraits"]
            self.assertEqual({row["name"] for row in projection["definitions"]["value"]}, names)
            self.assertEqual({row["displayName"] for row in projection["registry"]["value"]["traits"]}, names)
            for row in projection["definitions"]["value"]:
                self.assertEqual(row, definitions[row["name"]])
            for row in projection["registry"]["value"]["traits"]:
                self.assertEqual(row, registry[row["displayName"]])
            self.assertEqual(scenario["traitExecution"], {"mode": "experimental", "overrides": []})

    def test_source_pins_and_caller_consent_boundary_are_explicit(self):
        pin = hashlib.sha256((SOURCE_ROOT / corpus.MANIFEST_PATH).read_bytes()).hexdigest()
        self.assertEqual(self.manifest["bundleSha256"], pin)
        for scenario in self.scenarios.values():
            self.assertEqual(scenario["bundleSha256"], pin)
            self.assertEqual(scenario["ruleset"], {"set": 19, "patch": "provisional-combat-v1"})
            self.assertEqual(scenario["numericDataPolicy"], "allow_provisional_numeric")
        for resource in self.manifest["sourceResources"]:
            self.assertEqual(resource["sha256"],
                             hashlib.sha256((SOURCE_ROOT / resource["path"]).read_bytes()).hexdigest())
            self.assertFalse(Path(resource["path"]).is_absolute())
        self.assertIn("Required separately", self.manifest["design"]["nativeAdmission"])

    def test_generation_is_repeatable_and_has_independent_mutable_outputs(self):
        again, manifest = corpus.build_corpus(SOURCE_ROOT)
        self.assertEqual(again, self.scenarios)
        self.assertEqual(manifest, self.manifest)
        self.scenarios["marksman-screen-protected"]["teams"][1]["units"][0]["star"] = 3
        self.scenarios["marksman-screen-protected"]["combatTraits"]["definitions"]["value"].clear()
        self.manifest["champions"][0]["traits"].clear()
        self.assertEqual(again["marksman-screen-exposed"]["teams"][1],
                         self.scenarios["marksman-screen-exposed"]["teams"][1])
        self.assertTrue(self.scenarios["marksman-screen-exposed"]["combatTraits"]["definitions"]["value"])
        self.assertTrue(manifest["champions"][0]["traits"])

    def test_publication_hashes_match_exact_written_bytes(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "frozen"
            written = corpus.write_corpus(SOURCE_ROOT, output)
            self.assertEqual(written, read_json(output / "corpus.json"))
            self.assertEqual(set(path.name for path in output.iterdir()),
                             {case + ".json" for case in EXPECTED_CASES} | {"corpus.json", "SHA256SUMS"})
            for case in written["scenarios"]:
                data = (output / case["file"]).read_bytes()
                self.assertEqual(hashlib.sha256(data).hexdigest(), case["sha256"])
                self.assertEqual(json.loads(data), self.scenarios[case["id"]])
            for line in (output / "SHA256SUMS").read_text().splitlines():
                digest, name = line.split("  ")
                self.assertEqual(digest, hashlib.sha256((output / name).read_bytes()).hexdigest())

    def test_published_corpus_cannot_be_overwritten(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "frozen"
            corpus.write_corpus(SOURCE_ROOT, output)
            before = {path.name: path.read_bytes() for path in output.iterdir()}
            with self.assertRaises(FileExistsError):
                corpus.write_corpus(SOURCE_ROOT, output)
            self.assertEqual(before, {path.name: path.read_bytes() for path in output.iterdir()})

    def test_corrupted_champion_resource_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            source = copied_source(Path(temporary))
            manifest = read_json(source / corpus.MANIFEST_PATH)
            path = source / "data" / manifest["runtimeBundle"]["resources"]["champions"][0]["path"]
            path.write_bytes(path.read_bytes() + b" ")
            with self.assertRaisesRegex(ValueError, "resource hash mismatch"):
                corpus.build_corpus(source)

    def test_missing_or_duplicate_mechanic_enrollment_is_rejected(self):
        for duplicate in (False, True):
            with self.subTest(duplicate=duplicate), tempfile.TemporaryDirectory() as temporary:
                source = copied_source(Path(temporary))
                path = source / corpus.MANIFEST_PATH
                manifest = read_json(path)
                rows = manifest["runtimeBundle"]["mechanicBindings"]
                selected = next(row for row in rows if row["championApiName"] == "set19:ashe")
                if duplicate:
                    rows.append(deepcopy(selected))
                else:
                    rows.remove(selected)
                path.write_text(json.dumps(manifest), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "mechanic enrollment"):
                    corpus.build_corpus(source)

    def test_stale_trait_payload_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            source = copied_source(Path(temporary))
            path = source / corpus.TRAIT_PATH
            payload = read_json(path)
            payload["definitions"]["value"][0]["description"] += " changed without a new pin"
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "stale definitions resource pin"):
                corpus.build_corpus(source)

    def test_required_owned_augment_layer_cannot_be_silently_dropped(self):
        with tempfile.TemporaryDirectory() as temporary:
            source = copied_source(Path(temporary))
            path = source / corpus.TRAIT_PATH
            payload = read_json(path)
            payload["augmentLayers"].append({"effects": [{"trait": "Beach Pop"}]})
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "cannot omit an owned augment layer"):
                corpus.build_corpus(source)

    def test_manifest_change_during_fresh_construction_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            source = copied_source(Path(temporary))
            original = corpus.fresh_pilot_scenario

            def changed_manifest(root):
                path = root / corpus.MANIFEST_PATH
                path.write_bytes(path.read_bytes() + b" ")
                return original(root)

            with mock.patch.object(corpus, "fresh_pilot_scenario", side_effect=changed_manifest):
                with self.assertRaisesRegex(ValueError, "manifest changed during generation"):
                    corpus.build_corpus(source)

    def test_trait_change_during_projection_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            source = copied_source(Path(temporary))
            original = corpus._native_pilot_traits

            def changed_traits(root, ruleset, names):
                path = root / corpus.TRAIT_PATH
                path.write_bytes(path.read_bytes() + b" ")
                return original(root, ruleset, names)

            with mock.patch.object(corpus, "_native_pilot_traits", side_effect=changed_traits):
                with self.assertRaisesRegex(ValueError, "traits changed during generation"):
                    corpus.build_corpus(source)

    def test_resource_change_after_its_initial_read_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            source = copied_source(Path(temporary))
            original = corpus._native_pilot_traits
            manifest = read_json(source / corpus.MANIFEST_PATH)
            path = source / "data" / manifest["runtimeBundle"]["resources"]["champions"][0]["path"]

            def changed_champions(root, ruleset, names):
                result = original(root, ruleset, names)
                path.write_bytes(path.read_bytes() + b" ")
                return result

            with mock.patch.object(corpus, "_native_pilot_traits", side_effect=changed_champions):
                with self.assertRaisesRegex(ValueError, "resource hash mismatch"):
                    corpus.build_corpus(source)


if __name__ == "__main__":
    unittest.main()
