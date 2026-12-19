"""AI scenario authoring fixtures, extracted from the pinned native test helper.

Native reset/admission executes every scenario; this module contains no combat
simulation. The simulator retains its separate test fixture, not an AI API.
"""

from copy import deepcopy
import hashlib
import json
from pathlib import Path


_PILOT_TRAITS = frozenset({
    "Ionic Spark", "Melodic Heart", "Goth", "Swiftstriker", "Hyperpop", "Arcanist",
})


def _digest(value):
    return hashlib.sha256(json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode("utf-8")).hexdigest()


def _native_pilot_traits(source: Path, ruleset, names=_PILOT_TRAITS):
    """Mirror Set19NativeTraitFixture::catalog's complete default projection."""
    relative = "data/definitions/set19/augments/authoring/combat-traits.json"
    original_bytes = (source / relative).read_bytes()
    original = json.loads(original_bytes)
    if original["ruleset"] != ruleset:
        raise ValueError("native pilot trait supplier has a different ruleset")
    for field in ("definitions", "registry"):
        if original[field]["sha256"] != _digest(original[field]["value"]):
            raise ValueError(f"native pilot trait supplier has a stale {field} resource pin")
    if original["registry"]["value"]["definitionSha256"] != original["definitions"]["sha256"]:
        raise ValueError("native pilot trait supplier has a stale registry join")
    for layer in original.get("augmentLayers", []):
        if any(row["trait"] in names
               for section in ("effects", "anchors") for row in layer.get(section, [])):
            raise ValueError("native pilot trait projection cannot omit an owned augment layer")

    result = deepcopy(original)
    result.pop("augmentLayers", None)
    result.pop("persistentOwners", None)
    owners = [row for row in original.get("persistentOwners", []) if row["trait"] in names]
    if owners:
        result["persistentOwners"] = deepcopy(owners)
    definitions = [row for row in original["definitions"]["value"] if row["name"] in names]
    registrations = [row for row in original["registry"]["value"]["traits"]
                     if row["displayName"] in names]
    if ({row["name"] for row in definitions} != names or
            {row["displayName"] for row in registrations} != names):
        raise ValueError("native pilot trait projection requires every exact definition and registry row")
    result["definitions"]["value"] = deepcopy(definitions)
    result["registry"]["value"]["traits"] = deepcopy(registrations)
    result["provenance"].update({
        "reference": relative,
        "sourceDefinitionsSha256": hashlib.sha256(original_bytes).hexdigest(),
        "compilerVersion": "exact-native-trait-test-projection-v1",
        "note": "Exact complete native trait rows and strict dispositions for enrolled fixture champions; "
                "no source fidelity approval or omission promotion.",
    })
    result["definitions"]["sha256"] = _digest(result["definitions"]["value"])
    result["registry"]["value"]["definitionSha256"] = result["definitions"]["sha256"]
    result["registry"]["sha256"] = _digest(result["registry"]["value"])
    return result


def fresh_pilot_scenario(source: Path):
    """Build a new current-bundle starting board, never retag a supplied scenario."""
    source = Path(source)
    manifest_bytes = (source / "data/set19_provisional_combat_pilot_manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    ruleset = manifest["ruleset"]
    if ruleset != {"set": 19, "patch": "provisional-combat-v1"}:
        raise ValueError("synthetic pilot requires the selected Set 19 provisional combat bundle")
    return {
        "ruleset": deepcopy(ruleset),
        "bundleSha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "numericDataPolicy": "allow_provisional_numeric",
        "metadata": {"combatSeed": 889},
        "teams": [
            {"units": [
                {"id": "gwen-a", "champion": "set19:gwen", "star": 2, "position": {"x": 2, "y": 3}},
                {"id": "zeri-a", "champion": "set19:zeri", "star": 2, "position": {"x": 1, "y": 1}},
            ]},
            {"units": [
                {"id": "gwen-b", "champion": "set19:gwen", "star": 2, "position": {"x": 2, "y": 4}},
                {"id": "zeri-b", "champion": "set19:zeri", "star": 2, "position": {"x": 3, "y": 6}},
            ]},
        ],
        "combatTraits": _native_pilot_traits(source, ruleset),
        "traitExecution": {"mode": "experimental", "overrides": []},
    }
