#!/usr/bin/env python3
"""Build a fixed synthetic positioning corpus from current pinned Set 19 data.

The layouts are design hypotheses, not outcome-selected examples. Every family
keeps both layouts even if development fights are flat or contradict its labels.
Native scenario admission remains mandatory before evaluating generated boards.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
from typing import Any


ROOT = Path(__file__).resolve().parent
from ._synthetic_scenarios import _native_pilot_traits, fresh_pilot_scenario
from .native_api import package_root


SCHEMA = "tft.positioning-corpus.v1"
CORPUS_ID = "set19-positioning-diversity-v1"
MANIFEST_PATH = "data/set19_provisional_combat_pilot_manifest.json"
TRAIT_PATH = "data/definitions/set19/augments/authoring/combat-traits.json"

# Positions below are supplied fixture coordinates, not a legal-action model.
# The native reset and v2 action mask remain the authoritative geometry checks.
FAMILIES = (
    {
        "id": "marksman-screen",
        "own": (("taric", 2), ("ashe", 2)),
        "opponent": (("elise", 2, 2, 4), ("yunara", 2, 3, 7)),
        "layouts": (("protected", ((2, 3), (2, 0))),
                    ("exposed", ((0, 0), (2, 3)))),
        "rationale": "Compare a tank screening a long-range marksman with the marksman exposed at the front.",
    },
    {
        "id": "caster-screen",
        "own": (("annie", 2), ("lux", 2), ("yunara", 1)),
        "opponent": (("lillia", 2, 3, 4), ("katarina", 2, 1, 4), ("tristana", 2, 5, 7)),
        "layouts": (("protected", ((3, 3), (1, 0), (5, 0))),
                    ("exposed", ((1, 0), (3, 3), (4, 3)))),
        "rationale": "Compare caster and marksman exposure against a fixed mixed melee/ranged opponent; retain the three-holder Ionic Spark effect.",
    },
    {
        "id": "line-pressure",
        "own": (("lillia", 2), ("renata-glasc", 2), ("ashe", 2)),
        "opponent": (("annie", 2, 3, 4), ("lux", 2, 2, 7), ("yunara", 2, 5, 7)),
        "layouts": (("grouped", ((2, 3), (2, 1), (3, 1))),
                    ("split", ((3, 3), (0, 0), (6, 0)))),
        "rationale": "Compare grouped backliners with separated flanks against a fixed beam caster; range, travel and target changes may compete.",
    },
    {
        "id": "beach-anchor",
        "own": (("taric", 2), ("renekton", 2), ("ashe", 1), ("zoe", 1)),
        "opponent": (("annie", 2, 2, 4), ("elise", 2, 4, 4),
                     ("lux", 1, 1, 7), ("yunara", 1, 5, 7)),
        "layouts": (("near", ((2, 3), (3, 3), (1, 2), (3, 2))),
                    ("distant", ((0, 3), (6, 3), (0, 0), (6, 0)))),
        "rationale": "Compare proximity to the source-authored default Beach Pop instrument with distant flanks, preserving its complete trait program.",
    },
)


def _json_bytes(value: Any) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2,
                       allow_nan=False) + "\n").encode("utf-8")


def _sha256(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _resource(source: Path, relative: str, expected: str | None = None):
    path = source / relative
    if Path(relative).is_absolute() or ".." in Path(relative).parts:
        raise ValueError("corpus source resource must stay beneath its source root")
    data = path.read_bytes()
    digest = _sha256(data)
    if expected is not None and digest != expected:
        raise ValueError("corpus source resource hash mismatch: " + relative)
    return data, {"path": relative, "sha256": digest}


def _champion_catalog(source: Path, manifest):
    champions = {}
    resources = []
    for resource in manifest["runtimeBundle"]["resources"]["champions"]:
        data, identity = _resource(source, "data/" + resource["path"], resource["sha256"])
        resources.append(identity)
        for champion in json.loads(data):
            identity = champion["apiName"]
            if identity in champions:
                raise ValueError("duplicate native champion identity: " + identity)
            champions[identity] = champion
    bindings = {}
    for binding in manifest["runtimeBundle"]["mechanicBindings"]:
        identity = binding["championApiName"]
        if identity in bindings:
            raise ValueError("duplicate native mechanic enrollment: " + identity)
        bindings[identity] = binding
    return champions, bindings, resources


def _unit(name, star, position, team, index):
    return {"id": f"team-{team}-{index}-{name}", "champion": "set19:" + name,
            "star": star, "position": {"x": position[0], "y": position[1]}}


def build_corpus(source_root: Path):
    """Return independent scenario objects and a deterministic provenance manifest.

    Resource and enrollment checks establish the supplied source declaration;
    they do not replace native compiled-bundle admission or prove game fidelity.
    No combat results, ranking, or evaluation seeds are consumed here.
    """
    source = Path(source_root)
    raw_manifest, manifest_identity = _resource(source, MANIFEST_PATH)
    manifest = json.loads(raw_manifest)
    base = fresh_pilot_scenario(source)
    if base["bundleSha256"] != manifest_identity["sha256"]:
        raise ValueError("corpus source manifest changed during generation")
    champions, bindings, resources = _champion_catalog(source, manifest)
    _, traits_identity = _resource(source, TRAIT_PATH)
    resources = [manifest_identity, *resources, traits_identity]
    used = set()
    scenarios, cases = {}, []
    for family in FAMILIES:
        opponent = [_unit(name, star, (x, y), 2, index)
                    for index, (name, star, x, y) in enumerate(family["opponent"], 1)]
        roster = {"set19:" + name for name, _ in family["own"]}
        roster.update(unit["champion"] for unit in opponent)
        for identity in sorted(roster):
            if identity not in champions or identity not in bindings:
                raise ValueError("corpus champion lacks native mechanic enrollment: " + identity)
            if champions[identity].get("cost", 0) <= 0:
                raise ValueError("corpus requires positive-cost supplied roster units: " + identity)
        used.update(roster)
        names = frozenset(trait for identity in roster for trait in champions[identity]["traits"])
        # This shared constructor verifies complete source rows and retains
        # unsupported/persistent dispositions; it rejects omitted augment layers.
        trait_fixture = _native_pilot_traits(source, base["ruleset"], names)
        if trait_fixture["provenance"]["sourceDefinitionsSha256"] != traits_identity["sha256"]:
            raise ValueError("corpus source traits changed during generation")
        for layout, positions in family["layouts"]:
            case_id = family["id"] + "-" + layout
            if len(positions) != len(family["own"]):
                raise ValueError("every declared corpus unit needs one supplied position")
            scenario = deepcopy(base)
            scenario["schemaVersion"] = 1
            scenario["metadata"] = {"generatorSeed": 20261214, "combatSeed": 0}
            scenario["teams"] = [
                {"units": [_unit(name, star, position, 1, index)
                           for index, ((name, star), position) in enumerate(
                               zip(family["own"], positions), 1)]},
                {"units": deepcopy(opponent)},
            ]
            scenario["combatTraits"] = deepcopy(trait_fixture)
            scenarios[case_id] = scenario
            cases.append({
                "id": case_id, "file": case_id + ".json", "family": family["id"],
                "layoutHypothesis": layout, "rationale": family["rationale"],
                "sha256": _sha256(_json_bytes(scenario)), "traits": sorted(names),
                "teamSizes": [len(team["units"]) for team in scenario["teams"]],
            })
    # The helpers above deliberately reopen source files. Reject a mixed-source
    # experiment if a resource changed after its pinned bytes were captured.
    for resource in resources:
        _resource(source, resource["path"], resource["sha256"])
    source_files = [Path(__file__), ROOT / "_synthetic_scenarios.py"]
    generator_sources = [{"path": str(path.relative_to(ROOT)), "sha256": _sha256(path.read_bytes())}
                         for path in source_files]
    corpus = {
        "schemaId": SCHEMA, "corpusId": CORPUS_ID,
        "ruleset": deepcopy(base["ruleset"]), "bundleSha256": base["bundleSha256"],
        "sourceResources": resources, "generatorSources": generator_sources,
        "design": {
            "kind": "fixed_synthetic_layout_hypotheses", "familyCount": len(FAMILIES),
            "selection": "Declared before development or held-out combat outcomes; retain every case.",
            "comparisonUnit": "Each family shares one roster and fixed opponent; its two layouts are correlated.",
            "nativeAdmission": "Required separately with current-caller provisional numeric consent.",
            "scope": "Combat-only, no equipment, augments, numeric overrides, full-game state or production-fidelity claim.",
            "evaluation": "Freeze this manifest and all inputs before held-out evaluation; development, search and held-out seeds must be disjoint.",
        },
        "champions": [{"id": identity, "role": champions[identity]["combatRole"],
                       "traits": deepcopy(champions[identity]["traits"]),
                       "mechanicBinding": deepcopy(bindings[identity])}
                      for identity in sorted(used)],
        "scenarios": cases,
    }
    return scenarios, corpus


def write_corpus(source_root: Path, destination: Path):
    """Write a new directory only; a frozen corpus is never overwritten."""
    scenarios, corpus = build_corpus(source_root)
    payloads = {case_id + ".json": _json_bytes(value) for case_id, value in scenarios.items()}
    payloads["corpus.json"] = _json_bytes(corpus)
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    for name, data in payloads.items():
        with (destination / name).open("xb") as stream:
            stream.write(data)
    checksums = "".join(_sha256(data) + "  " + name + "\n"
                        for name, data in sorted(payloads.items()))
    with (destination / "SHA256SUMS").open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(checksums)
    return corpus


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=None)
    parser.add_argument("--out", type=Path, required=True, help="new, nonexistent output directory")
    args = parser.parse_args(argv)
    corpus = write_corpus(args.source_root or package_root(), args.out)
    print(json.dumps({"directory": str(args.out), "corpusId": corpus["corpusId"],
                      "scenarios": len(corpus["scenarios"]),
                      "nativeAdmission": "required before evaluation"}))


if __name__ == "__main__":
    main()
