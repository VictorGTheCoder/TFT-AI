#!/usr/bin/env python3
"""Freeze diverse Set 19 positioning scenarios with disjoint roster partitions.

This supplies synthetic inputs, not combat rules or native admission. No fight
outcome participates in roster selection, partitioning, or opponent placement.
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parent
from .native_api import package_root
from .corpus import (
    MANIFEST_PATH, TRAIT_PATH, _champion_catalog, _json_bytes, _resource,
    _sha256, _unit, _native_pilot_traits, fresh_pilot_scenario,
)

SCHEMA = "tft.positioning-generalization-corpus.v1"
SPLITS = ("train", "validation", "test")
ROLES = frozenset({"Tank", "Fighter", "Assassin", "Marksman", "Caster", "Specialist"})
BACKLINE = frozenset({"Marksman", "Caster"})


def scoped_champions(catalog, bindings, trait_source):
    """Limit inputs to the existing complete no-augment projection contract.

    _native_pilot_traits refuses to drop an augment layer owned by a requested
    trait. Exclude those champions before partitioning instead of stripping
    layers/effects, manufacturing augment state, or filtering combat outcomes.
    """
    layer_traits = {}
    for layer in trait_source.get("augmentLayers", []):
        for section in ("effects", "anchors"):
            for row in layer.get(section, []):
                layer_traits.setdefault(row["trait"], set()).add(layer["id"])
    pool, excluded = {}, []
    for identity, champion in sorted(catalog.items()):
        blocked = sorted(set(champion["traits"]) & set(layer_traits))
        reason = ("outside declared cost-1/2 scope" if champion.get("cost") not in (1, 2)
                  else "no native mechanic enrollment" if identity not in bindings
                  else "unsupported source combat role" if champion.get("combatRole") not in ROLES
                  else "owned augment-layer context outside the no-augment projection contract" if blocked
                  else None)
        if reason:
            row = {"id": identity, "reason": reason}
            if blocked and champion.get("cost") in (1, 2) and identity in bindings:
                row.update(traits=blocked, augment_layers=sorted(set().union(
                    *(layer_traits[trait] for trait in blocked))))
            excluded.append(row)
        else:
            pool[identity] = champion
    return pool, excluded, {name: sorted(layers) for name, layers in sorted(layer_traits.items())}


def roster_key(champions):
    """Composition identity ignores stars, items, positions, and scenario IDs."""
    return tuple(sorted(champions))


def partition_rosters(champions, counts, seed, forbidden=()):
    """Generate distinct 3/4/5-unit compositions before any matchup variants.

    Each roster has a tank and a caster/marksman. Least-used training identities
    get a mandatory slot, so the identity-only model can see the whole pool.
    The remaining choices are uniformly sampled from the applicable role pool.
    """
    if set(counts) != set(SPLITS) or any(type(v) is not int or v < 9 for v in counts.values()):
        raise ValueError("each roster partition needs at least nine compositions")
    identities = sorted(champions)
    tanks = [name for name in identities if champions[name]["combatRole"] == "Tank"]
    backline = [name for name in identities if champions[name]["combatRole"] in BACKLINE]
    if len(identities) < 6 or not tanks or not backline:
        raise ValueError("roster pool needs at least six identities, tanks, and backliners")
    if any(not name.startswith("set19:") or champions[name]["combatRole"] not in ROLES
           for name in identities):
        raise ValueError("roster pool must contain source-enrolled Set 19 roles")
    rng, used, frequencies, rosters = random.Random(seed), {roster_key(r) for r in forbidden}, Counter(), []
    for split in SPLITS:
        for index in range(counts[split]):
            size = 3 + index % 3
            for _ in range(20000):
                chosen = []
                if split == "train":
                    low = min(frequencies[name] for name in identities)
                    chosen.append(rng.choice([name for name in identities if frequencies[name] == low]))
                if not any(name in tanks for name in chosen):
                    chosen.append(rng.choice(tanks))
                if not any(name in backline for name in chosen):
                    chosen.append(rng.choice(backline))
                chosen.extend(rng.sample([name for name in identities if name not in chosen],
                                         size - len(chosen)))
                key = roster_key(chosen)
                if key not in used:
                    break
            else:
                raise ValueError("requested roster partitions exhaust the distinct composition pool")
            used.add(key)
            identity = "roster-" + _sha256(_json_bytes(key))[:16]
            rosters.append({"id": identity, "split": split, "champions": list(key)})
            if split == "train":
                frequencies.update(key)
    validate_partitions(rosters)
    training = {name for row in rosters if row["split"] == "train" for name in row["champions"]}
    if training != set(identities):
        raise ValueError("training partition is too small to expose every eligible champion")
    return rosters


def validate_partitions(rosters, scenarios=None):
    """Reject composition overlap on either team, unknown IDs, and OOV holdouts."""
    seen, by_id, identities = {}, {}, {split: set() for split in SPLITS}
    for row in rosters:
        split, identity, key = row["split"], row["id"], roster_key(row["champions"])
        if split not in identities or identity in by_id or key in seen or len(key) != len(set(key)):
            raise ValueError("duplicate/invalid roster identity or composition across partitions")
        seen[key], by_id[identity] = split, row
        identities[split].update(key)
    if not all(identities.values()):
        raise ValueError("all roster partitions must be nonempty")
    if (identities["validation"] | identities["test"]) - identities["train"]:
        raise ValueError("held-out champion identity is absent from training")
    case_ids = set()
    for case in scenarios or []:
        if case["id"] in case_ids:
            raise ValueError("duplicate scenario identity")
        case_ids.add(case["id"])
        for field in ("own_roster", "opponent_roster"):
            if case[field] not in by_id or by_id[case[field]]["split"] != case["split"]:
                raise ValueError("scenario combines rosters from different partitions")
        if case["own_roster"] == case["opponent_roster"]:
            raise ValueError("scenario opponent must be a distinct composition")


def opponent_pairs(rosters, champions, opponents_per_roster=2):
    """Pair same-sized teams within folds using nearby source-cost totals.

    Cost ordering is an input-design heuristic, not an estimate of combat power.
    Cyclic offsets expose every roster on both sides and never use fight results.
    """
    if type(opponents_per_roster) is not int or opponents_per_roster < 1:
        raise ValueError("opponents_per_roster must be a positive integer")
    pairs = []
    for split in SPLITS:
        for size in (3, 4, 5):
            group = [row for row in rosters if row["split"] == split and len(row["champions"]) == size]
            group.sort(key=lambda row: (sum(champions[name]["cost"] for name in row["champions"]), row["id"]))
            if len(group) <= opponents_per_roster:
                raise ValueError("not enough same-sized rosters for distinct opponents")
            offsets = []
            for offset in range(1, len(group)):
                for direction in (offset, -offset):
                    value = direction % len(group)
                    if value and value not in offsets:
                        offsets.append(value)
            for index, own in enumerate(group):
                pairs.extend((own, group[(index + shift) % len(group)], slot)
                             for slot, shift in enumerate(offsets[:opponents_per_roster]))
    return pairs


def fixture_positions(roster, champions, team, rng, randomized=False):
    """Supply starting fixture coordinates; native reset remains authoritative."""
    if team not in (1, 2):
        raise ValueError("fixture requires team 1 or 2")
    if randomized:
        local = rng.sample([(col, row) for row in range(4) for col in range(7)], len(roster))
    else:
        row_by_role = {"Tank": 0, "Fighter": 1, "Assassin": 1,
                       "Specialist": 2, "Caster": 3, "Marksman": 3}
        columns = {row: rng.sample(range(7), 7) for row in range(4)}
        local = [(columns[row_by_role[champions[name]["combatRole"]]].pop(),
                  row_by_role[champions[name]["combatRole"]]) for name in roster]
    return [(col, 3 - row if team == 1 else 4 + row) for col, row in local]


def build_corpus(source_root, *, seed=20261219, train_rosters=80,
                 validation_rosters=20, test_rosters=20, opponents_per_roster=2, exclude_corpora=()):
    source = Path(source_root)
    raw_manifest, manifest_identity = _resource(source, MANIFEST_PATH)
    manifest = json.loads(raw_manifest)
    base = fresh_pilot_scenario(source)
    if base["bundleSha256"] != manifest_identity["sha256"]:
        raise ValueError("source manifest changed during generation")
    catalog, bindings, resources = _champion_catalog(source, manifest)
    raw_traits, traits_identity = _resource(source, TRAIT_PATH)
    resources = [manifest_identity, *resources, traits_identity]
    pool, excluded, layer_traits = scoped_champions(catalog, bindings, json.loads(raw_traits))
    counts = {"train": train_rosters, "validation": validation_rosters, "test": test_rosters}
    forbidden, exclusion_hashes = set(), []
    for directory in exclude_corpora:
        # The old corpus must itself be complete and hash-valid.
        from .positioning_generalization import load_corpus
        previous, _ = load_corpus(directory)
        forbidden.update(roster_key(row["champions"]) for row in previous["rosters"])
        exclusion_hashes.append(_sha256((Path(directory) / "corpus.json").read_bytes()))
    rosters = partition_rosters(pool, counts, seed, forbidden)
    if any(roster_key(row["champions"]) in forbidden for row in rosters):
        raise ValueError("previous experiment roster leaked into new corpus")
    pairs = opponent_pairs(rosters, pool, opponents_per_roster)
    scenarios, cases, trait_cache = {}, [], {}
    for pair_index, (own, opponent, opponent_slot) in enumerate(pairs):
        rng = random.Random(seed + 100000 + pair_index)
        size = len(own["champions"])
        # Equal numbers of two-star units avoid confounding size/star budgets;
        # which champions are upgraded varies independently on the two teams.
        two_stars = pair_index % (size + 1)
        own_two = set(rng.sample(own["champions"], two_stars))
        opponent_two = set(rng.sample(opponent["champions"], two_stars))
        a_positions = fixture_positions(own["champions"], pool, 1, rng)
        structured_b = fixture_positions(opponent["champions"], pool, 2, rng)
        random_b = fixture_positions(opponent["champions"], pool, 2, rng, True)
        if random_b == structured_b:
            random_b = random_b[1:] + random_b[:1]
        names = frozenset(trait for name in own["champions"] + opponent["champions"]
                          for trait in pool[name]["traits"])
        if names not in trait_cache:
            traits = _native_pilot_traits(source, base["ruleset"], names)
            if traits["provenance"]["sourceDefinitionsSha256"] != traits_identity["sha256"]:
                raise ValueError("source traits changed during generation")
            trait_cache[names] = traits
        for variant, b_positions in (("structured", structured_b), ("random", random_b)):
            case_id = f"{own['split']}-{pair_index:04d}-{variant}"
            scenario = deepcopy(base)
            scenario["schemaVersion"] = 1
            scenario["metadata"] = {"generatorSeed": seed, "combatSeed": 0}
            scenario["teams"] = []
            for team, roster, upgraded, positions in (
                    (1, own["champions"], own_two, a_positions),
                    (2, opponent["champions"], opponent_two, b_positions)):
                scenario["teams"].append({"units": [
                    _unit(name.removeprefix("set19:"), 2 if name in upgraded else 1, position, team, index)
                    for index, (name, position) in enumerate(zip(roster, positions), 1)]})
            scenario["combatTraits"] = deepcopy(trait_cache[names])
            scenarios[case_id] = scenario
            cases.append({"id": case_id, "file": case_id + ".json",
                          "sha256": _sha256(_json_bytes(scenario)), "split": own["split"],
                          "own_roster": own["id"], "opponent_roster": opponent["id"],
                          "opponent_slot": opponent_slot, "variant": variant,
                          "teamSizes": [size, size], "twoStarsPerTeam": two_stars,
                          "traits": sorted(names)})
    validate_partitions(rosters, cases)
    for resource in resources:
        _resource(source, resource["path"], resource["sha256"])
    generator_paths = [Path(__file__), ROOT / "corpus.py",
                       ROOT / "_synthetic_scenarios.py"]
    corpus = {
        "schema": SCHEMA, "seed": seed, "ruleset": deepcopy(base["ruleset"]),
        "bundleSha256": base["bundleSha256"], "sourceResources": resources,
        "generatorSources": [{"path": str(path.relative_to(ROOT)), "sha256": _sha256(path.read_bytes())}
                             for path in generator_paths],
        "config": {"roster_counts": counts, "team_sizes": [3, 4, 5],
                   "opponents_per_roster": opponents_per_roster, "variants": ["structured", "random"],
                   "excluded_corpus_sha256": exclusion_hashes,
                   "champion_costs": [1, 2], "stars": [1, 2], "equipment": "none",
                   "unsupported_augment_trait_layers": layer_traits},
        "design": {
            "partition": "Whole champion-multiset roster, ignoring stars/items/layout/unit IDs; both teams stay within one split.",
            "selection": "Input design only; no combat outcome filtering or held-out tuning.",
            "coverage": "Every held-out champion identity occurs in training; each roster is used on both sides.",
            "pairing": "Same size and equal two-star counts, nearby source-cost totals; not a power or win-rate guarantee.",
            "positions": "Authored fixture hypotheses, validated separately through native admission/action masks.",
            "scope": "Synthetic small-board positioning, cost 1/2, no items or augments; owned augment-layer traits excluded before splitting, complete remaining native trait context retained.",
            "fidelity": "Provisional source-pinned simulator task; native admission and production fidelity remain separate gates.",
        },
        "champions": [{"id": name, "role": pool[name]["combatRole"], "cost": pool[name]["cost"],
                       "traits": deepcopy(pool[name]["traits"]), "mechanicBinding": deepcopy(bindings[name])}
                      for name in sorted(pool)],
        "excluded_champions": excluded, "rosters": rosters, "scenarios": cases,
    }
    return scenarios, corpus


def write_corpus(source_root, destination, **kwargs):
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError("frozen corpus output already exists: " + str(destination))
    scenarios, corpus = build_corpus(source_root, **kwargs)
    destination.mkdir(parents=True, exist_ok=False)
    payloads = {case_id + ".json": _json_bytes(value) for case_id, value in scenarios.items()}
    payloads["corpus.json"] = _json_bytes(corpus)
    for name, payload in payloads.items():
        with (destination / name).open("xb") as stream:
            stream.write(payload)
    with (destination / "SHA256SUMS").open("x", encoding="utf-8", newline="\n") as stream:
        stream.write("".join(_sha256(payload) + "  " + name + "\n"
                             for name, payload in sorted(payloads.items())))
    return corpus


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=None)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261219)
    parser.add_argument("--exclude-corpus", type=Path, action="append", default=[],
                        help="exclude every roster from a previous frozen corpus")
    parser.add_argument("--train-rosters", type=int, default=80)
    parser.add_argument("--validation-rosters", type=int, default=20)
    parser.add_argument("--test-rosters", type=int, default=20)
    parser.add_argument("--opponents-per-roster", type=int, default=2)
    args = parser.parse_args(argv)
    corpus = write_corpus(args.source_root or package_root(), args.out, seed=args.seed,
                          train_rosters=args.train_rosters, validation_rosters=args.validation_rosters,
                          test_rosters=args.test_rosters, opponents_per_roster=args.opponents_per_roster,
                          exclude_corpora=args.exclude_corpus)
    print(json.dumps({"directory": str(args.out), "schema": corpus["schema"],
                      "scenarios": len(corpus["scenarios"]), "rosters": len(corpus["rosters"]),
                      "champions": len(corpus["champions"]), "nativeAdmission": "required before training"}))


if __name__ == "__main__":
    main()
