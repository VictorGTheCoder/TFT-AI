"""Generate a reproducible Set 19 early-game composition matchup corpus.

The catalog deliberately samples the large legal roster space. Every generated
composition is compared against every other composition in both board-side
orientations. Compact matchup records retain native item identities; callers
materialize each record with the pinned scenario context before native reset.
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import random
from typing import Any

from .corpus import (
    MANIFEST_PATH, TRAIT_PATH, _champion_catalog, _json_bytes, _native_pilot_traits,
    _resource, _sha256, fresh_pilot_scenario,
)
from .native_api import package_root


SCHEMA = "tft.early-game-matchup-corpus.v1"
SIZES = (3, 4, 5, 6)
ROLES = frozenset({"Tank", "Fighter", "Assassin", "Marksman", "Caster", "Specialist"})
FRONTLINE = frozenset({"Tank", "Fighter"})
BACKLINE = frozenset({"Marksman", "Caster"})


def _component_catalog(source: Path, manifest: dict[str, Any]):
    resource = manifest["runtimeBundle"]["resources"].get("items")
    if not resource:
        raise ValueError("the pinned Set 19 bundle has no combat item resource")
    raw, identity = _resource(source, "data/" + resource["path"], resource["sha256"])
    values = json.loads(raw)
    components = sorted(row["name"] for row in values if row.get("category") == "component")
    if len(components) < 8:
        raise ValueError("the pinned Set 19 bundle lacks the expected item components")
    return components, identity


def _json_line(value: Any) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True,
                       separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")


def _eligible_champions(catalog, bindings, trait_source):
    augment_traits = {
        row["trait"]
        for layer in trait_source.get("augmentLayers", [])
        for section in ("effects", "anchors")
        for row in layer.get(section, [])
    }
    pool, excluded = {}, []
    for identity, champion in sorted(catalog.items()):
        blocked = sorted(set(champion.get("traits", [])) & augment_traits)
        reason = None
        if champion.get("cost") not in (1, 2, 3):
            reason = "outside cost-1/2/3 scope"
        elif identity not in bindings:
            reason = "no native mechanic enrollment"
        elif champion.get("combatRole") not in ROLES:
            reason = "unsupported native combat role"
        elif blocked:
            reason = "trait is owned by a special augment layer"
        if reason:
            excluded.append({"id": identity, "reason": reason, "traits": blocked})
        else:
            pool[identity] = champion
    if len(pool) < 10:
        raise ValueError("eligible champion pool is too small for a useful catalog")
    return pool, excluded


def _roster_catalog(pool, count: int, seed: int):
    if type(count) is not int or count < 16:
        raise ValueError("catalog needs at least 16 compositions")
    rng = random.Random(seed)
    identities = sorted(pool)
    front = [name for name in identities if pool[name]["combatRole"] in FRONTLINE]
    back = [name for name in identities if pool[name]["combatRole"] in BACKLINE]
    if not front or not back:
        raise ValueError("eligible pool needs frontline and backline champions")
    uses = Counter()
    seen = set()
    compositions = []
    component_counts = ([0] * (count // 10) + [1] * (count // 10) +
                        [2] * (count // 10) + [3] * (3 * count // 10) +
                        [4] * (2 * count // 10) + [5] * (2 * count // 10))
    if len(component_counts) != count:
        # Keep the exact mean at three for any requested count.
        component_counts = [0, 1, 2, 3, 4, 5] * (count // 6)
        component_counts += [3] * (count - len(component_counts))
        delta = 3 * count - sum(component_counts)
        for index in range(count - len(component_counts), count):
            component_counts[index] = 3
        if delta:
            for index in range(count):
                change = 1 if delta > 0 else -1
                if 0 <= component_counts[index] + change <= 5:
                    component_counts[index] += change
                    delta -= change
                    if not delta:
                        break
        if delta:
            raise ValueError("could not construct a mean-three component schedule")
    rng.shuffle(component_counts)

    for index in range(count):
        size = SIZES[index % len(SIZES)]
        for _ in range(50000):
            least_front = min(uses[name] for name in front)
            least_back = min(uses[name] for name in back)
            chosen = [rng.choice([name for name in front if uses[name] == least_front])]
            chosen.append(rng.choice([name for name in back if name not in chosen and uses[name] == least_back]))
            remaining = [name for name in identities if name not in chosen]
            weights = [1.0 / (1 + uses[name]) for name in remaining]
            while len(chosen) < size:
                name = rng.choices(remaining, weights=weights, k=1)[0]
                at = remaining.index(name)
                remaining.pop(at)
                weights.pop(at)
                chosen.append(name)
            key = tuple(sorted(chosen))
            if key not in seen:
                break
        else:
            raise ValueError("requested catalog exhausted the unique composition pool")
        seen.add(key)
        uses.update(key)
        stars = {}
        for name in key:
            cost = pool[name]["cost"]
            chance = {1: 0.22, 2: 0.12, 3: 0.01}[cost]
            stars[name] = 2 if rng.random() < chance else 1
        compositions.append({
            "id": f"early-{index:04d}",
            "champions": list(key),
            "stars": stars,
            "components": component_counts[index],
        })
    return compositions


def _assign_components(compositions, components, seed):
    rng = random.Random(seed ^ 0xE19C0A)
    for comp in compositions:
        by_unit = {name: [] for name in comp["champions"]}
        for _ in range(comp["components"]):
            eligible = [name for name, items in by_unit.items() if len(items) < 3]
            name = rng.choice(eligible)
            by_unit[name].append(rng.choice(components))
        comp["items"] = {name: by_unit[name] for name in comp["champions"] if by_unit[name]}


def _positions(comp, pool, team, seed):
    rng = random.Random(seed)
    cols = {row: rng.sample(range(7), 7) for row in range(4)}
    row_for = {"Tank": 0, "Fighter": 1, "Assassin": 1,
               "Specialist": 2, "Caster": 3, "Marksman": 3}
    result = []
    for name in comp["champions"]:
        row = row_for[pool[name]["combatRole"]]
        x = cols[row].pop()
        y = 3 - row if team == 1 else 4 + row
        result.append((x, y))
    return result


def _scenario_unit(name, comp, position, index):
    return {
        "id": f"{comp['id']}-{index}-{name.removeprefix('set19:')}",
        "champion": name,
        "star": comp["stars"][name],
        "position": {"x": position[0], "y": position[1]},
        "items": list(comp["items"].get(name, [])),
    }


def materialize_scenario(source_root: Path, matchup: dict[str, Any]):
    """Restore the shared pinned scenario context around one compact matchup."""
    source = Path(source_root)
    base = fresh_pilot_scenario(source)
    manifest = json.loads((source / MANIFEST_PATH).read_text(encoding="utf-8"))
    champion_catalog, _, _ = _champion_catalog(source, manifest)
    names = frozenset(
        trait
        for team in matchup["teams"]
        for unit in team["units"]
        for trait in champion_catalog[unit["champion"]]["traits"]
    )
    base["schemaVersion"] = 1
    base["metadata"] = deepcopy(matchup["metadata"])
    base["teams"] = deepcopy(matchup["teams"])
    base["combatTraits"] = _native_pilot_traits(source, base["ruleset"], names)
    return base


def build_corpus(source_root: Path, *, seed=20261230, composition_count=140):
    source = Path(source_root)
    manifest_bytes, manifest_identity = _resource(source, MANIFEST_PATH)
    manifest = json.loads(manifest_bytes)
    base = fresh_pilot_scenario(source)
    if base["bundleSha256"] != manifest_identity["sha256"]:
        raise ValueError("catalog source bundle changed during generation")
    catalog, bindings, champion_resources = _champion_catalog(source, manifest)
    traits_bytes, traits_identity = _resource(source, TRAIT_PATH)
    trait_source = json.loads(traits_bytes)
    pool, excluded = _eligible_champions(catalog, bindings, trait_source)
    components, item_identity = _component_catalog(source, manifest)
    compositions = _roster_catalog(pool, composition_count, seed)
    _assign_components(compositions, components, seed)

    scenarios = []
    pairs = {}
    # Validate the complete no-augment trait context once. The scenario helper
    # reconstructs this shared context when a native fight is materialized.
    all_traits = frozenset(trait for champion in pool.values() for trait in champion["traits"])
    _native_pilot_traits(source, base["ruleset"], all_traits)
    pair_index = 0
    for left_index, left in enumerate(compositions):
        for right in compositions[left_index + 1:]:
            for orientation in (0, 1):
                first, second = (left, right) if orientation == 0 else (right, left)
                case_id = f"match-{pair_index:06d}-{orientation}"
                teams = []
                for team, comp in enumerate((first, second), 1):
                    places = _positions(comp, pool, team, seed ^ (int(comp["id"].split("-")[-1]) * 1009))
                    teams.append({"units": [
                        _scenario_unit(name, comp, place, unit_index)
                        for unit_index, (name, place) in enumerate(zip(comp["champions"], places), 1)
                    ]})
                scenarios.append({
                    "metadata": {
                        "generatorSeed": seed,
                        "combatSeed": seed + pair_index,
                        "corpusCaseId": case_id,
                    },
                    "teams": teams,
                })
                pairs[case_id] = {
                    "id": case_id,
                    "left": first["id"],
                    "right": second["id"],
                    "orientation": orientation,
                    "pairIndex": pair_index,
                    "combatSeed": seed + pair_index,
                }
            pair_index += 1

    resources = [manifest_identity, *champion_resources, traits_identity, item_identity]
    for resource in resources:
        _resource(source, resource["path"], resource["sha256"])
    profile = Counter(comp["components"] for comp in compositions)
    corpus = {
        "schemaId": SCHEMA,
        "corpusId": f"set19-early-game-{seed}-{composition_count}",
        "seed": seed,
        "ruleset": deepcopy(base["ruleset"]),
        "bundleSha256": base["bundleSha256"],
        "sourceResources": resources,
        "generatorSources": [
            {"path": "early_game_corpus.py", "sha256": _sha256(Path(__file__).read_bytes())},
        ],
        "constraints": {
            "costs": [1, 2, 3], "teamSizes": list(SIZES), "stars": [1, 2],
            "threeStarUnits": 0, "threeCostTwoStarUnitProbability": 0.01,
            "specialAugments": 0, "itemsAreComponentsOnly": True,
            "componentsPerComposition": dict(sorted(profile.items())),
            "meanComponents": sum(comp["components"] for comp in compositions) / composition_count,
            "maxComponents": max(comp["components"] for comp in compositions),
            "eligibleChampionCount": len(pool),
        },
        "matchupPlan": {
            "compositionCount": composition_count,
            "unorderedPairs": composition_count * (composition_count - 1) // 2,
            "sideOrientationsPerPair": 2,
            "fightScenarios": len(scenarios),
            "selfMatchups": 0,
        },
        "selection": "Seeded, exposure-balanced sample with frontline/backline coverage; no fight outcomes used.",
        "scope": "Synthetic Set 19 early-board combat ranking; not a full-game economy or shop policy.",
        "compositions": compositions,
        "excludedChampions": excluded,
        "components": components,
    }
    return corpus, scenarios, pairs


def write_corpus(source_root: Path, destination: Path, *, seed=20261230, composition_count=140):
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError("frozen corpus output already exists: " + str(destination))
    corpus, scenarios, pairs = build_corpus(source_root, seed=seed, composition_count=composition_count)
    destination.mkdir(parents=True, exist_ok=False)
    payloads = {
        "catalog.json": _json_bytes(corpus),
        "matchups.jsonl": b"".join(_json_line({"pair": pair, "scenario": scenario})
                                 for pair, scenario in zip(pairs.values(), scenarios)),
    }
    for name, payload in payloads.items():
        with (destination / name).open("xb") as stream:
            stream.write(payload)
    checksums = "".join(_sha256(payload) + "  " + name + "\n" for name, payload in sorted(payloads.items()))
    with (destination / "SHA256SUMS").open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(checksums)
    return corpus


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=None)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261230)
    parser.add_argument("--compositions", type=int, default=140)
    args = parser.parse_args(argv)
    corpus = write_corpus(args.source_root or package_root(), args.out,
                          seed=args.seed, composition_count=args.compositions)
    print(json.dumps({
        "directory": str(args.out),
        "compositions": corpus["matchupPlan"]["compositionCount"],
        "unorderedPairs": corpus["matchupPlan"]["unorderedPairs"],
        "fightScenarios": corpus["matchupPlan"]["fightScenarios"],
        "meanComponents": corpus["constraints"]["meanComponents"],
        "eligibleChampions": corpus["constraints"]["eligibleChampionCount"],
    }, sort_keys=True))


if __name__ == "__main__":
    main()
