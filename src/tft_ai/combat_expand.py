"""Add native-labelled position variants to a frozen combat dataset."""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import random

from .combat_surrogate import SCHEMA, digest, file_sha256, load_dataset, target
from .native_api import native_package, load_lock

VARIANT = "position-permutation-v1"


def reposition(scenario, seed):
    """Shuffle existing cells within each team, preserving all other inputs."""
    result = deepcopy(scenario)
    rng = random.Random(seed)
    for team in result["teams"]:
        units = team["units"]
        cells = [deepcopy(u["position"]) for u in units]
        if len({(p["x"], p["y"]) for p in cells}) != len(cells):
            raise ValueError("duplicate opening cell")
        shuffled = cells[:]
        rng.shuffle(shuffled)
        if shuffled == cells and len(cells) > 1:
            shuffled = cells[1:] + cells[:1]
        for unit, pos in zip(units, shuffled):
            unit["position"] = pos
    return result


def variant_seed(root_seed, variant, seed):
    value = f"{VARIANT}:{seed}:{root_seed}:{variant}".encode()
    return int.from_bytes(hashlib.sha256(value).digest()[:8], "little")


def expand(source, output, *, variants, seed, allow_provisional):
    if not allow_provisional or variants < 1 or seed < 0:
        raise ValueError("expansion requires provisional consent and valid controls")
    source, output = Path(source), Path(output)
    if output.exists():
        raise FileExistsError(output)
    manifest, _ = load_dataset(source)
    if manifest.get("engine_lock") != digest(load_lock()) or not manifest.get("provisional_numeric"):
        raise ValueError("source dataset must match the locked native runtime")
    native = native_package()
    config = native.CombatScenarioConfig()
    config.ruleset_set = 19
    config.ruleset_patch = "provisional-combat-v1"
    env = native.EnvironmentCore(config)
    output.mkdir(parents=True)
    counts = Counter()
    with (source/"examples.jsonl").open() as src, (output/"examples.jsonl").open("x") as dst:
        for line in src:
            row = json.loads(line)
            dst.write(line.rstrip("\n")+"\n")
            counts[row["split"]] += 1
            for k in range(variants):
                root = variant_seed(row["root_seed"], k, seed)
                scenario = reposition(row["scenario"], root)
                reset = env.reset(root, scenario)
                if reset.get("runtime_identity") != manifest["runtime"]:
                    raise RuntimeError("native runtime differs from source dataset")
                result = env.step()
                if not result.get("done") or not isinstance(result.get("combat"), dict):
                    raise RuntimeError("native variant did not complete")
                combat = result["combat"]
                new = {**row, "root_seed": root, "scenario": reset["scenario"],
                       "target": target(combat), "combat_seed": combat.get("seed"),
                       "variant": {"method": VARIANT, "parent_root_seed": row["root_seed"], "index": k}}
                dst.write(json.dumps(new, separators=(",", ":"), allow_nan=False)+"\n")
                counts[row["split"]] += 1
    result = {**manifest, "counts": dict(counts), "examples_sha256": file_sha256(output/"examples.jsonl"),
              "expansion": {"method": VARIANT, "seed": seed, "variants": variants,
                            "parent_manifest_sha256": file_sha256(source/"manifest.json")}}
    (output/"manifest.json").write_text(json.dumps(result, indent=2, sort_keys=True))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--variants", type=int, default=2)
    p.add_argument("--seed", type=int, default=20261230)
    p.add_argument("--allow-provisional-numeric", action="store_true")
    a = p.parse_args()
    print(json.dumps(expand(a.data, a.out, variants=a.variants, seed=a.seed,
                            allow_provisional=a.allow_provisional_numeric), indent=2))


if __name__ == "__main__":
    main()
