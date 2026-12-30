"""Compare v1 and spatial checkpoints on the same untouched native test split."""
import argparse
import json

from . import combat_surrogate as baseline
from . import combat_transformer as spatial


def compare(data, old, new, device="cpu", batch_size=64):
    if batch_size < 1:
        raise ValueError("batch size must be positive")
    manifest, rows = baseline.load_dataset(data)
    a, ca = baseline.load_model(old, device)
    b, cb = spatial.load_model(new, device)
    identity = baseline.digest(manifest)
    if ca["dataset_manifest"] != identity or cb["dataset_manifest"] != identity:
        raise ValueError("both checkpoints must use the same dataset manifest")
    x = baseline.metrics(a, rows["test"], device, batch_size)
    y = spatial.evaluate(b, rows["test"], batch_size, device)
    keys = ("winner_accuracy", "winner_brier", "survivor_mae")
    return {"dataset_manifest": identity, "examples": len(rows["test"]),
            "baseline": {k: x[k] for k in keys}, "spatial": {k: y[k] for k in keys},
            "spatial_minus_baseline": {k: y[k]-x[k] for k in keys}}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "baseline", "spatial"):
        p.add_argument("--"+key, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--batch-size", type=int, default=64)
    a = p.parse_args()
    print(json.dumps(compare(a.data, a.baseline, a.spatial, a.device, a.batch_size), indent=2))


if __name__ == "__main__":
    main()
