"""Compare compact evaluators across paired training seeds on one development dataset."""
from __future__ import annotations

import argparse
from hashlib import sha256
from itertools import batched
import json
from pathlib import Path
import platform
from statistics import fmean, stdev

import torch

from . import evaluator_experiment as experiment
from .combat_evaluator import CLASSES
from .native_api import state_hash
from .runtime import file_hash, verify_installed

MAX_SEEDS = 8


def _check_budget(seeds, epochs):
    if (not isinstance(seeds, (tuple, list)) or not 2 <= len(seeds) <= MAX_SEEDS
            or any(type(s) is not int or not 0 <= s < 2**64 for s in seeds)):
        raise ValueError(f"expected 2..{MAX_SEEDS} uint64 training seeds")
    # Torch's CPU generator can produce identical streams for distinct uint64s.
    if len({s % 2**32 for s in seeds}) != len(seeds):
        raise ValueError("training seeds must have distinct low 32 bits")
    if type(epochs) is not int or not 1 <= epochs <= 100:
        raise ValueError("expected 1..100 epochs")


def _write(path, value):
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    with path.open("x", encoding="utf-8") as stream:
        stream.write(raw + "\n")


def _fit(model, examples, orders):
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=experiment.LEARNING_RATE)
    losses = []
    for order in orders:
        total = 0.0
        for indices in batched(order, experiment.BATCH_SIZE):
            boards, labels = zip(*(examples[i] for i in indices))
            optimizer.zero_grad(set_to_none=True)
            logits = model(boards)
            loss = torch.nn.functional.cross_entropy(logits, torch.tensor(labels))
            experiment._finite([logits, loss])
            loss.backward()
            experiment._finite(p.grad for p in model.parameters())
            optimizer.step()
            experiment._finite(model.parameters())
            experiment._finite(t for state in optimizer.state.values() for t in state.values())
            total += loss.item() * len(indices)
        losses.append(total / len(examples))
    model.eval().requires_grad_(False)
    return losses


@torch.inference_mode()
def _predict(model, inputs, variant):
    predictions = {}
    for key, boards in inputs.items():
        logits = model(boards)
        if logits.shape != (len(boards), len(CLASSES)):
            raise ValueError("expected one win/draw/loss vector per board")
        probabilities = logits.softmax(-1)
        experiment._finite([logits, probabilities])
        if variant == "roster" and not (probabilities == probabilities[0]).all():
            raise ValueError("roster control distinguishes placements")
        predictions[key] = probabilities.tolist()
    return predictions


def _freeze_models(out, champions, examples, inputs, seeds, epochs):
    """Consume only training examples and public validation boards."""
    from .evaluator_models import VARIANTS, make_evaluator

    if VARIANTS != ("sum", "roster", "relational"):
        raise ValueError("unexpected evaluator variants")
    runs, parameters, schedules = [], {}, {}
    for seed in seeds:
        # Generate once, independently of any RNG consumption by the architectures.
        generator = torch.Generator(device="cpu").manual_seed(seed)
        orders = [torch.randperm(len(examples), generator=generator).tolist() for _ in range(epochs)]
        schedules[str(seed)] = state_hash(orders)
        for variant in VARIANTS:
            torch.default_generator.manual_seed(seed)
            model = make_evaluator(variant, champions)
            count = sum(p.numel() for p in model.parameters())
            if parameters.setdefault(variant, count) != count:
                raise ValueError("model parameter count changed across seeds")
            losses = _fit(model, examples, orders)
            predictions = _predict(model, inputs, variant)
            checkpoint = f"{variant}-{seed}.pt"
            prediction_file = f"{variant}-{seed}.json"
            identity = {"variant": variant, "seed": seed}
            with (out / checkpoint).open("xb") as stream:
                torch.save({**identity, "champions": champions, "classes": CLASSES,
                            "state_dict": model.state_dict()}, stream)
            _write(out / prediction_file, {**identity, "classes": CLASSES, "model": predictions})
            runs.append({**identity, "checkpoint": checkpoint, "predictions": prediction_file,
                         "epoch_cross_entropy": losses})
    return {"runs": runs, "parameters": parameters, "epoch_orders_sha256": schedules}


def _metrics(scores):
    return {
        **{name: scores["probability"][name] for name in ("brier", "log_loss")},
        **{f"{level}.{name}": scores["ranking"][level][name]
           for level in ("macro_case", "macro_roster") for name in experiment.RANK_METRICS},
    }


def _aggregate(rows):
    """Describe training variation on the same reference sample."""
    summary = {}
    for name in rows[0]:
        values = [row[name] for row in rows]
        if all(v is None for v in values):
            summary[name] = None
        elif None in values:
            raise ValueError("metric coverage changed across seeds")
        else:
            summary[name] = {"mean": fmean(values), "stdev": stdev(values),
                             "min": min(values), "max": max(values)}
    return summary


def _score_frozen(out, manifest, validation, panels, owners, ledger):
    runs = []
    by_variant = {name: [] for name in manifest["parameters"]}
    constant = manifest["training"]["constant"]
    baseline = None
    for run in manifest["runs"]:
        path = out / run["predictions"]
        raw = path.read_bytes()
        if sha256(raw).hexdigest() != manifest["artifacts_sha256"][path.name]:
            raise ValueError("frozen predictions changed")
        predictions = json.loads(raw)["model"]
        scores = experiment._score(validation, panels, owners, ledger, predictions, constant)
        # Retain common coverage and the constant once, without duplicating case tables.
        if baseline is None:
            baseline = scores["constant"]
        elif baseline != scores["constant"]:
            raise ValueError("reference comparison changed across fits")
        metrics = _metrics(scores["model"])
        by_variant[run["variant"]].append(metrics)
        runs.append({"variant": run["variant"], "seed": run["seed"], "metrics": metrics,
                     "prediction_ties": scores["model"]["ranking"]["prediction_ties"],
                     "worse_than_constant": experiment._worse_than_constant(scores)})
    return {"constant": baseline, "runs": runs,
            "aggregate": {name: _aggregate(rows) for name, rows in by_variant.items()}}


def run_ablation(data, out, *, seeds, epochs):
    """Run on the validated dictionary returned by combat_dataset.load_dataset."""
    _check_budget(seeds, epochs)
    ledger, panels, owners = experiment._prepare(data)
    digest = state_hash({k: v for k, v in data.items() if k != "dataset_sha256"})
    if data.get("dataset_sha256", digest) != digest:
        raise ValueError("dataset checksum changed")
    examples, constant, train = experiment._training_sample(data["cases"], panels, ledger)
    validation = [c for c in data["cases"] if c["spec"]["split"] == "validation"]
    inputs = {c["spec"]["id"]: panels[c["spec"]["id"]] for c in validation}
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    _write(out / "dataset.json", data)
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.device("cpu"), torch.random.fork_rng(devices=[]):
            frozen = _freeze_models(out, data["pool"]["champions"], examples, inputs, seeds, epochs)
    finally:
        torch.set_num_threads(threads)

    source = Path(__file__).parent
    batch = experiment.BATCH_SIZE
    files = ["dataset.json", *(r[k] for r in frozen["runs"] for k in ("checkpoint", "predictions"))]
    manifest = {
        "schema": "tft.ai.evaluator_ablation.freeze.v1", **frozen,
        "artifacts_sha256": {name: file_hash(out / name) for name in files},
        "dataset_sha256": digest, "plan_sha256": data.get("plan_sha256"),
        "pool_sha256": state_hash(data["pool"]),
        "implementation": {"python": platform.python_version(), "torch": str(torch.__version__),
                           "files_sha256": {p.name: file_hash(p) for p in
                                            [*source.glob("*.py"), source / "engine-lock.json"]}},
        "config": {"seeds": list(seeds), "epochs": epochs, "batch_size": batch, "threads": 1,
                   "device": "cpu", "optimizer": "Adam", "lr": experiment.LEARNING_RATE,
                   "k": 2, "classes": list(CLASSES), "constant_pseudocount": 1},
        "training": {**train, "cases": len(data["cases"]) - len(validation), "constant": constant,
                     "optimizer_steps_per_model": epochs * ((len(examples) + batch - 1) // batch)},
    }
    _write(out / "manifest.json", manifest)
    frozen_hash = file_hash(out / "manifest.json")
    scores = _score_frozen(out, manifest, validation, panels, owners, ledger)
    report = {
        "schema": "tft.ai.evaluator_ablation.v1", "manifest_sha256": frozen_hash,
        "dataset_sha256": digest, "parameters": frozen["parameters"],
        "model_count": len(frozen["runs"]), "validation": scores, "ready_for_search": False,
    }
    _write(out / "report.json", report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--epochs", type=int, required=True)
    args = parser.parse_args(argv)
    from .combat_dataset import load_dataset

    verify_installed()
    report = run_ablation(load_dataset(args.dataset), args.out, seeds=args.seeds, epochs=args.epochs)
    validation = report["validation"]
    print(json.dumps({"model_count": report["model_count"], "parameters": report["parameters"],
                      "constant": validation["constant"], "aggregate": validation["aggregate"],
                      "ready_for_search": report["ready_for_search"]}, allow_nan=False))


if __name__ == "__main__":
    main()
