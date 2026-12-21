"""Compare prediction, ranking and combined losses on matched development panels."""
from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import dataclass
from hashlib import sha256
from itertools import batched
import json
from pathlib import Path
import platform

import torch

from . import combat_dataset, evaluator_ablation as ablation, evaluator_experiment as experiment
from .combat_evaluator import Board, CLASSES
from .evaluator_models import make_evaluator
from .generalization_corpus import validate_partitions
from .native_api import state_hash
from .positioning_generalization import merge_seed_mapping
from .ranking_objectives import OBJECTIVES, objective_loss, prepare_panel
from .runtime import file_hash, verify_installed

BATCH_SIZE = 8
MAX_TRAIN_CASES = 256
MAX_TRAIN_RECEIPTS = 4096


@dataclass(frozen=True)
class _Validation:
    cases: list[dict]
    boards: dict[str, tuple[Board, ...]]
    owners: dict[str, str]
    ledger: dict[int, int]


def _load_sources(dataset, extras):
    """Keep case IDs local to their source. Only the primary supplies scoring inputs."""
    ledger, rosters, sources, panels = {}, [], [], []
    combats = 0
    for index, path in enumerate((dataset, *extras)):
        data = combat_dataset.load_dataset(path)
        provenance = data["provenance"]
        pool = data["pool"]
        if index == 0:
            champions = pool["champions"]
            implementation = provenance["implementation"]
            runtimes = provenance["runtimes"]
        if (len(runtimes) != 1 or provenance["runtimes"] != runtimes
                or provenance["implementation"] != implementation):
            raise ValueError("expected one identical runtime and collector implementation")
        if pool["champions"] != champions:
            raise ValueError("training vocabulary or order differs across datasets")

        summary = data["summary"]["train"]
        combats += summary["combats"]
        if len(panels) + summary["cases"] > MAX_TRAIN_CASES or combats > MAX_TRAIN_RECEIPTS:
            raise ValueError("pooled training exceeds case or receipt budget")
        mapping, boards, owners = experiment._prepare(data)
        rosters.extend(pool["rosters"])
        # merge_seed_mapping permits repeated identical reservations within a ledger.
        if ledger.keys() & data["seed_mapping"].keys():
            raise ValueError("reused root across datasets")
        merge_seed_mapping(ledger, mapping)

        train = [c for c in data["cases"] if c["spec"]["split"] == "train"]
        panels.extend(prepare_panel(case) for case in train)
        if index == 0:
            validation = [c for c in data["cases"] if c["spec"]["split"] == "validation"]
            inputs = {c["spec"]["id"]: boards[c["spec"]["id"]] for c in validation}
            primary_owners = {key: owners[key] for key in inputs}
        sources.append({
            "role": "primary" if index == 0 else "extra_train", "path": str(path),
            "dataset_sha256": data["dataset_sha256"], "plan_sha256": data["plan_sha256"],
            "pool_sha256": provenance["pool_sha256"], "pool": pool,
            "seed_mapping_sha256": state_hash(data["seed_mapping"]), "roots": len(mapping),
            "train": summary, "train_case_ids": [c["spec"]["id"] for c in train],
        })

    # This checks both IDs and canonical compositions, even for unused test rosters.
    validate_partitions(rosters)
    scoring = _Validation(validation, inputs, primary_owners,
                          {int(root): native for root, native in ledger.items()})
    evidence = {"sources": sources, "collector_implementation": implementation,
                "runtimes": runtimes}
    return champions, tuple(panels), scoring, evidence


def _training_summary(panels, sources, epochs):
    counts = [sum(row[i] for panel in panels for row in panel.class_counts)
              for i in range(len(CLASSES))]
    combats = sum(s["train"]["combats"] for s in sources)
    completed = sum(counts)
    if not completed:
        raise ValueError("no completed training receipts")
    if not any(p.pairs for p in panels):
        raise ValueError("no comparable training pairs")
    return {
        "cases": len(panels), "combats": combats, "completed": completed,
        "censored": combats - completed, "counts": dict(zip(CLASSES, counts, strict=True)),
        "constant": [(n + 1) / (completed + len(CLASSES)) for n in counts],
        "completed_roots": sum(p.completed_roots for p in panels),
        "excluded_roots": sum(p.excluded_roots for p in panels),
        "paired_cases": sum(bool(p.pairs) for p in panels),
        "flat_cases": sum(s["train"]["flat"] for s in sources),
        "undefined_cases": sum(s["train"]["unscorable"] for s in sources),
        "pairs": sum(len(p.pairs) for p in panels),
        "optimizer_steps_per_model": epochs * ((len(panels) + BATCH_SIZE - 1) // BATCH_SIZE),
    }


def _fit(model, panels, orders, objective):
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=experiment.LEARNING_RATE)
    history = []
    for order in orders:
        totals = [0.0, 0.0, 0.0]
        steps = 0
        for indices in batched(order, BATCH_SIZE):
            batch = tuple(panels[i] for i in indices)
            boards = [board for panel in batch for board in panel.boards]
            optimizer.zero_grad(set_to_none=True)
            logits = model(boards)
            experiment._finite([logits])
            losses = objective_loss(logits, batch, objective)
            experiment._finite(losses)
            losses[0].backward()
            experiment._finite(p.grad for p in model.parameters())
            # Even a batch with zero ranking signal gets the same Adam step.
            optimizer.step()
            experiment._finite(model.parameters())
            experiment._finite(t for state in optimizer.state.values() for t in state.values())
            for i, loss in enumerate(losses):
                totals[i] += loss.item()
            steps += 1
        history.append({k: v / steps for k, v in zip(("loss", "prediction", "ranking"), totals)})
    model.eval().requires_grad_(False)
    return history


def _freeze(out, champions, panels, inputs, seeds, epochs):
    """No validation receipts, prior case IDs or source digests enter fitting."""
    runs, schedules, initial_weights = [], {}, {}
    for seed in seeds:
        generator = torch.Generator(device="cpu").manual_seed(seed)
        orders = [torch.randperm(len(panels), generator=generator).tolist() for _ in range(epochs)]
        schedules[str(seed)] = state_hash(orders)
        torch.default_generator.manual_seed(seed)
        initial = make_evaluator("sum", champions)
        initial_weights[str(seed)] = state_hash({k: t.tolist() for k, t in initial.state_dict().items()})
        for objective in OBJECTIVES:
            model = deepcopy(initial)
            history = _fit(model, panels, orders, objective)
            predictions = ablation._predict(model, inputs, "sum")
            checkpoint, prediction_file = f"{objective}-{seed}.pt", f"{objective}-{seed}.json"
            identity = {"variant": "sum", "objective": objective, "seed": seed}
            with (out / checkpoint).open("xb") as stream:
                torch.save({**identity, "champions": champions, "classes": CLASSES,
                            "state_dict": model.state_dict()}, stream)
            ablation._write(out / prediction_file, {**identity, "classes": CLASSES, "model": predictions})
            runs.append({**identity, "checkpoint": checkpoint, "predictions": prediction_file,
                         "epoch_step_means": history})
    return {"runs": runs, "parameters": sum(p.numel() for p in initial.parameters()),
            "epoch_orders_sha256": schedules, "initial_weights_sha256": initial_weights}


def _score_frozen(out, manifest, validation):
    constant = manifest["training"]["constant"]
    baseline, runs = None, []
    by_objective = {name: [] for name in OBJECTIVES}
    for run in manifest["runs"]:
        name = run["predictions"]
        raw = (out / name).read_bytes()
        if sha256(raw).hexdigest() != manifest["artifacts_sha256"][name]:
            raise ValueError("frozen predictions changed")
        scores = experiment._score(validation.cases, validation.boards, validation.owners,
                                   validation.ledger, json.loads(raw)["model"], constant)
        if baseline is None:
            baseline = scores["constant"]
        elif baseline != scores["constant"]:
            raise ValueError("reference comparison changed across fits")
        metrics = ablation._metrics(scores["model"])
        by_objective[run["objective"]].append(metrics)
        runs.append({"objective": run["objective"], "seed": run["seed"], "metrics": metrics,
                     "prediction_ties": scores["model"]["ranking"]["prediction_ties"],
                     "worse_than_constant": experiment._worse_than_constant(scores)})
    return {"constant": baseline, "runs": runs,
            "aggregate": {name: ablation._aggregate(rows) for name, rows in by_objective.items()}}


def run_experiment(dataset, out, *, extra_train_datasets=(), seeds=(21, 22, 23), epochs=50):
    """Validate collector paths, freeze every fit, then score primary validation."""
    ablation._check_budget(seeds, epochs)
    if OBJECTIVES != ("prediction", "ranking", "combined"):
        raise ValueError("unexpected training objectives")
    verify_installed()
    champions, panels, validation, evidence = _load_sources(dataset, extra_train_datasets)
    training = _training_summary(panels, evidence["sources"], epochs)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.device("cpu"), torch.random.fork_rng(devices=[]):
            frozen = _freeze(out, champions, panels, validation.boards, seeds, epochs)
    finally:
        torch.set_num_threads(threads)

    source = Path(__file__).parent
    files = [run[k] for run in frozen["runs"] for k in ("checkpoint", "predictions")]
    manifest = {
        "schema": "tft.ai.ranking_experiment.freeze.v1", **evidence, **frozen,
        "training": training,
        "artifacts_sha256": {name: file_hash(out / name) for name in files},
        "implementation": {"python": platform.python_version(), "torch": str(torch.__version__),
                           "files_sha256": {p.name: file_hash(p) for p in
                                            [*source.glob("*.py"), source / "engine-lock.json"]}},
        "config": {"seeds": list(seeds), "epochs": epochs, "panels_per_batch": BATCH_SIZE,
                   "variant": "sum", "objectives": OBJECTIVES, "threads": 1, "device": "cpu",
                   "optimizer": "Adam", "lr": experiment.LEARNING_RATE, "k": 2,
                   "classes": CLASSES, "constant_pseudocount": 1},
    }
    ablation._write(out / "manifest.json", manifest)
    digest = file_hash(out / "manifest.json")
    scores = _score_frozen(out, manifest, validation)
    report = {
        "schema": "tft.ai.ranking_experiment.v1", "manifest_sha256": digest,
        "dataset_sha256": evidence["sources"][0]["dataset_sha256"],
        "model_count": len(frozen["runs"]), "parameters": frozen["parameters"],
        "validation": scores, "ready_for_search": False,
    }
    ablation._write(out / "report.json", report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--extra-train-dataset", type=Path, action="append", default=[])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[21, 22, 23])
    parser.add_argument("--epochs", type=int, default=50)
    args = parser.parse_args(argv)
    report = run_experiment(args.dataset, args.out, extra_train_datasets=args.extra_train_dataset,
                            seeds=args.seeds, epochs=args.epochs)
    print(json.dumps({"model_count": report["model_count"], "parameters": report["parameters"],
                      "constant": report["validation"]["constant"],
                      "aggregate": report["validation"]["aggregate"],
                      "ready_for_search": report["ready_for_search"]}, allow_nan=False))


if __name__ == "__main__":
    main()
