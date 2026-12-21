"""Compare probability-derived and direct placement scores on matched development panels."""
from __future__ import annotations

import argparse
from copy import deepcopy
from hashlib import sha256
from itertools import batched
import json
import math
from pathlib import Path
import platform

import torch
from torch import nn
from torch.nn import functional as F

from . import combat_evaluator as ev
from . import evaluator_ablation as ablation
from . import evaluator_experiment as experiment
from . import ranking_experiment as ranking
from .native_api import state_hash
from .ranking_objectives import Panel, objective_loss
from .runtime import file_hash, verify_installed

OBJECTIVES = ("prediction", "coupled", "separate")
DIRECT_SCALE = 1.0


class DualHeadEvaluator(ev.CombatEvaluator):
    """Return the original class logits and one unrestricted scalar per board."""

    def __init__(self, champions):
        super().__init__(champions)
        # Leave the inherited forward intact through the last shared SiLU.
        self.probability_head = self.head.pop(-1)
        self.rank_head = nn.Linear(self.probability_head.in_features, 1, bias=False)

    def forward(self, boards):
        hidden = super().forward(boards)
        return self.probability_head(hidden), self.rank_head(hidden).squeeze(-1)


def _check_scores(scores, size):
    if (not isinstance(scores, torch.Tensor) or scores.layout != torch.strided
            or scores.is_nested or scores.is_meta or not scores.is_floating_point()
            or scores.shape != (size,)):
        raise ValueError("expected one floating ranking score per candidate")
    experiment._finite([scores])


def _loss(logits: torch.Tensor, scores: torch.Tensor, panels: tuple[Panel, ...], objective: str):
    """Return total, categorical and ranking contributions for this arm."""
    if not isinstance(objective, str) or objective not in OBJECTIVES:
        raise ValueError("unknown dual-head objective")
    selected, prediction, coupled = objective_loss(
        logits, panels, "combined" if objective == "coupled" else "prediction")
    _check_scores(scores, len(logits))
    if objective == "coupled":
        return selected, prediction, coupled
    if objective == "prediction":
        return selected, prediction, prediction.new_zeros(())

    sizes = [len(panel.boards) for panel in panels]
    means = []
    for panel, local in zip(panels, scores.split(sizes), strict=True):
        if panel.pairs:
            better, worse = zip(*panel.pairs)
            gap = local[list(better)] - local[list(worse)]
            experiment._finite([gap])
            means.append(F.softplus(-DIRECT_SCALE * gap).mean())
    # Keep the rank head connected even on a flat or fully censored step.
    direct = torch.stack(means).mean() if means else scores[:0].sum()
    total = prediction + direct
    experiment._finite([total, direct])
    return total, prediction, direct


def _fit(model, panels, orders, objective):
    model.train()
    # Controls retain the identical initial head in their checkpoints. Only
    # frozen parameters may have None gradients and Adam skips those updates.
    model.rank_head.requires_grad_(objective == "separate")
    optimizer = torch.optim.Adam(model.parameters(), lr=experiment.LEARNING_RATE)
    history = []
    for order in orders:
        totals = dict.fromkeys(("loss", "prediction", "ranking"), 0.0)
        steps = 0
        for indices in batched(order, ranking.BATCH_SIZE):
            batch = tuple(panels[i] for i in indices)
            boards = [board for panel in batch for board in panel.boards]
            optimizer.zero_grad(set_to_none=True)
            logits, scores = model(boards)
            losses = _loss(logits, scores, batch, objective)
            losses[0].backward()
            for parameter in model.parameters():
                if parameter.requires_grad and parameter.grad is None:
                    raise RuntimeError("missing gradient on an active parameter")
            experiment._finite(p.grad for p in model.parameters() if p.grad is not None)
            optimizer.step()
            experiment._finite(model.parameters())
            experiment._finite(t for state in optimizer.state.values() for t in state.values())
            for name, value in zip(totals, losses, strict=True):
                totals[name] += value.item()
            steps += 1
        history.append({name: value / steps for name, value in totals.items()})
    model.eval().requires_grad_(False)
    return history


@torch.inference_mode()
def _predict(model, inputs, objective):
    probabilities, scores = {}, {}
    for key, boards in inputs.items():
        logits, direct = model(boards)
        if logits.shape != (len(boards), len(ev.CLASSES)):
            raise ValueError("expected one win/draw/loss vector per board")
        _check_scores(direct, len(boards))
        probs = logits.softmax(-1)
        experiment._finite([logits, probs])
        probabilities[key] = probs.tolist()
        scores[key] = (direct.tolist() if objective == "separate" else
                       [win + .5 * draw for win, draw, _ in probabilities[key]])
    return {"model": probabilities, "ranking_scores": scores}


def _freeze(out, champions, panels, inputs, seeds, epochs):
    """Fit every arm with train panels and public primary validation boards only."""
    runs, schedules, initial_weights = [], {}, {}
    for seed in seeds:
        generator = torch.Generator(device="cpu").manual_seed(seed)
        orders = [torch.randperm(len(panels), generator=generator).tolist() for _ in range(epochs)]
        schedules[str(seed)] = state_hash(orders)
        torch.default_generator.manual_seed(seed)
        initial = DualHeadEvaluator(champions)
        initial_weights[str(seed)] = state_hash({k: t.tolist() for k, t in initial.state_dict().items()})
        for objective in OBJECTIVES:
            model = deepcopy(initial)
            history = _fit(model, panels, orders, objective)
            predictions = _predict(model, inputs, objective)
            checkpoint, prediction_file = f"{objective}-{seed}.pt", f"{objective}-{seed}.json"
            identity = {"objective": objective, "seed": seed}
            with (out / checkpoint).open("xb") as stream:
                torch.save({**identity, "variant": "dual_head", "champions": champions,
                            "classes": ev.CLASSES, "state_dict": model.state_dict()}, stream)
            ablation._write(out / prediction_file, {**identity, "classes": ev.CLASSES, **predictions})
            runs.append({**identity, "checkpoint": checkpoint, "predictions": prediction_file,
                         "epoch_step_means": history})
    total = sum(p.numel() for p in initial.parameters())
    rank = sum(p.numel() for p in initial.rank_head.parameters())
    active = {name: total if name == "separate" else total - rank for name in OBJECTIVES}
    return {"runs": runs, "parameters": total, "active_parameters": active,
            "epoch_orders_sha256": schedules, "initial_weights_sha256": initial_weights}


def _ordinal_rows(scores):
    """Encode order alone for ranking_metrics, preserving even very close distinct scores."""
    if (not isinstance(scores, (list, tuple)) or not 2 <= len(scores) <= 32
            or any(type(s) not in (int, float) or not math.isfinite(s) for s in scores)):
        raise ValueError("expected finite panel scores")
    levels = sorted(set(scores))
    ranks = {value: i / max(1, len(levels) - 1) for i, value in enumerate(levels)}
    return [(ranks[s], 0., 1. - ranks[s]) for s in scores]


def _score(validation, probabilities, scores):
    if probabilities.keys() != validation.boards.keys() or scores.keys() != validation.boards.keys():
        raise ValueError("expected exactly the primary validation cases")
    cases, pooled, receipts = [], [], []
    for case in validation.cases:
        key = case["spec"]["id"]
        boards = validation.boards[key]
        reference = {r: validation.ledger[r] for r in case["reference_roots"]}
        prior = {r: n for r, n in validation.ledger.items() if r not in reference}
        rows = {b: c["outcomes"] for b, c in zip(boards, case["candidates"], strict=True)}
        ordering = dict(zip(boards, _ordinal_rows(scores[key]), strict=True))
        metrics = ev.ranking_metrics(ordering, rows, used_seeds=prior, reference_seeds=reference, k=2)
        cases.append({"own_roster": validation.owners[key], "model": {"ranking": metrics}})
        for board, prediction in zip(boards, probabilities[key], strict=True):
            pooled.extend([prediction] * len(rows[board]))
            receipts.extend(rows[board])
    return {"probability": ev.probability_metrics(pooled, receipts),
            "ranking": experiment._ranking_summary(cases, "model")}


def _score_frozen(out, manifest, validation):
    constant = manifest["training"]["constant"]
    baseline = _score(validation, {k: [constant] * len(v) for k, v in validation.boards.items()},
                      {k: [0.] * len(v) for k, v in validation.boards.items()})
    runs = []
    by_objective = {name: [] for name in OBJECTIVES}
    for run in manifest["runs"]:
        name = run["predictions"]
        raw = (out / name).read_bytes()
        if sha256(raw).hexdigest() != manifest["artifacts_sha256"][name]:
            raise ValueError("frozen predictions changed")
        data = json.loads(raw)
        model = _score(validation, data["model"], data["ranking_scores"])
        metrics = ablation._metrics(model)
        by_objective[run["objective"]].append(metrics)
        worse = experiment._worse_than_constant({"model": model, "constant": baseline})
        runs.append({"objective": run["objective"], "seed": run["seed"], "metrics": metrics,
                     "prediction_ties": model["ranking"]["prediction_ties"],
                     "worse_than_constant": worse})
    return {"constant": baseline, "runs": runs,
            "aggregate": {name: ablation._aggregate(rows) for name, rows in by_objective.items()}}


def run_experiment(dataset, out, *, extra_train_datasets=(), seeds=(21, 22, 23), epochs=50):
    """Validate all sources, freeze every fit, then score primary validation."""
    ablation._check_budget(seeds, epochs)
    verify_installed()
    champions, panels, validation, evidence = ranking._load_sources(dataset, extra_train_datasets)
    training = ranking._training_summary(panels, evidence["sources"], epochs)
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
        "schema": "tft.ai.dual_head_experiment.freeze.v1", **evidence, **frozen,
        "training": training,
        "artifacts_sha256": {name: file_hash(out / name) for name in files},
        "implementation": {"python": platform.python_version(), "torch": str(torch.__version__),
                           "files_sha256": {p.name: file_hash(p) for p in
                                            [*source.glob("*.py"), source / "engine-lock.json"]}},
        "config": {"seeds": list(seeds), "epochs": epochs, "panels_per_batch": ranking.BATCH_SIZE,
                   "variant": "dual_head", "encoder": "sum", "objectives": OBJECTIVES,
                   "direct_scale": DIRECT_SCALE, "threads": 1, "device": "cpu",
                   "optimizer": "Adam", "lr": experiment.LEARNING_RATE, "k": 2,
                   "classes": ev.CLASSES, "constant_pseudocount": 1},
    }
    ablation._write(out / "manifest.json", manifest)
    digest = file_hash(out / "manifest.json")
    scores = _score_frozen(out, manifest, validation)
    report = {
        "schema": "tft.ai.dual_head_experiment.v1", "manifest_sha256": digest,
        "dataset_sha256": evidence["sources"][0]["dataset_sha256"],
        "model_count": len(frozen["runs"]), "parameters": frozen["parameters"],
        "active_parameters": frozen["active_parameters"],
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
