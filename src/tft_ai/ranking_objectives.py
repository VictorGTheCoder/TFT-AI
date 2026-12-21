"""Matched prediction and within-matchup ranking losses for training panels."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import torch
from torch.nn import functional as F

from . import combat_dataset as ds
from . import combat_evaluator as ev
from .evaluator_experiment import _finite
from .positioning_generalization import merge_seed_mapping
from .positioning_task import layout_hash
from .teacher_benchmark import SCORES

OBJECTIVES = ("prediction", "ranking", "combined")
_RANK_SCALE = 4.0
_RECEIPT_FIELDS = {"seed", "native_seed", "winner", "reward", "time_limit"}


@dataclass(frozen=True)
class Panel:
    """One training case in dataset order. Pair indices are local to boards."""

    boards: tuple[ev.Board, ...]
    class_counts: tuple[tuple[int, int, int], ...]
    pairs: tuple[tuple[int, int], ...]
    completed_roots: int
    excluded_roots: int

    def __post_init__(self):
        n = len(self.boards)
        if (not 2 <= n <= 32 or any(not isinstance(b, ev.Board) for b in self.boards)
                or len(self.class_counts) != n
                or any(type(r) is not int or r < 0 for r in (self.completed_roots, self.excluded_roots))):
            raise ValueError("invalid panel dimensions")
        roots = self.completed_roots + self.excluded_roots
        for counts in self.class_counts:
            if (len(counts) != len(ev.CLASSES) or any(type(c) is not int or c < 0 for c in counts)
                    or not self.completed_roots <= sum(counts) <= roots):
                raise ValueError("invalid individual receipt counts")
        seen = set()
        for i, j in self.pairs:
            if (self.completed_roots < 2 or type(i) is not int or type(j) is not int
                    or not 0 <= i < n or not 0 <= j < n or i == j or (i, j) in seen):
                raise ValueError("invalid within-panel pair")
            seen.update(((i, j), (j, i)))


def _boards(case):
    candidates = case["candidates"]
    if type(candidates) is not list or not 2 <= len(candidates) <= 32:
        raise ValueError("invalid candidate count")
    boards, seen = [], set()
    for candidate in candidates:
        if set(candidate) != {"board", "layout_hash", "outcomes"}:
            raise ValueError("unexpected candidate fields")
        board = ds.board_from_dict(candidate["board"])
        digest = layout_hash(ds._layout(board))
        if digest != candidate["layout_hash"] or digest in seen:
            raise ValueError("duplicate or mismatched layout")
        if "cells" in case and any([u.x, u.y] not in case["cells"] for u in board.own):
            raise ValueError("layout outside frozen cells")
        seen.add(digest)
        boards.append(board)
    if len({(tuple(u[:2] for u in b.own), b.opponent) for b in boards}) != 1:
        raise ValueError("candidates must share one matchup")
    return tuple(boards)


def prepare_panel(case) -> Panel:
    """Extract targets from one train case returned by combat_dataset.load_dataset."""
    try:
        if case["spec"]["split"] != "train":
            raise ValueError("expected a training case")
        roots = case["reference_roots"]
        if (type(roots) is not list or not 1 <= len(roots) <= 128
                or any(type(r) is not int for r in roots) or len(set(roots)) != len(roots)
                or case.get("admission_root") in roots):
            raise ValueError("invalid or reused reference roots")
        boards = _boards(case)
        groups = [c["outcomes"] for c in case["candidates"]]
        if any(type(rows) is not list or len(rows) != len(roots) for rows in groups):
            raise ValueError("expected one receipt per candidate and reference root")
    except (KeyError, TypeError, IndexError, AttributeError) as exc:
        raise ValueError("malformed training case") from exc

    counts = [[0] * len(ev.CLASSES) for _ in boards]
    totals = [0.0] * len(boards)
    completed = 0
    mapping = {}
    for root, *rows in zip(roots, *groups, strict=True):
        censored = False
        for i, row in enumerate(rows):
            label = ev.outcome_label(row)
            if i == 0:
                mapping[root] = row["native_seed"]
            if (set(row) != _RECEIPT_FIELDS or row["seed"] != root
                    or row["native_seed"] != mapping[root]):
                raise ValueError("unpaired training receipt")
            if label is None:
                censored = True
            else:
                counts[i][label] += 1
        if not censored:
            completed += 1
            for i, row in enumerate(rows):
                totals[i] += SCORES[row["winner"]]
    merge_seed_mapping({}, mapping)

    # The denominator is shared, and half-point totals are exact.
    pairs = []
    if completed >= 2:
        for i, j in combinations(range(len(boards)), 2):
            if totals[i] != totals[j]:
                pairs.append((i, j) if totals[i] > totals[j] else (j, i))
    return Panel(boards, tuple(map(tuple, counts)), tuple(pairs), completed, len(roots) - completed)


def objective_loss(logits: torch.Tensor, panels: tuple[Panel, ...] | list[Panel],
                   objective: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return selected, receipt-mean and informative-panel-mean losses for one batch."""
    if not isinstance(objective, str) or objective not in OBJECTIVES:
        raise ValueError("unknown training objective")
    if (not isinstance(panels, (list, tuple)) or not panels
            or any(not isinstance(p, Panel) for p in panels)):
        raise ValueError("expected a nonempty batch of training panels")
    sizes = [len(p.boards) for p in panels]
    if (not isinstance(logits, torch.Tensor) or logits.layout != torch.strided
            or logits.is_nested or logits.is_meta
            or logits.dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64)
            or logits.shape != (sum(sizes), len(ev.CLASSES))):
        raise ValueError("expected floating win/draw/loss logits for every candidate")
    _finite([logits])
    if logits.dtype in (torch.float16, torch.bfloat16):
        logits = logits.float()

    # Keep absent terms connected to the model, even on a fully censored step.
    zero = logits[:0].sum()
    counts = [row for p in panels for row in p.class_counts]
    receipts = sum(map(sum, counts))
    prediction = zero
    if receipts:
        prediction = -(logits.new_tensor(counts) * logits.log_softmax(-1)).sum() / receipts

    probabilities = logits.softmax(-1)
    scores = probabilities[:, 0] + 0.5 * probabilities[:, 1]
    panel_losses = []
    for panel, local in zip(panels, scores.split(sizes), strict=True):
        if panel.pairs:
            better, worse = zip(*panel.pairs)
            gaps = local[list(better)] - local[list(worse)]
            panel_losses.append(F.softplus(-_RANK_SCALE * gaps).mean())
    ranking = torch.stack(panel_losses).mean() if panel_losses else zero
    loss = {"prediction": prediction, "ranking": ranking, "combined": prediction + ranking}[objective]
    _finite([loss, prediction, ranking])
    return loss, prediction, ranking
