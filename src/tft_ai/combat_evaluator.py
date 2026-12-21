"""Supervised outcome prediction for admitted Set 19 fixed-board formations."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from itertools import combinations
import math
from typing import NamedTuple

import torch
from torch import nn

from .formation_policy import decode_layout, encode_formation
from .generalization_corpus import SPLITS, roster_key, validate_partitions
from .native_api import training_mask, training_observation
from .positioning_generalization import merge_seed_mapping
from .positioning_task import layout_hash
from .teacher_benchmark import REWARDS, SCORES

SCHEMA = "tft.ai.combat_input.v1"
CLASSES = ("win", "draw", "loss")
_WINNERS = (1, 0, 2)


class Unit(NamedTuple):
    champion: str
    star: int
    x: int
    y: int


@dataclass(frozen=True)
class Board:
    """Own coordinates are candidate col/row, opponent coordinates public x/y."""
    own: tuple[Unit, ...]
    opponent: tuple[Unit, ...]
    schema: str = field(default=SCHEMA, init=False)


def encode_candidate(observation, mask, target) -> Board:
    """Project a player-one FixedMatchup reset and a complete proposed layout."""
    obs = training_observation(observation)
    legal = training_mask(mask)
    if legal["error"] != "None":
        raise ValueError("native mask reported an error")
    if (obs["observerPlayerId"] != "player-1" or "positioning" not in obs
            or any(p["privateBench"] for p in obs["players"])):
        raise ValueError("expected a player-one fixed positioning board without benches")
    refs = obs["positioning"]["units"]
    public = {(u["x"], u["y"]): u["championId"] for p in obs["players"]
              if p["playerId"] == obs["observerPlayerId"] for u in p["publicBoard"]}
    if (len({r["unitId"] for r in refs}) != len(refs)
            or any(public.get((r["x"], r["y"])) != r["championId"] for r in refs)):
        raise ValueError("ambiguous or unmatched positioning references")
    formation = encode_formation(obs, legal)
    n = formation["own_count"]
    units = formation["units"]
    if (not 3 <= n <= 5 or len(units) != 2 * n
            or any(not u["championId"].startswith("set19:") or u["star"] not in (1, 2)
                   or u["itemIds"] for u in units)
            or any(len({u["championId"] for u in team}) != n
                   for team in (units[:n], units[n:]))):
        raise ValueError("unsupported Set 19 formation pool board")

    # Champion names are unique in this pool. Round-trip through the decoder
    # to check complete signatures and unique cells independently of row order.
    if not isinstance(target, list) or len(target) != n:
        raise ValueError("expected a complete candidate layout")
    try:
        choices = {}
        for row in target:
            if type(row["col"]) is not int or type(row["row"]) is not int:
                raise ValueError("candidate coordinates must be integers")
            choices[row["signature"][0]] = formation["cells"].index([row["col"], row["row"]])
        placed = decode_layout(formation, [choices[s[0]] for s in formation["signatures"]])
        if layout_hash(placed) != layout_hash(target):
            raise ValueError("candidate signature mismatch")
    except (KeyError, TypeError, IndexError, ValueError) as exc:
        raise ValueError("candidate differs from the admitted roster or cells") from exc

    own = tuple(Unit(u["championId"], u["star"], r["col"], r["row"])
                for u, r in zip(units[:n], placed))
    opponent = tuple(Unit(u["championId"], u["star"], u["x"], u["y"]) for u in units[n:])
    return Board(own, opponent)


def split_indices(boards, rosters):
    """Assign row indices by both observed compositions in a frozen pool."""
    validate_partitions(rosters)
    folds = {roster_key(r["champions"]): r["split"] for r in rosters}
    result = {name: [] for name in SPLITS}
    for i, board in enumerate(boards):
        a, b = (roster_key(u.champion for u in side) for side in (board.own, board.opponent))
        if a == b or a not in folds or b not in folds or folds[a] != folds[b]:
            raise ValueError("unknown, identical or cross-split whole rosters")
        result[folds[a]].append(i)
    return result


def outcome_label(receipt) -> int | None:
    """Class index in CLASSES, or None for a validated time-limited combat."""
    if not isinstance(receipt, Mapping):
        raise ValueError("expected a native outcome receipt")
    winner, reward = receipt.get("winner"), receipt.get("reward")
    root, native = receipt.get("seed"), receipt.get("native_seed")
    if (type(root) is not int or not 0 <= root < 2**64
            or type(native) is not int or not 0 <= native < 2**32
            or type(winner) is not int or winner not in REWARDS
            or type(reward) not in (int, float) or reward != REWARDS[winner]
            or type(receipt.get("time_limit")) is not bool):
        raise ValueError("invalid native outcome receipt")
    return None if receipt["time_limit"] else _WINNERS.index(winner)


def _probabilities(values):
    if (not isinstance(values, (list, tuple)) or len(values) != len(CLASSES)
            or any(type(p) not in (int, float) or not 0 <= p <= 1 for p in values)
            or not math.isclose(math.fsum(values), 1.0, abs_tol=1e-6)):
        raise ValueError("expected normalized win/draw/loss probabilities")
    return values


def probability_metrics(predictions, receipts):
    """Mean multiclass Brier and natural log loss, conditional on completion."""
    if (not isinstance(predictions, (list, tuple)) or not isinstance(receipts, (list, tuple))
            or not predictions or len(predictions) != len(receipts)):
        raise ValueError("expected one prediction per receipt and a nonempty sample")
    brier, losses = [], []
    counts = dict.fromkeys(CLASSES, 0)
    for prediction, receipt in zip(predictions, receipts):
        p = _probabilities(prediction)
        label = outcome_label(receipt)
        if label is not None:
            counts[CLASSES[label]] += 1
            brier.append(sum((v - (i == label)) ** 2 for i, v in enumerate(p)))
            losses.append(-math.log(max(p[label], 1e-15)))
    n = len(losses)
    return {"combats": len(receipts), "completed": n, "censored": len(receipts) - n,
            "counts": counts, "brier": math.fsum(brier) / n if n else None,
            "log_loss": math.fsum(losses) / n if n else None}


def _check_seeds(used, reference):
    ledger = {}
    for mapping in (used, reference):
        if not isinstance(mapping, Mapping) or not mapping or any(type(r) is not int for r in mapping):
            raise ValueError("expected nonempty integer root to native seed mappings")
        if any(str(r) in ledger for r in mapping):
            raise ValueError("reference roots must be disjoint from previously used roots")
        merge_seed_mapping(ledger, mapping)


def ranking_metrics(predictions, references, *, used_seeds, reference_seeds, k):
    """Score one frozen Board -> probability map against paired independent fights."""
    if (not isinstance(predictions, Mapping) or not isinstance(references, Mapping)
            or len(predictions) < 2 or predictions.keys() != references.keys()
            or any(not isinstance(b, Board) for b in predictions)
            or type(k) is not int or not 1 <= k <= len(predictions)):
        raise ValueError("expected matching candidates and a valid shortlist size")
    matchups = {(tuple((u.champion, u.star) for u in b.own), b.opponent) for b in predictions}
    if len(matchups) != 1:
        raise ValueError("ranking requires one fixed matchup")
    _check_seeds(used_seeds, reference_seeds)
    estimates, labels = {}, {}
    for board, prediction in predictions.items():
        p = _probabilities(prediction)
        estimates[board] = p[0] + .5 * p[1]
        rows = {}
        if not isinstance(references[board], (list, tuple)):
            raise ValueError("expected reference receipts for each board")
        for receipt in references[board]:
            label = outcome_label(receipt)
            root = receipt["seed"]
            if root in rows or reference_seeds.get(root) != receipt["native_seed"]:
                raise ValueError("duplicate or mismatched reference seed")
            rows[root] = label
        if rows.keys() != reference_seeds.keys():
            raise ValueError("incomplete paired reference panel")
        labels[board] = rows

    # A timeout removes the same root for everyone, even for shortlist scoring.
    completed = [r for r in reference_seeds if all(row[r] is not None for row in labels.values())]
    result = {"candidates": len(labels), "k": k, "roots": len(reference_seeds),
              "completed_roots": len(completed), "excluded_roots": len(reference_seeds) - len(completed),
              "censored_combats": sum(v is None for row in labels.values() for v in row.values()),
              "top1_regret": None, "shortlist_regret": None, "pairwise_accuracy": None,
              "comparable_pairs": 0, "reference_ties": 0, "prediction_ties": 0}
    if not completed:
        return result
    scores = {b: sum(SCORES[_WINNERS[row[r]]] for r in completed) / len(completed)
              for b, row in labels.items()}
    # Break prediction ties by canonical placement, independently of the outcomes.
    order = sorted(predictions, key=lambda b: (-estimates[b], b.own))
    best = max(scores.values())
    result["top1_regret"] = best - scores[order[0]]
    result["shortlist_regret"] = best - max(scores[b] for b in order[:k])
    correct = 0
    for a, b in combinations(order, 2):
        if scores[a] == scores[b]:
            result["reference_ties"] += 1
            continue
        result["comparable_pairs"] += 1
        if estimates[a] == estimates[b]:
            result["prediction_ties"] += 1
            correct += .5
        elif scores[a] > scores[b]:
            correct += 1
    if result["comparable_pairs"]:
        result["pairwise_accuracy"] = correct / result["comparable_pairs"]
    return result


class CombatEvaluator(nn.Module):
    """Small sum-pooled entity baseline. Returns logits in CLASSES order."""

    def __init__(self, champions):
        super().__init__()
        self.index = {name: i for i, name in enumerate(champions)}
        if not self.index or len(self.index) != len(champions):
            raise ValueError("expected a nonempty unique training vocabulary")
        self.embedding = nn.Embedding(len(self.index), 8)
        self.entity = nn.Sequential(nn.Linear(12, 32), nn.SiLU())
        self.head = nn.Sequential(nn.Linear(32, 32), nn.SiLU(), nn.Linear(32, len(CLASSES)))

    def forward(self, boards):
        if not boards:
            raise ValueError("empty combat batch")
        ids, features, sizes = [], [], []
        for board in boards:
            sizes.append(len(board.own) + len(board.opponent))
            for own, side in ((True, board.own), (False, board.opponent)):
                for u in side:
                    ids.append(self.index[u.champion])
                    features.append([float(own), u.star, u.x, u.y])
        weight = self.embedding.weight
        tokens = self.embedding(torch.tensor(ids, device=weight.device))
        encoded = self.entity(torch.cat((tokens, weight.new_tensor(features)), dim=1))
        return self.head(torch.stack([group.sum(0) for group in encoded.split(sizes)]))
