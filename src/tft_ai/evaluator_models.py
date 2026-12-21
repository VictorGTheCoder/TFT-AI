"""Compact ablations on already admitted public combat boards."""

import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence

from .combat_evaluator import Board, CombatEvaluator, Unit

VARIANTS = ("sum", "roster", "relational")
_MAX_X = 6


def make_evaluator(variant, champions) -> nn.Module:
    """Build a model returning one row of CLASSES logits per Board."""
    if variant == "sum":
        return CombatEvaluator(champions)
    if variant == "roster":
        return _RosterEvaluator(champions)
    if variant == "relational":
        return _RelationalEvaluator(champions)
    raise ValueError(f"unknown evaluator variant: {variant!r}")


def _teams(board):
    # FormationPolicy scales own candidate rows and public opponent y separately.
    return ((1, board.own, 3), (0, board.opponent, 7))


def _validate(boards):
    """Check model input bounds. Native admission still determines legal cells."""
    if not boards:
        raise ValueError("empty combat batch")
    for board in boards:
        if not 3 <= len(board.own) == len(board.opponent) <= 5:
            raise ValueError("expected equal combat team sizes of 3–5")
        for _, team, max_y in _teams(board):
            for u in team:
                if type(u.star) is not int or u.star not in (1, 2):
                    raise ValueError("invalid combat star")
                if (type(u.x) is not int or not 0 <= u.x <= _MAX_X
                        or type(u.y) is not int or not 0 <= u.y <= max_y):
                    raise ValueError("invalid combat coordinates")
            if (len({u.champion for u in team}) != len(team)
                    or len({(u.x, u.y) for u in team}) != len(team)):
                raise ValueError("duplicate champion or cell within team")


def _roster(team):
    return tuple(sorted(Unit(u.champion, u.star, 0, 0) for u in team))


class _RosterEvaluator(CombatEvaluator):
    """Keep the baseline state dictionary and remove both teams' positions."""

    def forward(self, boards):
        _validate(boards)
        # Ranking uses exact ties. Reuse each row so batch arithmetic cannot
        # give different scores to identical inputs. Repeats still backpropagate.
        unique, indices = {}, []
        for b in boards:
            key = Board(_roster(b.own), _roster(b.opponent))
            indices.append(unique.setdefault(key, len(unique)))
        logits = super().forward(list(unique))
        return logits[indices]


class _RelationalEvaluator(CombatEvaluator):
    """Contextualize the baseline's entity vectors before sum pooling."""

    def __init__(self, champions):
        super().__init__(champions)
        self.attention = nn.MultiheadAttention(32, 4, batch_first=True)
        self.norm = nn.LayerNorm(32)

    def forward(self, boards):
        _validate(boards)
        ids, features, sizes = [], [], []
        for board in boards:
            sizes.append(len(board.own) + len(board.opponent))
            for own, team, max_y in _teams(board):
                for u in team:
                    ids.append(self.index[u.champion])
                    features.append([own, u.star, u.x / _MAX_X, u.y / max_y])

        weight = self.embedding.weight
        tokens = self.embedding(torch.tensor(ids, device=weight.device))
        encoded = self.entity(torch.cat((tokens, weight.new_tensor(features)), dim=-1))
        units = pad_sequence(encoded.split(sizes), batch_first=True)
        lengths = torch.tensor(sizes, device=weight.device)
        pad = torch.arange(units.size(1), device=weight.device) >= lengths[:, None]
        messages, _ = self.attention(units, units, units, key_padding_mask=pad,
                                     need_weights=False)
        # The key mask leaves padded queries active. Exclude them from pooling.
        context = self.norm(units + messages)
        return self.head(context.masked_fill(pad.unsqueeze(-1), 0).sum(dim=1))
