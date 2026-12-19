"""Experimental identity-only positioning policy; native legality remains authoritative."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random
from typing import Mapping, Sequence

import torch
from torch import nn
from torch.nn import functional as F

MODEL_SCHEMA = "tft.minimal-positioning.v1"


def _board(observation):
    if observation["schemaId"] != "tft.observation.combat.v1" or observation["schemaVersion"] != 1:
        raise ValueError("unsupported observation")
    own_id = observation["observerPlayerId"]
    players = observation["players"]
    own = [p for p in players if p["playerId"] == own_id]
    enemy = [p for p in players if p["playerId"] != own_id]
    if len(own) != 1 or len(enemy) != 1:
        raise ValueError("expected two combat players")
    return own[0]["publicBoard"], enemy[0]["publicBoard"]


def vocabularies(observations):
    """Fit only on training observations; index zero is unknown."""
    champions, items = set(), set()
    for obs in observations:
        for board in _board(obs):
            for unit in board:
                champions.add(unit["championId"])
                items.update(unit["itemIds"])
    return sorted(champions), sorted(items)


class MinimalPositioningPolicy(nn.Module):
    """Shared entity and legal-action scorer, not a fixed slot-index classifier.

    No health, mana, costs, traits, abilities, replay state or numeric unit IDs
    are features. Native IDs are used solely to resolve action references.
    """
    def __init__(self, champions: Sequence[str], items: Sequence[str], width: int = 64):
        super().__init__()
        if width < 8 or len(set(champions)) != len(champions) or len(set(items)) != len(items):
            raise ValueError("invalid model vocabulary or width")
        self.champions, self.items, self.width = list(champions), list(items), width
        self.champion_index = {name: i + 1 for i, name in enumerate(champions)}
        self.item_index = {name: i + 1 for i, name in enumerate(items)}
        self.champion = nn.Embedding(len(champions) + 1, 16)
        self.item = nn.Embedding(len(items) + 1, 8)
        self.unit = nn.Sequential(nn.Linear(29, width), nn.ReLU(), nn.Linear(width, width), nn.ReLU())
        self.move = nn.Sequential(nn.Linear(4 * width + 3, width), nn.ReLU(), nn.Linear(width, 1))
        self.pass_head = nn.Sequential(nn.Linear(2 * width, width), nn.ReLU(), nn.Linear(width, 1))

    def _unit(self, unit, own: bool):
        device = self.champion.weight.device
        champion = self.champion(torch.tensor(self.champion_index.get(unit["championId"], 0), device=device))
        ids = [self.item_index.get(name, 0) for name in unit["itemIds"]]
        items = self.item(torch.tensor(ids, dtype=torch.long, device=device)).sum(0) if ids else champion.new_zeros(8)
        features = champion.new_tensor([unit["star"] / 3, unit["x"] / 6, unit["y"] / 7,
                                       float(own), len(ids) / 3])
        return self.unit(torch.cat((champion, items, features)))

    def _forward_with_context(self, observation: Mapping, legal_actions: Mapping,
                              context_shift=None):
        """Score all legal moves in one MLP call; preserve v1 parameter shapes."""
        own, enemy = _board(observation)
        positioning = observation["positioning"]
        if (positioning["schemaId"] != "tft.observation.positioning.v1"
                or positioning["playerId"] != observation["observerPlayerId"]
                or legal_actions["schemaVersion"] != 2):
            raise ValueError("unsupported positioning/action contract")
        own_by_xy = {(u["x"], u["y"]): u for u in own}
        if len(own_by_xy) != len(own):
            raise ValueError("ambiguous owned board coordinates")
        zero = self.champion.weight.new_zeros(self.width)
        own_tokens = {xy: self._unit(unit, True) for xy, unit in own_by_xy.items()}
        enemy_tokens = [self._unit(u, False) for u in enemy]
        def pool(tokens):
            return torch.stack(tokens).mean(0) if tokens else zero
        context = torch.cat((pool(list(own_tokens.values())), pool(enemy_tokens)))
        if context_shift is not None:
            context = context + context_shift
        source = {}
        locations = {}
        for ref in positioning["units"]:
            xy = (ref["x"], ref["y"])
            local = (ref["col"], ref["row"])
            uid = ref["unitId"]
            if (xy not in own_by_xy or own_by_xy[xy]["championId"] != ref["championId"]
                    or uid in source or local in locations):
                raise ValueError("positioning reference does not resolve uniquely")
            source[uid] = own_tokens[xy]
            locations[local] = uid
        if len(source) != len(own):
            raise ValueError("incomplete positioning references")

        actions = sorted(tuple(entry["action"]) for entry in legal_actions["entries"]
                         if entry["legal"] is True)
        if not actions or len(actions) != len(set(actions)):
            raise ValueError("missing or duplicate legal actions")
        move_sources, move_occupants, destinations = [], [], []
        has_pass = False
        for action in actions:
            if action == (0,):
                has_pass = True
                continue
            if len(action) != 6 or action[0] != 5 or action[2:4] != (1, 0):
                raise ValueError("unsupported legal positioning action")
            _, uid, _, _, col, row = action
            if uid not in source or not 0 <= col < 7 or not 0 <= row < 4:
                raise ValueError("invalid legal positioning reference")
            occupant = locations.get((col, row))
            move_sources.append(source[uid])
            move_occupants.append(source.get(occupant, zero))
            destinations.append([col / 6, row / 3, float(occupant is not None)])
        # Canonical sorting puts pass first; all remaining actions are moves.
        scores = []
        if has_pass:
            scores.append(self.pass_head(context).reshape(1))
        if move_sources:
            inputs = torch.cat((context.expand(len(move_sources), -1),
                                torch.stack(move_sources), torch.stack(move_occupants),
                                zero.new_tensor(destinations)), dim=-1)
            scores.append(self.move(inputs).squeeze(-1))
        return [list(a) for a in actions], torch.cat(scores), context

    def forward(self, observation: Mapping, legal_actions: Mapping):
        actions, scores, _ = self._forward_with_context(observation, legal_actions)
        return actions, scores

    @torch.no_grad()
    def select_action(self, observation, legal_actions):
        actions, logits = self(observation, legal_actions)
        return actions[int(logits.argmax().item())]

    def save(self, path, metadata=None):
        torch.save({"schema": MODEL_SCHEMA, "champions": self.champions, "items": self.items,
                    "width": self.width, "weights": self.state_dict(), "metadata": metadata or {}}, path)

    @classmethod
    def load(cls, path):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if checkpoint["schema"] != MODEL_SCHEMA:
            raise ValueError("unsupported model checkpoint")
        model = cls(checkpoint["champions"], checkpoint["items"], checkpoint["width"])
        model.load_state_dict(checkpoint["weights"])
        return model.eval()


def imitation_loss(model, transition):
    actions, logits = model(transition["observation"], transition["legal_action_mask"])
    target = actions.index(transition["action"])
    loss = F.cross_entropy(logits.unsqueeze(0), torch.tensor([target], device=logits.device))
    return loss, int(logits.argmax().item()) == target


def fit(model, train, validation, epochs=10, seed=0, lr=0.001):
    if not train or not validation or epochs < 1:
        raise ValueError("nonempty training/validation and positive epochs required")
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    rng = random.Random(seed)
    history = []
    for epoch in range(epochs):
        model.train()
        order = list(range(len(train)))
        rng.shuffle(order)
        total = 0.0
        for index in order:
            loss, _ = imitation_loss(model, train[index])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item()
        model.eval()
        with torch.no_grad():
            results = [imitation_loss(model, row) for row in validation]
        history.append({"epoch": epoch + 1, "train_loss": total / len(train),
                        "validation_loss": sum(loss.item() for loss, _ in results) / len(results),
                        "validation_accuracy": sum(correct for _, correct in results) / len(results)})
    return history


def main():
    from .native_api import iter_transitions
    parser = argparse.ArgumentParser(description="Train the minimal positioning imitation baseline")
    parser.add_argument("--train", nargs="+", required=True, type=Path)
    parser.add_argument("--validation", nargs="+", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()
    train_hashes = [digest(path) for path in args.train]
    validation_hashes = [digest(path) for path in args.validation]
    if set(train_hashes) & set(validation_hashes):
        raise ValueError("training and validation share an identical episode")
    train = [row for path in args.train for row in iter_transitions(path, training=True)]
    validation = [row for path in args.validation for row in iter_transitions(path, training=True)]
    torch.manual_seed(args.seed)
    champions, items = vocabularies(row["observation"] for row in train)
    model = MinimalPositioningPolicy(champions, items)
    history = fit(model, train, validation, args.epochs, args.seed)
    model.save(args.output, {"train_sha256": train_hashes, "validation_sha256": validation_hashes,
                             "seed": args.seed, "history": history})
    print(json.dumps(history, indent=2))


if __name__ == "__main__":
    main()
