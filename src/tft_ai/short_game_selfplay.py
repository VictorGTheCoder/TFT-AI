"""Experimental 10-HP Set 19 full-lobby self-play, using native game decisions only.

The authored profile, actions, observations, combat, and placements belong to
TFT-Simulator. This consumer deliberately contains no game-rule implementation.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import random
from statistics import mean
from typing import Any

SCHEMA = "tft.ai.short_game_selfplay.v1"
SEATS = tuple(range(1, 9))
FEATURES = 94  # 14 action kinds, 6 parameters, 9 public state, 1 cost, 64 identity hashes


def short_game_profile(document: dict, hp: int = 10) -> dict:
    """Change only the match starting HP; native hashes the resulting document.

    Does not modify the caller's profile or any source-pinned resources. No
    attempt is made to transform provisional Set 19 into production content.
    """
    if type(hp) is not int or not 1 <= hp <= 100:
        raise ValueError("experimental initial HP must be an integer from 1 to 100")
    profile = deepcopy(document)
    match = profile.get("match")
    if (not isinstance(match, dict) or match.get("playerCount") != 8
            or type(match.get("initialHealth")) is not int
            or type(profile.get("provisional")) is not bool or not profile["provisional"]):
        raise ValueError("requires an eight-seat provisional authored native profile")
    profile["match"]["initialHealth"] = hp
    return profile


def profile_digest(profile: dict) -> str:
    # Metadata digest, not a replacement for the authoritative native receipt.
    return hashlib.sha256(json.dumps(profile, sort_keys=True, separators=(",", ":"),
                                    ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def action_group(action: Any) -> int:
    if isinstance(action, dict) and ("claim" in action or "decision" in action):
        return 11
    if isinstance(action, str):
        return 12  # Native shared encounter offer.
    if action is None:
        return 13  # Native automatic choice.
    if isinstance(action, list) and action and type(action[0]) is int and 0 <= action[0] <= 10:
        return action[0]
    raise ValueError("unknown native action encoding")


def legal_menu(entries: list[dict], rng: random.Random, per_group: int = 12) -> list[dict]:
    """Bound network work without fabricating actions or changing legality.

    Reservoir-samples each native action tag so movement candidates cannot
    drown out shop/choice candidates. Native candidates are never modified.
    """
    if per_group < 1:
        raise ValueError("per_group must be positive")
    buckets: dict[int, list[dict]] = defaultdict(list)
    counts: dict[int, int] = defaultdict(int)
    for entry in entries:
        if type(entry.get("legal")) is not bool:
            raise ValueError("native menu is missing an explicit legality bit")
        if not entry["legal"]:
            continue
        group = action_group(entry["action"])
        counts[group] += 1
        bucket = buckets[group]
        if len(bucket) < per_group:
            bucket.append(entry)
        else:
            slot = rng.randrange(counts[group])
            if slot < per_group:
                bucket[slot] = entry
    return [entry for key in sorted(buckets) for entry in buckets[key]]


def _num(value: Any, scale: float = 1) -> float:
    return max(-1.0, min(1.0, float(value) / scale)) if type(value) in (int, float) else 0.0


def _units(board: Any) -> int:
    return len(board) if isinstance(board, (dict, list)) else 0


def _identity_vector(names: list[str], width: int = 32) -> list[float]:
    """Stable feature hashing, not a guessed champion/trait catalog."""
    output = [0.0] * width
    for name in names:
        if isinstance(name, str) and name:
            digest = hashlib.sha256(name.encode("utf-8")).digest()
            output[int.from_bytes(digest[:4], "big") % width] += 1.0 / 8.0
    return [min(value, 1.0) for value in output]


def _chosen_identity(view: dict, action: Any) -> tuple[list[str], float]:
    group = action_group(action)
    if group == 3 and len(action) > 1:
        shop = view.get("private", {}).get("shop", {})
        slots = shop.get("slots", []) if isinstance(shop, dict) else []
        index = action[1]  # ShopAction uses native zero-based slot.
        if type(index) is int and isinstance(slots, list) and 0 <= index < len(slots):
            slot = slots[index]
            if isinstance(slot, dict):
                champion = slot.get("apiName")
                return ([champion] if isinstance(champion, str) else [], _num(slot.get("cost"), 5))
    if group == 5 and len(action) > 1:
        unit_id = action[1]
        owned = view.get("private", {}).get("units", [])
        if isinstance(owned, dict):
            owned = list(owned.values())
        if isinstance(owned, list):
            for unit in owned:
                if isinstance(unit, dict) and unit.get("id") == unit_id:
                    champion = unit.get("champion") or unit.get("apiName")
                    if isinstance(champion, str):
                        return [champion], 0.0
    if isinstance(action, str):
        return ["choice:" + action], 0.0
    if isinstance(action, dict):
        return ["progression:" + str(action.get("option", ""))], 0.0
    return [], 0.0


def action_features(view: dict, action: Any) -> list[float]:
    """Only public observation/native menu features; no hidden opponent state."""
    category = action_group(action)
    categories = [float(index == category) for index in range(14)]
    payload = action[1:7] if isinstance(action, list) else []
    parameters = [_num(payload[i], 32) if i < len(payload) else 0.0 for i in range(6)]
    private = view.get("private", {})
    if not isinstance(private, dict):
        private = {}
    players = view.get("players", [])
    own = {}
    seat = view.get("player", 0)
    if isinstance(players, list) and type(seat) is int and 1 <= seat <= len(players):
        own = players[seat - 1] if isinstance(players[seat - 1], dict) else {}
    board = own.get("board", [])
    board_names = [u["champion"] for u in board if isinstance(u, dict) and isinstance(u.get("champion"), str)] if isinstance(board, list) else []
    names, cost = _chosen_identity(view, action)
    state = [_num(private.get("gold"), 50), _num(own.get("health"), 100),
             _num(own.get("level"), 10), _num(view.get("stage"), 10),
             _num(view.get("round"), 10), _num(_units(board), 10),
             _num(private.get("boardCapacity"), 10), _num(private.get("xp"), 100),
             float(view.get("planningOpen") is True)]
    result = categories + parameters + state + [cost] + _identity_vector(names) + _identity_vector(board_names)
    assert len(result) == FEATURES
    return result


@dataclass
class Episode:
    seed: int
    placements: dict[int, int]
    decisions: int
    identity: dict
    log_probs: dict[int, list] = field(default_factory=dict)
    entropies: dict[int, list] = field(default_factory=dict)
    max_board_size: dict[int, int] = field(default_factory=dict)


class RandomPolicy:
    def select(self, view: dict, menu: list[dict], rng: random.Random, training: bool):
        return rng.choice(menu)["action"], None, None


class TorchPolicy:
    """Shared small action-scoring network; terminal reward uses REINFORCE."""
    def __init__(self, *, seed: int = 0, learning_rate: float = 0.0003):
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError("Install the optional pinned Torch training dependency") from exc
        self.torch = torch
        torch.manual_seed(seed)
        self.net = torch.nn.Sequential(torch.nn.Linear(FEATURES, 64), torch.nn.Tanh(),
                                       torch.nn.Linear(64, 64), torch.nn.Tanh(),
                                       torch.nn.Linear(64, 1))
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=learning_rate)

    def select(self, view: dict, menu: list[dict], rng: random.Random, training: bool):
        torch = self.torch
        features = torch.tensor([action_features(view, row["action"]) for row in menu],
                                dtype=torch.float32)
        with torch.enable_grad() if training else torch.no_grad():
            scores = self.net(features).squeeze(-1)
            distribution = torch.distributions.Categorical(logits=scores)
            slot = distribution.sample() if training else torch.argmax(scores)
            log_prob = distribution.log_prob(slot) if training else None
            entropy = distribution.entropy() if training else None
        return menu[int(slot)]["action"], log_prob, entropy

    def update(self, episode: Episode, entropy_weight: float = 0.001) -> float:
        """Terminal placement reward, centered within a real 8-seat lobby."""
        torch = self.torch
        if set(episode.placements) != set(SEATS):
            raise ValueError("REINFORCE requires complete native placements")
        rewards = {seat: (9 - 2 * place) / 7 for seat, place in episode.placements.items()}
        baseline = mean(rewards.values())
        terms = []
        for seat in SEATS:
            logs = episode.log_probs.get(seat, [])
            if not logs:
                continue
            # Mean per-decision to avoid overweighting seats with many actions.
            policy_loss = -torch.stack(logs).mean() * (rewards[seat] - baseline)
            entropies = episode.entropies.get(seat, [])
            if entropies:
                policy_loss = policy_loss - entropy_weight * torch.stack(entropies).mean()
            terms.append(policy_loss)
        if not terms:
            raise ValueError("no trainable agent decisions in completed episode")
        loss = torch.stack(terms).mean()
        if not torch.isfinite(loss):
            raise FloatingPointError("non-finite self-play policy loss")
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
        self.optimizer.step()
        return float(loss.detach())


def _board_size(view: dict, seat: int) -> int:
    rows = view.get("players", [])
    if isinstance(rows, list) and len(rows) >= seat and isinstance(rows[seat - 1], dict):
        return _units(rows[seat - 1].get("board"))
    return 0


def play_episode(factory, profile: dict, seed: int, policy, *, random_opponents=False,
                 learner_seat: int = 1, max_boundaries: int = 500,
                 max_actions_per_epoch: int = 32, candidates_per_group: int = 12) -> Episode:
    """One real native lobby. Never awards a reward for truncated/failed runs."""
    if learner_seat not in SEATS:
        raise ValueError("invalid learner seat")
    game = factory()
    receipt = game.reset_authored(seed, profile, allow_provisional=True)
    if receipt.get("playerCount") != 8:
        raise RuntimeError("native reset did not admit eight seats")
    composition = receipt.get("composition", {})
    if (composition.get("profileSha256") != profile_digest(profile)
            or composition.get("combat", {}).get("set") != 19
            or composition.get("combat", {}).get("patch") != "provisional-combat-v1"):
        raise RuntimeError("native reset identity differs from pinned short-game profile")
    boundary = game.decision_boundary(1048576, 1 << 22)
    identity = {key: deepcopy(value) for key, value in receipt.items() if key != "observation"}
    history: dict[int, list] = defaultdict(list)
    entropies: dict[int, list] = defaultdict(list)
    boards: dict[int, int] = {seat: 0 for seat in SEATS}
    placements: dict[int, int] = {}
    rngs = {seat: random.Random((seed << 8) ^ (seat * 0x9e3779b9)) for seat in SEATS}
    random_policy = RandomPolicy()
    epoch = None
    epoch_actions = 0
    for tick in range(max_boundaries):
        if boundary.get("safety_stop"):
            raise RuntimeError("native match reached safety stop; no reward assigned")
        if boundary.get("decision_policy") != "tft.joint_decision.authored.v1":
            raise RuntimeError("native decision contract is not the authored Set 19 profile")
        for row in boundary["players"]:
            seat = row["seat"]
            if seat not in SEATS or row["view"].get("player") != seat or row["view"].get("schema") != "tft.observation.full_game.v1":
                raise RuntimeError("native observation identity differs from acting seat")
            if row.get("placement") is not None:
                placement = row["placement"]
                if type(placement) is not int or not 1 <= placement <= 8:
                    raise RuntimeError("invalid native placement")
                if seat in placements and placements[seat] != placement:
                    raise RuntimeError("native placement changed")
                placements[seat] = placement
            boards[seat] = max(boards[seat], _board_size(row["view"], seat))
        if boundary.get("finished"):
            if set(placements) != set(SEATS) or len(set(placements.values())) != 8:
                raise RuntimeError("finished native match lacks eight unique placements")
            return Episode(seed, placements, tick, identity, dict(history), dict(entropies), boards)
        if tuple(boundary["epoch"]) != epoch:
            epoch = tuple(boundary["epoch"])
            epoch_actions = 0
        epoch_actions += 1
        commands = {}
        for row in boundary["players"]:
            seat = row["seat"]
            if seat in placements:
                continue
            rng = rngs[seat]
            menu = legal_menu(row["candidates"], rng, candidates_per_group)
            if not menu:
                if row["view"].get("planningOpen") is True:
                    raise RuntimeError("open planning has no legal action")
                commands[seat] = None
                continue
            # A bounded planning sequence prevents infinite buy/sell/move loops.
            # Forced pass is still selected from the authoritative native menu.
            if epoch_actions > max_actions_per_epoch:
                passes = [entry for entry in menu if entry["action"] == [0]]
                if not passes:
                    raise RuntimeError("native planning did not supply a legal pass within action cap")
                commands[seat] = [0]
                continue
            selected = policy if not random_opponents or seat == learner_seat else random_policy
            action, log_prob, entropy = selected.select(row["view"], menu, rng, not random_opponents)
            if not any(action == entry["action"] for entry in menu):
                raise RuntimeError("policy returned a non-legal native candidate")
            commands[seat] = deepcopy(action)
            if log_prob is not None:
                history[seat].append(log_prob)
            if entropy is not None:
                entropies[seat].append(entropy)
        boundary = game.joint_step(commands)
    raise RuntimeError("full game exceeded experiment boundary limit; no reward assigned")


def _native_factory():
    from .runtime import verify_installed
    verify_installed()  # Strict existing wheel/source/data/environment lock.
    from tft_simulator import FullGameEnvironment
    required = ("reset_authored", "decision_boundary", "joint_step")
    if not all(hasattr(FullGameEnvironment, name) for name in required):
        raise RuntimeError("locked native wheel lacks the Set 19 authored full-game API (PR #1059)")
    return FullGameEnvironment


def evaluate(factory, profile: dict, policy, seeds: list[int]) -> dict:
    """One learned player versus seven fresh random policies; paired seeds/seats."""
    places, control, boards = [], [], []
    for index, seed in enumerate(seeds):
        learner_seat = SEATS[index % len(SEATS)]
        trained = play_episode(factory, profile, seed, policy,
                               random_opponents=True, learner_seat=learner_seat)
        baseline = play_episode(factory, profile, seed, RandomPolicy(),
                                random_opponents=True, learner_seat=learner_seat)
        places.append(trained.placements[learner_seat])
        control.append(baseline.placements[learner_seat])
        boards.append(trained.max_board_size[learner_seat])
    return {"games": len(seeds), "learned_mean_placement": mean(places),
            "random_mean_placement": mean(control),
            "learned_mean_max_board_size": mean(boards),
            "learned_placements": places, "random_placements": control}


def run(args: argparse.Namespace) -> dict:
    output = Path(args.output).resolve()
    if output.exists():
        raise FileExistsError("fresh experiment output directory required; no run overwrite")
    if args.episodes < 1 or args.evaluate < 1 or args.hp != 10:
        raise ValueError("pilot requires positive episodes/evaluation and explicit 10 HP")
    source_profile = json.loads(Path(args.profile).read_text(encoding="utf-8"))
    profile = short_game_profile(source_profile, args.hp)
    factory = _native_factory()  # Fail before writing output or loading Torch.
    model = TorchPolicy(seed=args.seed, learning_rate=args.learning_rate)
    losses, placements = [], []
    reference = None
    for i in range(args.episodes):
        episode = play_episode(factory, profile, args.seed + i, model)
        immutable = {key: value for key, value in episode.identity.items() if key != "seed"}
        if reference is not None and immutable != reference:
            raise RuntimeError("native game identity drifted across training seeds")
        reference = immutable
        losses.append(model.update(episode))
        placements.append(episode.placements)
    eval_seeds = [args.seed + 1_000_000 + index for index in range(args.evaluate)]
    metrics = evaluate(factory, profile, model, eval_seeds)
    receipt = {"schema": SCHEMA, "config": {"seed": args.seed, "hp": args.hp,
               "episodes": args.episodes, "evaluation_games": args.evaluate,
               "learning_rate": args.learning_rate}, "profile_sha256": profile_digest(profile),
               "source_profile_sha256": profile_digest(source_profile),
               "native_reset_identity": episode.identity, "training_loss": losses,
               "training_placements": placements, "evaluation": metrics,
               "evaluation_seeds": eval_seeds,
               "limitations": "provisional Set 19; native simulator placement only; not live-game skill"}
    output.mkdir(parents=True, exist_ok=False)
    (output / "result.json").write_text(json.dumps(receipt, sort_keys=True, indent=2) + "\n")
    model.torch.save({"schema": SCHEMA, "model_state": model.net.state_dict(),
                      "profile_sha256": profile_digest(profile),
                      "native_reset_identity": episode.identity}, output / "policy.pt")
    return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, help="assembled source-pinned Set 19 authored JSON")
    parser.add_argument("--output", required=True, help="new empty/nonexistent results directory")
    parser.add_argument("--hp", type=int, default=10, choices=[10], help="experimental only; never modifies normal game")
    parser.add_argument("--seed", type=int, default=20261222)
    parser.add_argument("--episodes", type=int, default=32)
    parser.add_argument("--evaluate", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    args = parser.parse_args(argv)
    result = run(args)
    print(json.dumps({"evaluation": result["evaluation"], "output": args.output}, indent=2))


if __name__ == "__main__":
    main()
