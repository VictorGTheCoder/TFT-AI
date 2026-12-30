"""PPO over native full-game decisions. No game rules are implemented here."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import torch
from torch import nn
from torch.distributions import Categorical
from torch.nn.utils.rnn import pad_sequence

from .strategy_env import NativeLobby, Profile

GROUPS, FEATURES, ACTION_FIELDS, HASH_SIZE = 16, 256, 8, 4096


def stable_hash(value):
    return int.from_bytes(hashlib.blake2b(str(value).encode(), digest_size=8).digest(), "little")


def encode_view(view):
    """Deterministic feature hashing of the public/private native observation.

    Hash collisions are possible. No privileged snapshot is read.
    """
    features = torch.zeros(GROUPS, FEATURES)
    counts = [0] * GROUPS
    def visit(value, path):
        if isinstance(value, dict):
            for key in sorted(value):
                visit(value[key], path + "/" + str(key))
        elif isinstance(value, (list, tuple)):
            for i, item in enumerate(value):
                visit(item, path + "/" + str(i))
        elif value is not None:
            group = stable_hash(path.split("/")[1]) % GROUPS
            if isinstance(value, bool):
                key, weight = path + "=" + str(value), 1.0
            elif isinstance(value, (int, float)):
                if not math.isfinite(value):
                    raise ValueError("nonfinite observation")
                key = path
                weight = math.copysign(math.log1p(abs(value)), value) if value else 0.0
            elif isinstance(value, str):
                key, weight = path + "=" + value, 1.0
            else:
                raise ValueError("unsupported observation field")
            h = stable_hash(key)
            features[group, h % FEATURES] += weight * (1 if (h >> 32) & 1 else -1)
            counts[group] += 1
    visit(view, "")
    for i, count in enumerate(counts):
        features[i] /= math.sqrt(max(1, count))
    return features


def encode_actions(actions):
    """Encode only legal commands; the original commands remain the transport."""
    rows = []
    for action in actions:
        fields = ["choice", action] if isinstance(action, str) else list(action)
        if len(fields) > ACTION_FIELDS:
            raise ValueError("unsupported native action width")
        row = [1 + stable_hash(f"{i}:{v}") % (HASH_SIZE-1) for i, v in enumerate(fields)]
        rows.append(row + [0] * (ACTION_FIELDS-len(row)))
    if not rows:
        raise ValueError("no legal native actions")
    return torch.tensor(rows, dtype=torch.long)


class StrategyActorCritic(nn.Module):
    """Shared state transformer and a scorer for variable native candidates."""
    def __init__(self, width=64):
        super().__init__()
        self.width = width
        self.projection = nn.Linear(FEATURES, width)
        self.groups = nn.Parameter(torch.randn(GROUPS + 1, width) * 0.02)
        self.summary = nn.Parameter(torch.zeros(1, 1, width))
        layer = nn.TransformerEncoderLayer(width, 4, width * 4, dropout=0,
                                            batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(width)
        self.action_embed = nn.Embedding(HASH_SIZE, width, padding_idx=0)
        self.action_proj = nn.Sequential(nn.Linear(ACTION_FIELDS * width, width), nn.Tanh())
        self.query = nn.Linear(width, width)
        self.value = nn.Sequential(nn.Linear(width, width), nn.Tanh(), nn.Linear(width, 1))

    def forward(self, states, actions, mask):
        tokens = torch.cat((self.summary.expand(len(states), -1, -1), self.projection(states)), dim=1)
        context = self.norm(self.encoder(tokens + self.groups))[:, 0]
        candidates = self.action_proj(self.action_embed(actions).flatten(2))
        logits = (candidates * self.query(context)[:, None, :]).sum(-1) / math.sqrt(self.width)
        if not bool(mask.any(dim=1).all()):
            raise ValueError("empty legal action set")
        return Categorical(logits=logits.masked_fill(~mask, -torch.inf)), self.value(context).squeeze(-1)


def batch(states, actions):
    lengths = torch.tensor([len(a) for a in actions])
    padded = pad_sequence(actions, batch_first=True)
    mask = torch.arange(padded.shape[1])[None, :] < lengths[:, None]
    return torch.stack(states), padded, mask


def advantages(rewards, values, rounds, lam=0.95):
    if not rewards or not len(rewards) == len(values) == len(rounds):
        raise ValueError("invalid episode")
    result = [0.0] * len(rewards)
    next_value = next_adv = 0.0
    for i in reversed(range(len(rewards))):
        decay = 1.0 if i+1 < len(rounds) and rounds[i] == rounds[i+1] else lam
        delta = rewards[i] + next_value - values[i]
        next_adv = delta + decay * next_adv
        result[i] = next_adv
        next_value = values[i]
    return result, [a+v for a, v in zip(result, values)]


@torch.no_grad()
def rollout(model, env, seed, deterministic=False, max_ticks=10000):
    boundary = env.reset(seed)
    rows = {i: [] for i in range(1, 9)}
    values = {i: [] for i in rows}
    rewards = {i: [] for i in rows}
    rounds = {i: [] for i in rows}
    places = {}
    for _ in range(max_ticks):
        if boundary["safety_stop"]:
            raise RuntimeError("native safety stop; incomplete episode discarded")
        if boundary["finished"]:
            break
        commands = {}
        for seat, player in env.live.items():
            legal = env.legal(player)
            if not legal:
                commands[seat] = None  # native closed planner
                continue
            state, candidates = encode_view(player["view"]), encode_actions(legal)
            dist, value = model(*batch([state], [candidates]))
            index = dist.probs.argmax(-1) if deterministic else dist.sample()
            j = int(index.item())
            commands[seat] = legal[j]
            rows[seat].append((state, candidates, j, float(dist.log_prob(index).item())))
            values[seat].append(float(value.item()))
            rewards[seat].append(0.0)
            rounds[seat].append(tuple(boundary["epoch"][:2]))
        boundary = env.step(commands)
        for player in boundary["players"]:
            seat, place = player["seat"], player["placement"]
            if place and seat not in places:
                if not 1 <= place <= 8 or not rewards[seat]:
                    raise RuntimeError("invalid native placement")
                places[seat] = place
                rewards[seat][-1] = (9 - 2 * place) / 7
    else:
        raise RuntimeError("decision safety limit; incomplete episode discarded")
    if not boundary["finished"] or sorted(places.values()) != list(range(1, 9)):
        raise RuntimeError("incomplete native placements")
    samples = []
    for seat in rows:
        adv, ret = advantages(rewards[seat], values[seat], rounds[seat])
        samples.extend(zip(rows[seat], adv, ret))
    return samples, places


def update(model, optimizer, samples, epochs=3, minibatch=32, clip=0.2):
    if not samples or epochs < 1 or minibatch < 1 or not 0 < clip < 1:
        raise ValueError("invalid PPO batch")
    stats = []
    for _ in range(epochs):
        for indices in torch.randperm(len(samples)).split(minibatch):
            selected = [samples[int(i)] for i in indices]
            rows, adv, returns = zip(*selected)
            states, candidates, actions, old_log = zip(*rows)
            dist, value = model(*batch(states, candidates))
            log = dist.log_prob(torch.tensor(actions))
            adv = torch.tensor(adv, dtype=torch.float32)
            adv = (adv-adv.mean()) / adv.std(unbiased=False).clamp_min(1e-8)
            ratio = (log-torch.tensor(old_log)).exp()
            surrogate = torch.minimum(ratio*adv, ratio.clamp(1-clip, 1+clip)*adv)
            value_loss = (value-torch.tensor(returns, dtype=torch.float32)).square().mean()
            loss = -surrogate.mean() + 0.5*value_loss - 0.001*dist.entropy().mean()
            if not torch.isfinite(loss):
                raise FloatingPointError("nonfinite PPO loss")
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            optimizer.step()
            stats.append(float(loss.detach()))
    return {"loss": sum(stats)/len(stats)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--set", type=int, default=18)
    parser.add_argument("--patch", default="18.3b")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--updates", type=int, default=1)
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.updates < 1 or args.episodes < 1 or args.out.exists():
        parser.error("positive updates/episodes and a new output directory are required")
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    profile = Profile(args.set, args.patch)
    env = NativeLobby(profile)
    # Fail before creating output if the profile is unsupported or unavailable.
    env.reset(args.seed)
    args.out.mkdir(parents=True)
    model = StrategyActorCritic()
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
    for iteration in range(args.updates):
        samples, places = [], []
        for episode in range(args.episodes):
            rows, ranks = rollout(model, env, args.seed + iteration*args.episodes + episode)
            samples.extend(rows)
            places.append(ranks[1])
        print(json.dumps({"update": iteration+1, "seat1_mean_place": sum(places)/len(places),
                          **update(model, optimizer, samples)}), flush=True)
    torch.save({"schema": "tft.strategy.native.v1", "width": model.width,
                "profile": vars(profile), "identity": env.identity,
                "weights": model.state_dict()}, args.out / "model.pt")


if __name__ == "__main__":
    main()
