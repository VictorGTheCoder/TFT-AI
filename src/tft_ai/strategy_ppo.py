"""Masked actor-critic PPO for strategy environments; CPU reference implementation."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random

import torch
from torch import nn
from torch.distributions import Categorical

from .strategy_env import ACTIONS, GLOBALS, SLOTS, VOCAB, EconomyFixture


class StrategyActorCritic(nn.Module):
    """Slot-aware encoder with a shared policy and value representation."""
    def __init__(self, width=64):
        super().__init__()
        self.width = width
        self.units = nn.Embedding(VOCAB, width)
        self.stars = nn.Embedding(4, width)
        self.positions = nn.Parameter(torch.randn(SLOTS + 1, width) * 0.02)
        self.globals = nn.Linear(GLOBALS, width)
        layer = nn.TransformerEncoderLayer(width, 4, width * 4, dropout=0,
                                            batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(width)
        self.policy = nn.Sequential(nn.Linear(width * (SLOTS + 1), width),
                                    nn.Tanh(), nn.Linear(width, ACTIONS))
        self.value = nn.Sequential(nn.Linear(width, width), nn.Tanh(), nn.Linear(width, 1))

    def forward(self, ids, stars, globals_, mask):
        if not bool(mask.any(dim=-1).all()):
            raise ValueError("every policy state must have a legal action")
        tokens = self.units(ids) + self.stars(stars)
        tokens = torch.cat((self.globals(globals_)[:, None, :], tokens), dim=1)
        tokens = self.norm(self.encoder(tokens + self.positions))
        logits = self.policy(tokens.flatten(1)).masked_fill(~mask, -torch.inf)
        return Categorical(logits=logits), self.value(tokens[:, 0]).squeeze(-1)


def batch_observations(observations, masks):
    return (torch.tensor([o["ids"] for o in observations], dtype=torch.long),
            torch.tensor([o["stars"] for o in observations], dtype=torch.long),
            torch.tensor([o["global"] for o in observations], dtype=torch.float32),
            torch.tensor(masks, dtype=torch.bool))


def advantages(rewards, values, lam=0.95):
    """GAE for a complete episode with gamma=1 and zero terminal bootstrap."""
    if not rewards or len(rewards) != len(values) or not 0 <= lam <= 1:
        raise ValueError("invalid episode")
    result = [0.0] * len(rewards)
    following_value = following_adv = 0.0
    for i in reversed(range(len(rewards))):
        delta = rewards[i] + following_value - values[i]
        following_adv = delta + lam * following_adv
        result[i] = following_adv
        following_value = values[i]
    return result, [a + v for a, v in zip(result, values)]


@torch.no_grad()
def rollout(model, env, seed, deterministic=False):
    obs, mask = env.reset(seed)
    rows, rewards, values = [], [], []
    done = False
    while not done:
        inputs = batch_observations([obs], [mask])
        dist, value = model(*inputs)
        action = dist.probs.argmax(-1) if deterministic else dist.sample()
        rows.append((obs, mask, int(action.item()), float(dist.log_prob(action).item())))
        obs, mask, reward, done = env.step(int(action.item()))
        rewards.append(reward)
        values.append(float(value.item()))
    adv, returns = advantages(rewards, values)
    return list(zip(rows, adv, returns)), sum(rewards)


def update(model, optimizer, samples, *, epochs=3, minibatch=64, clip=0.2):
    if not samples or epochs < 1 or minibatch < 1:
        raise ValueError("invalid PPO batch")
    rows, adv, returns = zip(*samples)
    observations, masks, actions, old_log = zip(*rows)
    inputs = batch_observations(observations, masks)
    actions = torch.tensor(actions, dtype=torch.long)
    old_log = torch.tensor(old_log)
    adv = torch.tensor(adv, dtype=torch.float32)
    returns = torch.tensor(returns, dtype=torch.float32)
    adv = (adv - adv.mean()) / adv.std(unbiased=False).clamp_min(1e-8)
    stats = []
    for _ in range(epochs):
        for index in torch.randperm(len(samples)).split(minibatch):
            dist, value = model(*(x[index] for x in inputs))
            log_prob = dist.log_prob(actions[index])
            ratio = (log_prob - old_log[index]).exp()
            surrogate = torch.minimum(ratio * adv[index],
                ratio.clamp(1-clip, 1+clip) * adv[index])
            value_loss = (value - returns[index]).square().mean()
            loss = -surrogate.mean() + 0.5 * value_loss - 0.001 * dist.entropy().mean()
            if not torch.isfinite(loss):
                raise FloatingPointError("nonfinite PPO loss")
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            optimizer.step()
            stats.append((float(loss.detach()), float(value_loss.detach())))
    return {"loss": sum(x[0] for x in stats)/len(stats),
            "value_loss": sum(x[1] for x in stats)/len(stats)}


def evaluate(model, seeds):
    scores = [rollout(model, EconomyFixture(), seed, True)[1] for seed in seeds]
    return sum(scores) / len(scores)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--updates", type=int, default=10)
    parser.add_argument("--episodes", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.updates < 1 or args.episodes < 1:
        parser.error("updates and episodes must be positive")
    if args.out.exists():
        parser.error("output directory already exists")
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    model = StrategyActorCritic()
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
    args.out.mkdir(parents=True)
    evaluation_seeds = range(args.seed + 1_000_000_000, args.seed + 1_000_000_008)
    print(json.dumps({"fixture": True, "initial_eval": evaluate(model, evaluation_seeds)}), flush=True)
    for iteration in range(args.updates):
        samples, scores = [], []
        for episode in range(args.episodes):
            seed = args.seed + iteration * args.episodes + episode
            if seed in evaluation_seeds:
                raise ValueError("training and evaluation seeds overlap")
            rows, score = rollout(model, EconomyFixture(), seed)
            samples.extend(rows)
            scores.append(score)
        stats = update(model, optimizer, samples)
        print(json.dumps({"update": iteration + 1, "train_utility": sum(scores)/len(scores),
                          **stats}), flush=True)
    print(json.dumps({"final_eval": evaluate(model, evaluation_seeds)}), flush=True)
    torch.save({"schema": "tft.strategy-fixture.v1", "width": model.width,
                "seed": args.seed, "weights": model.state_dict()}, args.out / "model.pt")


if __name__ == "__main__":
    main()
