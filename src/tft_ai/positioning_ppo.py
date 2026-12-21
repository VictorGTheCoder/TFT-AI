"""Optional finite-horizon actor/critic and bounded PPO updates.

The caller collects complete native positioning episodes. At its move limit it
executes one native pass, attaches that terminal reward to the last chosen move,
and marks that move terminal. The forced pass is not a sampled policy action.
No replay state, combat seed, champion statistics or target layout is a feature.
"""
from __future__ import annotations

import math
import random

import torch
from torch import nn
from torch.distributions import Categorical
from torch.nn import functional as F

from .minimal_policy import MinimalPositioningPolicy


MODEL_SCHEMA = "tft.positioning-actor-critic.v2"


class PositioningActorCritic(MinimalPositioningPolicy):
    """The v1 candidate scorer plus explicit remaining budget and a value head."""

    def __init__(self, champions, items, width=64):
        super().__init__(champions, items, width)
        self.budget_context = nn.Linear(1, 2 * width, bias=False)
        nn.init.zeros_(self.budget_context.weight)
        self.value_head = nn.Sequential(nn.Linear(2 * width + 1, width), nn.Tanh(),
                                        nn.Linear(width, 1))

    def forward(self, observation, legal_actions, remaining_moves, max_moves):
        if (type(max_moves) is not int or max_moves < 1
                or type(remaining_moves) is not int or not 0 <= remaining_moves <= max_moves):
            raise ValueError("expected integer remaining moves within a positive move budget")
        budget = self.champion.weight.new_tensor([remaining_moves / max_moves])
        actions, logits, context = self._forward_with_context(
            observation, legal_actions, self.budget_context(budget))
        value = self.value_head(torch.cat((context, budget))).squeeze(-1)
        return actions, logits, value

    @torch.no_grad()
    def act(self, observation, legal_actions, remaining_moves, max_moves,
            deterministic=False):
        actions, logits, value = self(observation, legal_actions, remaining_moves, max_moves)
        distribution = Categorical(logits=logits)
        index = logits.argmax() if deterministic else distribution.sample()
        return {"action": actions[int(index)],
                "log_prob": float(distribution.log_prob(index)), "value": float(value)}

    @torch.no_grad()
    def select_action(self, observation, legal_actions, remaining_moves, max_moves):
        return self.act(observation, legal_actions, remaining_moves, max_moves,
                        deterministic=True)["action"]

    def save(self, path, metadata=None):
        torch.save({"schema": MODEL_SCHEMA, "champions": self.champions, "items": self.items,
                    "width": self.width, "weights": self.state_dict(),
                    "metadata": metadata or {}}, path)

    @classmethod
    def load(cls, path):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if checkpoint["schema"] != MODEL_SCHEMA:
            raise ValueError("unsupported actor/critic checkpoint")
        model = cls(checkpoint["champions"], checkpoint["items"], checkpoint["width"])
        model.load_state_dict(checkpoint["weights"])
        return model.eval()

    @classmethod
    def from_policy(cls, policy):
        model = cls(policy.champions, policy.items, policy.width)
        model.to(policy.champion.weight.device)
        missing, unexpected = model.load_state_dict(policy.state_dict(), strict=False)
        if unexpected or any(not name.startswith(("budget_context.", "value_head."))
                             for name in missing):
            raise ValueError("incompatible source policy")
        return model


def generalized_advantages(rewards, values, *, gamma=1.0, gae_lambda=0.95):
    """GAE for ONE complete episode; terminal bootstrap is exactly zero."""
    if not 0 <= gamma <= 1 or not 0 <= gae_lambda <= 1:
        raise ValueError("gamma and lambda must lie within [0, 1]")
    rewards = torch.as_tensor(rewards, dtype=torch.float32)
    values = torch.as_tensor(values, dtype=torch.float32)
    if (rewards.ndim != 1 or rewards.numel() == 0 or rewards.shape != values.shape
            or not torch.isfinite(rewards).all() or not torch.isfinite(values).all()):
        raise ValueError("expected nonempty finite episode rewards and values")
    advantages = torch.empty_like(rewards)
    following_value, following_advantage = 0.0, 0.0
    for index in reversed(range(len(rewards))):
        delta = rewards[index] + gamma * following_value - values[index]
        following_advantage = delta + gamma * gae_lambda * following_advantage
        advantages[index] = following_advantage
        following_value = values[index]
    return advantages, advantages + values


def clipped_policy_loss(log_prob, old_log_prob, advantages, clip=0.2):
    """Negative PPO clipped surrogate, including the negative-advantage case."""
    if not 0 < clip < 1:
        raise ValueError("clip must lie strictly between zero and one")
    ratio = (log_prob - old_log_prob).exp()
    return -torch.minimum(ratio * advantages,
                          ratio.clamp(1 - clip, 1 + clip) * advantages).mean()


def _row_prediction(model, row):
    actions, logits, value = model(row["observation"], row["legal_action_mask"],
                                   row["remaining_moves"], row["max_moves"])
    try:
        index = actions.index(row["action"])
    except ValueError as exc:
        raise ValueError("recorded action is absent from its native legal mask") from exc
    return logits, value, torch.tensor(index, device=logits.device)


def _batch_predictions(model, rows):
    """Keep existing per-state fallback; entity models encode a padded batch."""
    if not hasattr(model, "forward_batch"):
        return [_row_prediction(model, row) for row in rows]
    outputs = model.forward_batch(rows)
    if len(outputs) != len(rows):
        raise ValueError("model batch cardinality changed")
    predictions = []
    for row, (actions, logits, value) in zip(rows, outputs):
        try:
            index = actions.index(row["action"])
        except ValueError as exc:
            raise ValueError("recorded action is absent from its native legal mask") from exc
        predictions.append((logits, value, torch.tensor(index, device=logits.device)))
    return predictions


def behavior_clone(model, rows, *, epochs=10, lr=0.001, batch_size=32, seed=0,
                   optimizer=None, epoch_offset=0):
    """Fit teacher actions; the caller owns split, validation and checkpoints.

    Reuse one optimizer and the same seed, rows/order and batch size across
    calls, setting epoch_offset to completed epochs. This preserves optimizer
    moments and exactly the uninterrupted shuffle sequence; epoch labels remain
    cumulative. A supplied optimizer keeps its learning rates (lr is used only
    when creating Adam here). For process restart, restore both model weights
    and optimizer.state_dict(), then resume with the saved epoch_offset.
    """
    if (not rows or type(epochs) is not int or epochs < 1
            or type(batch_size) is not int or batch_size < 1
            or type(epoch_offset) is not int or epoch_offset < 0):
        raise ValueError("nonempty rows, positive training limits and nonnegative epoch offset required")
    if optimizer is None:
        if not math.isfinite(lr) or lr <= 0:
            raise ValueError("positive finite learning rate required")
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    if not isinstance(optimizer, torch.optim.Optimizer):
        raise ValueError("expected a PyTorch optimizer for this model")
    parameters = {id(parameter) for parameter in model.parameters()}
    trainable = {id(parameter) for parameter in model.parameters() if parameter.requires_grad}
    owned = [id(parameter) for group in optimizer.param_groups for parameter in group["params"]]
    if (len(owned) != len(set(owned)) or not trainable <= set(owned)
            or not set(owned) <= parameters):
        raise ValueError("optimizer must own this model's trainable parameters without foreign or duplicate parameters")
    rng = random.Random(seed)
    # Replay only inexpensive index shuffles; default calls retain the original
    # ordering and chunk boundaries do not change training or consume Torch RNG.
    for _ in range(epoch_offset):
        previous_order = list(range(len(rows)))
        rng.shuffle(previous_order)
    history = []
    for epoch in range(epochs):
        model.train()
        order = list(range(len(rows)))
        rng.shuffle(order)
        total, correct = 0.0, 0
        for start in range(0, len(order), batch_size):
            losses = []
            for logits, _, target in _batch_predictions(model, [rows[index] for index in order[start:start + batch_size]]):
                loss = F.cross_entropy(logits.unsqueeze(0), target.unsqueeze(0))
                losses.append(loss)
                total += float(loss.detach())
                correct += int(logits.argmax() == target)
            loss = torch.stack(losses).mean()
            if not torch.isfinite(loss):
                raise ValueError("nonfinite behavior cloning loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
        history.append({"epoch": epoch_offset + epoch + 1, "loss": total / len(rows),
                        "action_accuracy": correct / len(rows), "rows": len(rows),
                        "optimizer_steps": (len(rows) + batch_size - 1) // batch_size})
    return history


def ppo_update(model, optimizer, episodes, *, epochs=4, minibatch_size=32, seed=0,
               gamma=1.0, gae_lambda=0.95, clip=0.2, entropy_coef=0.01,
               value_coef=0.5, max_grad_norm=0.5, target_kl=0.03):
    """Update once from complete on-policy episodes, without native simulation.

    Each row contains observation, legal_action_mask, action, remaining_moves,
    max_moves, old_log_prob, old_value, reward and terminal. Only the final row
    may be terminal; all episodes must terminate. Store the probabilities from
    collection before any optimizer update. Minibatches keep canonical actions
    and their original masks together; no global fixed action-index mapping.
    """
    if not episodes or epochs < 1 or minibatch_size < 1:
        raise ValueError("nonempty episodes and positive update limits required")
    if (not 0 < clip < 1 or not all(math.isfinite(x) and x >= 0
                                   for x in (entropy_coef, value_coef, target_kl))
            or not math.isfinite(max_grad_norm) or max_grad_norm <= 0):
        raise ValueError("invalid PPO loss or stability parameter")
    rows, all_advantages, all_returns = [], [], []
    for episode in episodes:
        if (not episode or episode[-1]["terminal"] is not True
                or any(row["terminal"] is not False for row in episode[:-1])):
            raise ValueError("PPO requires complete episodes with exactly one final terminal")
        for row in episode:
            if not math.isfinite(row["old_log_prob"]) or row["old_log_prob"] > 1e-6:
                raise ValueError("invalid collected log probability")
        advantage, returns = generalized_advantages(
            [row["reward"] for row in episode], [row["old_value"] for row in episode],
            gamma=gamma, gae_lambda=gae_lambda)
        rows.extend(episode)
        all_advantages.append(advantage)
        all_returns.append(returns)
    device = model.champion.weight.device
    advantages = torch.cat(all_advantages).to(device)
    returns = torch.cat(all_returns).to(device)
    # A one-transition or zero-variance batch still retains its learning signal.
    std = advantages.std(unbiased=False)
    if len(advantages) > 1 and float(std) > 1e-8:
        advantages = (advantages - advantages.mean()) / std
    old_log_probs = torch.tensor([row["old_log_prob"] for row in rows], device=device)
    rng = random.Random(seed)
    totals = {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0,
              "approx_kl": 0.0, "clip_fraction": 0.0, "grad_norm": 0.0}
    updates, measured, early_stop, stop_kl = 0, 0, False, None
    model.train()
    for _ in range(epochs):
        order = list(range(len(rows)))
        rng.shuffle(order)
        for start in range(0, len(order), minibatch_size):
            indices = order[start:start + minibatch_size]
            log_probs, values, entropies = [], [], []
            for logits, value, target in _batch_predictions(model, [rows[index] for index in indices]):
                distribution = Categorical(logits=logits)
                log_probs.append(distribution.log_prob(target))
                values.append(value)
                entropies.append(distribution.entropy())
            log_probs = torch.stack(log_probs)
            log_ratio = log_probs - old_log_probs[indices]
            ratio = log_ratio.exp()
            approx_kl = ((ratio - 1) - log_ratio).mean()
            if not torch.isfinite(approx_kl):
                raise ValueError("nonfinite PPO probability ratio")
            if target_kl and float(approx_kl.detach()) > target_kl:
                early_stop = True
                stop_kl = float(approx_kl.detach())
                break
            policy_loss = clipped_policy_loss(log_probs, old_log_probs[indices],
                                               advantages[indices], clip)
            value_loss = F.mse_loss(torch.stack(values), returns[indices])
            entropy = torch.stack(entropies).mean()
            loss = policy_loss + value_coef * value_loss - entropy_coef * entropy
            if not torch.isfinite(loss):
                raise ValueError("nonfinite PPO loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            norm = nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm,
                                            error_if_nonfinite=True)
            optimizer.step()
            metrics = {"policy_loss": policy_loss, "value_loss": value_loss,
                       "entropy": entropy, "approx_kl": approx_kl,
                       "clip_fraction": ((ratio - 1).abs() > clip).float().mean(),
                       "grad_norm": norm}
            for key, value in metrics.items():
                totals[key] += float(value.detach()) * len(indices)
            measured += len(indices)
            updates += 1
        if early_stop:
            break
    return {**{key: total / max(measured, 1) for key, total in totals.items()},
            "optimizer_steps": updates, "transitions": len(rows),
            "episodes": len(episodes), "early_stop_kl": early_stop, "stop_kl": stop_kl}
