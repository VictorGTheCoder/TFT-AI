"""Structured spatial combat surrogate. Uses the native-labelled v1 dataset contract."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import time

import torch
from torch import nn
from torch.nn import functional as F

from .combat_surrogate import (
    MAX_UNITS, FEATURES, decode, digest, features, load_dataset,
)

SCHEMA = "tft.combat-spatial.v2"
MAX_TRAITS = 64
KINDS = ("champions", "items", "traits")


def trait_ids(scenario):
    catalog = scenario.get("combatTraits", {}).get("definitions", {}).get("value", [])
    return sorted({row["stableId"] for row in catalog if isinstance(row.get("stableId"), str)})


def build_vocab(rows):
    """Fit identities on training inputs only. Zero is padding, one is unknown."""
    found = {key: set() for key in KINDS}
    for i in range(len(rows)):
        s = rows.record(i)["scenario"]
        found["traits"].update(trait_ids(s))
        for team in s["teams"]:
            for u in team["units"]:
                found["champions"].add(u["champion"])
                found["items"].update(u.get("items", []))
    return {key: sorted(values) for key, values in found.items()}


def encode_spatial(scenario, vocab):
    maps = {key: {name: i+2 for i, name in enumerate(vocab[key])} for key in KINDS}
    units = scenario.get("teams")
    if not isinstance(units, list) or len(units) != 2:
        raise ValueError("expected two native teams")
    # Only combat inputs enter the model; transport identities and seeds do not.
    champ = torch.zeros(2, MAX_UNITS, dtype=torch.long)
    items = torch.zeros(2, MAX_UNITS, 3, dtype=torch.long)
    xy = torch.zeros(2, MAX_UNITS, 2, dtype=torch.long)
    numeric = torch.zeros(2, MAX_UNITS, FEATURES+1)
    valid = torch.zeros(2, MAX_UNITS, dtype=torch.bool)
    team_features = []
    for side, team in enumerate(units):
        roster = team["units"]
        if not 1 <= len(roster) <= MAX_UNITS:
            raise ValueError("invalid team size")
        team_features.append(features({k: v for k, v in team.items() if k != "units"}))
        for j, u in enumerate(sorted(roster, key=lambda u: (
                u["position"]["y"], u["position"]["x"], u["champion"]))):
            pos = u["position"]
            x, y = pos["x"], pos["y"]
            if type(x) is not int or type(y) is not int or not 0 <= x < 7 or not 0 <= y < 8:
                raise ValueError("invalid native hex")
            held = u.get("items", [])
            if len(held) > 3:
                raise ValueError("too many items for spatial encoder")
            champ[side, j] = maps["champions"].get(u["champion"], 1)
            for k, item in enumerate(held):
                items[side, j, k] = maps["items"].get(item, 1)
            xy[side, j] = torch.tensor([x, y])
            extra = {k: v for k, v in u.items()
                     if k not in ("id", "unitId", "champion", "items", "position", "star")}
            numeric[side, j] = torch.tensor([float(u.get("star", 1))/3] + features(extra))
            valid[side, j] = True
    names = trait_ids(scenario)
    if len(names) > MAX_TRAITS:
        raise ValueError("too many trait definitions for spatial encoder")
    traits = torch.zeros(MAX_TRAITS, dtype=torch.long)
    for i, name in enumerate(names):
        traits[i] = maps["traits"].get(name, 1)
    context = {k: v for k, v in scenario.items()
               if k not in ("teams", "metadata", "schemaVersion", "combatTraits")}
    # Definitions are pinned by the native runtime. Preserve other trait inputs.
    context["traitExecution"] = scenario.get("traitExecution", {})
    return (champ, items, xy, numeric, valid, traits, torch.tensor(team_features),
            torch.tensor(features(context)))


class SpatialBlock(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        if width % heads:
            raise ValueError("width must be divisible by heads")
        self.heads = heads
        self.norm1 = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3*width)
        self.out = nn.Linear(width, width)
        self.norm2 = nn.LayerNorm(width)
        self.ff = nn.Sequential(nn.Linear(width, 3*width), nn.GELU(), nn.Linear(3*width, width))
        self.relative = nn.Embedding(2*15*13*2, heads)
        nn.init.zeros_(self.relative.weight)

    def forward(self, h, keep, relation, unit_start, unit_count):
        b, n, d = h.shape
        q, k, v = self.qkv(self.norm1(h)).reshape(
            b, n, 3, self.heads, d//self.heads).permute(2, 0, 3, 1, 4).unbind(0)
        bias = h.new_zeros(b, self.heads, n, n)
        bias[:, :, unit_start:unit_start+unit_count, unit_start:unit_start+unit_count] = (
            self.relative(relation).permute(0, 3, 1, 2))
        bias = bias.masked_fill(~keep[:, None, None, :], float("-inf"))
        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        h = h + self.out(attn.transpose(1, 2).reshape(b, n, d))
        return h + self.ff(self.norm2(h))


class SpatialCombat(nn.Module):
    """Winner and conditional survivor counts; preserves the native target contract."""
    def __init__(self, vocab, width=256, layers=5, heads=8):
        super().__init__()
        if width < 8 or heads < 1 or width % heads or layers < 1:
            raise ValueError("invalid transformer dimensions")
        self.vocab = vocab
        self.config = dict(width=width, layers=layers, heads=heads)
        self.champion = nn.Embedding(len(vocab["champions"])+2, width, padding_idx=0)
        self.item = nn.Embedding(len(vocab["items"])+2, width, padding_idx=0)
        self.trait = nn.Embedding(len(vocab["traits"])+2, width, padding_idx=0)
        self.side = nn.Embedding(2, width)
        self.kind = nn.Embedding(4, width)
        self.unit_numeric = nn.Linear(FEATURES+1, width)
        self.team_numeric = nn.Linear(FEATURES, width)
        self.context_numeric = nn.Linear(FEATURES, width)
        self.hex = nn.Embedding(56, width)
        self.blocks = nn.ModuleList(SpatialBlock(width, heads) for _ in range(layers))
        self.norm = nn.LayerNorm(width)
        self.winner = nn.Linear(width, 3)
        # Conditional count heads avoid a sparse 3*29*29 categorical head.
        self.counts = nn.Linear(width, 3*2*(MAX_UNITS+1))

    def forward(self, champ, items, xy, numeric, valid, traits, team_numeric, context):
        b = champ.shape[0]
        dev = champ.device
        side = torch.arange(2, device=dev)
        unit_side = side[None, :, None]
        unit = (self.champion(champ) + self.item(items).sum(-2)
                + self.unit_numeric(numeric) + self.hex(xy[..., 1]*7+xy[..., 0])
                + self.side(unit_side) + self.kind.weight[1]).reshape(b, -1, self.config["width"])
        team = self.team_numeric(team_numeric) + self.side(side) + self.kind.weight[2]
        trait = self.trait(traits) + self.kind.weight[3]
        root = (self.context_numeric(context) + self.kind.weight[0])[:, None, :]
        h = torch.cat((root, team, unit, trait), dim=1)
        keep = torch.cat((torch.ones(b, 3, dtype=torch.bool, device=dev),
                          valid.reshape(b, -1), traits.ne(0)), dim=1)
        coords = xy.reshape(b, -1, 2)
        dx = coords[:, :, None, 0] - coords[:, None, :, 0]
        dy = coords[:, :, None, 1] - coords[:, None, :, 1]
        sides = side.repeat_interleave(MAX_UNITS)
        rel = (((coords[:, :, None, 1] % 2 * 15 + dy + 7)*13 + dx + 6)*2
               + (sides[:, None] == sides[None, :]).long())
        for block in self.blocks:
            h = block(h, keep, rel, 3, 2*MAX_UNITS)
        root = self.norm(h[:, 0])
        return self.winner(root), self.counts(root).reshape(b, 3, 2, MAX_UNITS+1)

    @torch.no_grad()
    def predict(self, scenarios):
        if not scenarios:
            raise ValueError("empty prediction batch")
        device = next(self.parameters()).device
        encoded = [encode_spatial(s, self.vocab) for s in scenarios]
        batch = [torch.stack(parts).to(device) for parts in zip(*encoded)]
        winner, counts = self(*batch)
        return winner.softmax(-1), counts.softmax(-1)

    @torch.no_grad()
    def sample(self, scenarios, *, generator=None):
        win, counts = self.predict(scenarios)
        w = torch.multinomial(win, 1, generator=generator).squeeze(1)
        selected = counts[torch.arange(len(w), device=w.device), w]
        n = torch.multinomial(selected.reshape(-1, MAX_UNITS+1), 1, generator=generator).reshape(-1, 2)
        return [{"winningTeam": a, "survivorsLeft": c, "survivorsRight": d}
                for a, (c, d) in zip(w.tolist(), n.tolist())]


def loss_fn(outputs, labels):
    win, counts = outputs
    w, a, b = decode(labels)
    chosen = counts[torch.arange(len(w), device=w.device), w]
    return (F.cross_entropy(win, w) + F.cross_entropy(chosen[:, 0], a)
            + F.cross_entropy(chosen[:, 1], b))


def spatial_batches(rows, vocab, size, device, rng=None):
    indices = list(range(len(rows)))
    if rng is not None:
        rng.shuffle(indices)
    for start in range(0, len(indices), size):
        records = [rows.record(i) for i in indices[start:start+size]]
        encoded = [encode_spatial(r["scenario"], vocab) for r in records]
        yield ([torch.stack(parts).to(device) for parts in zip(*encoded)],
               torch.tensor([r["target"] for r in records], device=device))


@torch.no_grad()
def evaluate(model, rows, size, device):
    model.eval()
    total = hits = 0
    nll = brier = mae = 0.
    grid = torch.arange(MAX_UNITS+1, device=device)
    for inputs, y in spatial_batches(rows, model.vocab, size, device):
        win, counts = model(*inputs)
        w, a, b = decode(y)
        n = len(y)
        total += n
        hits += (win.argmax(-1) == w).sum().item()
        nll += loss_fn((win, counts), y).item()*n
        p = win.softmax(-1)
        brier += (p-F.one_hot(w, 3)).square().sum().item()
        expected = ((counts.softmax(-1)*grid).sum(-1)*p[:, :, None]).sum(1)
        mae += ((expected[:, 0]-a).abs()+(expected[:, 1]-b).abs()).sum().item()/2
    return dict(examples=total, winner_accuracy=hits/total, winner_brier=brier/total,
                conditional_nll=nll/total, survivor_mae=mae/total)


def train(data, out, *, width=256, layers=5, heads=8, epochs=20, batch_size=64, seed=42, device="cpu"):
    if min(epochs, batch_size) < 1 or Path(out).exists():
        raise ValueError("invalid training controls or output already exists")
    manifest, rows = load_dataset(data)
    vocab = build_vocab(rows["train"])
    torch.manual_seed(seed)
    rng = random.Random(seed)
    model = SpatialCombat(vocab, width, layers, heads).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    out = Path(out)
    out.mkdir(parents=True)
    best = float("inf")
    history = []
    for epoch in range(epochs):
        model.train()
        for inputs, y in spatial_batches(rows["train"], vocab, batch_size, device, rng):
            loss = loss_fn(model(*inputs), y)
            if not torch.isfinite(loss):
                raise FloatingPointError("nonfinite loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
        score = evaluate(model, rows["validation"], batch_size, device)
        history.append(score)
        if score["conditional_nll"] < best:
            best = score["conditional_nll"]
            torch.save(dict(schema=SCHEMA, config=model.config, vocab=vocab, weights=model.state_dict(),
                            dataset_manifest=digest(manifest), epoch=epoch+1), out/"best.pt")
    (out/"training.json").write_text(json.dumps(dict(schema=SCHEMA, seed=seed, history=history,
                                                    dataset_manifest=digest(manifest)), indent=2))


def load_model(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=True)
    if ck.get("schema") != SCHEMA:
        raise ValueError("unsupported spatial checkpoint")
    model = SpatialCombat(ck["vocab"], **ck["config"]).to(device)
    model.load_state_dict(ck["weights"])
    return model.eval(), ck


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    t = sub.add_parser("train")
    t.add_argument("--out", required=True)
    for k, default in (("width", 256), ("layers", 5), ("heads", 8), ("epochs", 20),
                       ("batch-size", 64), ("seed", 42)):
        t.add_argument("--"+k, type=int, default=default)
    e = sub.add_parser("evaluate")
    e.add_argument("--checkpoint", required=True)
    e.add_argument("--batch-size", type=int, default=64)
    for parser in (t, e):
        parser.add_argument("--data", required=True)
        parser.add_argument("--device", default="cpu")
    a = p.parse_args()
    if a.command == "train":
        train(a.data, a.out, width=a.width, layers=a.layers, heads=a.heads, epochs=a.epochs,
              batch_size=a.batch_size, seed=a.seed, device=a.device)
    else:
        manifest, rows = load_dataset(a.data)
        model, ck = load_model(a.checkpoint, a.device)
        if digest(manifest) != ck["dataset_manifest"] or a.batch_size < 1:
            raise ValueError("dataset identity or batch size mismatch")
        print(json.dumps(evaluate(model, rows["test"], a.batch_size, a.device), indent=2))


if __name__ == "__main__":
    main()
