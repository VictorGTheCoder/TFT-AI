"""Supervised probabilistic combat surrogate. Native simulator owns all labels.

Collection requires the pinned native runtime and the PR 9 early-board corpus.
This module does not implement combat or full-game settlement.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
from functools import lru_cache
import json
import math
from pathlib import Path
import random
import time

import torch
from torch import nn
from torch.nn import functional as F

SCHEMA = "tft.combat-surrogate.v1"
MAX_UNITS = 28
FEATURES = 128
CLASSES = 3 * (MAX_UNITS + 1) ** 2


def digest(value):
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(data).hexdigest()


def board_splits(ids, seed):
    """Disjoint board identities. Cross-split matchups must be discarded."""
    ids = sorted(set(ids), key=lambda x: digest([seed, x]))
    if len(ids) < 10:
        raise ValueError("at least ten distinct board identities required")
    train, validation = int(len(ids)*0.7), int(len(ids)*0.15)
    return {name: ("train" if i < train else "validation" if i < train+validation else "test")
            for i, name in enumerate(ids)}


def _hash(key):
    return int.from_bytes(hashlib.blake2b(key.encode(), digest_size=8).digest(), "little")


def features(value):
    """Hash structured public combat inputs, excluding transport IDs and seeds."""
    out = [0.0] * FEATURES
    def visit(v, path):
        if isinstance(v, dict):
            for k in sorted(v):
                if k not in ("unitId",):
                    visit(v[k], path + "/" + str(k))
        elif isinstance(v, (list, tuple)):
            for i, x in enumerate(v):
                visit(x, path + "/" + str(i))
        elif v is not None:
            if type(v) is bool:
                key, weight = path + "=" + str(v), 1.0
            elif type(v) in (float, int):
                if not math.isfinite(v):
                    raise ValueError("nonfinite combat input")
                key, weight = path, math.copysign(math.log1p(abs(v)), v)
            elif isinstance(v, str):
                key, weight = path + "=" + v, 1.0
            else:
                raise ValueError("unsupported combat input")
            h = _hash(key)
            out[h % FEATURES] += weight * (1 if (h >> 32) & 1 else -1)
    visit(value, "")
    return out


@lru_cache(maxsize=8192)
def _cached_features(serialized):
    return tuple(features(json.loads(serialized)))


def cached_features(value):
    return _cached_features(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False))


def encode(scenario):
    teams = scenario.get("teams")
    if not isinstance(teams, list) or len(teams) != 2:
        raise ValueError("expected two native scenario teams")
    tokens, masks = [], []
    for team in teams:
        units = team.get("units")
        if not isinstance(units, list) or not 1 <= len(units) <= MAX_UNITS:
            raise ValueError("invalid native team size")
        # Sort by geometry and identity so arbitrary unit transport IDs cannot
        # change the representation. All declared unit attributes are retained.
        units = sorted(units, key=lambda u: (
            u["position"]["y"], u["position"]["x"], u["champion"]))
        values = [cached_features({k: v for k, v in team.items() if k != "units"})]
        values += [cached_features({k: v for k, v in u.items() if k not in ("id", "unitId")}) for u in units]
        valid = len(values)
        values += [[0.0]*FEATURES for _ in range(MAX_UNITS + 1 - valid)]
        tokens.append(values)
        masks.append([True]*valid + [False]*(MAX_UNITS + 1 - valid))
    # Native trait programs and other explicit scenario inputs can affect combat.
    context = {k: v for k, v in scenario.items()
               if k not in ("teams", "metadata", "schemaVersion")}
    return (torch.tensor(tokens, dtype=torch.float32), torch.tensor(masks, dtype=torch.bool),
            torch.tensor(cached_features(context), dtype=torch.float32))


def target(combat):
    winner = combat.get("winningTeam")
    if type(winner) is not int or winner not in (0, 1, 2):
        raise ValueError("invalid native winner")
    survivors = combat.get("survivors")
    if not isinstance(survivors, list):
        raise ValueError("missing native survivors")
    counts = Counter()
    for unit in survivors:
        team = unit.get("team")
        if type(team) is not int or team not in (1, 2):
            raise ValueError("invalid survivor team")
        counts[team] += 1
    a, b = counts[1], counts[2]
    if max(a, b) > MAX_UNITS:
        raise ValueError("survivor count exceeds encoding")
    return (winner * (MAX_UNITS+1) + a) * (MAX_UNITS+1) + b


def decode(classes):
    n = MAX_UNITS + 1
    return classes // (n*n), (classes // n) % n, classes % n


class CombatSurrogate(nn.Module):
    """Joint categorical distribution of winner and both survivor counts."""
    def __init__(self, width=96):
        super().__init__()
        self.width = width
        self.project = nn.Linear(FEATURES, width)
        self.side = nn.Parameter(torch.randn(2, width)*0.02)
        self.context = nn.Parameter(torch.zeros(1, 1, width))
        layer = nn.TransformerEncoderLayer(width, 4, width*4, dropout=0,
                                            batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, 3, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width),
                                  nn.GELU(), nn.Linear(width, CLASSES))

    def forward(self, units, valid, context):
        b = len(units)
        tokens = self.project(units) + self.side[None, :, None, :]
        tokens = torch.cat((self.project(context)[:, None, :] + self.context,
                            tokens.reshape(b, -1, self.width)), dim=1)
        keep = torch.cat((torch.ones((b, 1), dtype=torch.bool, device=valid.device),
                          valid.reshape(b, -1)), dim=1)
        return self.head(self.encoder(tokens, src_key_padding_mask=~keep)[:, 0])

    @torch.no_grad()
    def predict(self, scenarios, device=None):
        if not scenarios:
            raise ValueError("empty prediction batch")
        device = device or next(self.parameters()).device
        data = list(zip(*(encode(s) for s in scenarios)))
        return self(*(torch.stack(x).to(device) for x in data)).softmax(-1)


    @torch.no_grad()
    def sample(self, scenarios, *, generator=None):
        """Sample one joint outcome per canonical scenario using a device-local RNG."""
        indices = torch.multinomial(self.predict(scenarios), 1, generator=generator).squeeze(1)
        winner, left, right = decode(indices)
        return [{"winningTeam": w, "survivorsLeft": a, "survivorsRight": b}
                for w, a, b in zip(winner.tolist(), left.tolist(), right.tolist())]


def collect(corpus_dir, output, source_root, repeats, seed, allow_provisional):
    if not allow_provisional:
        raise ValueError("explicit provisional numeric consent is required")
    if repeats < 1 or seed < 0:
        raise ValueError("invalid collection controls")
    from .native_api import native_package, load_lock
    from .early_game_corpus import materialize_scenario
    native = native_package()
    config = native.CombatScenarioConfig()
    config.ruleset_set = 19
    config.ruleset_patch = "provisional-combat-v1"
    env = native.EnvironmentCore(config)
    corpus_dir, output = Path(corpus_dir), Path(output)
    if output.exists():
        raise FileExistsError(output)
    catalog_bytes = (corpus_dir/"catalog.json").read_bytes()
    matchups_bytes = (corpus_dir/"matchups.jsonl").read_bytes()
    catalog = json.loads(catalog_bytes)
    if catalog.get("schemaId") != "tft.early-game-matchup-corpus.v1":
        raise ValueError("unexpected corpus schema")
    # Verify the frozen corpus before running any native work.
    expected = {"catalog.json": hashlib.sha256(catalog_bytes).hexdigest(),
                "matchups.jsonl": hashlib.sha256(matchups_bytes).hexdigest()}
    checksums = dict(line.split(None, 1)[::-1] for line in
                     (corpus_dir/"SHA256SUMS").read_text().splitlines() if line.strip())
    if any(checksums.get(name) != sha for name, sha in expected.items()):
        raise ValueError("corpus checksum mismatch")
    splits = board_splits([c["id"] for c in catalog["compositions"]], seed)
    output.mkdir(parents=True)
    counts = Counter()
    runtime = None
    with (output/"examples.jsonl").open("x") as stream:
        for line in matchups_bytes.splitlines():
            row = json.loads(line)
            pair = row["pair"]
            split = splits[pair["left"]]
            if split != splits[pair["right"]]:
                continue
            scenario = materialize_scenario(Path(source_root), row["scenario"])
            for repeat in range(repeats):
                root = seed + pair["pairIndex"] * repeats + repeat
                if not 0 <= root < 2**64:
                    raise ValueError("seed out of range")
                reset = env.reset(root, scenario)
                identity = reset.get("runtime_identity")
                if not isinstance(identity, dict) or not isinstance(identity.get("data"), dict):
                    raise RuntimeError("missing native runtime identity")
                if runtime is None:
                    runtime = identity
                elif runtime != identity:
                    raise RuntimeError("native runtime identity changed")
                canonical = reset["scenario"]
                if canonical.get("ruleset") != {"set": 19, "patch": "provisional-combat-v1"}:
                    raise RuntimeError("unexpected native ruleset")
                result = env.step()
                if not result.get("done") or not isinstance(result.get("combat"), dict):
                    raise RuntimeError("native combat did not complete")
                combat = result["combat"]
                label = target(combat)
                record = {"split": split, "left": pair["left"], "right": pair["right"],
                          "root_seed": root, "scenario": canonical, "target": label,
                          "combat_seed": combat.get("seed")}
                stream.write(json.dumps(record, separators=(",", ":"), allow_nan=False)+"\n")
                counts[split] += 1
    if any(counts[s] == 0 for s in ("train", "validation", "test")):
        raise RuntimeError("empty split; increase corpus size")
    manifest = {"schema": SCHEMA, "corpus": expected, "split_seed": seed, "repeats": repeats,
                "board_splits": splits, "runtime": runtime, "engine_lock": digest(load_lock()),
                "examples_sha256": file_sha256(output/"examples.jsonl"),
                "counts": dict(counts), "provisional_numeric": True}
    (output/"manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True))
    return manifest


def file_sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


class IndexedRows:
    """Keep offsets in memory; materialize one example at a time."""
    def __init__(self, path, offsets):
        self.path, self.offsets = Path(path), offsets

    def __len__(self):
        return len(self.offsets)

    def record(self, index):
        with self.path.open("rb") as stream:
            stream.seek(self.offsets[index])
            return json.loads(stream.readline())

    def __getitem__(self, index):
        row = self.record(index)
        return (*encode(row["scenario"]), row["target"])


def load_dataset(directory):
    directory = Path(directory)
    manifest = json.loads((directory/"manifest.json").read_text())
    path = directory/"examples.jsonl"
    if manifest.get("schema") != SCHEMA or file_sha256(path) != manifest["examples_sha256"]:
        raise ValueError("dataset identity mismatch")
    offsets = {s: [] for s in ("train", "validation", "test")}
    with path.open("rb") as stream:
        while True:
            offset = stream.tell()
            line = stream.readline()
            if not line:
                break
            row = json.loads(line)
            split = row["split"]
            if split not in offsets or any(manifest["board_splits"][row[k]] != split
                                            for k in ("left", "right")):
                raise ValueError("board leakage or invalid split")
            label = row["target"]
            if type(label) is not int or not 0 <= label < CLASSES:
                raise ValueError("invalid target")
            offsets[split].append(offset)
    if any(len(offsets[s]) != manifest["counts"].get(s) or not offsets[s] for s in offsets):
        raise ValueError("invalid split counts")
    return manifest, {s: IndexedRows(path, indices) for s, indices in offsets.items()}


def batches(rows, size, rng=None):
    indices = list(range(len(rows)))
    if rng is not None:
        rng.shuffle(indices)
    for start in range(0, len(indices), size):
        selected = [rows[i] for i in indices[start:start+size]]
        a, b, c, y = zip(*selected)
        yield torch.stack(a), torch.stack(b), torch.stack(c), torch.tensor(y)


@torch.no_grad()
def metrics(model, rows, device, size):
    model.eval()
    nll = correct = brier = error = 0.0
    bins = [[0, 0.0, 0.0] for _ in range(10)]
    for units, mask, context, y in batches(rows, size):
        units, mask, context, y = [x.to(device) for x in (units, mask, context, y)]
        logits = model(units, mask, context)
        nll += F.cross_entropy(logits, y, reduction="sum").item()
        prob = logits.softmax(-1).reshape(-1, 3, MAX_UNITS+1, MAX_UNITS+1)
        win = prob.sum((2, 3))
        w, a, b = decode(y)
        confidence, prediction = win.max(1)
        ok = prediction == w
        correct += ok.sum().item()
        brier += (win - F.one_hot(w, 3)).square().sum().item()
        grid = torch.arange(MAX_UNITS+1, device=device)
        ea = (prob.sum((1, 3))*grid).sum(1)
        eb = (prob.sum((1, 2))*grid).sum(1)
        error += ((ea-a).abs() + (eb-b).abs()).sum().item()/2
        for conf, hit in zip(confidence.tolist(), ok.tolist()):
            bucket = bins[min(9, int(conf*10))]
            bucket[0] += 1
            bucket[1] += conf
            bucket[2] += int(hit)
    n = len(rows)
    ece = sum(abs(c-h) for count, c, h in bins if count)/n
    return {"examples": n, "joint_nll": nll/n, "winner_accuracy": correct/n,
            "winner_brier": brier/n, "winner_ece": ece, "survivor_mae": error/n}


def train(dataset, output, epochs, batch_size, seed, device):
    if epochs < 1 or batch_size < 1 or Path(output).exists():
        raise ValueError("invalid training controls or existing output")
    manifest, rows = load_dataset(dataset)
    torch.manual_seed(seed)
    rng = random.Random(seed)
    model = CombatSurrogate().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    output = Path(output)
    output.mkdir(parents=True)
    best = float("inf")
    history = []
    for epoch in range(epochs):
        model.train()
        for units, mask, context, y in batches(rows["train"], batch_size, rng):
            units, mask, context, y = [x.to(device) for x in (units, mask, context, y)]
            loss = F.cross_entropy(model(units, mask, context), y)
            if not torch.isfinite(loss):
                raise FloatingPointError("nonfinite training loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        score = metrics(model, rows["validation"], device, batch_size)
        history.append(score)
        if score["joint_nll"] < best:
            best = score["joint_nll"]
            torch.save({"schema": SCHEMA, "width": model.width, "weights": model.state_dict(),
                        "dataset_manifest": digest(manifest), "epoch": epoch+1}, output/"best.pt")
    (output/"training.json").write_text(json.dumps(
        {"schema": SCHEMA, "seed": seed, "device": device, "history": history,
         "dataset_manifest": digest(manifest), "selection": "validation joint_nll"}, indent=2))


def load_model(path, device):
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if checkpoint.get("schema") != SCHEMA:
        raise ValueError("unsupported checkpoint")
    model = CombatSurrogate(checkpoint["width"]).to(device)
    model.load_state_dict(checkpoint["weights"])
    return model.eval(), checkpoint


def benchmark(dataset, checkpoint, device, batch_size, limit, allow_provisional):
    """Measure end-to-end canonical-input inference and serial native reset+step."""
    if not allow_provisional or batch_size < 1 or limit < 1:
        raise ValueError("benchmark requires provisional consent and positive limits")
    from .native_api import native_package, load_lock
    manifest, rows = load_dataset(dataset)
    model, saved = load_model(checkpoint, device)
    if saved["dataset_manifest"] != digest(manifest) or manifest["engine_lock"] != digest(load_lock()):
        raise ValueError("benchmark identity mismatch")
    native = native_package()
    config = native.CombatScenarioConfig()
    config.ruleset_set = 19
    config.ruleset_patch = "provisional-combat-v1"
    env = native.EnvironmentCore(config)
    records = [rows["test"].record(i) for i in range(min(limit, len(rows["test"])))]
    scenarios = [r["scenario"] for r in records]

    def sync():
        if torch.device(device).type == "cuda":
            torch.cuda.synchronize(device)

    model.predict(scenarios[:batch_size])
    sync()
    start = time.perf_counter()
    for i in range(0, len(scenarios), batch_size):
        model.predict(scenarios[i:i+batch_size])
    sync()
    model_seconds = time.perf_counter() - start
    start = time.perf_counter()
    for row in records:
        reset = env.reset(row["root_seed"], row["scenario"])
        if reset.get("runtime_identity") != manifest["runtime"]:
            raise RuntimeError("native runtime identity differs from dataset")
        result = env.step()
        if not result.get("done") or target(result["combat"]) != row["target"]:
            raise RuntimeError("native replay differs from recorded target")
    native_seconds = time.perf_counter() - start
    return {"examples": len(records), "device": device, "batch_size": batch_size,
            "model_seconds_including_encoding": model_seconds,
            "native_seconds_including_reset": native_seconds,
            "speedup": native_seconds / model_seconds if model_seconds else None,
            "scope": "canonical scenarios; excludes full-game orchestration"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("collect")
    for name in ("corpus", "out"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--source-root", type=Path)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--allow-provisional-numeric", action="store_true")
    p = sub.add_parser("train")
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cpu")
    p = sub.add_parser("evaluate")
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--batch-size", type=int, default=64)
    p = sub.add_parser("benchmark")
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--limit", type=int, default=100)
    p.add_argument("--allow-provisional-numeric", action="store_true")
    args = parser.parse_args()
    if args.command == "collect":
        from .native_api import package_root
        print(json.dumps(collect(args.corpus, args.out, args.source_root or package_root(), args.repeats,
                                 args.seed, args.allow_provisional_numeric), indent=2))
    elif args.command == "train":
        train(args.data, args.out, args.epochs, args.batch_size, args.seed, args.device)
    elif args.command == "benchmark":
        print(json.dumps(benchmark(args.data, args.checkpoint, args.device, args.batch_size,
                                   args.limit, args.allow_provisional_numeric), indent=2))
    else:
        manifest, rows = load_dataset(args.data)
        model, checkpoint = load_model(args.checkpoint, args.device)
        if checkpoint["dataset_manifest"] != digest(manifest):
            raise ValueError("checkpoint and dataset identities differ")
        print(json.dumps(metrics(model, rows["test"], args.device, args.batch_size), indent=2))


if __name__ == "__main__":
    main()
