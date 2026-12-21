"""Plan eight-seat lobbies offline. No simulator, policy execution or updates."""

from dataclasses import asdict, dataclass
import hashlib
import json
import re

SCHEMA = "tft.ai.opponent_league.v1"
_SEATS = range(1, 9)


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _digest(*parts):
    return hashlib.sha256(_json([SCHEMA, *parts]).encode()).digest()


@dataclass(frozen=True, slots=True)
class Opponent:
    """A label and the digest of a frozen, self-contained policy bundle."""

    name: str
    kind: str
    sha256: str

    def __post_init__(self):
        if (type(self.name) is not str or self.name == "learner"
                or not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", self.name)):
            raise ValueError("invalid opponent name")
        if type(self.kind) is not str or self.kind not in ("checkpoint", "script"):
            raise ValueError("invalid opponent kind")
        if type(self.sha256) is not str or not re.fullmatch(r"[0-9a-f]{64}", self.sha256):
            raise ValueError("invalid opponent sha256")

    def verify_content(self, bundle: bytes) -> None:
        """Verify the exact immutable bytes to consume, without reopening a path."""
        if type(bundle) is not bytes or hashlib.sha256(bundle).hexdigest() != self.sha256:
            raise ValueError(f"content mismatch for {self.name}")


def _population(entries):
    if not isinstance(entries, (tuple, list)) or any(type(p) is not Opponent for p in entries):
        raise ValueError("expected a sequence of frozen opponents")
    if len(entries) < len(_SEATS) - 1:
        raise ValueError("each population needs at least seven opponents")
    return tuple(sorted(entries, key=lambda p: p.name))


@dataclass(frozen=True, slots=True)
class League:
    """Disjoint snapshots. Changing training history requires a new league."""

    train: tuple[Opponent, ...]
    evaluation: tuple[Opponent, ...]

    def __post_init__(self):
        object.__setattr__(self, "train", _population(self.train))
        object.__setattr__(self, "evaluation", _population(self.evaluation))
        members = self.train + self.evaluation
        if len({p.name for p in members}) != len(members):
            raise ValueError("duplicate opponent name within or across populations")
        if len({p.sha256 for p in members}) != len(members):
            raise ValueError("aliased opponent content within or across populations")

    def schedule(self, *, split: str, seed: int, count: int, start: int = 0) -> str:
        """Return canonical JSON for a contiguous window of the seeded schedule."""
        if type(split) is not str or split not in ("train", "evaluation"):
            raise ValueError("invalid league split")
        if type(seed) is not int or not 0 <= seed < 2**64:
            raise ValueError("seed must be an unsigned 64-bit integer")
        if (type(count) is not int or type(start) is not int
                or count < 1 or start < 0 or start + count > 2**64):
            raise ValueError("invalid lobby range")
        pool = self.train if split == "train" else self.evaluation
        manifest = [asdict(p) for p in pool]
        offset = _digest(split, seed, "rotation")[0] % len(_SEATS)
        used = set()

        def derive(*parts):
            value = int.from_bytes(_digest(split, seed, *parts)[:8], "big")
            if value in used:
                raise ValueError("league seed collision")
            used.add(value)
            return value

        lobbies = []
        for index in range(start, start + count):
            learner = _SEATS[(offset + index) % len(_SEATS)]
            assignment = derive(index, "assignment")
            # Hash ranking samples without replacement, independent of input
            # order, labels, other lobbies and Python's random implementation.
            ranked = sorted(pool, key=lambda p: (_digest(assignment, p.sha256), p.sha256))
            opponents = iter(ranked)
            seats = [
                {"seat": seat, "player": "learner" if seat == learner else next(opponents).name,
                 "policy_seed": derive(index, "policy", seat)}
                for seat in _SEATS
            ]
            lobbies.append({"index": index, "game_seed": derive(index, "game"),
                            "assignment_seed": assignment, "seats": seats})

        return _json({
            "schema": SCHEMA, "scope": "schedule_only", "split": split,
            "seed": seed, "start": start, "count": count,
            "population": manifest,
            "population_sha256": hashlib.sha256(_json(manifest).encode()).hexdigest(),
            "lobbies": lobbies,
        }) + "\n"

    def verify(self, receipt: str, *, split: str, seed: int, count: int, start: int = 0) -> dict:
        """Check against independently pinned inputs before returning decoded rows."""
        expected = self.schedule(split=split, seed=seed, count=count, start=start)
        # Exact comparison also rejects duplicate JSON keys and bool/int substitutions.
        if type(receipt) is not str or receipt != expected:
            raise ValueError("receipt does not match the frozen league schedule")
        return json.loads(expected)
