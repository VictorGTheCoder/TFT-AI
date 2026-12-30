"""Adapter to the simulator's authoritative joint full-game decision boundary.

No economy, combat, shop or placement rules are implemented here.
"""
from __future__ import annotations

from dataclasses import dataclass


POLICY = "tft.joint_decision.strict_deployment.v1"


@dataclass(frozen=True)
class Profile:
    set: int = 18
    patch: str = "18.3b"
    observation_bytes: int = 1048576
    candidate_slots: int = 4096

    def __post_init__(self):
        if self.observation_bytes <= 0 or self.candidate_slots <= 0:
            raise ValueError("invalid native boundary capacity")


class NativeLobby:
    """Joint decisions for all living seats. Commands come from native masks."""
    def __init__(self, profile=Profile(), factory=None):
        self.profile = profile
        self.factory = factory
        self.game = None
        self.boundary = None
        self.identity = None

    def reset(self, seed):
        if type(seed) is not int or not 0 <= seed < 2**64:
            raise ValueError("seed must be an unsigned 64-bit integer")
        if self.factory is None:
            from .native_api import native_package
            package = native_package()
            factory = package.FullGameEnvironment
        else:
            factory = self.factory  # contract tests only
        game = factory()
        receipt = game.reset(seed, 8, self.profile.set, self.profile.patch)
        boundary = game.decision_boundary(self.profile.observation_bytes,
                                          self.profile.candidate_slots)
        self._validate(boundary)
        if boundary["finished"] or boundary["safety_stop"]:
            raise RuntimeError("unexpected initial terminal boundary")
        self.game, self.boundary = game, boundary
        self.identity = {k: v for k, v in receipt.items() if k != "observation"}
        return boundary

    @staticmethod
    def _validate(boundary):
        if boundary["decision_policy"] != POLICY:
            raise RuntimeError("unsupported native decision policy")
        players = boundary["players"]
        seats = [p["seat"] for p in players]
        if len(seats) != len(set(seats)) or any(type(i) is not int or not 1 <= i <= 8 for i in seats):
            raise RuntimeError("invalid native seat membership")
        for p in players:
            if p["view"].get("player") != p["seat"] or p["view"].get("schema") != "tft.observation.full_game.v1":
                raise RuntimeError("invalid native observation identity")
            if not p["placement"]:
                for c in p["candidates"]:
                    if c["legal"] and not isinstance(c["action"], (list, str)):
                        raise RuntimeError("unsupported native command")

    @property
    def live(self):
        if self.boundary is None:
            raise RuntimeError("reset required")
        return {p["seat"]: p for p in self.boundary["players"] if not p["placement"]}

    @staticmethod
    def legal(player):
        return [c["action"] for c in player["candidates"] if c["legal"]]

    def step(self, commands):
        live = self.live
        if self.boundary["finished"] or self.boundary["safety_stop"]:
            raise RuntimeError("episode finished")
        if set(commands) != set(live):
            raise ValueError("one command per living seat is required")
        for seat, player in live.items():
            legal = self.legal(player)
            command = commands[seat]
            if (legal and command not in legal) or (not legal and command is not None):
                raise ValueError("command absent from native legal candidates")
        boundary = self.game.joint_step(commands)
        self._validate(boundary)
        self.boundary = boundary
        return boundary
