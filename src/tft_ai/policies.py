"""Deterministic baseline policies over native observations and legal masks."""

from __future__ import annotations

import random
from typing import Any, Dict, List, Protocol, Sequence


CompactAction = List[int]
Observation = Dict[str, Any]
LegalActionMask = Dict[str, Any]


class BaselinePolicy(Protocol):
    """A policy receives only a copied observation and the canonical mask."""

    def select_action(self, observation: Observation, legal_actions: LegalActionMask) -> CompactAction:
        ...


def _legal_vectors(legal_actions: LegalActionMask) -> List[CompactAction]:
    entries = legal_actions.get("entries", [])
    actions = [entry.get("action") for entry in entries if entry.get("legal") is True]
    if not actions:
        raise ValueError("native legal-action mask contains no legal action")
    return [list(action) for action in actions]


class RandomLegalPolicy:
    """Seeded random policy; it samples only from native-legal actions.

    When pass is available it is selected with a fixed probability so random
    episodes terminate without depending on the number of board moves emitted
    by the native mask.
    """

    def __init__(self, seed: int, pass_probability: float = 0.2) -> None:
        if not 0.0 <= pass_probability <= 1.0:
            raise ValueError("pass_probability must be between zero and one")
        self._random = random.Random(seed)
        self._pass_probability = pass_probability

    def select_action(self, observation: Observation, legal_actions: LegalActionMask) -> CompactAction:
        del observation
        actions = _legal_vectors(legal_actions)
        passes = [action for action in actions if action == [0]]
        if passes and self._random.random() < self._pass_probability:
            return passes[0]
        candidates = [action for action in actions if action != [0]] or actions
        return list(self._random.choice(candidates))


class NoOpPolicy:
    """Pass immediately when native legality allows it, else take first legal action."""

    def select_action(self, observation: Observation, legal_actions: LegalActionMask) -> CompactAction:
        del observation
        actions = _legal_vectors(legal_actions)
        return next((action for action in actions if action == [0]), actions[0])


class FrontlinePolicy:
    """Move the owned units forward one legal row at a time, then pass.

    Champion identity and hidden state are ignored. Choices use only the
    public positioning coordinates and the canonical native action mask.
    Among equal forward moves, the policy prefers the center columns.
    """

    def select_action(self, observation: Observation, legal_actions: LegalActionMask) -> CompactAction:
        actions = _legal_vectors(legal_actions)
        units = observation.get("positioning", {}).get("units", [])
        by_id = {
            int(unit["unitId"]): (int(unit["col"]), int(unit["row"]))
            for unit in units
            if "unitId" in unit and "col" in unit and "row" in unit
        }
        occupied = {position: unit_id for unit_id, position in by_id.items()}
        move_actions = [
            action for action in actions
            if len(action) == 6 and action[0] == 5 and action[2] == 1 and action[3] == 0
        ]
        mask_columns = [action[4] for action in move_actions]
        center_column = (min(mask_columns) + max(mask_columns)) / 2 if mask_columns else None
        candidates = []
        for action in move_actions:
            unit_id, column, row = action[1], action[4], action[5]
            current_position = by_id.get(unit_id)
            if current_position is None:
                continue
            current_column, current_row = current_position
            occupant = occupied.get((column, row))
            if occupant is not None and occupant != unit_id:
                continue
            if row < current_row:
                center_distance = abs(column - center_column) if center_column is not None else 0
                candidates.append((current_row - row, center_distance, unit_id, row, column, action))
        if candidates:
            candidates.sort(key=lambda candidate: (-candidate[0], candidate[1], candidate[2],
                                                    candidate[3], candidate[4]))
            return list(candidates[0][-1])
        return next((action for action in actions if action == [0]), actions[0])


def make_policy(name: str, seed: int = 0) -> BaselinePolicy:
    if name == "random_legal":
        return RandomLegalPolicy(seed)
    if name == "noop":
        return NoOpPolicy()
    if name == "frontline":
        return FrontlinePolicy()
    raise ValueError("unknown baseline policy: " + name)


POLICY_NAMES: Sequence[str] = ("random_legal", "noop", "frontline")
