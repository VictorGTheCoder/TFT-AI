"""Bounded positioning search using the native action and combat interfaces.

This is an offline search teacher with explicit replay-scenario access, not an
observation-only BaselinePolicy. Its seeds are exclusively search seeds; evaluate
the returned fixed action plan on a separate, held-out seed suite.
"""

from __future__ import annotations

from copy import deepcopy
import random
import time
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from .native_api import state_hash


SEARCH_SCHEMA = "tft.positioning-search.v1"
OBJECTIVE = "native_winner_score.v1"
_MAX_SEED = 0xFFFFFFFFFFFFFFFF
CompactAction = List[int]
PositionKey = Tuple[Tuple[int, int, int], ...]


def _unsigned_seed(value: Any, name: str) -> int:
    if type(value) is not int or not 0 <= value <= _MAX_SEED:
        raise ValueError(name + " must be an unsigned 64-bit integer")
    return value


def _search_seed_list(seeds: Iterable[int]) -> List[int]:
    try:
        values = list(seeds)
    except TypeError as error:
        raise ValueError("search_seeds must be a nonempty sequence of unique seeds") from error
    if not values:
        raise ValueError("search_seeds must not be empty")
    for seed in values:
        _unsigned_seed(seed, "search seed")
    if len(set(values)) != len(values):
        raise ValueError("search_seeds must be unique")
    return values


def _position_key(observation: Mapping[str, Any]) -> PositionKey:
    positioning = observation.get("positioning")
    if not isinstance(positioning, Mapping) or not isinstance(positioning.get("units"), list):
        raise RuntimeError("native planning observation has no positioning units")
    positions = []
    for unit in positioning["units"]:
        if not isinstance(unit, Mapping):
            raise RuntimeError("native positioning unit must be an object")
        values = tuple(unit.get(key) for key in ("unitId", "col", "row"))
        if any(type(value) is not int for value in values):
            raise RuntimeError("native positioning identities and coordinates must be integers")
        positions.append(values)
    if len({unit[0] for unit in positions}) != len(positions):
        raise RuntimeError("native positioning observation contains duplicate unit identities")
    if len({unit[1:] for unit in positions}) != len(positions):
        raise RuntimeError("native positioning observation contains overlapping units")
    return tuple(sorted(positions))


def _non_position_hash(scenario: Mapping[str, Any]) -> str:
    fixed = deepcopy(dict(scenario))
    try:
        units = fixed["teams"][0]["units"]
    except (KeyError, IndexError, TypeError) as error:
        raise RuntimeError("native scenario has no canonical owned roster") from error
    for unit in units:
        for key in ("position", "pos", "x", "y", "col", "row"):
            unit.pop(key, None)
    return state_hash(fixed)


def _board_moves(environment: Any) -> List[CompactAction]:
    mask = environment.legal_actions(1)
    if mask.get("schemaVersion") != 2 or mask.get("error", "None") != "None":
        raise RuntimeError("positioning search requires the canonical native action mask v2")
    positions = {unit[0]: unit[1:] for unit in _position_key(environment.observe(1))}
    moves = set()
    for entry in mask.get("entries", []):
        if entry.get("legal") is not True:
            continue
        action = entry.get("action")
        if not isinstance(action, list) or any(type(value) is not int for value in action):
            raise RuntimeError("native legal actions must be compact integer lists")
        if len(action) != 6 or action[0] != 5 or action[2:4] != [1, 0]:
            continue
        if action[1] not in positions:
            raise RuntimeError("native move references an unknown positioning unit")
        # Native applyGameAction owns empty-cell moves and occupied-cell swaps.
        # A move to the current cell would only repeat an evaluated placement.
        if tuple(action[4:]) != positions[action[1]]:
            moves.add(tuple(action))
    return [list(action) for action in sorted(moves)]


def _step(environment: Any, action: CompactAction, terminal: bool) -> Mapping[str, Any]:
    result = environment.step_action(list(action))
    applied = result.get("action", {})
    if applied.get("error") != "None" or applied.get("applied") is not True:
        raise RuntimeError("native environment rejected positioning search action: " + repr(action))
    if result.get("done") is not terminal:
        raise RuntimeError("native positioning action ended at an unexpected boundary")
    if not terminal and result.get("combat") is not None:
        raise RuntimeError("native positioning move unexpectedly executed combat")
    return result


class _SearchRun:
    """Own one search's snapshots, native instances and identity comparison."""

    def __init__(self, environment_factory: Callable[[], Any], scenario: Mapping[str, Any]) -> None:
        self.source = deepcopy(dict(scenario))
        self.evaluator = environment_factory()
        self.planner = environment_factory()
        self.runtime_identity: Dict[str, Any] = {}
        self._identity_hash = None
        self.effective_seeds = None
        self.reset_calls = 0
        self.move_calls = 0
        self.combat_calls = 0

    def prepare(self, environment: Any, seed: int,
                moves: Sequence[CompactAction]) -> Mapping[str, Any]:
        self.reset_calls += 1
        reset = environment.reset(seed, deepcopy(self.source))
        identity = reset.get("runtime_identity")
        if not isinstance(identity, Mapping) or not identity:
            raise RuntimeError("positioning search requires native reset runtime_identity")
        fingerprint = state_hash(identity)
        if self._identity_hash is None:
            self._identity_hash = fingerprint
            self.runtime_identity = deepcopy(dict(identity))
        elif fingerprint != self._identity_hash:
            raise RuntimeError("native runtime identity changed during positioning search")
        for action in moves:
            self.move(environment, action)
        return environment.observe(1)

    def move(self, environment: Any, action: CompactAction) -> None:
        before = _non_position_hash(environment.scenario)
        _step(environment, action, terminal=False)
        self.move_calls += 1
        if _non_position_hash(environment.scenario) != before:
            raise RuntimeError("native positioning move changed non-position scenario state")

    def evaluate(self, moves: Sequence[CompactAction], seeds: Sequence[int],
                 index: int, parent: Any) -> Tuple[Dict[str, Any], Dict[str, Any], PositionKey]:
        outcomes = []
        scenario = None
        positions = None
        effective_seeds = []
        for seed in seeds:
            observation = self.prepare(self.evaluator, seed, moves)
            if scenario is None:
                scenario = deepcopy(self.evaluator.scenario)
                positions = _position_key(observation)
            result = _step(self.evaluator, [0], terminal=True)
            self.combat_calls += 1
            combat = result.get("combat")
            if (not isinstance(combat, Mapping) or
                    type(combat.get("winningTeam")) is not int or
                    combat["winningTeam"] not in (0, 1, 2)):
                raise RuntimeError("native combat returned no valid terminal winning team")
            effective_seed = combat.get("seed")
            if type(effective_seed) is not int or not 0 <= effective_seed <= 0xFFFFFFFF:
                raise RuntimeError("native combat must report its unsigned 32-bit seed")
            if effective_seed in effective_seeds:
                raise ValueError("search root seeds collide after native combat-seed derivation")
            effective_seeds.append(effective_seed)
            outcomes.append({"seed": seed, "combat": deepcopy(dict(combat)),
                             "reward": result.get("reward")})
        if self.effective_seeds is None:
            self.effective_seeds = effective_seeds
        elif effective_seeds != self.effective_seeds:
            raise RuntimeError("native combat-seed derivation changed between candidates")
        wins = sum(outcome["combat"]["winningTeam"] == 1 for outcome in outcomes)
        draws = sum(outcome["combat"]["winningTeam"] == 0 for outcome in outcomes)
        return ({
            "candidate_index": index,
            "parent_index": parent,
            "actions": deepcopy(list(moves)) + [[0]],
            "score": (wins + 0.5 * draws) / len(seeds),
            "wins": wins,
            "draws": draws,
            "losses": len(seeds) - wins - draws,
            "outcomes": outcomes,
        }, scenario, positions)


class _CandidateSearch:
    """Share native evaluation, placement deduplication and incumbent selection."""

    def __init__(self, run: _SearchRun, seeds: Sequence[int],
                 max_candidates: int, proposal_seed: int) -> None:
        self.run = run
        self.seeds = seeds
        self.max_candidates = max_candidates
        self.random = random.Random(proposal_seed)
        self.baseline, self.scenario, positions = run.evaluate([], seeds, 0, None)
        self.selected = self.baseline
        self.candidates = [self.baseline]
        self.seen = {positions}
        self.proposal_attempts = 0
        self.repeated_placements = 0

    def full(self) -> bool:
        return len(self.candidates) >= self.max_candidates

    def maximum_score(self) -> bool:
        return self.selected["wins"] == len(self.seeds)

    def neighbors(self, parent: Mapping[str, Any]) -> List[CompactAction]:
        self.run.prepare(self.run.planner, self.seeds[0], parent["actions"][:-1])
        proposals = _board_moves(self.run.planner)
        self.random.shuffle(proposals)
        return proposals

    def try_move(self, parent: Mapping[str, Any],
                 move: CompactAction) -> Optional[Dict[str, Any]]:
        moves = parent["actions"][:-1]
        self.run.prepare(self.run.planner, self.seeds[0], moves)
        self.run.move(self.run.planner, move)
        positions = _position_key(self.run.planner.observe(1))
        self.proposal_attempts += 1
        if positions in self.seen:
            self.repeated_placements += 1
            return None
        candidate, scenario, evaluated_positions = self.run.evaluate(
            moves + [move], self.seeds, len(self.candidates), parent["candidate_index"])
        if evaluated_positions != positions:
            raise RuntimeError("native candidate replay changed its positioning")
        self.candidates.append(candidate)
        self.seen.add(positions)
        if candidate["score"] > self.selected["score"]:
            self.selected = candidate
            self.scenario = scenario
        return candidate

    def greedy(self) -> str:
        while not self.full():
            if self.maximum_score():
                return "maximum_search_score"
            improved = False
            exhausted = True
            for move in self.neighbors(self.selected):
                if self.full():
                    exhausted = False
                    break
                parent = self.selected
                self.try_move(parent, move)
                if self.selected is not parent:
                    improved = True
                    break
            if not improved:
                return "neighborhood_exhausted" if exhausted else "budget_exhausted"
        return "budget_exhausted"

    def beam(self, width: int, branching: int) -> str:
        self.baseline["depth"] = 0
        frontier = [self.baseline]
        while not self.full():
            if self.maximum_score():
                return "maximum_search_score"
            parents = [{"candidate": parent, "moves": iter(self.neighbors(parent)),
                        "children": 0} for parent in frontier]
            layer = []
            # Round-robin expansion reserves budget for different parents.
            # Only newly evaluated children count toward a parent's quota.
            while parents and not self.full():
                active = []
                for entry in parents:
                    if self.full():
                        break
                    for move in entry["moves"]:
                        candidate = self.try_move(entry["candidate"], move)
                        if candidate is None:
                            continue
                        candidate["depth"] = entry["candidate"]["depth"] + 1
                        layer.append(candidate)
                        entry["children"] += 1
                        if self.maximum_score():
                            return "maximum_search_score"
                        if entry["children"] < branching:
                            active.append(entry)
                        break
                parents = active
            if not layer:
                return "frontier_exhausted"
            # Intermediate ties and losses may lead to useful coordinated moves.
            # They affect exploration only; try_move keeps the global incumbent.
            frontier = sorted(layer, key=lambda item: (
                -item["score"], item["candidate_index"]))[:width]
        return "budget_exhausted"


def search_positioning(environment_factory: Callable[[], Any],
                       scenario: Mapping[str, Any], search_seeds: Iterable[int], *,
                       max_candidates: int = 32, proposal_seed: int = 0,
                       strategy: str = "greedy", beam_width: int = 4,
                       beam_branching: int = 4) -> Dict[str, Any]:
    """Choose a positioning plan with bounded greedy or sampled beam search.

    Each distinct candidate, including the unmodified board, costs exactly one
    native combat per search seed. The maximum combat budget is therefore
    max_candidates * len(search_seeds). Legal move/swap neighbors are sorted
    before a separate seeded shuffle. Strictly higher winner score is required
    to replace the selected plan; ties retain it. Previously evaluated placements
    are skipped. Greedy preserves the original first-improvement search.

    Beam explores up to beam_branching unseen children per frontier parent in
    round-robin order. Each next layer keeps its best beam_width new children,
    ranked by score then evaluation order. Intermediate ties and losses remain
    eligible for expansion, allowing coordinated moves across score plateaus.
    The candidate budget also bounds depth; this sampled beam is not exhaustive.
    Both strategies stop at the budget, exhaustion, or an all-win search score.

    Returned actions replay from the original scenario and end with exactly one
    pass. The selected scenario is the native planning snapshot for the first
    search seed; reset replaces that seed for later evaluation. Native runtime
    identities and derived combat seeds must remain identical across candidates.

    The score counts native wins as 1, draws as 0.5, and losses as 0. Complete
    combat results retain native time-limit flags. Improvement on search seeds
    does not establish improvement on held-out seeds or in the live game.
    """
    seeds = _search_seed_list(search_seeds)
    if type(max_candidates) is not int or max_candidates < 1:
        raise ValueError("max_candidates must be a positive integer")
    if not isinstance(strategy, str) or strategy not in ("greedy", "beam"):
        raise ValueError("strategy must be 'greedy' or 'beam'")
    for name, value in (("beam_width", beam_width), ("beam_branching", beam_branching)):
        if type(value) is not int or value < 1:
            raise ValueError(name + " must be a positive integer")
    _unsigned_seed(proposal_seed, "proposal_seed")
    if not isinstance(scenario, Mapping):
        raise ValueError("scenario must be a versioned combat scenario object")
    # Reject non-JSON and non-finite input before invoking any native work.
    state_hash(scenario)
    started = time.perf_counter()
    run = _SearchRun(environment_factory, scenario)
    search = _CandidateSearch(run, seeds, max_candidates, proposal_seed)
    termination_reason = (search.greedy() if strategy == "greedy" else
                          search.beam(beam_width, beam_branching))
    elapsed = time.perf_counter() - started
    report = {
        "schemaId": SEARCH_SCHEMA,
        "algorithm": "seeded_first_improvement.v1" if strategy == "greedy" else "seeded_beam.v1",
        "objective": {"id": OBJECTIVE, "win": 1.0, "draw": 0.5, "loss": 0.0,
                      "tie_break": "retain_current"},
        "search_seeds": seeds,
        "effective_combat_seeds": run.effective_seeds,
        "proposal_seed": proposal_seed,
        "runtime_identity": run.runtime_identity,
        "scenario": search.scenario,
        "actions": deepcopy(search.selected["actions"]),
        "baseline": deepcopy(search.baseline),
        "selected": deepcopy(search.selected),
        "candidates": search.candidates,
        "termination_reason": termination_reason,
        "budget": {"max_candidates": max_candidates,
                   "max_combat_simulations": max_candidates * len(seeds),
                   "evaluated_candidates": len(search.candidates),
                   "combat_simulations": run.combat_calls,
                   "native_resets": run.reset_calls,
                   "native_move_actions": run.move_calls,
                   "proposal_attempts": search.proposal_attempts,
                   "repeated_placements": search.repeated_placements},
        "timing": {"wall_seconds": elapsed},
    }
    if strategy == "beam":
        report["beam"] = {"width": beam_width, "branching": beam_branching,
                          "frontier_tie_break": "candidate_index",
                          "max_depth": max(candidate["depth"] for candidate in search.candidates)}
    return report
