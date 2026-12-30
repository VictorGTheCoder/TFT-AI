"""Eight-seat strategy lobby with a configurable, provisional economy.

Combat, champions and shops are synthetic until a set-specific native adapter
is supplied. The lobby owns all money, inventory, pool and placement changes.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import random
from typing import Protocol

BENCH, BOARD, SHOP = 9, 10, 5
SLOTS = SHOP + BENCH + BOARD
SELL = 3 + SHOP
SWAP = SELL + BENCH + BOARD
ACTIONS = SWAP + BENCH * BOARD
GLOBALS = 19
VOCAB = 51  # synthetic IDs 1..50, ten per cost tier; zero is empty


@dataclass(frozen=True)
class EconomyRules:
    """Provisional standard-mode defaults. Pin and verify for each set/patch."""
    base_income: int = 5
    interest_step: int = 10
    interest_cap: int = 5
    win_gold: int = 1
    streak_breaks: tuple = ((3, 1), (5, 2), (6, 3))
    reroll_cost: int = 2
    xp_cost: int = 4
    xp_bought: int = 4
    passive_xp: int = 2
    # XP needed to advance from levels 3 through 9.
    level_xp: tuple = (6, 10, 20, 36, 48, 76, 84)
    pool_per_champion: tuple = (29, 22, 18, 12, 10)
    # Provisional shop odds by level, expressed as relative weights.
    shop_odds: tuple = (
        (100, 0, 0, 0, 0), (100, 0, 0, 0, 0), (75, 25, 0, 0, 0),
        (55, 30, 15, 0, 0), (45, 33, 20, 2, 0), (30, 40, 25, 5, 0),
        (19, 30, 40, 10, 1), (18, 25, 32, 22, 3),
        (10, 20, 25, 35, 10), (5, 10, 20, 40, 25))
    max_rounds: int = 60
    # Calendar starts at 2-1. Carousel rewards and PvE loot are not modeled.
    neutral_streak_income: bool = True
    def __post_init__(self):
        if (self.interest_step <= 0 or self.interest_cap < 0 or self.max_rounds < 1
                or len(self.level_xp) != 7 or any(x <= 0 for x in self.level_xp)
                or len(self.shop_odds) != BOARD or any(len(x) != 5 or min(x) < 0
                   or sum(x) <= 0 for x in self.shop_odds)
                or len(self.pool_per_champion) != 5 or min(self.pool_per_champion) < 1
                or min(self.base_income, self.win_gold, self.passive_xp) < 0
                or min(self.reroll_cost, self.xp_cost, self.xp_bought) <= 0
                or any(a <= 0 or b < 0 for a, b in self.streak_breaks)
                or tuple(sorted(self.streak_breaks)) != self.streak_breaks):
            raise ValueError("invalid economy rules")

    def streak_gold(self, streak):
        return max((gold for threshold, gold in self.streak_breaks if abs(streak) >= threshold),
                   default=0)

    def income(self, gold, streak, won, *, pvp=True):
        # Interest is calculated on the pre-income balance.
        return (self.base_income + min(self.interest_cap, gold // self.interest_step)
                + (self.streak_gold(streak) if pvp or self.neutral_streak_income else 0)
                + (self.win_gold if pvp and won else 0))


def cost(unit):
    return 1 + (unit[0] - 1) // 10


def copies(unit):
    return 3 ** (unit[1] - 1)


def next_streak(streak, won):
    sign = 1 if won else -1
    return streak + sign if streak * sign > 0 else sign


@dataclass
class Seat:
    hp: int = 100
    gold: int = 10
    level: int = 3
    xp: int = 0
    streak: int = 0
    last_result: int = 0
    moves: int = 0
    placement: int | None = None
    shop: list = field(default_factory=lambda: [None] * SHOP)
    bench: list = field(default_factory=lambda: [None] * BENCH)
    board: list = field(default_factory=lambda: [None] * BOARD)


class CombatResolver(Protocol):
    def __call__(self, left: Seat, right: Seat, round_index: int,
                 rng: random.Random) -> tuple[bool, int]: ...
    # Returns whether left won and HP damage to the loser.


def synthetic_combat(left, right, round_index, rng):
    """Fallback for economy integration tests; replace with a native resolver."""
    def power(seat):
        units = [u for u in seat.board if u]
        traits = [sum(u[0] % 5 == t for u in units) for t in range(5)]
        return (sum(cost(u) * (1, 2.1, 4.0)[u[1]-1] for u in units)
                + sum(max(0, n-1) * 0.65 for n in traits))
    a, b = power(left), power(right)
    won = a + rng.uniform(-2, 2) >= b + rng.uniform(-2, 2)
    # Synthetic damage estimate, not native survivor counts.
    return won, 4 + round_index // 6 + min(6, int(abs(a-b) / 3))


class StrategyEnv(Protocol):
    def reset(self, seed: int) -> tuple[dict, list[bool]]: ...
    def step(self, action: int) -> tuple[dict, list[bool], float, bool]: ...


class Lobby:
    """Sequential planning, simultaneous combat. Each seat uses the same rules.

    Only observations of the acting seat are exposed. Other players' hidden
    shops, pool RNG and future outcomes never enter the observation.
    """
    def __init__(self, rules=None, combat=synthetic_combat):
        self.rules = rules or EconomyRules()
        self.combat = combat

    def reset(self, seed):
        self.rng = random.Random(seed)
        self.pool = {i: self.rules.pool_per_champion[(i-1)//10] for i in range(1, VOCAB)}
        self.seats = [Seat() for _ in range(8)]
        self.round = 0
        self.done = False
        self.pending = list(range(8))
        self.current = self.pending[0]
        self.last_pairs = set()
        self.stage_snapshots = {}
        self.public = self._snapshot()
        for seat in self.seats:
            self._refresh(seat)
        return self.observe(), self.mask()

    def _snapshot(self):
        # Public information is frozen throughout planning to avoid order leaks.
        return [(s.hp, s.level, s.streak, s.placement) for s in self.seats]

    def _release(self, units):
        for unit in units:
            if unit:
                self.pool[unit[0]] += copies(unit)

    def _refresh(self, seat):
        self._release(seat.shop)
        seat.shop = []
        odds = self.rules.shop_odds[seat.level-1]
        for _ in range(SHOP):
            tiers = [t for t in range(5) if odds[t] and
                     any(self.pool[i] for i in range(1+10*t, 11+10*t))]
            if not tiers:
                seat.shop.append(None)
                continue
            tier = self.rng.choices(tiers, weights=[odds[t] for t in tiers])[0]
            ids = list(range(1+10*tier, 11+10*tier))
            identity = self.rng.choices(ids, weights=[self.pool[i] for i in ids])[0]
            self.pool[identity] -= 1
            seat.shop.append((identity, 1))

    def _gain_xp(self, seat, amount):
        seat.xp += amount
        while seat.level < BOARD and seat.xp >= self.rules.level_xp[seat.level-3]:
            seat.xp -= self.rules.level_xp[seat.level-3]
            seat.level += 1
        if seat.level == BOARD:
            seat.xp = 0

    def phase(self):
        # Seven rounds per stage, starting at stage 2.
        return {4: "carousel", 7: "pve"}.get(self.round % 7 + 1, "pvp")

    def observe(self):
        s = self.seats[self.current]
        slots = s.shop + s.bench + s.board
        return {"ids": [u[0] if u else 0 for u in slots],
                "stars": [u[1] if u else 0 for u in slots],
                "global": [s.hp / 100, s.gold / 60, s.level / 10, s.xp / 100,
                    max(-6, min(6, s.streak))/6, self.round / self.rules.max_rounds,
                    s.moves / 8, s.last_result,
                    sum(u is None for u in s.bench)/BENCH,
                    sum(u is not None for u in s.board)/BOARD,
                    sum(p[3] is None for p in self.public)/8,
                    sum(p[0] for p in self.public if p[3] is None)/800,
                    *[sum(p[0] for p in self.public if p[3] is None and
                          low <= p[0] < low+25)/8 for low in (0, 25, 50, 75)],
                    *[float(self.phase() == phase) for phase in ("pvp", "carousel", "pve")]]}

    def mask(self):
        if self.done:
            return [False] * ACTIONS
        s = self.seats[self.current]
        mask = [False] * ACTIONS
        mask[0] = True
        if s.moves >= 8:
            return mask
        mask[1] = s.gold >= self.rules.reroll_cost
        mask[2] = s.gold >= self.rules.xp_cost and s.level < BOARD
        for i, u in enumerate(s.shop):
            mask[3+i] = bool(u and s.gold >= cost(u) and None in s.bench)
        for i, u in enumerate(s.bench + s.board):
            mask[SELL+i] = u is not None
        count = sum(u is not None for u in s.board)
        for b, u in enumerate(s.bench):
            for p, v in enumerate(s.board):
                mask[SWAP+b*BOARD+p] = u != v and (u is None or v is not None or count < s.level)
        return mask

    @staticmethod
    def _combine(s):
        for star in (1, 2):
            for identity in range(1, VOCAB):
                slots = [(arr, i) for arr in (s.board, s.bench)
                         for i, u in enumerate(arr) if u == (identity, star)]
                while len(slots) >= 3:
                    arr, i = slots.pop(0)
                    arr[i] = (identity, star+1)
                    for other, j in slots[:2]:
                        other[j] = None
                    slots = slots[2:]

    def step(self, action):
        if type(action) is not int or not 0 <= action < ACTIONS or not self.mask()[action]:
            raise ValueError("illegal action")
        s = self.seats[self.current]
        if action == 0:
            self.pending.pop(0)
            if not self.pending:
                self._resolve_round()
            if self.done:
                return None, [False]*ACTIONS
            self.current = self.pending[0]
        else:
            s.moves += 1
            if action == 1:
                s.gold -= self.rules.reroll_cost
                self._refresh(s)
            elif action == 2:
                s.gold -= self.rules.xp_cost
                self._gain_xp(s, self.rules.xp_bought)
            elif 3 <= action < SELL:
                i = action-3
                unit = s.shop[i]
                s.gold -= cost(unit)
                s.bench[s.bench.index(None)] = unit
                s.shop[i] = None  # already reserved from the shared pool
                self._combine(s)
            elif SELL <= action < SWAP:
                i = action-SELL
                arr, j = (s.bench, i) if i < BENCH else (s.board, i-BENCH)
                unit = arr[j]
                s.gold += cost(unit) * copies(unit)
                self._release([unit])
                arr[j] = None
            else:
                b, p = divmod(action-SWAP, BOARD)
                s.bench[b], s.board[p] = s.board[p], s.bench[b]
        return self.observe(), self.mask()

    def _pairs(self, alive):
        # Prefer pairs not encountered in the previous round.
        candidates = []
        def visit(left, pairs):
            if len(left) < 2:
                candidates.append((sum(tuple(sorted(p)) in self.last_pairs for p in pairs),
                                   pairs, left))
                return
            a = left[0]
            for k in range(1, len(left)):
                visit(left[1:k] + left[k+1:], pairs + [(a, left[k])])
        order = list(alive)
        self.rng.shuffle(order)
        visit(order, [])
        best = min(c[0] for c in candidates)
        _, pairs, remaining = self.rng.choice([c for c in candidates if c[0] == best])
        ghost = (remaining[0], self.rng.choice([i for i in alive if i != remaining[0]])) if remaining else None
        return pairs, ghost

    def _resolve_round(self):
        alive = [i for i, s in enumerate(self.seats) if s.placement is None]
        pvp = self.phase() == "pvp"
        pairs, ghost = self._pairs(alive) if pvp else ([], None)
        if pvp:
            self.last_pairs = {tuple(sorted(p)) for p in pairs}
        results = {}
        for a, b in pairs + ([ghost] if ghost else []):
            won, damage = self.combat(self.seats[a], self.seats[b], self.round, self.rng)
            if type(won) is not bool or type(damage) is not int or damage < 0:
                raise ValueError("invalid combat result")
            results[a] = (won, damage)
            if (a, b) != ghost:
                results[b] = (not won, damage)
        previous = {i: self.seats[i].hp for i in alive}
        for i, (won, damage) in results.items():
            s = self.seats[i]
            s.streak = next_streak(s.streak, won)
            s.last_result = 1 if won else -1
            if not won:
                s.hp -= damage
        dead = sorted((i for i in alive if self.seats[i].hp <= 0),
                      key=lambda i: (self.seats[i].hp, previous[i], -i))
        for offset, i in enumerate(dead):
            self.seats[i].placement = len(alive) - offset
            self._release(self.seats[i].shop + self.seats[i].bench + self.seats[i].board)
            self.seats[i].shop = [None]*SHOP
            self.seats[i].bench = [None]*BENCH
            self.seats[i].board = [None]*BOARD
        self.round += 1
        if self.round % 7 == 0:
            self.stage_snapshots[1 + self.round // 7] = [
                {"seat": i, "hp": max(0, s.hp), "gold": s.gold, "level": s.level,
                 "streak": s.streak} for i, s in enumerate(self.seats) if s.placement is None]
        survivors = [i for i in alive if i not in dead]
        if len(survivors) <= 1 or self.round >= self.rules.max_rounds:
            survivors.sort(key=lambda i: (-self.seats[i].hp, i))
            for rank, i in enumerate(survivors, 1):
                self.seats[i].placement = rank
            self.done = True
            self.pending = []
            return
        for i in survivors:
            s = self.seats[i]
            s.gold += self.rules.income(s.gold, s.streak, results[i][0] if pvp else False, pvp=pvp)
            self._gain_xp(s, self.rules.passive_xp)
            s.moves = 0
        # Randomized refresh order prevents a fixed seat getting first access.
        self.pending = list(survivors)
        self.rng.shuffle(self.pending)
        for i in self.pending:
            self._refresh(self.seats[i])
        self.public = self._snapshot()


def utility(placement):
    if not 1 <= placement <= 8:
        raise ValueError("invalid placement")
    return (4.5 - placement) / 3.5


def random_action(obs, mask, rng):
    # Biased toward deploying purchased units; used only as a test opponent.
    legal = [i for i, allowed in enumerate(mask) if allowed]
    swaps = [i for i in legal if i >= SWAP]
    buys = [i for i in legal if 3 <= i < SELL]
    if swaps and rng.random() < 0.6:
        return rng.choice(swaps)
    if buys and rng.random() < 0.6:
        return rng.choice(buys)
    return rng.choice(legal) if rng.random() < 0.6 else 0


class EconomyFixture:
    """Single-seat adapter against seven independent test policies."""
    def reset(self, seed):
        self.lobby = Lobby()
        self.lobby.reset(seed)
        self.rng = random.Random(seed ^ 0x7F8)
        return self._advance()

    def _advance(self):
        while (not self.lobby.done and self.lobby.seats[0].placement is None
               and self.lobby.current != 0):
            obs, mask = self.lobby.observe(), self.lobby.mask()
            self.lobby.step(random_action(obs, mask, self.rng))
        if self.lobby.done or self.lobby.seats[0].placement is not None:
            return None, [False]*ACTIONS
        return self.lobby.observe(), self.lobby.mask()

    def step(self, action):
        self.lobby.step(action)
        obs, mask = self._advance()
        rank = self.lobby.seats[0].placement
        return obs, mask, utility(rank) if rank is not None else 0.0, rank is not None
