"""Strategy environment contract and deliberately simplified economy smoke test.

This fixture is not a TFT rules implementation. Replace it with a verified
full-game adapter before drawing conclusions about TFT strategy.
"""
from __future__ import annotations

import random
from typing import Protocol

BENCH = BOARD = 6
SHOP = 5
SLOTS = SHOP + BENCH + BOARD
ACTIONS = 20 + BENCH * BOARD
GLOBALS = 12
VOCAB = 13  # zero is empty; fixture units are 1..12


class StrategyEnv(Protocol):
    def reset(self, seed: int) -> tuple[dict, list[bool]]: ...
    def step(self, action: int) -> tuple[dict, list[bool], float, bool]: ...


class EconomyFixture:
    """Synthetic rounds, shops and opponents for testing the PPO interface.

    No real champion effects, hex positioning, augments or items. Opponents
    have synthetic strength curves and use simplified pairing and damage.
    """
    def reset(self, seed):
        self.rng = random.Random(seed)
        self.hp, self.gold, self.level, self.xp = 100, 10, 3, 0
        self.streak, self.round, self.moves, self.last_result = 0, 0, 0, 0
        self.bench = [None] * BENCH
        self.board = [(self.rng.randint(1, 4), 1) for _ in range(3)] + [None] * (BOARD - 3)
        self.shop = self._shop()
        self.done = False
        self.players = [{"hp": 100, "streak": 0,
                         "strength": self.rng.uniform(-6.0, 2.5)} for _ in range(7)]
        self.players.append({"hp": 100, "streak": 0, "strength": 0})
        self.placement = None
        return self.observe(), self.mask()

    @staticmethod
    def cost(unit):
        return 1 + (unit[0] - 1) // 4

    def _shop(self):
        return [(self.rng.randint(1, 12), 1) for _ in range(SHOP)]

    def observe(self):
        slots = self.shop + self.bench + self.board
        return {
            "ids": [u[0] if u else 0 for u in slots],
            "stars": [u[1] if u else 0 for u in slots],
            "global": [self.hp / 100, self.gold / 60, self.level / 6,
                       self.xp / 20, max(-5, min(5, self.streak)) / 5, self.round / 48,
                       self.moves / 8, self.last_result,
                       sum(u is None for u in self.bench) / BENCH,
                       sum(u is not None for u in self.board) / BOARD,
                       sum(p["hp"] > 0 for p in self.players) / 8,
                       sum(max(0, p["hp"]) for p in self.players) / 800],
        }

    def mask(self):
        if self.done:
            return [False] * ACTIONS
        mask = [True] + [False] * (ACTIONS - 1)
        if self.moves >= 8:
            return mask
        mask[1] = self.gold >= 2
        mask[2] = self.gold >= 4 and self.level < BOARD
        for i, u in enumerate(self.shop):
            mask[3+i] = bool(u and self.gold >= self.cost(u) and None in self.bench)
        for i, u in enumerate(self.bench + self.board):
            mask[8+i] = u is not None
        for b, u in enumerate(self.bench):
            for p, v in enumerate(self.board):
                count = sum(x is not None for x in self.board)
                mask[20 + b*BOARD+p] = u != v and (
                    u is None or v is not None or count < self.level)
        return mask

    def _combine(self):
        # Merge three equal units, preserving a board slot when possible.
        for star in (1, 2):
            for identity in range(1, 13):
                slots = [(arr, i) for arr in (self.board, self.bench)
                         for i, u in enumerate(arr) if u == (identity, star)]
                while len(slots) >= 3:
                    arr, i = slots.pop(0)
                    arr[i] = (identity, star+1)
                    for other, j in slots[:2]:
                        other[j] = None
                    slots = slots[2:]

    def _fight(self):
        units = [u for u in self.board if u]
        synergy = sum(1 for i, u in enumerate(units)
                      for v in units[i+1:] if u[0] % 3 == v[0] % 3)
        power = sum(self.cost(u) * (1.0 if u[1] == 1 else 2.1 if u[1] == 2 else 4)
                    for u in units) + 0.65 * synergy
        # Pair surviving seats each round. For an odd number of seats the
        # final seat fights a ghost, which cannot lose HP.
        alive = [i for i, player in enumerate(self.players) if player["hp"] > 0]
        self.rng.shuffle(alive)
        pairs = [(alive[i], alive[i+1] if i+1 < len(alive) else None)
                 for i in range(0, len(alive), 2)]
        def strength(i):
            if i == 7:
                return power
            return 4 + self.round * 0.60 + self.players[i]["strength"]
        previous_hp = [p["hp"] for p in self.players]
        for a, b in pairs:
            other = b if b is not None else self.rng.choice([i for i in alive if i != a])
            won_a = strength(a) + self.rng.uniform(-2, 2) >= strength(other) + self.rng.uniform(-2, 2)
            for i, won in ((a, won_a), (b, not won_a)):
                if i is None:
                    continue
                player = self.players[i]
                sign = 1 if won else -1
                player["streak"] = player["streak"] + sign if player["streak"] * sign > 0 else sign
                if not won:
                    player["hp"] -= 4 + self.round // 3
                if i == 7:
                    self.last_result, self.streak = sign, player["streak"]
                    if won:
                        self.gold += 1
        self.hp = max(0, self.players[7]["hp"])
        self.round += 1
        self.moves = 0
        survivors = [i for i, p in enumerate(self.players) if p["hp"] > 0]
        eliminated = [i for i in alive if self.players[i]["hp"] <= 0]
        if 7 in eliminated:
            # Simultaneous eliminations are ordered by post-fight HP, then
            # previous HP. Seat ID provides a deterministic final tie break.
            eliminated.sort(key=lambda i: (-self.players[i]["hp"], -previous_hp[i], i))
            self.placement = len(survivors) + eliminated.index(7) + 1
        elif survivors == [7]:
            self.placement = 1
        elif self.round >= 48:
            survivors.sort(key=lambda i: (-self.players[i]["hp"], i))
            self.placement = survivors.index(7) + 1
        self.done = self.placement is not None
        if not self.done:
            streak_bonus = 3 if abs(self.streak) >= 5 else 2 if abs(self.streak) >= 3 else 0
            self.gold += 5 + min(5, self.gold // 10) + streak_bonus
            self.xp += 2
            while self.xp >= 8 and self.level < BOARD:
                self.xp -= 8
                self.level += 1
            self.shop = self._shop()

    def step(self, action):
        if type(action) is not int or not 0 <= action < ACTIONS or not self.mask()[action]:
            raise ValueError("illegal action")
        reward = 0.0
        if action == 0:
            self._fight()
            if self.done:
                # Placement utility in the synthetic lobby.
                reward = (4.5 - self.placement) / 3.5
        else:
            self.moves += 1
            if action == 1:
                self.gold -= 2
                self.shop = self._shop()
            elif action == 2:
                self.gold -= 4
                self.xp += 4
                while self.xp >= 8 and self.level < BOARD:
                    self.xp -= 8
                    self.level += 1
            elif 3 <= action < 8:
                i = action - 3
                unit = self.shop[i]
                self.gold -= self.cost(unit)
                self.bench[self.bench.index(None)] = unit
                self.shop[i] = None
                self._combine()
            elif 8 <= action < 20:
                i = action - 8
                arr, j = (self.bench, i) if i < BENCH else (self.board, i-BENCH)
                unit = arr[j]
                self.gold += self.cost(unit) * (1 if unit[1] == 1 else 3 if unit[1] == 2 else 9)
                arr[j] = None
            else:
                b, p = divmod(action-20, BOARD)
                self.bench[b], self.board[p] = self.board[p], self.bench[b]
        return self.observe(), self.mask(), reward, self.done
