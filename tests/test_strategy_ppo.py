import random
import unittest

import torch

from tft_ai.strategy_env import (ACTIONS, BENCH, BOARD, SELL, SWAP, EconomyFixture,
    EconomyRules, Lobby, Seat, copies, next_streak, utility)
from tft_ai.strategy_ppo import (StrategyActorCritic, advantages, batch_observations,
    rollout_selfplay, update)


class StrategyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_rules(self):
        r = EconomyRules()
        self.assertEqual([r.streak_gold(i) for i in range(7)], [0, 0, 0, 1, 1, 2, 3])
        self.assertEqual(next_streak(4, False), -1)
        self.assertEqual(next_streak(-3, False), -4)
        self.assertEqual(r.income(19, -3, False), 7)
        self.assertEqual(r.income(50, 6, True), 14)
        self.assertEqual(r.income(50, 6, True, pvp=False), 13)
        self.assertEqual(utility(1), 1)
        self.assertEqual(utility(8), -1)

    def test_seed_and_legality(self):
        a, b = Lobby(), Lobby()
        self.assertEqual(a.reset(10), b.reset(10))
        with self.assertRaises(ValueError):
            a.step(ACTIONS)
        for _ in range(8):
            self.assertEqual(a.current, b.current)
            self.assertEqual(a.step(0), b.step(0))
        self.assertEqual(a.round, 1)

    def test_pool_conservation_buy_sell_reroll(self):
        lobby = Lobby()
        lobby.reset(3)
        def total():
            counts = dict(lobby.pool)
            for seat in lobby.seats:
                for u in seat.shop + seat.bench + seat.board:
                    if u:
                        counts[u[0]] += copies(u)
            return counts
        initial = total()
        lobby.step(3)
        self.assertEqual(total(), initial)
        lobby.step(SELL)
        self.assertEqual(total(), initial)
        lobby.step(1)
        self.assertEqual(total(), initial)
        self.assertTrue(all(n >= 0 for n in lobby.pool.values()))

    def test_combining_and_board_limit(self):
        lobby = Lobby()
        lobby.reset(2)
        s = lobby.seats[0]
        s.board[0] = (1, 1)
        s.bench[:2] = [(1, 1), (1, 1)]
        lobby._combine(s)
        self.assertEqual(s.board[0], (1, 2))
        self.assertIsNone(s.bench[0])
        s.board[:3] = [(1, 1), (2, 1), (3, 1)]
        s.bench[0] = (4, 1)
        self.assertFalse(lobby.mask()[SWAP + 3])
        self.assertTrue(lobby.mask()[SWAP])

    def test_neutral_round_does_not_change_streak(self):
        lobby = Lobby(combat=lambda *args: (True, 5))
        lobby.reset(4)
        for _ in range(3 * 8):
            lobby.step(0)
        self.assertEqual(lobby.phase(), "carousel")
        before = [(s.hp, s.streak) for s in lobby.seats]
        for _ in range(8):
            lobby.step(0)
        self.assertEqual(before, [(s.hp, s.streak) for s in lobby.seats])
        for _ in range(2 * 8):
            lobby.step(0)
        self.assertEqual(lobby.phase(), "pve")
        before = [(s.hp, s.streak) for s in lobby.seats]
        for _ in range(8):
            lobby.step(0)
        self.assertEqual(lobby.phase(), "pvp")
        self.assertEqual(before, [(s.hp, s.streak) for s in lobby.seats])

    def test_all_ranks_and_terminal(self):
        lobby = Lobby(EconomyRules(max_rounds=3))
        lobby.reset(1)
        while not lobby.done:
            lobby.step(0)
        self.assertEqual(sorted(s.placement for s in lobby.seats), list(range(1, 9)))
        self.assertFalse(any(lobby.mask()))

    def test_gae(self):
        _, returns = advantages([0, 1], [0.2, 0.3], lam=1)
        self.assertAlmostEqual(returns[0], 1)
        self.assertAlmostEqual(returns[1], 1)

    def test_real_selfplay_update(self):
        torch.manual_seed(7)
        model = StrategyActorCritic()
        opt = torch.optim.Adam(model.parameters(), lr=3e-4)
        before = model.value[0].weight.detach().clone()
        rows, ranks = rollout_selfplay(model, 7, Lobby(EconomyRules(max_rounds=2)))
        self.assertEqual(sorted(ranks), list(range(1, 9)))
        self.assertTrue(rows)
        stats = update(model, opt, rows, epochs=1, minibatch=32)
        self.assertTrue(all(torch.isfinite(torch.tensor(v)) for v in stats.values()))
        self.assertFalse(torch.equal(before, model.value[0].weight))

    def test_single_seat_adapter(self):
        env = EconomyFixture()
        obs, mask = env.reset(12)
        self.assertEqual(len(obs["global"]), 19)
        self.assertEqual(len(mask), ACTIONS)
        obs, mask, reward, done = env.step(0)
        self.assertTrue(done or any(mask))


if __name__ == "__main__":
    unittest.main()
