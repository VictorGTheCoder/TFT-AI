import unittest

import torch

from tft_ai.strategy_env import ACTIONS, EconomyFixture
from tft_ai.strategy_ppo import (StrategyActorCritic, advantages, batch_observations,
                                 rollout, update)


class StrategyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_seed_and_legality(self):
        a, b = EconomyFixture(), EconomyFixture()
        self.assertEqual(a.reset(10), b.reset(10))
        with self.assertRaises(ValueError):
            a.step(ACTIONS)
        self.assertEqual(a.step(0), b.step(0))

    def test_mask_and_forced_pass(self):
        env = EconomyFixture()
        obs, mask = env.reset(1)
        env.moves = 8
        mask = env.mask()
        self.assertEqual(sum(mask), 1)
        model = StrategyActorCritic()
        dist, value = model(*batch_observations([obs], [mask]))
        self.assertEqual(float(dist.probs[0, 0].detach()), 1.0)
        self.assertTrue(torch.isfinite(value).all())

    def test_terminal_gae(self):
        adv, returns = advantages([0, 1], [0.2, 0.3], lam=1)
        self.assertAlmostEqual(returns[0], 1)
        self.assertAlmostEqual(returns[1], 1)

    def test_real_update(self):
        torch.manual_seed(7)
        model = StrategyActorCritic()
        optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
        before = model.value[0].weight.detach().clone()
        rows, score = rollout(model, EconomyFixture(), 7)
        self.assertTrue(rows)
        stats = update(model, optimizer, rows, epochs=1, minibatch=32)
        self.assertTrue(all(torch.isfinite(torch.tensor(v)) for v in stats.values()))
        self.assertFalse(torch.equal(before, model.value[0].weight))


if __name__ == "__main__":
    unittest.main()
