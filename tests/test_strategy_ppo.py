import unittest

import torch

from tft_ai.strategy_env import NativeLobby, Profile, POLICY
from tft_ai.strategy_ppo import (StrategyActorCritic, advantages, batch, encode_actions,
                                  encode_view, rollout, update)


class FakeBoundary:
    """Transport fixture only. No TFT economy or combat is simulated."""
    def reset(self, seed, count, set_id, patch):
        if (count, set_id, patch) != (8, 18, "18.3b"):
            raise ValueError("unsupported full-game profile")
        self.tick = 0
        return {"seed": seed, "observation": {}}

    def decision_boundary(self, size, slots):
        return self.frame()

    def frame(self):
        players = []
        for seat in range(1, 9):
            place = seat if self.tick == 2 else 0
            actions = [{"action": [0], "legal": True}, {"action": [1, 1], "legal": True}]
            if self.tick == 1:
                actions = [{"action": [0], "legal": False}, {"action": "offer", "legal": True}]
            if place:
                actions = []
            players.append({"seat": seat, "placement": place, "candidates": actions,
                "view": {"schema": "tft.observation.full_game.v1", "player": seat,
                         "private": {"gold": seat}, "players": []}})
        return {"decision_policy": POLICY, "players": players,
                "epoch": [1, self.tick+1, "Planning"], "finished": self.tick == 2,
                "safety_stop": False}

    def joint_step(self, commands):
        if set(commands) != set(range(1, 9)):
            raise ValueError("membership")
        if self.tick == 1 and any(a != "offer" for a in commands.values()):
            raise ValueError("choice")
        self.tick += 1
        return self.frame()


class NativeAdapterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_transport_and_reject_invalid(self):
        env = NativeLobby(factory=FakeBoundary)
        env.reset(42)
        self.assertEqual(len(env.live), 8)
        with self.assertRaises(ValueError):
            env.step({1: [0]})
        with self.assertRaises(ValueError):
            env.step(dict.fromkeys(range(1, 9), [99]))
        env.step(dict.fromkeys(range(1, 9), [0]))
        env.step(dict.fromkeys(range(1, 9), "offer"))
        self.assertTrue(env.boundary["finished"])

    def test_profile_failure_propagates(self):
        env = NativeLobby(Profile(19, "provisional-combat-v1"), factory=FakeBoundary)
        with self.assertRaisesRegex(ValueError, "unsupported"):
            env.reset(42)
        with self.assertRaises(ValueError):
            env.reset(-1)

    def test_feature_and_gae_contract(self):
        view = {"player": 1, "private": {"gold": 10}}
        self.assertTrue(torch.equal(encode_view(view), encode_view(view)))
        self.assertNotEqual(encode_actions([[0]]).tolist(), encode_actions(["offer"]).tolist())
        _, returns = advantages([0, 1], [0.2, 0.3], [(1, 1), (1, 1)])
        self.assertAlmostEqual(returns[0], 1)

    def test_ppo_update_with_native_shaped_commands(self):
        torch.manual_seed(4)
        model = StrategyActorCritic()
        env = NativeLobby(factory=FakeBoundary)
        rows, places = rollout(model, env, 12)
        self.assertEqual(sorted(places.values()), list(range(1, 9)))
        before = model.value[0].weight.detach().clone()
        stats = update(model, torch.optim.Adam(model.parameters()), rows, epochs=1)
        self.assertTrue(torch.isfinite(torch.tensor(stats["loss"])))
        self.assertFalse(torch.equal(before, model.value[0].weight))

    def test_native_integration_if_available(self):
        import os
        if os.environ.get("TFT_TEST_NATIVE_STRATEGY") != "1":
            self.skipTest("requires the exact installed native full-game profile")
        model = StrategyActorCritic()
        rows, places = rollout(model, NativeLobby(), 116508, deterministic=True)
        self.assertEqual(sorted(places.values()), list(range(1, 9)))
        self.assertTrue(rows)


if __name__ == "__main__":
    unittest.main()
