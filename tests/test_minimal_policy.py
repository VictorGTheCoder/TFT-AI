"""Unit tests for the optional model; no native build needed."""
import copy
import importlib.util
from pathlib import Path
import tempfile
import unittest

import torch

spec = importlib.util.spec_from_file_location("minimal_policy", Path(__file__).resolve().parents[1]
                                              / "src/tft_ai/minimal_policy.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def fixture():
    def unit(champion, x, y, items=()):
        return {"championId": champion, "star": 1, "x": x, "y": y, "itemIds": list(items),
                "health": 100, "mana": 0}
    obs = {"schemaId": "tft.observation.combat.v1", "schemaVersion": 1,
           "observerPlayerId": "player-1",
           "players": [{"playerId": "player-1", "publicBoard": [
               unit("a", 0, 3, ["sword"]), unit("b", 1, 2)], "privateBench": []},
               {"playerId": "player-2", "publicBoard": [unit("c", 2, 4)], "privateBench": []}],
           "positioning": {"schemaId": "tft.observation.positioning.v1", "playerId": "player-1",
                           "units": [{"unitId": 10, "championId": "a", "x": 0, "y": 3, "col": 0, "row": 0},
                                     {"unitId": 20, "championId": "b", "x": 1, "y": 2, "col": 1, "row": 1}]}}
    mask = {"schemaVersion": 2, "entries": [
        {"action": [0], "legal": True}, {"action": [5, 10, 1, 0, 1, 1], "legal": True},
        {"action": [5, 20, 1, 0, 2, 1], "legal": True},
        {"action": [5, 10, 1, 0, 6, 3], "legal": False}]}
    return obs, mask


class MinimalPolicyTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.obs, self.mask = fixture()
        self.model = module.MinimalPositioningPolicy(["a", "b", "c"], ["sword"])

    def test_legal_and_stat_invariant(self):
        actions, scores = self.model(self.obs, self.mask)
        self.assertEqual(len(actions), 3)
        self.assertIn(self.model.select_action(self.obs, self.mask), actions)
        obs = copy.deepcopy(self.obs)
        obs["players"][0]["publicBoard"][0].update(health=9999, mana=999, secret="ignore")
        obs["debug_replay"] = {"seed": 123}
        torch.testing.assert_close(scores, self.model(obs, self.mask)[1], rtol=0, atol=0)

    def test_id_and_order_permutation(self):
        actions, scores = self.model(self.obs, self.mask)
        obs, mask = copy.deepcopy(self.obs), copy.deepcopy(self.mask)
        obs["players"][0]["publicBoard"].reverse()
        obs["positioning"]["units"].reverse()
        mapping = {10: 200, 20: 100}
        for unit in obs["positioning"]["units"]:
            unit["unitId"] = mapping[unit["unitId"]]
        for entry in mask["entries"]:
            if entry["action"][0] == 5:
                entry["action"][1] = mapping[entry["action"][1]]
        mask["entries"].reverse()
        actual_actions, actual_scores = self.model(obs, mask)
        for action, score in zip(actions, scores):
            changed = list(action)
            if changed[0] == 5:
                changed[1] = mapping[changed[1]]
            torch.testing.assert_close(score, actual_scores[actual_actions.index(changed)])

    def test_training_checkpoint(self):
        row = {"observation": self.obs, "legal_action_mask": self.mask,
               "action": [5, 10, 1, 0, 1, 1]}
        initial = module.imitation_loss(self.model, row)[0].item()
        history = module.fit(self.model, [row] * 4, [row], epochs=8, lr=0.01)
        self.assertLess(history[-1]["validation_loss"], initial)
        self.assertEqual(self.model.select_action(self.obs, self.mask), row["action"])
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "policy.pt"
            self.model.save(path)
            restored = module.MinimalPositioningPolicy.load(path)
            torch.testing.assert_close(self.model(self.obs, self.mask)[1], restored(self.obs, self.mask)[1])

    def test_reject_unsupported_action_and_missing_reference(self):
        mask = copy.deepcopy(self.mask)
        mask["entries"].append({"action": [1], "legal": True})
        with self.assertRaises(ValueError):
            self.model(self.obs, mask)
        obs = copy.deepcopy(self.obs)
        obs["positioning"]["units"].pop()
        with self.assertRaises(ValueError):
            self.model(obs, self.mask)


if __name__ == "__main__":
    unittest.main()
