"""Optional PyTorch tests; native gameplay is exercised by the experiment runner."""
import copy
import importlib.util
import math
from pathlib import Path
import sys
import tempfile
import types
import unittest

import torch


ROOT = Path(__file__).resolve().parents[1]
PACKAGE = "_positioning_ppo_tests"
package = types.ModuleType(PACKAGE)
package.__path__ = [str(ROOT / "src/tft_ai")]
sys.modules[PACKAGE] = package


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


minimal = load(PACKAGE + ".minimal_policy", ROOT / "src/tft_ai/minimal_policy.py")
ppo = load(PACKAGE + ".positioning_ppo", ROOT / "src/tft_ai/positioning_ppo.py")
fixtures = load(PACKAGE + ".fixtures", ROOT / "tests/test_minimal_policy.py")


def scalar_reference(model, obs, mask):
    """Original v1 scorer evaluated one candidate at a time (including swaps)."""
    own, enemy = minimal._board(obs)
    own_tokens = {(u["x"], u["y"]): model._unit(u, True) for u in own}
    context = torch.cat((torch.stack(list(own_tokens.values())).mean(0),
                         torch.stack([model._unit(u, False) for u in enemy]).mean(0)))
    refs = obs["positioning"]["units"]
    source = {u["unitId"]: own_tokens[u["x"], u["y"]] for u in refs}
    locations = {(u["col"], u["row"]): u["unitId"] for u in refs}
    actions = sorted(e["action"] for e in mask["entries"] if e["legal"] is True)
    zero, scores = context.new_zeros(model.width), []
    for action in actions:
        if action == [0]:
            scores.append(model.pass_head(context).squeeze(-1))
        else:
            occupant = locations.get(tuple(action[-2:]))
            destination = zero.new_tensor([action[4] / 6, action[5] / 3,
                                           float(occupant is not None)])
            scores.append(model.move(torch.cat((context, source[action[1]],
                                               source.get(occupant, zero), destination))).squeeze(-1))
    return actions, torch.stack(scores)


class PositioningPPOTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.obs, self.mask = fixtures.fixture()
        self.model = ppo.PositioningActorCritic(["a", "b", "c"], ["sword"], width=16)

    def row(self, action=None, remaining=3):
        output = self.model.act(self.obs, self.mask, remaining, 3)
        if action is not None:
            actions, logits, value = self.model(self.obs, self.mask, remaining, 3)
            index = actions.index(action)
            output = {"action": action, "log_prob": float(logits.log_softmax(0)[index].detach()),
                      "value": float(value.detach())}
        return {"observation": copy.deepcopy(self.obs), "legal_action_mask": copy.deepcopy(self.mask),
                "action": output["action"], "remaining_moves": remaining, "max_moves": 3,
                "old_log_prob": output["log_prob"], "old_value": output["value"],
                "reward": 1.0, "terminal": True}

    def test_vectorized_v1_matches_scalar_scores_and_gradients(self):
        model = minimal.MinimalPositioningPolicy(["a", "b", "c"], ["sword"], width=16)
        reference = copy.deepcopy(model)
        actions, actual = model(self.obs, self.mask)
        expected_actions, expected = scalar_reference(reference, self.obs, self.mask)
        self.assertEqual(actions, expected_actions)
        torch.testing.assert_close(actual, expected)
        coefficients = torch.tensor([0.3, -0.7, 1.1])
        (actual * coefficients).sum().backward()
        (expected * coefficients).sum().backward()
        for parameter, original in zip(model.parameters(), reference.parameters()):
            torch.testing.assert_close(parameter.grad, original.grad)
        for entries in [self.mask["entries"][:1], self.mask["entries"][1:]]:
            mask = {"schemaVersion": 2, "entries": entries}
            torch.testing.assert_close(model(self.obs, mask)[1],
                                       scalar_reference(reference, self.obs, mask)[1])

    def test_gae_terminal_and_lambda_returns(self):
        advantages, returns = ppo.generalized_advantages([0, 0, 1], [0.2, 0.3, 0.4])
        torch.testing.assert_close(advantages, torch.tensor([0.7365, 0.67, 0.6]))
        torch.testing.assert_close(returns, torch.tensor([0.9365, 0.97, 1.0]))
        _, returns = ppo.generalized_advantages([0, 0, 1], [0.2, 0.3, 0.4], gae_lambda=1)
        torch.testing.assert_close(returns, torch.ones(3))
        advantage, returns = ppo.generalized_advantages([-1], [0.75])
        torch.testing.assert_close(advantage, torch.tensor([-1.75]))
        torch.testing.assert_close(returns, torch.tensor([-1.0]))
        for rewards, values in [([], []), ([1], [1, 2]), ([math.nan], [0])]:
            with self.assertRaises(ValueError):
                ppo.generalized_advantages(rewards, values)

    def test_clipping_handles_both_advantage_signs(self):
        log_prob = torch.tensor([1.5, 0.5, 1.5, 0.5]).log().requires_grad_()
        loss = ppo.clipped_policy_loss(log_prob, torch.zeros(4),
                                       torch.tensor([1.0, 1.0, -1.0, -1.0]))
        self.assertAlmostEqual(float(loss.detach()), 0.15, places=6)
        loss.backward()
        torch.testing.assert_close(log_prob.grad, torch.tensor([0.0, -0.125, 0.375, 0.0]))

    def test_budget_visible_stats_hidden_and_checkpoint_roundtrip(self):
        with torch.no_grad():
            self.model.budget_context.weight.fill_(0.25)
        actions, logits, value = self.model(self.obs, self.mask, 3, 3)
        self.assertFalse(torch.allclose(logits, self.model(self.obs, self.mask, 0, 3)[1]))
        changed = copy.deepcopy(self.obs)
        changed["debug_replay"] = {"seed": 999}
        changed["players"][0]["publicBoard"][0].update(health=9999, mana=999)
        _, changed_logits, changed_value = self.model(changed, self.mask, 3, 3)
        torch.testing.assert_close(logits, changed_logits, rtol=0, atol=0)
        torch.testing.assert_close(value, changed_value, rtol=0, atol=0)
        self.assertIn(self.model.act(self.obs, self.mask, 3, 3)["action"], actions)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "actor.pt"
            self.model.save(path, {"test": True})
            restored = ppo.PositioningActorCritic.load(path)
            actual_actions, actual_logits, actual_value = restored(self.obs, self.mask, 3, 3)
            self.assertEqual(actions, actual_actions)
            torch.testing.assert_close(logits, actual_logits, rtol=0, atol=0)
            torch.testing.assert_close(value, actual_value, rtol=0, atol=0)
            with self.assertRaises(ValueError):
                minimal.MinimalPositioningPolicy.load(path)
        for remaining, maximum in [(4, 3), (-1, 3), (1, 0), (True, 3)]:
            with self.assertRaises(ValueError):
                self.model(self.obs, self.mask, remaining, maximum)

    def test_base_policy_transfer_and_id_permutation(self):
        base = minimal.MinimalPositioningPolicy(["a", "b", "c"], ["sword"], width=16)
        model = ppo.PositioningActorCritic.from_policy(base)
        actions, logits, value = model(self.obs, self.mask, 3, 3)
        torch.testing.assert_close(logits, base(self.obs, self.mask)[1], rtol=0, atol=0)
        obs, mask = copy.deepcopy(self.obs), copy.deepcopy(self.mask)
        mapping = {10: 300, 20: 100}
        for ref in obs["positioning"]["units"]:
            ref["unitId"] = mapping[ref["unitId"]]
        for entry in mask["entries"]:
            if entry["action"][0] == 5:
                entry["action"][1] = mapping[entry["action"][1]]
        obs["players"][0]["publicBoard"].reverse()
        obs["positioning"]["units"].reverse()
        mask["entries"].reverse()
        actual_actions, actual_logits, actual_value = model(obs, mask, 3, 3)
        for action, score in zip(actions, logits):
            changed = list(action)
            if changed[0] == 5:
                changed[1] = mapping[changed[1]]
            torch.testing.assert_close(score, actual_logits[actual_actions.index(changed)])
        torch.testing.assert_close(value, actual_value)

    def test_bc_reduces_teacher_loss(self):
        target = [5, 10, 1, 0, 1, 1]
        rows = [self.row(target, remaining=n) for n in (1, 2, 3)]
        history = ppo.behavior_clone(self.model, rows, epochs=20, lr=0.02, batch_size=3)
        self.assertLess(history[-1]["loss"], history[0]["loss"])
        self.assertEqual(self.model.select_action(self.obs, self.mask, 3, 3), target)

    def test_bc_checkpoint_resume_matches_uninterrupted_optimizer_and_shuffle(self):
        actions = [[0], [5, 10, 1, 0, 1, 1], [5, 20, 1, 0, 2, 1]]
        rows = [self.row(actions[i % 3], remaining=1 + i % 3) for i in range(7)]
        full, split = copy.deepcopy(self.model), copy.deepcopy(self.model)
        full_optimizer = torch.optim.Adam(full.parameters(), lr=0.003)
        split_optimizer = torch.optim.Adam(split.parameters(), lr=0.003)
        expected_history = ppo.behavior_clone(full, rows, epochs=5, batch_size=3, seed=19,
                                              optimizer=full_optimizer)
        history = ppo.behavior_clone(split, rows, epochs=2, batch_size=3, seed=19,
                                     optimizer=split_optimizer)
        with tempfile.TemporaryDirectory() as directory:
            model_path, optimizer_path = Path(directory) / "model.pt", Path(directory) / "optimizer.pt"
            split.save(model_path)
            torch.save(split_optimizer.state_dict(), optimizer_path)
            resumed = ppo.PositioningActorCritic.load(model_path)
            resumed_optimizer = torch.optim.Adam(resumed.parameters(), lr=0.9)
            resumed_optimizer.load_state_dict(torch.load(optimizer_path, weights_only=True))
            history.extend(ppo.behavior_clone(resumed, rows, epochs=3, batch_size=3, seed=19,
                                              optimizer=resumed_optimizer, epoch_offset=2))
        self.assertEqual(history, expected_history)
        self.assertEqual([entry["epoch"] for entry in history], [1, 2, 3, 4, 5])
        self.assertEqual(resumed_optimizer.param_groups[0]["lr"], 0.003)
        for expected, actual in zip(full.parameters(), resumed.parameters()):
            torch.testing.assert_close(expected, actual, rtol=0, atol=0)
            first, second = full_optimizer.state.get(expected, {}), resumed_optimizer.state.get(actual, {})
            self.assertEqual(first.keys(), second.keys())
            for key in first:
                if isinstance(first[key], torch.Tensor):
                    torch.testing.assert_close(first[key], second[key], rtol=0, atol=0)
                else:
                    self.assertEqual(first[key], second[key])

    def test_bc_rejects_wrong_optimizer_and_invalid_epoch_offset(self):
        rows = [self.row()]
        other = copy.deepcopy(self.model)
        optimizer = torch.optim.Adam(other.parameters(), lr=0.001)
        with self.assertRaisesRegex(ValueError, "optimizer must own"):
            ppo.behavior_clone(self.model, rows, epochs=1, optimizer=optimizer)
        incomplete = torch.optim.Adam(self.model.pass_head.parameters(), lr=0.001)
        with self.assertRaisesRegex(ValueError, "optimizer must own"):
            ppo.behavior_clone(self.model, rows, epochs=1, optimizer=incomplete)
        for offset in (-1, True, 0.5):
            with self.subTest(offset=offset):
                with self.assertRaises(ValueError):
                    ppo.behavior_clone(self.model, rows, epochs=1, epoch_offset=offset)

    def test_ppo_increases_rewarded_action_probability(self):
        target = [5, 10, 1, 0, 1, 1]
        actions, logits, _ = self.model(self.obs, self.mask, 3, 3)
        index = actions.index(target)
        before = float(logits.softmax(0)[index].detach())
        episodes = []
        for _ in range(96):
            row = self.row()
            row["reward"] = 1.0 if row["action"] == target else -1.0
            episodes.append([row])
        optimizer = torch.optim.Adam(self.model.parameters(), lr=0.005)
        result = ppo.ppo_update(self.model, optimizer, episodes, epochs=3,
                                minibatch_size=32, entropy_coef=0, value_coef=0, target_kl=0)
        after = float(self.model(self.obs, self.mask, 3, 3)[1].softmax(0)[index].detach())
        self.assertGreater(after, before)
        self.assertEqual(result["optimizer_steps"], 9)
        self.assertTrue(all(math.isfinite(result[key]) for key in
                            ("policy_loss", "value_loss", "entropy", "approx_kl", "grad_norm")))

    def test_ppo_rejects_truncated_and_invalid_records(self):
        optimizer = torch.optim.Adam(self.model.parameters(), lr=0.001)
        for changes in [{"terminal": False}, {"old_log_prob": math.nan},
                        {"old_value": math.inf}, {"action": [5, 999, 1, 0, 0, 0]}]:
            row = self.row()
            row.update(changes)
            with self.assertRaises(ValueError):
                ppo.ppo_update(self.model, optimizer, [[row]])
        with self.assertRaises(ValueError):
            ppo.ppo_update(self.model, optimizer, [[self.row(), self.row()]])


if __name__ == "__main__":
    unittest.main()
