"""Fast source-only regressions for the 10-HP native self-play consumer."""
from copy import deepcopy
import random
import unittest
from unittest.mock import patch

from tft_ai.short_game_selfplay import (
    RandomPolicy, action_features, action_group, evaluate, legal_menu,
    play_episode, profile_digest, short_game_profile,
)


class FakeGame:
    """Contract-only test double: no mock result is gameplay evidence."""
    def reset_authored(self, seed, profile, allow_provisional=False):
        assert allow_provisional is True
        assert profile["match"]["initialHealth"] == 10
        self.seed = seed
        self.profile = deepcopy(profile)
        self.actions = None
        return {"playerCount": 8, "composition": {
                    "profileSha256": profile_digest(profile),
                    "combat": {"set": 19, "patch": "provisional-combat-v1"}},
                "observation": {"never": "policy-visible"}}

    def _boundary(self, *, finished=False, safety_stop=False):
        rows = []
        places = self._places if finished else {}
        for seat in range(1, 9):
            view = {"schema": "tft.observation.full_game.v1", "player": seat,
                    "phase": "Planning", "planningOpen": True,
                    "private": {"gold": 5, "level": 2, "bench": []},
                    "players": [{"board": [1], "health": 10} for _ in range(8)]}
            rows.append({"seat": seat, "view": view, "placement": places.get(seat),
                         "candidates": [] if finished else [
                             {"legal": True, "action": [0]},
                             {"legal": True, "action": [3, 0]},
                             {"legal": False, "action": [3, 1]},
                         ]})
        return {"epoch": [1, 1], "decision_policy": "tft.joint_decision.authored.v1",
                "finished": finished,
                "safety_stop": safety_stop, "players": rows}

    def decision_boundary(self, observation_bytes, candidate_slots):
        assert candidate_slots >= (1 << 22)
        return self._boundary()

    def joint_step(self, commands):
        assert set(commands) == set(range(1, 9))
        self.actions = deepcopy(commands)
        for action in commands.values():
            assert action in ([0], [3, 0])
        # The fake verifies only that placement feedback enters the learner.
        ordering = sorted(commands, key=lambda seat: (commands[seat] != [3, 0], seat))
        self._places = {seat: place for place, seat in enumerate(ordering, 1)}
        return self._boundary(finished=True)


class PreferBuy:
    def select(self, view, menu, rng, training):
        return next(x["action"] for x in menu if x["action"] == [3, 0]), None, None


class ShortGameSelfPlayTests(unittest.TestCase):
    def setUp(self):
        self.profile = {"provisional": True, "match": {"playerCount": 8,
                         "initialHealth": 100, "maxRoundsSafetyLimit": 1000},
                        "resources": {"untouched": {"sha256": "deadbeef"}}}

    def test_ten_hp_does_not_mutate_source_data_or_legacy_rules(self):
        changed = short_game_profile(self.profile)
        self.assertEqual(changed["match"]["initialHealth"], 10)
        self.assertEqual(self.profile["match"]["initialHealth"], 100)
        self.assertEqual(changed["resources"], self.profile["resources"])
        with self.assertRaises(ValueError):
            short_game_profile(self.profile, 0)
        with self.assertRaises(ValueError):
            short_game_profile({**self.profile, "provisional": False})
        with self.assertRaises(ValueError):
            short_game_profile({**self.profile, "match": {"playerCount": 2, "initialHealth": 100}})
        with self.assertRaises(ValueError):
            short_game_profile(self.profile, True)

    def test_native_action_groups_respect_legality_and_bounded_movement(self):
        entries = [{"action": [5, 1, 1, 0, n, 0], "legal": True} for n in range(100)]
        entries += [{"action": [3, 0], "legal": True},
                    {"action": [3, 1], "legal": False},
                    {"action": {"claim": "choice", "option": "a"}, "legal": True}]
        menu = legal_menu(entries, random.Random(5), per_group=3)
        self.assertEqual(sum(action_group(e["action"]) == 5 for e in menu), 3)
        self.assertTrue(any(e["action"] == [3, 0] for e in menu))
        self.assertTrue(any(action_group(e["action"]) == 11 for e in menu))
        self.assertFalse(any(e["action"] == [3, 1] for e in menu))
        self.assertEqual(menu, legal_menu(entries, random.Random(5), per_group=3))
        with self.assertRaises(ValueError):
            legal_menu([{"action": [0]}], random.Random(0))
        self.assertEqual(action_group("shared-choice-offer"), 12)
        self.assertEqual(action_group(None), 13)
        self.assertEqual(len(action_features({"private": {}}, "shared-choice-offer")), 94)
        with self.assertRaises(ValueError):
            action_group([98])

    def test_choice_and_auto_offer_use_native_encoding(self):
        self.assertEqual(action_group({"claim": "progress", "option": "a"}), 11)
        self.assertEqual(action_group("offer:a"), 12)
        self.assertEqual(action_group(None), 13)
        rows = legal_menu([{"legal": True, "action": "offer:a"},
                           {"legal": True, "action": None}], random.Random(1))
        self.assertEqual(len(rows), 2)

    def test_shop_and_board_identity_are_public_policy_features(self):
        view = {"player": 1, "stage": 2, "round": 1,
                "players": [{"health": 10, "level": 3,
                             "board": [{"champion": "set19:champion:a"}]}],
                "private": {"gold": 5, "boardCapacity": 3,
                            "shop": {"slots": [
                                {"apiName": "set19:champion:b", "cost": 1},
                                {"apiName": "set19:champion:c", "cost": 3}]}}}
        a, b = action_features(view, [3, 0]), action_features(view, [3, 1])
        self.assertEqual(len(a), 94)
        self.assertNotEqual(a, b)
        self.assertEqual(a[29], 0.2)  # Native shop price is observation-derived.
        self.assertEqual(b[29], 0.6)

    def test_policy_does_not_read_privileged_snapshot(self):
        game = FakeGame()
        episode = play_episode(lambda: game, short_game_profile(self.profile), 123, PreferBuy())
        self.assertEqual(episode.decisions, 1)
        self.assertEqual(episode.placements, {i: i for i in range(1, 9)})
        self.assertTrue(all(action == [3, 0] for action in game.actions.values()))
        self.assertEqual(set(episode.max_board_size), set(range(1, 9)))
        self.assertNotIn("observation", episode.identity)
        self.assertEqual(len(action_features({"private": {"gold": 9}}, [0])), 94)

    def test_random_and_evaluation_use_fresh_games_with_fixed_seed(self):
        profile = short_game_profile(self.profile)
        e1 = play_episode(FakeGame, profile, 22, RandomPolicy())
        e2 = play_episode(FakeGame, profile, 22, RandomPolicy())
        self.assertEqual(e1.placements, e2.placements)
        report = evaluate(FakeGame, profile, PreferBuy(), [101, 102])
        self.assertEqual(report["games"], 2)
        self.assertEqual(report["learned_mean_placement"], 1.5)
        self.assertEqual(len(report["random_placements"]), 2)

    def test_safety_stop_has_no_fabricated_reward(self):
        class Unsafe(FakeGame):
            def decision_boundary(self, observation_bytes, candidate_slots):
                return self._boundary(safety_stop=True)
        with self.assertRaisesRegex(RuntimeError, "no reward"):
            play_episode(Unsafe, short_game_profile(self.profile), 9, RandomPolicy())

    def test_native_reset_profile_identity_mismatch_rejected(self):
        class Incorrect(FakeGame):
            def reset_authored(self, seed, profile, allow_provisional=False):
                receipt = super().reset_authored(seed, profile, allow_provisional)
                receipt["composition"]["profileSha256"] = "corrupted"
                return receipt
        with self.assertRaisesRegex(RuntimeError, "identity differs"):
            play_episode(Incorrect, short_game_profile(self.profile), 22, RandomPolicy())

    def test_runtime_guard_requires_actual_verified_new_api(self):
        from tft_ai import short_game_selfplay
        with patch("tft_ai.runtime.verify_installed", side_effect=RuntimeError("old wheel")):
            with self.assertRaisesRegex(RuntimeError, "old wheel"):
                short_game_selfplay._native_factory()


if __name__ == "__main__":
    unittest.main()
