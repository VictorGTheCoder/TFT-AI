"""Source-only tests of the spatial surrogate; no native combat claims."""
import tempfile
from pathlib import Path
import unittest

import torch

from tft_ai.combat_surrogate import target
from tft_ai.combat_transformer import (
    SpatialCombat, build_vocab, encode_spatial, evaluate, load_model, loss_fn, train,
)
from test_combat_surrogate import fixture, scenario
from tft_ai.combat_surrogate import load_dataset


class SpatialTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_encoding_and_unknowns(self):
        s = scenario()
        s["combatTraits"] = {"definitions": {"value": [{"stableId": "trait:a"}]}}
        vocab = {"champions": ["set19:a"], "items": ["item"], "traits": ["trait:a"]}
        champ, items, xy, numeric, valid, traits, team, context = encode_spatial(s, vocab)
        self.assertEqual(champ[0, 0].item(), 2)
        self.assertEqual(champ[1, 0].item(), 1)
        self.assertEqual(items[1, 0, 0].item(), 2)
        self.assertEqual(traits[0].item(), 2)
        self.assertEqual(valid.sum().item(), 2)
        self.assertEqual(xy[1, 0].tolist(), [2, 1])
        s["teams"][0]["units"][0]["position"]["x"] = 7
        with self.assertRaises(ValueError):
            encode_spatial(s, vocab)

    def test_forward_sampling_and_gradient(self):
        s = scenario()
        vocab = {"champions": ["set19:a", "set19:b"], "items": ["item"], "traits": []}
        model = SpatialCombat(vocab, width=16, heads=4, layers=1)
        encoded = [x.unsqueeze(0) for x in encode_spatial(s, vocab)]
        win, counts = model(*encoded)
        self.assertEqual(tuple(win.shape), (1, 3))
        self.assertEqual(tuple(counts.shape), (1, 3, 2, 29))
        y = torch.tensor([target({"winningTeam": 1, "survivors": [{"team": 1}]})])
        loss_fn((win, counts), y).backward()
        self.assertIsNotNone(model.blocks[0].relative.weight.grad)
        first = model.sample([s], generator=torch.Generator().manual_seed(4))
        second = model.sample([s], generator=torch.Generator().manual_seed(4))
        self.assertEqual(first, second)

    def test_compare_requires_same_dataset(self):
        from tft_ai import combat_surrogate as baseline
        from tft_ai.combat_compare import compare
        with tempfile.TemporaryDirectory() as root:
            data, old, new = (Path(root)/name for name in ("data", "old", "new"))
            fixture(data)
            baseline.train(data, old, 1, 2, 42, "cpu")
            train(data, new, width=16, heads=4, layers=1, epochs=1, batch_size=2)
            result = compare(data, old/"best.pt", new/"best.pt", batch_size=2)
            self.assertEqual(result["examples"], 4)
            self.assertIn("winner_accuracy", result["spatial"])
            manifest = data/"manifest.json"
            manifest.write_text(manifest.read_text() + "\n")
            import json
            changed = json.loads(manifest.read_text())
            changed["extra"] = True
            manifest.write_text(json.dumps(changed))
            with self.assertRaises(ValueError):
                compare(data, old/"best.pt", new/"best.pt")

    def test_train_reload_and_evaluate(self):
        with tempfile.TemporaryDirectory() as root:
            data, out = Path(root)/"data", Path(root)/"run"
            fixture(data)
            _, rows = load_dataset(data)
            vocab = build_vocab(rows["train"])
            self.assertEqual(vocab["champions"], ["set19:a", "set19:b"])
            train(data, out, width=16, heads=4, layers=1, epochs=1, batch_size=2)
            model, checkpoint = load_model(out/"best.pt")
            score = evaluate(model, rows["test"], 2, "cpu")
            self.assertEqual(score["examples"], 4)
            self.assertTrue(0 <= score["winner_accuracy"] <= 1)
            with self.assertRaises(ValueError):
                train(data, out, epochs=1)

class ExpansionTests(unittest.TestCase):
    def test_reposition_preserves_non_position_inputs(self):
        from copy import deepcopy
        from tft_ai.combat_expand import reposition, variant_seed
        s = scenario()
        extra = deepcopy(s["teams"][0]["units"][0])
        extra.update(id="c", champion="set19:c", position={"x": 3, "y": 2})
        s["teams"][0]["units"].append(extra)
        seed = variant_seed(100, 1, 42)
        self.assertEqual(seed, variant_seed(100, 1, 42))
        self.assertNotEqual(seed, variant_seed(100, 2, 42))
        result = reposition(s, seed)
        self.assertNotEqual(result["teams"][0]["units"][0]["position"],
                            s["teams"][0]["units"][0]["position"])
        for before, after in zip(s["teams"][0]["units"], result["teams"][0]["units"]):
            self.assertEqual(before["champion"], after["champion"])
        self.assertEqual(s["metadata"], result["metadata"])

    def test_expansion_requires_consent(self):
        from tft_ai.combat_expand import expand
        with self.assertRaises(ValueError):
            expand("missing", "unused", variants=1, seed=1, allow_provisional=False)


if __name__ == "__main__":
    unittest.main()
