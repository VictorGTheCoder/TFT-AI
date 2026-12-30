import hashlib
import json
from pathlib import Path
import random
import tempfile
import unittest

import torch

from tft_ai.combat_surrogate import (
    CLASSES, SCHEMA, CombatSurrogate, board_splits, decode, digest, encode,
    file_sha256, load_dataset, load_model, metrics, target, train,
)


def scenario():
    return {
        "ruleset": {"set": 19, "patch": "provisional-combat-v1"},
        "metadata": {"combatSeed": 12},
        "teams": [
            {"units": [{"id": "a", "champion": "set19:a", "star": 1,
                        "position": {"x": 1, "y": 2}, "items": []}]},
            {"units": [{"id": "b", "champion": "set19:b", "star": 2,
                        "position": {"x": 2, "y": 1}, "items": ["item"]}]},
        ],
    }


def fixture(path):
    records = []
    splits = {}
    for split in ("train", "validation", "test"):
        splits[split + "-a"] = splits[split + "-b"] = split
        for i in range(4):
            records.append({"split": split, "left": split+"-a", "right": split+"-b",
                            "scenario": scenario(), "target": target({
                                "winningTeam": 1 if i % 2 else 2,
                                "survivors": [{"team": 1 if i % 2 else 2}]})})
    path.mkdir()
    (path/"examples.jsonl").write_text("".join(json.dumps(r)+"\n" for r in records))
    manifest = {"schema": SCHEMA, "board_splits": splits,
                "counts": {s: 4 for s in ("train", "validation", "test")},
                "examples_sha256": file_sha256(path/"examples.jsonl")}
    (path/"manifest.json").write_text(json.dumps(manifest))
    return manifest


class SurrogateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_board_split_disjoint_and_stable(self):
        ids = list(map(str, range(100)))
        first = board_splits(ids, 42)
        random.Random(12).shuffle(ids)
        self.assertEqual(first, board_splits(ids, 42))
        self.assertEqual(list(first.values()).count("train"), 70)
        self.assertEqual(list(first.values()).count("validation"), 15)
        self.assertEqual(list(first.values()).count("test"), 15)

    def test_encoding_ignores_seed_and_transport_id(self):
        a, b = scenario(), scenario()
        b["metadata"]["combatSeed"] = 999
        b["teams"][0]["units"][0]["id"] = "different"
        for x, y in zip(encode(a), encode(b)):
            self.assertTrue(torch.equal(x, y))
        b["teams"][0]["units"][0]["star"] = 3
        self.assertFalse(torch.equal(encode(a)[0], encode(b)[0]))

    def test_target_roundtrip(self):
        value = target({"winningTeam": 2, "survivors": [{"team": 2}, {"team": 2}]})
        self.assertEqual(decode(value), (2, 0, 2))
        with self.assertRaises(ValueError):
            target({"winningTeam": 4, "survivors": []})
        with self.assertRaises(ValueError):
            target({"winningTeam": 1, "survivors": [{"team": 3}]})

    def test_batch_prediction_and_seeded_sampling(self):
        model = CombatSurrogate().eval()
        p = model.predict([scenario(), scenario()])
        self.assertEqual(tuple(p.shape), (2, CLASSES))
        self.assertTrue(torch.allclose(p.sum(1), torch.ones(2)))
        one = model.sample([scenario()], generator=torch.Generator().manual_seed(3))
        two = model.sample([scenario()], generator=torch.Generator().manual_seed(3))
        self.assertEqual(one, two)
        with self.assertRaises(ValueError):
            model.predict([])

    def test_train_evaluate_and_reject_corruption(self):
        with tempfile.TemporaryDirectory() as root:
            data, out = Path(root)/"data", Path(root)/"run"
            manifest = fixture(data)
            train(data, out, 1, 2, 42, "cpu")
            model, checkpoint = load_model(out/"best.pt", "cpu")
            self.assertEqual(checkpoint["dataset_manifest"], digest(manifest))
            _, rows = load_dataset(data)
            result = metrics(model, rows["test"], "cpu", 2)
            self.assertEqual(result["examples"], 4)
            self.assertTrue(0 <= result["winner_accuracy"] <= 1)
            with (data/"examples.jsonl").open("a") as stream:
                stream.write("{}\n")
            with self.assertRaises(ValueError):
                load_dataset(data)

    def test_reject_cross_split_board(self):
        with tempfile.TemporaryDirectory() as root:
            data = Path(root)/"data"
            manifest = fixture(data)
            path = data/"examples.jsonl"
            rows = path.read_text().splitlines()
            first = json.loads(rows[0])
            first["right"] = "test-a"
            rows[0] = json.dumps(first)
            path.write_text("\n".join(rows)+"\n")
            manifest["examples_sha256"] = file_sha256(path)
            (data/"manifest.json").write_text(json.dumps(manifest))
            with self.assertRaises(ValueError):
                load_dataset(data)


if __name__ == "__main__":
    unittest.main()
