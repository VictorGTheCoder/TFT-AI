"""Installed-runtime end-to-end native constructive RL smoke."""
import json
from pathlib import Path
import tempfile
import unittest


class NativeConstructiveFormationTests(unittest.TestCase):
    def test_paired_pure_rl_and_reserved_test(self):
        from tft_ai.formation_pool import make_pool
        from tft_ai.formation_rl import run_experiment
        pool=make_pool(2026122080,36,9,9)
        with tempfile.TemporaryDirectory(prefix="formation-native-") as temporary:
            out=Path(temporary)/"run"
            report=run_experiment(pool,out,consent=True,device="cpu",workers=2,seed=2026122081,
                                  updates=1,groups_per_update=2,candidates=2,eval_every=1,
                                  model_config={"width":32,"layers":1,"heads":4,"ff":64})
            self.assertEqual(report["train_combats"],8)
            self.assertEqual(report["test_combats"],54)
            receipts=json.loads((out/"seed-receipts.json").read_text())
            self.assertEqual(len(receipts),len({r["native_seed"] for r in receipts.values()}))
            roots=[]
            for algorithm in ("group-reinforce","ppo"):
                data=json.loads((out/algorithm/"training.json").read_text())
                self.assertGreater(data["history"][0]["optimizer_steps"],0)
                rows=[json.loads(l) for l in (out/algorithm/"groups.jsonl").read_text().splitlines()]
                self.assertTrue(all(r["spec"]["split"]=="train" for r in rows))
                roots.append([r["root_receipt"] for r in rows])
            self.assertEqual(roots[0],roots[1])
            self.assertTrue((out/"selection.json").is_file())
