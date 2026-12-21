"""Exercise coordinator freeze, validation and process-result ordering with fake native I/O."""
import json

import pytest

from tft_ai import parallel_combat_dataset as parallel, combat_dataset as ds
from test_combat_dataset import pool, task  # same admitted-source and native-I/O fixtures


class InlineExecutor:
    def __init__(self, *, max_workers, mp_context, initializer, initargs):
        assert max_workers == 3 and mp_context.get_start_method() == "spawn"
        self.initializer = initializer
        self.initargs = initargs

    def __enter__(self):
        self.initializer(*self.initargs)
        return self

    def __exit__(self, *args):
        pass

    def map(self, f, jobs):
        return map(f, jobs)


@pytest.fixture(autouse=True)
def inline(monkeypatch):
    monkeypatch.setattr(parallel, "ProcessPoolExecutor", InlineExecutor)
    monkeypatch.setattr(parallel, "verify_installed", lambda: None)
    monkeypatch.setattr(parallel, "_worker_init", lambda: None)


def test_parallel_frozen_artifact(pool, task, tmp_path):
    data = parallel.run(pool, tmp_path / "run", train_cases=6, validation_cases=6,
                        candidates=3, seeds=2, seed=42, workers=3, consent=True)
    assert data == ds.load_dataset(tmp_path / "run")
    assert data["actual_combats"] == 72
    assert len(task.fights) == 36
    evidence = json.loads((tmp_path / "run/execution.json").read_text())
    assert evidence["dataset_sha256"] == data["dataset_sha256"]


def test_global_seed_collision(pool, task, tmp_path, monkeypatch):
    reset = task.reset
    def collide(self, root):
        reset(self, root)
        self.seed_mapping[root] = 7
    monkeypatch.setattr(task, "reset", collide)
    with pytest.raises(ValueError, match="collide"):
        parallel.run(pool, tmp_path / "run", train_cases=3, validation_cases=3,
                     candidates=3, seeds=2, seed=42, consent=True)
    assert not task.fights


def test_prior_ledger_collision_rejected(tmp_path):
    f = tmp_path / "ledger.json"
    f.write_text(json.dumps({"1": 2}))
    with pytest.raises(ValueError, match="collide"):
        parallel._reserve_prior([f], {"3": 2})
    with pytest.raises(ValueError, match="reuses"):
        parallel._reserve_prior([f], {"1": 2})
    parallel._reserve_prior([f], {"3": 4})


@pytest.mark.parametrize("workers", [False, 0, 5])
def test_worker_bounds(tmp_path, workers):
    with pytest.raises(ValueError, match="workers"):
        parallel.run({}, tmp_path / "run", train_cases=1, validation_cases=1,
                     candidates=2, seeds=1, seed=42, workers=workers, consent=True)
