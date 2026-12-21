"""Small matched CPU fits with the collector harness and real ranking objectives."""
from copy import deepcopy
import json
import math
from statistics import fmean, stdev

import pytest
import torch

from test_combat_dataset import pool, task
from tft_ai import combat_dataset as dataset, evaluator_experiment as experiment, formation_pool
from tft_ai import ranking_experiment as runner
from tft_ai.evaluator_models import make_evaluator
from tft_ai.runtime import file_hash

OBJECTIVES = ("prediction", "ranking", "combined")


def read(path):
    return json.loads(path.read_bytes())


def collect(pool, path, seed):
    dataset.run(pool, path, train_cases=3, validation_cases=3, candidates=3,
                seeds=3, seed=seed, consent=True)
    return path


@pytest.fixture
def primary(pool, task, tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "verify_installed", lambda: None)
    return collect(pool, tmp_path / "run", 42)


@pytest.fixture
def extra(primary, tmp_path):
    other = formation_pool.make_pool(195, 36, 9, 9, exclude_pools=[save_pool(primary)])
    return collect(other, tmp_path / "extra", 43)


def save_pool(path):
    result = path.parent / (path.name + "-pool.json")
    result.write_text(json.dumps(read(path / "dataset.json")["pool"]))
    return result


def resave(path, data):
    """Exercise admission beyond the checksum, without changing the source."""
    data["plan_sha256"] = dataset._plan_hash(data)
    data["summary"] = dataset._report(data)
    del data["dataset_sha256"]
    data["dataset_sha256"] = dataset.state_hash(data)
    path.write_text(json.dumps(data))
    return path


def run(source, out, *extras):
    return runner.run_experiment(source, out, extra_train_datasets=extras, seeds=(21, 22), epochs=2)


def test_cli_pool_freeze_before_scoring_and_replay(primary, extra, tmp_path, monkeypatch, capsys):
    third = formation_pool.make_pool(196, 36, 9, 9, exclude_pools=[save_pool(primary), save_pool(extra)])
    last = collect(third, tmp_path / "last", 44) / "dataset.json"
    paths = [primary, extra, last]
    sources = [dataset.load_dataset(path) for path in paths]
    out = tmp_path / "out"
    calls, scored = [], []
    load, score = dataset.load_dataset, experiment._score

    def record(path):
        calls.append(path)
        return load(path)

    def check_freeze(cases, inputs, owners, ledger, predictions, constant):
        assert cases == sources[0]["cases"][3:]
        assert inputs.keys() == owners.keys() == predictions.keys() == {c["spec"]["id"] for c in cases}
        assert ledger == {int(k): v for d in sources for k, v in d["seed_mapping"].items()}
        if not scored:
            frozen = read(out / "manifest.json")
            assert len(frozen["artifacts_sha256"]) == 18
            for name, digest in frozen["artifacts_sha256"].items():
                assert file_hash(out / name) == digest
        scored.append(file_hash(out / "manifest.json"))
        return score(cases, inputs, owners, ledger, predictions, constant)

    monkeypatch.setattr(runner, "verify_installed", lambda: calls.append("verified"))
    monkeypatch.setattr(dataset, "load_dataset", record)
    monkeypatch.setattr(experiment, "_score", check_freeze)
    runner.main(["--dataset", str(primary), "--extra-train-dataset", str(extra),
                 "--extra-train-dataset", str(last), "--out", str(out), "--epochs", "2"])
    assert calls == ["verified", *paths]
    assert sources == [load(path) for path in paths]
    report = read(out / "report.json")
    manifest = read(out / "manifest.json")
    assert scored == [report["manifest_sha256"]] * 9
    assert report["model_count"] == 9 and report["ready_for_search"] is False
    validation = report["validation"]
    assert json.loads(capsys.readouterr().out)["aggregate"] == validation["aggregate"]
    assert manifest["config"]["objectives"] == list(OBJECTIVES)
    for info, data in zip(manifest["sources"], sources, strict=True):
        for key in ("pool", "dataset_sha256", "plan_sha256"):
            assert info[key] == data[key]
        assert info["pool_sha256"] == data["provenance"]["pool_sha256"]
        assert info["train"] == data["summary"]["train"]
        assert info["train_case_ids"] == [c["spec"]["id"] for c in data["cases"][:3]]
    training = manifest["training"]
    assert training["cases"] == 9 and training["combats"] == 81
    assert training["completed"] == 48 and training["censored"] == 33
    assert training["paired_cases"] == 3 and training["pairs"] == 6
    assert training["flat_cases"] == training["undefined_cases"] == 3
    assert training["completed_roots"] == 15 and training["excluded_roots"] == 12
    assert training["constant"] == [13 / 51, 1 / 51, 37 / 51]
    assert training["optimizer_steps_per_model"] == 4

    constant = validation["constant"]
    assert constant["probability"]["completed"] == 16
    ranking = constant["ranking"]
    assert ranking["comparable_cases"] == ranking["flat_cases"] == ranking["undefined_cases"] == 1
    assert ranking["macro_case"]["pairwise_accuracy"] == .5
    assert ranking["macro_case"]["top1_regret"] == 1
    assert ranking["macro_case"]["shortlist_regret"] == 0
    for objective in OBJECTIVES:
        rows = [r for r in validation["runs"] if r["objective"] == objective]
        assert [r["seed"] for r in rows] == [21, 22, 23]
        assert len(validation["aggregate"][objective]) == 8
        for key, summary in validation["aggregate"][objective].items():
            values = [r["metrics"][key] for r in rows]
            assert all(map(math.isfinite, values))
            assert summary["mean"] == fmean(values) and summary["stdev"] == stdev(values)

    for row in manifest["runs"]:
        assert len(row["epoch_step_means"]) == 2
        assert all(math.isfinite(v) for epoch in row["epoch_step_means"] for v in epoch.values())
        saved = torch.load(out / row["checkpoint"], map_location="cpu", weights_only=True)
        assert saved["variant"] == "sum" and saved["objective"] == row["objective"]
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(saved["seed"])
            model = make_evaluator("sum", saved["champions"])
        state = saved["state_dict"]
        assert all(torch.isfinite(t).all() for t in state.values())
        assert any(not torch.equal(state[k], p) for k, p in model.named_parameters())
        model.load_state_dict(state)
        model.eval().requires_grad_(False)
        boards = {c["spec"]["id"]: [dataset.board_from_dict(a["board"]) for a in c["candidates"]]
                  for c in sources[0]["cases"][3:]}
        with torch.inference_mode():
            assert read(out / row["predictions"])["model"] == {
                key: model(panel).softmax(-1).tolist() for key, panel in boards.items()}


def test_matched_init_orders_and_validation_label_invariance(primary, extra, tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "BATCH_SIZE", 1)
    fit, step = runner._fit, torch.optim.Adam.step
    records, steps = [], []

    def record(model, panels, orders, objective):
        assert torch.get_num_threads() == 1
        records.append((objective, dataset.state_hash({k: t.tolist() for k, t in model.state_dict().items()}),
                        deepcopy(orders)))
        return fit(model, panels, orders, objective)

    def count_step(optimizer):
        steps.append(len(records))
        return step(optimizer)

    monkeypatch.setattr(runner, "_fit", record)
    monkeypatch.setattr(torch.optim.Adam, "step", count_step)
    state, threads = torch.get_rng_state(), torch.get_num_threads()
    first = run(primary, tmp_path / "first", extra)
    assert torch.equal(torch.get_rng_state(), state) and torch.get_num_threads() == threads
    manifest = read(tmp_path / "first/manifest.json")
    assert steps == [i for i in range(1, 7) for _ in range(12)]
    for i, seed in enumerate((21, 22)):
        rng = torch.Generator(device="cpu").manual_seed(seed)
        expected = [torch.randperm(6, generator=rng).tolist() for _ in range(2)]
        digest = manifest["initial_weights_sha256"][str(seed)]
        assert records[3 * i:3 * i + 3] == [(name, digest, expected) for name in OBJECTIVES]
        assert manifest["epoch_orders_sha256"][str(seed)] == dataset.state_hash(expected)
    assert records[0][1] != records[3][1]
    assert first == run(primary, tmp_path / "repeat", extra)

    def censor_validation(source):
        data = dataset.load_dataset(source)
        for case in data["cases"][3:]:
            for candidate in case["candidates"]:
                for row in candidate["outcomes"]:
                    row["time_limit"] = True
        return resave(tmp_path / (source.name + "-changed.json"), data)

    old = censor_validation(extra)
    assert run(primary, tmp_path / "old", old)["validation"] == first["validation"]
    changed = run(censor_validation(primary), tmp_path / "changed", old)
    for directory in ("old", "changed"):
        other = read(tmp_path / directory / "manifest.json")
        for key in ("training", "runs", "artifacts_sha256"):
            assert manifest[key] == other[key]
    assert changed["validation"]["constant"]["ranking"]["undefined_cases"] == 3
    assert all(v is None for row in changed["validation"]["aggregate"].values() for v in row.values())


def test_primary_only_flat_validation_keeps_probability_scores(primary, tmp_path):
    data = dataset.load_dataset(primary)
    for case in data["cases"][3:]:
        for candidate in case["candidates"]:
            for row in candidate["outcomes"]:
                row.update(winner=0, reward=0, time_limit=False)
    source = resave(tmp_path / "flat.json", data)
    validation = run(source, tmp_path / "out")["validation"]
    assert validation["constant"]["ranking"]["flat_cases"] == 3
    for summary in validation["aggregate"].values():
        for key, result in summary.items():
            assert (result is None) == key.startswith("macro_")


@pytest.mark.parametrize("change", ["id", "composition", "root", "native", "runtime",
                                    "implementation", "vocabulary", "validation", "test"])
def test_reject_cross_source_conflicts(primary, extra, tmp_path, monkeypatch, change):
    first, old = map(dataset.load_dataset, (primary, extra))
    held_out = old["cases"][-1]
    # Isolate cross-source guards for identities the loader also checks independently.
    if change in ("id", "composition", "root", "implementation", "vocabulary"):
        if change in ("id", "composition"):
            field = "id" if change == "id" else "champions"
            assert old["pool"]["rosters"][-1]["split"] == "test"
            old["pool"]["rosters"][-1][field] = first["pool"]["rosters"][-1][field]
        elif change == "root":
            root = first["cases"][-1]["admission_root"]
            old["seed_mapping"][str(root)] = old["seed_mapping"].pop(str(held_out["admission_root"]))
            held_out["admission_root"] = root
        elif change == "implementation":
            old["provenance"]["implementation"]["engine_implementation"] = {}
        else:
            old["pool"]["champions"].reverse()
        monkeypatch.setattr(dataset, "load_dataset", {primary: first, extra: old}.__getitem__)
    else:
        if change == "native":
            old["seed_mapping"][str(held_out["admission_root"])] = first["seed_mapping"][
                str(first["cases"][-1]["reference_roots"][0])]
        elif change == "runtime":
            runtime = {"data": {"source": "different"}}
            key = dataset.state_hash(runtime)
            old["provenance"]["runtimes"] = {key: runtime}
            for case in old["cases"]:
                case["runtime_sha256"] = key
        else:
            held_out["spec"]["split"] = "train" if change == "validation" else "test"
        extra = resave(tmp_path / "invalid.json", old)
    with pytest.raises(ValueError):
        run(primary, tmp_path / "output", extra)
    assert not (tmp_path / "output").exists()


@pytest.mark.parametrize("censored", [True, False])
def test_no_supervision(primary, tmp_path, censored):
    data = dataset.load_dataset(primary)
    for case in data["cases"][:3]:
        for candidate in case["candidates"]:
            for row in candidate["outcomes"]:
                row.update(winner=1, reward=1, time_limit=censored)
    source = resave(tmp_path / "invalid.json", data)
    with pytest.raises(ValueError, match="no completed" if censored else "no comparable"):
        run(source, tmp_path / "out")


def test_limits_and_existing_output(primary, extra, tmp_path, monkeypatch):
    for seeds, epochs in ((range(9), 1), ([1, 1 + 2**32], 2), ([1, 2], 101)):
        with pytest.raises(ValueError):
            runner.run_experiment(primary, tmp_path / "out", seeds=list(seeds), epochs=epochs)
    for name, limit in (("MAX_TRAIN_CASES", 5), ("MAX_TRAIN_RECEIPTS", 53)):
        with monkeypatch.context() as patch:
            patch.setattr(runner, name, limit)
            with pytest.raises(ValueError, match="budget"):
                run(primary, tmp_path / "out", extra)
    with pytest.raises(FileExistsError):
        run(primary, primary)
    assert not (primary / "manifest.json").exists()


def test_nonfinite_optimizer_state_aborts_freeze(primary, tmp_path, monkeypatch):
    def corrupt(optimizer):
        param = optimizer.param_groups[0]["params"][0]
        optimizer.state[param]["step"] = torch.tensor(float("nan"))

    monkeypatch.setattr(torch.optim.Adam, "step", corrupt)
    with pytest.raises(FloatingPointError):
        run(primary, tmp_path / "out")
    assert not (tmp_path / "out/manifest.json").exists()
    assert not (tmp_path / "out/report.json").exists()


def test_nonfinite_validation_logit_aborts_freeze(primary, tmp_path, monkeypatch):
    model = experiment.ev.CombatEvaluator
    forward = model.forward

    def corrupt(self, boards):
        logits = forward(self, boards)
        if not self.training:
            logits[0, 0] = -torch.inf
        return logits

    monkeypatch.setattr(model, "forward", corrupt)
    with pytest.raises(FloatingPointError):
        run(primary, tmp_path / "out")
    assert not (tmp_path / "out/manifest.json").exists()
    assert not (tmp_path / "out/report.json").exists()


def test_frozen_prediction_tamper(primary, tmp_path, monkeypatch):
    write = runner.ablation._write

    def corrupt(path, value):
        write(path, value)
        if path.name == "manifest.json":
            (path.parent / value["runs"][0]["predictions"]).write_text("{}")

    monkeypatch.setattr(runner.ablation, "_write", corrupt)
    with pytest.raises(ValueError, match="frozen predictions"):
        run(primary, tmp_path / "out")
    assert not (tmp_path / "out/report.json").exists()
