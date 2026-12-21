"""Small CPU fits on synthetic development data, with the real evaluator factory."""
from copy import deepcopy
import json
import math
from statistics import fmean, stdev

import pytest
import torch

from test_combat_dataset import pool, task
from test_evaluator_experiment import case, data, receipt
from tft_ai import combat_dataset as dataset, combat_evaluator as ev
from tft_ai import evaluator_ablation as ablation, evaluator_experiment as experiment
from tft_ai.runtime import file_hash

SEEDS = (21, 22)
VARIANTS = ("sum", "roster", "relational")


def read(path):
    return json.loads(path.read_bytes())


def run(data, out, seeds=SEEDS, epochs=2):
    return ablation.run_ablation(data, out, seeds=seeds, epochs=epochs)


def test_freeze_every_fit_before_reference_scoring(data, tmp_path, monkeypatch):
    from tft_ai.evaluator_models import make_evaluator

    out = tmp_path / "output"
    original = deepcopy(data)
    label = ev.outcome_label
    observed = []

    def check_label(row):
        if row["seed"] in (3, 4) and not observed:
            manifest = read(out / "manifest.json")
            assert len(manifest["artifacts_sha256"]) == 1 + 2 * len(VARIANTS) * len(SEEDS)
            for name, digest in manifest["artifacts_sha256"].items():
                assert file_hash(out / name) == digest
            observed.append(file_hash(out / "manifest.json"))
        return label(row)

    monkeypatch.setattr(ev, "outcome_label", check_label)
    report = run(data, out)
    assert data == original
    assert report == read(out / "report.json")
    assert observed == [report["manifest_sha256"]]
    assert not report["ready_for_search"]
    manifest = read(out / "manifest.json")
    assert "evaluator_models.py" in manifest["implementation"]["files_sha256"]
    assert manifest["config"]["seeds"] == list(SEEDS)
    assert manifest["training"]["completed"] == 3
    assert manifest["training"]["censored"] == 1
    assert manifest["training"]["constant"] == [3 / 6, 1 / 6, 2 / 6]
    assert manifest["training"]["optimizer_steps_per_model"] == 2
    validation = report["validation"]
    expected = [(s, v) for s in SEEDS for v in VARIANTS]
    assert len(expected) == report["model_count"] == 6
    for rows in (manifest["runs"], validation["runs"]):
        assert [(row["seed"], row["variant"]) for row in rows] == expected
    boards = [experiment._board(c["board"]) for c in data["cases"][1]["candidates"]]
    for row in manifest["runs"]:
        variant, seed = row["variant"], row["seed"]
        assert len(row["epoch_cross_entropy"]) == 2
        assert all(map(math.isfinite, row["epoch_cross_entropy"]))
        checkpoint = torch.load(out / row["checkpoint"], map_location="cpu", weights_only=True)
        predictions = read(out / row["predictions"])
        for artifact in (checkpoint, predictions):
            assert (artifact["seed"], artifact["variant"]) == (seed, variant)
            assert tuple(artifact["classes"]) == ev.CLASSES
        assert checkpoint["champions"] == data["pool"]["champions"]
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(seed)
            model = make_evaluator(variant, checkpoint["champions"])
        count = sum(p.numel() for p in model.parameters())
        assert count == report["parameters"][variant] == manifest["parameters"][variant]
        state = checkpoint["state_dict"]
        assert all(t.device.type == "cpu" and torch.isfinite(t).all() for t in state.values())
        assert any(not torch.equal(p, state[k]) for k, p in model.named_parameters())
        model.load_state_dict(state)
        model.eval().requires_grad_(False)
        with torch.device("cpu"), torch.inference_mode():
            probs = model(boards).softmax(-1).tolist()
        assert predictions["model"] == {"validation-0": probs}
        if variant == "roster":
            assert probs == [probs[0]] * len(boards)
    with pytest.raises(FileExistsError):
        run(data, out)
    assert report == read(out / "report.json")


def test_deterministic_paired_schedule_and_label_invariance(data, tmp_path, monkeypatch):
    monkeypatch.setattr(experiment, "BATCH_SIZE", 2)
    orders = []
    fit = ablation._fit

    def record(model, examples, schedule):
        assert torch.get_num_threads() == 1
        orders.append(deepcopy(schedule))
        return fit(model, examples, schedule)

    monkeypatch.setattr(ablation, "_fit", record)
    state, threads = torch.get_rng_state(), torch.get_num_threads()
    first = run(data, tmp_path / "first")
    assert torch.equal(state, torch.get_rng_state()) and threads == torch.get_num_threads()
    manifest = read(tmp_path / "first/manifest.json")
    assert manifest["training"]["optimizer_steps_per_model"] == 4
    assert len(orders) == 6
    for i, seed in enumerate(SEEDS):
        rng = torch.Generator(device="cpu").manual_seed(seed)
        expected = [torch.randperm(3, generator=rng).tolist() for _ in range(2)]
        assert orders[i * 3:i * 3 + 3] == [expected] * 3
        assert manifest["epoch_orders_sha256"][str(seed)] == experiment.state_hash(expected)
    assert first == run(data, tmp_path / "repeat")
    reversed_run = run(data, tmp_path / "reversed", SEEDS[::-1])
    assert reversed_run["validation"]["aggregate"] == first["validation"]["aggregate"]
    artifacts = manifest["artifacts_sha256"]
    assert read(tmp_path / "reversed/manifest.json")["artifacts_sha256"] == artifacts
    for variant in VARIANTS:
        a, b = [read(tmp_path / f"first/{variant}-{s}.json")["model"] for s in SEEDS]
        assert a != b

    data["cases"][0]["candidates"][1]["outcomes"][1] = receipt(2, 1, True)
    for c in data["cases"][1]["candidates"]:
        c["outcomes"] = [receipt(3, 1), receipt(4, 1)]
    changed = run(data, tmp_path / "changed")
    assert first["validation"] != changed["validation"]
    other = read(tmp_path / "changed/manifest.json")
    assert manifest["training"] == other["training"] and manifest["runs"] == other["runs"]
    for name, digest in artifacts.items():
        assert (digest == other["artifacts_sha256"][name]) == (name != "dataset.json")


def test_sum_matches_original_runner(data, tmp_path, monkeypatch):
    monkeypatch.setattr(experiment, "BATCH_SIZE", 2)
    original = experiment.run_experiment(data, tmp_path / "original", seed=21, epochs=2)
    report = run(data, tmp_path / "comparison")
    assert report["validation"]["constant"] == original["validation"]["constant"]
    assert report["validation"]["runs"][0]["metrics"] == ablation._metrics(original["validation"]["model"])
    assert read(tmp_path / "original/predictions.json")["model"] == read(
        tmp_path / "comparison/sum-21.json")["model"]


def test_macro_metrics_and_training_seed_summary(data, tmp_path):
    data["cases"].extend([
        case("validation", 1, "abd", "cef", [5], [2, 1]),
        case("validation", 2, "cef", "abd", [6], [1, 2]),
        case("validation", 3, "cef", "abd", [7], [1, 1]),
        case("validation", 4, "abd", "cef", [8], [1, 2]),
    ])
    data["cases"][-1]["candidates"][0]["outcomes"][0]["time_limit"] = True
    scores = run(data, tmp_path / "run", (21, 22, 23))["validation"]
    assert scores["constant"]["probability"]["completed"] == 12
    ranking = scores["constant"]["ranking"]
    assert ranking["completed_roots"] == 4 and ranking["excluded_roots"] == 2
    assert ranking["comparable_cases"] == 3 and ranking["comparable_rosters"] == 2
    assert ranking["flat_cases"] == ranking["undefined_cases"] == 1
    assert set(scores["aggregate"]) == set(VARIANTS)
    for variant in VARIANTS:
        rows = [r for r in scores["runs"] if r["variant"] == variant]
        assert len(rows) == 3
        for row in rows:
            assert len(row["metrics"]) == 8 and all(map(math.isfinite, row["metrics"].values()))
            if variant == "roster":
                assert row["prediction_ties"] == ranking["comparable_pairs"]
                assert row["metrics"]["macro_case.pairwise_accuracy"] == .5
                assert row["metrics"]["macro_case.top1_regret"] == pytest.approx(2 / 3)
                assert row["metrics"]["macro_roster.top1_regret"] == .5
        for name, summary in scores["aggregate"][variant].items():
            values = [r["metrics"][name] for r in rows]
            assert summary == {"min": min(values), "max": max(values),
                               "mean": fmean(values), "stdev": stdev(values)}


@pytest.mark.parametrize("timeout", [False, True])
def test_no_comparable_cases(data, tmp_path, timeout):
    for c in data["cases"][1]["candidates"]:
        c["outcomes"] = [receipt(3, 1, timeout), receipt(4, 1, timeout)]
    scores = run(data, tmp_path / "run")["validation"]
    assert scores["constant"]["ranking"]["undefined_cases" if timeout else "flat_cases"] == 1
    for summary in scores["aggregate"].values():
        for name, value in summary.items():
            assert (value is None) == (timeout or name.startswith("macro_"))


@pytest.mark.parametrize("seeds", [[], [1], [1, 1], [1, 2**32 + 1], [1, True], [1, -1],
                                   [1, 2**64], list(range(ablation.MAX_SEEDS + 1))])
def test_bad_seeds(data, tmp_path, seeds):
    with pytest.raises(ValueError, match="seeds"):
        run(data, tmp_path / "run", seeds)


@pytest.mark.parametrize("epochs", [0, 101, True, 1.0])
def test_bad_epochs(data, tmp_path, epochs):
    with pytest.raises(ValueError, match="epochs"):
        run(data, tmp_path / "run", epochs=epochs)


@pytest.mark.parametrize("change", [
    lambda d, t, v: d.update(dataset_sha256="wrong"),
    lambda d, t, v: v["spec"].update(split="test"),
    lambda d, t, v: v["spec"].update(own_roster="cef"),
    lambda d, t, v: v.update(reference_roots=[1, 4]),
    lambda d, t, v: d["seed_mapping"].update({"4": 101}),
    lambda d, t, v: v["candidates"][0]["outcomes"][0].update(native_seed=999),
    lambda d, t, v: t.update(candidates=[{**c, "outcomes": [receipt(i, 1, True) for i in (1, 2)]}
                                          for c in t["candidates"]]),
])
def test_invalid_inputs_fail_closed(data, tmp_path, change):
    change(data, *data["cases"])
    with pytest.raises(ValueError):
        run(data, tmp_path / "run")
    assert not (tmp_path / "run/report.json").exists()


def test_nonfinite_update_stops_before_scoring(data, tmp_path, monkeypatch):
    def corrupt(optimizer):
        with torch.no_grad():
            optimizer.param_groups[0]["params"][0].fill_(float("nan"))

    monkeypatch.setattr(torch.optim.Adam, "step", corrupt)
    state, threads = torch.get_rng_state(), torch.get_num_threads()
    with pytest.raises(FloatingPointError):
        run(data, tmp_path / "run")
    assert torch.equal(state, torch.get_rng_state()) and threads == torch.get_num_threads()
    assert not (tmp_path / "run/manifest.json").exists()
    assert not (tmp_path / "run/report.json").exists()


def test_nonfinite_validation_logits_abort_freeze(data, tmp_path, monkeypatch):
    forward = ev.CombatEvaluator.forward

    def corrupt_validation(model, boards):
        logits = forward(model, boards)
        if not model.training:
            logits[0, 0] = -torch.inf  # Softmax alone would hide this.
        return logits

    monkeypatch.setattr(ev.CombatEvaluator, "forward", corrupt_validation)
    with pytest.raises(FloatingPointError):
        run(data, tmp_path / "run")
    assert not (tmp_path / "run/manifest.json").exists()
    assert not (tmp_path / "run/report.json").exists()


def test_reject_changed_predictions_after_freeze(data, tmp_path, monkeypatch):
    write = ablation._write

    def tamper(path, value):
        write(path, value)
        if path.name == "manifest.json":
            (path.parent / value["runs"][0]["predictions"]).write_text("{}")

    monkeypatch.setattr(ablation, "_write", tamper)
    with pytest.raises(ValueError, match="frozen predictions"):
        run(data, tmp_path / "run")
    assert not (tmp_path / "run/report.json").exists()


def test_cli_validated_loader_and_snapshot(pool, task, tmp_path, monkeypatch, capsys):
    source, out = tmp_path / "run", tmp_path / "comparison"
    collected = dataset.run(pool, source, train_cases=3, validation_cases=3, candidates=3,
                            seeds=2, seed=42, consent=True)
    calls = []
    load = dataset.load_dataset

    def checked_load(path):
        calls.append(path)
        return load(path)

    monkeypatch.setattr(ablation, "verify_installed", lambda: calls.append("verified"))
    monkeypatch.setattr(dataset, "load_dataset", checked_load)
    ablation.main(["--dataset", str(source), "--out", str(out), "--seeds", "21", "22", "23",
                   "--epochs", "1"])
    assert calls == ["verified", source]
    printed = json.loads(capsys.readouterr().out)
    report = read(out / "report.json")
    manifest = read(out / "manifest.json")
    assert printed["model_count"] == report["model_count"] == 9
    assert printed["aggregate"] == report["validation"]["aggregate"]
    assert printed["ready_for_search"] is False
    assert load(out / "dataset.json") == collected
    assert manifest["dataset_sha256"] == report["dataset_sha256"] == collected["dataset_sha256"]
    assert manifest["plan_sha256"] == collected["plan_sha256"]
    assert manifest["pool_sha256"] == collected["provenance"]["pool_sha256"]
