"""Synthetic development panels. No native combat or quality claims."""
from copy import deepcopy
from dataclasses import asdict
import json
import math
import sys
from types import SimpleNamespace

import pytest
import torch

from tft_ai import combat_evaluator as ev, evaluator_experiment as experiment
from tft_ai.runtime import file_hash


def receipt(root, winner, censored=False):
    return {"seed": root, "native_seed": root + 100, "winner": winner,
            "reward": {1: 1, 0: 0, 2: -1}[winner], "time_limit": censored}


def case(split, index, own, opponent, roots, winners):
    def units(names, row):
        return tuple(ev.Unit("set19:" + c, 1, x, row) for x, c in enumerate(names))

    candidates = []
    for i, winner in enumerate(winners):
        board = ev.Board(units(own, i), units(opponent, 6))
        candidates.append({"layout_hash": f"layout-{i}", "board": asdict(board),
                           "outcomes": [receipt(r, winner) for r in roots]})
    return {"spec": {"split": split, "id": f"{split}-{index}", "own_roster": own,
                     "opponent_roster": opponent}, "reference_roots": roots,
            "candidates": candidates}


@pytest.fixture
def data():
    rosters = [{"id": names, "split": split, "champions": ["set19:" + n for n in names]}
               for split, teams in (("train", ("abc", "def")), ("validation", ("abd", "cef")),
                                    ("test", ("ace", "bdf"))) for names in teams]
    train = case("train", 0, "abc", "def", [1, 2], [1, 2])
    train["candidates"][1]["outcomes"][1]["time_limit"] = True
    val = case("validation", 0, "abd", "cef", [3, 4], [2, 0, 1])
    val["candidates"][0]["outcomes"][0]["time_limit"] = True
    return {"schema": "tft.ai.combat_dataset.v1", "provenance": {"source": "synthetic"},
            "seed_mapping": {str(r): 100 + r for r in range(1, 12)},
            "pool": {"rosters": rosters, "champions": ["set19:" + c for c in "fedcba"]},
            "cases": [train, val]}


def run(data, out, seed=21, epochs=2):
    return experiment.run_experiment(data, out, seed=seed, epochs=epochs)


def test_training_and_paired_comparison(data, tmp_path, monkeypatch):
    out = tmp_path / "run"
    original = deepcopy(data)
    observed = []
    ranking = ev.ranking_metrics
    label = ev.outcome_label

    def check_label(row):
        if row["seed"] in (3, 4):
            assert (out / "predictions.json").is_file()
        return label(row)

    def check_frozen(*args, **kwargs):
        assert (out / "model.pt").is_file() and (out / "predictions.json").is_file()
        observed.append(kwargs["used_seeds"])
        return ranking(*args, **kwargs)

    monkeypatch.setattr(ev, "outcome_label", check_label)
    monkeypatch.setattr(ev, "ranking_metrics", check_frozen)
    report = run(data, out)
    assert report == json.loads((out / "report.json").read_text())
    assert data == original and not report["ready_for_search"]
    assert observed == [{r: r + 100 for r in range(1, 12) if r not in (3, 4)}] * 2
    for name, digest in report["artifacts_sha256"].items():
        assert file_hash(out / name) == digest
    train = report["training"]
    assert train["completed"] == 3 and train["censored"] == 1
    assert train["counts"] == {"win": 2, "draw": 0, "loss": 1}
    assert train["constant"] == [3 / 6, 1 / 6, 2 / 6]
    assert len(train["epoch_cross_entropy"]) == 2
    assert all(math.isfinite(x) for x in train["epoch_cross_entropy"])

    checkpoint = torch.load(out / "model.pt", map_location="cpu", weights_only=True)
    assert checkpoint["champions"] == data["pool"]["champions"]
    assert checkpoint["classes"] == ev.CLASSES
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(21)
        model = ev.CombatEvaluator(checkpoint["champions"])
    assert not torch.equal(model.embedding.weight, checkpoint["state_dict"]["embedding.weight"])
    model.load_state_dict(checkpoint["state_dict"])
    assert all(torch.isfinite(p).all() for p in model.parameters())
    boards = [experiment._board(c["board"]) for c in data["cases"][1]["candidates"]]
    predictions = json.loads((out / "predictions.json").read_text())
    assert model(boards).softmax(-1).tolist() == predictions["model"]["validation-0"]

    validation = report["validation"]
    for method in ("constant", "model"):
        scores = validation[method]["probability"]
        assert scores["completed"] == 5 and scores["censored"] == 1
        assert math.isfinite(scores["log_loss"]) and math.isfinite(scores["brier"])
    ranking_case = validation["cases"][0]["constant"]["ranking"]
    assert ranking_case["completed_roots"] == ranking_case["excluded_roots"] == 1
    assert ranking_case["prediction_ties"] == ranking_case["comparable_pairs"] == 3
    assert ranking_case["top1_regret"] == 1 and ranking_case["shortlist_regret"] == .5
    assert validation["constant"]["ranking"]["macro_roster"]["pairwise_accuracy"] == .5
    with pytest.raises(FileExistsError):
        run(data, out)
    assert report == json.loads((out / "report.json").read_text())


def test_repeatable_minibatches_and_validation_labels_cannot_affect_fit(data, tmp_path, monkeypatch):
    monkeypatch.setattr(experiment, "BATCH_SIZE", 2)
    state = torch.get_rng_state()
    first = run(data, tmp_path / "first")
    assert first["training"]["optimizer_steps"] == 4
    assert torch.equal(state, torch.get_rng_state())
    assert first == run(data, tmp_path / "repeat")
    data["provenance"]["source"] = "different"
    for c in data["cases"][1]["candidates"]:
        c["outcomes"] = [receipt(3, 1), receipt(4, 1)]
    changed = run(data, tmp_path / "changed")
    assert changed["training"] == first["training"]
    for name in ("model.pt", "predictions.json"):
        assert changed["artifacts_sha256"][name] == first["artifacts_sha256"][name]
    assert changed["artifacts_sha256"]["dataset.json"] != first["artifacts_sha256"]["dataset.json"]
    assert changed["validation"] != first["validation"]
    seeded = run(data, tmp_path / "seeded", seed=22)
    assert seeded["artifacts_sha256"]["model.pt"] != changed["artifacts_sha256"]["model.pt"]


def test_censored_train_winner_never_changes_weights_or_prior(data, tmp_path):
    first = run(data, tmp_path / "first")
    data["cases"][0]["candidates"][1]["outcomes"][1] = receipt(2, 1, True)
    second = run(data, tmp_path / "second")
    assert first["training"] == second["training"]
    assert first["artifacts_sha256"]["model.pt"] == second["artifacts_sha256"]["model.pt"]


def test_reports_negative_result(data, tmp_path, monkeypatch):
    forward = ev.CombatEvaluator.forward
    monkeypatch.setattr(ev.CombatEvaluator, "forward", lambda self, boards: forward(self, boards) * 0)
    data["cases"][1] = case("validation", 0, "abd", "cef", [3, 4], [1, 1])
    result = run(data, tmp_path / "run")
    assert result["worse_than_constant"] == ["brier", "log_loss"]
    assert not result["ready_for_search"]


def test_roster_weighting_excludes_flat_and_undefined_cases(data, tmp_path):
    data["cases"].extend([
        case("validation", 1, "abd", "cef", [5], [2, 1]),
        case("validation", 2, "cef", "abd", [6], [1, 2]),
        case("validation", 3, "cef", "abd", [7], [1, 1]),
        case("validation", 4, "abd", "cef", [8], [1, 2]),
    ])
    data["cases"][-1]["candidates"][0]["outcomes"][0]["time_limit"] = True
    scores = run(data, tmp_path / "run")["validation"]
    summary = scores["constant"]["ranking"]
    assert summary["comparable_cases"] == 3 and summary["comparable_rosters"] == 2
    assert summary["flat_cases"] == summary["undefined_cases"] == 1
    assert summary["macro_case"]["top1_regret"] == pytest.approx(2 / 3)
    assert summary["macro_roster"]["top1_regret"] == .5
    assert scores["cases"][-2]["model"]["ranking"]["top1_regret"] == 0
    assert scores["cases"][-1]["model"]["ranking"]["top1_regret"] is None


@pytest.mark.parametrize("timeout", [True, False])
def test_no_comparable_panels(data, tmp_path, timeout):
    for c in data["cases"][1]["candidates"]:
        c["outcomes"] = [receipt(3, 1, timeout), receipt(4, 1, timeout)]
    result = run(data, tmp_path / "run")
    assert not result["ready_for_search"]
    for method in ("model", "constant"):
        scores = result["validation"][method]
        assert (scores["probability"]["brier"] is None) == timeout
        rank = scores["ranking"]
        assert rank["undefined_cases" if timeout else "flat_cases"] == 1
        assert rank["undefined_rosters" if timeout else "flat_rosters"] == 1
        assert rank["comparable_pairs"] == rank["comparable_rosters"] == 0
        assert set(rank["macro_case"].values()) == set(rank["macro_roster"].values()) == {None}


@pytest.mark.parametrize("change", [
    lambda d, t, v: d.update(schema="unknown"),
    lambda d, t, v: d.update(dataset_sha256="changed"),
    lambda d, t, v: d["cases"].clear(),
    lambda d, t, v: d["cases"].pop(),
    lambda d, t, v: v["spec"].update(split="test"),
    lambda d, t, v: d["cases"].append(case("validation", 2, "ace", "bdf", [5], [1, 2])),
    lambda d, t, v: v["spec"].update(own_roster="cef"),
    lambda d, t, v: v["spec"].update(id=t["spec"]["id"]),
    lambda d, t, v: d["pool"]["champions"].pop(),
    lambda d, t, v: d["seed_mapping"].update({"5": 101}),
    lambda d, t, v: d["seed_mapping"].update({"01": 101}),
    lambda d, t, v: v.update(reference_roots=[1, 4]),
    lambda d, t, v: t.update(admission_root=3),
    lambda d, t, v: t.update(reference_roots=[1, 1]),
    lambda d, t, v: v["candidates"].clear(),
    lambda d, t, v: v["candidates"][1].update(board=v["candidates"][0]["board"]),
    lambda d, t, v: v["candidates"][1].update(layout_hash="layout-0"),
    lambda d, t, v: t["candidates"][1]["board"].update(schema="other"),
    lambda d, t, v: t["candidates"][1]["board"].update(seed=23),
    lambda d, t, v: t["candidates"][1]["outcomes"][1].update(reward=True),
    lambda d, t, v: t["candidates"][0]["outcomes"][1].update(native_seed=101, seed=1),
    lambda d, t, v: t["candidates"][0]["outcomes"].pop(),
    lambda d, t, v: v["candidates"][0]["outcomes"][0].update(native_seed=999),
    lambda d, t, v: v["candidates"][0]["outcomes"].pop(),
])
def test_reject_incompatible_panels(data, tmp_path, change):
    change(data, *data["cases"])
    with pytest.raises(ValueError):
        run(data, tmp_path / "run")
    assert not (tmp_path / "run" / "report.json").exists()


def test_no_train_completions(data, tmp_path):
    for c in data["cases"][0]["candidates"]:
        for row in c["outcomes"]:
            row["time_limit"] = True
    with pytest.raises(ValueError, match="no completed"):
        run(data, tmp_path / "run")


@pytest.mark.parametrize(("seed", "epochs"), [(-1, 1), (2**64, 1), (True, 1), (1, 0), (1, 101)])
def test_invalid_budget(seed, epochs, data, tmp_path):
    with pytest.raises(ValueError):
        run(data, tmp_path / "run", seed, epochs)


def test_reject_nonfinite_update(data, tmp_path, monkeypatch):
    def corrupt(optimizer):
        with torch.no_grad():
            optimizer.param_groups[0]["params"][0].fill_(float("nan"))

    monkeypatch.setattr(torch.optim.Adam, "step", corrupt)
    with pytest.raises(FloatingPointError):
        run(data, tmp_path / "run")
    assert not (tmp_path / "run" / "model.pt").exists()


def test_cli_uses_validated_loader(data, tmp_path, monkeypatch, capsys):
    dataset = tmp_path / "input"
    out = tmp_path / "output"
    calls = []
    data["plan_sha256"] = "fixture-plan"
    data["dataset_sha256"] = experiment.state_hash(data)

    def load(path):
        calls.append(path)
        return json.loads(json.dumps(data))

    monkeypatch.setattr(experiment, "verify_installed", lambda: calls.append("verified"))
    monkeypatch.setitem(sys.modules, "tft_ai.combat_dataset", SimpleNamespace(load_dataset=load))
    experiment.main(["--dataset", str(dataset), "--out", str(out), "--seed", "21", "--epochs", "1"])
    assert calls == ["verified", dataset]
    report = json.loads((out / "report.json").read_text())
    assert report["dataset_sha256"] == data["dataset_sha256"]
    assert report["plan_sha256"] == data["plan_sha256"]
    assert json.loads(capsys.readouterr().out)["model"] == report["validation"]["model"]
