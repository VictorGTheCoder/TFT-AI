"""Source-only CPU fits on the existing collector harness and synthetic receipts."""
import json
import math
from pathlib import Path
from statistics import fmean, stdev

import pytest
import torch

from test_combat_dataset import pool, task
from test_ranking_experiment import collect, read, resave, save_pool
from test_ranking_objectives import case
from tft_ai import combat_dataset as dataset, combat_evaluator as ev, formation_pool
from tft_ai import dual_head_experiment as runner
from tft_ai.ranking_objectives import objective_loss, prepare_panel
from tft_ai.runtime import file_hash

ARMS = ("prediction", "coupled", "separate")
CHAMPIONS = ["set19:" + c for c in "abcdef"]


def test_shared_encoder_original_logits_and_exact_gradient_isolation():
    panel = prepare_panel(case("WW", "LL", "DD"))
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(21)
        baseline = ev.CombatEvaluator(CHAMPIONS)
        torch.default_generator.manual_seed(21)
        model = runner.DualHeadEvaluator(CHAMPIONS)
    logits, scores = model(panel.boards)
    assert logits.shape == (3, 3) and scores.shape == (3,)
    assert torch.equal(logits, baseline(panel.boards))
    assert model(panel.boards[:1])[1].shape == (1,)
    with pytest.raises(ValueError, match="empty"):
        model([])

    total, prediction, ranking = runner._loss(logits, scores, [panel], "separate")
    assert torch.equal(total, prediction + ranking)
    for loss, active, unused in ((prediction, model.probability_head, model.rank_head),
                                 (ranking, model.rank_head, model.probability_head)):
        model.zero_grad(set_to_none=True)
        loss.backward(retain_graph=True)
        assert all(p.grad is None for p in unused.parameters())
        assert all(p.grad.abs().sum() > 0 for p in active.parameters())
        assert model.embedding.weight.grad.abs().sum() > 0
    for arm, original in (("prediction", "prediction"), ("coupled", "combined")):
        selected = runner._loss(logits, scores, [panel], arm)[0]
        assert torch.equal(selected, objective_loss(logits, [panel], original)[0])
        model.zero_grad(set_to_none=True)
        selected.backward(retain_graph=True)
        assert model.rank_head.weight.grad is None
        assert model.probability_head.weight.grad.abs().sum() > 0


def test_pairs_average_within_then_across_panels_and_omit_unpaired_evidence():
    panels = [prepare_panel(case("LL", "WW")), prepare_panel(case("WW", "L-")),
              prepare_panel(case("WW-", "DDL", "DDW")), prepare_panel(case("DD", "DD"))]
    assert [p.pairs for p in panels] == [((1, 0),), (), ((0, 1), (0, 2)), ()]
    logits = torch.zeros(9, 3, requires_grad=True)
    scores = torch.tensor([4., 3., 10., -10., 3., 1., 0., -5., 8.], requires_grad=True)
    total, categorical, direct = runner._loss(logits, scores, panels, "separate")
    assert categorical.item() == pytest.approx(math.log(3))
    expected = (math.log1p(math.exp(1)) +
                (math.log1p(math.exp(-2)) + math.log1p(math.exp(-3))) / 2) / 2
    assert direct.item() == pytest.approx(expected)
    total.backward()
    assert scores.grad.sign().tolist() == [1, -1, 0, 0, -1, 1, 1, 0, 0]
    assert logits.grad[2:4].abs().sum() > 0

    for patterns in (("LL", "LL"), ("--", "--")):
        panel = prepare_panel(case(*patterns))
        x, y = torch.zeros(2, 3, requires_grad=True), torch.ones(2, requires_grad=True)
        loss, _, rank = runner._loss(x, y, [panel], "separate")
        loss.backward()
        assert rank.item() == 0 and torch.equal(y.grad, torch.zeros_like(y))
        assert bool(x.grad.any()) == (patterns[0] == "LL")


def test_invalid_shapes_values_and_objective():
    panels = [prepare_panel(case("WW", "LL"))]
    logits = torch.zeros(2, 3)
    for scores in (None, [1., 2.], torch.ones(2, 1), torch.ones(3), torch.arange(2)):
        with pytest.raises(ValueError):
            runner._loss(logits, scores, panels, "separate")
    with pytest.raises(ValueError):
        runner._loss(logits[:, :2], torch.ones(2), panels, "separate")
    limit = torch.finfo(torch.float32).max
    with pytest.raises(FloatingPointError):
        runner._loss(logits, torch.tensor([limit, -limit]), panels, "separate")
    with pytest.raises(ValueError, match="objective"):
        runner._loss(logits, torch.ones(2), panels, "combined")
    for value in (math.nan, math.inf, -math.inf):
        for arm in ARMS:
            with pytest.raises(FloatingPointError):
                runner._loss(logits, torch.tensor([1., value]), panels, arm)
            with pytest.raises(FloatingPointError):
                runner._loss(torch.full_like(logits, value), torch.ones(2), panels, arm)
        with pytest.raises(ValueError):
            runner._ordinal_rows([1., value])
    for invalid in ([1.], [True, 1.], ["1", 1.]):
        with pytest.raises(ValueError):
            runner._ordinal_rows(invalid)


@pytest.fixture
def primary(pool, task, tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "verify_installed", lambda: None)
    return collect(pool, tmp_path / "run", 42)


def test_ordering_is_independent_of_probabilities_and_preserves_ties(primary):
    _, _, validation, _ = runner.ranking._load_sources(primary, [])
    probs = {k: [[.8, .1, .1]] * len(v) for k, v in validation.boards.items()}
    # Candidate zero loses on the informative fixture panel. The other two win.
    def score(values):
        return runner._score(validation, probs, dict.fromkeys(probs, values))

    wrong = score([1e300, -1e300, -1e300])
    right = score([-2., math.nextafter(-2., 0.), math.nextafter(-2., 0.)])
    tied = score([7., 7., 7.])
    assert wrong["probability"] == right["probability"] == tied["probability"]
    assert wrong["ranking"]["macro_case"]["pairwise_accuracy"] == 0
    assert right["ranking"]["macro_case"]["pairwise_accuracy"] == 1
    assert tied["ranking"]["macro_case"]["pairwise_accuracy"] == .5
    assert tied["ranking"]["prediction_ties"] == 2
    with pytest.raises(ValueError):
        score([0., 1.])


def test_cli_freezes_contract_replays_checkpoints_and_preserves_sources(primary, tmp_path,
                                                                        monkeypatch, capsys):
    other = formation_pool.make_pool(195, 36, 9, 9, exclude_pools=[save_pool(primary)])
    extra = collect(other, tmp_path / "extra", 43)
    third = formation_pool.make_pool(196, 36, 9, 9, exclude_pools=[save_pool(primary), save_pool(extra)])
    last = collect(third, tmp_path / "last", 44) / "dataset.json"
    sources = [dataset.load_dataset(p) for p in (primary, extra, last)]
    original = {p: file_hash(p) for p in tmp_path.rglob("*.json")}
    out = tmp_path / "out"
    compare = ev.ranking_metrics
    verified = []

    def check_freeze(*args, used_seeds, reference_seeds, **kwargs):
        assert used_seeds | reference_seeds == {
            int(k): v for d in sources for k, v in d["seed_mapping"].items()}
        if not verified:
            frozen = read(out / "manifest.json")
            assert len(frozen["artifacts_sha256"]) == 18
            for name, digest in frozen["artifacts_sha256"].items():
                assert file_hash(out / name) == digest
            verified.append(file_hash(out / "manifest.json"))
        return compare(*args, used_seeds=used_seeds, reference_seeds=reference_seeds, **kwargs)

    monkeypatch.setattr(ev, "ranking_metrics", check_freeze)
    runner.main(["--dataset", str(primary), "--extra-train-dataset", str(extra),
                 "--extra-train-dataset", str(last), "--out", str(out),
                 "--seeds", "21", "22", "23", "--epochs", "2"])
    manifest, report = read(out / "manifest.json"), read(out / "report.json")
    assert verified == [report["manifest_sha256"]] == [file_hash(out / "manifest.json")]
    assert manifest["schema"] == "tft.ai.dual_head_experiment.freeze.v1"
    assert report["ready_for_search"] is False and report["model_count"] == 9
    assert report["dataset_sha256"] == sources[0]["dataset_sha256"]
    assert manifest["config"]["direct_scale"] == 1.
    assert manifest["config"]["objectives"] == list(ARMS)
    assert manifest["config"]["panels_per_batch"] == 8
    assert manifest["training"]["optimizer_steps_per_model"] == 4
    assert manifest["training"]["cases"] == 9 and manifest["training"]["paired_cases"] == 3
    assert manifest["active_parameters"] == {"prediction": 1803, "coupled": 1803, "separate": 1835}
    for module in (ev, runner, runner.ranking):
        path = Path(module.__file__)
        assert manifest["implementation"]["files_sha256"][path.name] == file_hash(path)
    for source, data in zip(manifest["sources"], sources, strict=True):
        assert source["seed_mapping_sha256"] == dataset.state_hash(data["seed_mapping"])
        for key in ("dataset_sha256", "plan_sha256", "pool"):
            assert source[key] == data[key]
    validation = report["validation"]
    assert json.loads(capsys.readouterr().out)["aggregate"] == validation["aggregate"]
    ranking = validation["constant"]["ranking"]
    assert ranking["comparable_cases"] == ranking["flat_cases"] == ranking["undefined_cases"] == 1
    for arm in ARMS:
        runs = [r for r in validation["runs"] if r["objective"] == arm]
        assert [r["seed"] for r in runs] == [21, 22, 23]
        assert len(validation["aggregate"][arm]) == 8
        for metric, result in validation["aggregate"][arm].items():
            values = [r["metrics"][metric] for r in runs]
            assert all(map(math.isfinite, values))
            assert result["mean"] == fmean(values) and result["stdev"] == stdev(values)

    boards = {c["spec"]["id"]: [dataset.board_from_dict(a["board"]) for a in c["candidates"]]
              for c in sources[0]["cases"] if c["spec"]["split"] == "validation"}
    for run in manifest["runs"]:
        arm, seed = run["objective"], run["seed"]
        assert all(math.isfinite(x) for epoch in run["epoch_step_means"] for x in epoch.values())
        saved = torch.load(out / run["checkpoint"], map_location="cpu", weights_only=True)
        assert saved["objective"] == arm and saved["seed"] == seed
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(seed)
            model = runner.DualHeadEvaluator(saved["champions"])
        state = saved["state_dict"]
        assert all(torch.isfinite(t).all() for t in state.values())
        assert not torch.equal(model.probability_head.weight, state["probability_head.weight"])
        assert torch.equal(model.rank_head.weight, state["rank_head.weight"]) == (arm != "separate")
        model.load_state_dict(state)
        model.eval().requires_grad_(False)
        predictions = read(out / run["predictions"])
        assert predictions["seed"] == seed and predictions["objective"] == arm
        assert predictions["classes"] == ["win", "draw", "loss"]
        assert predictions["model"].keys() == predictions["ranking_scores"].keys() == boards.keys()
        for key, panel in boards.items():
            logits, scores = model(panel)
            probs = logits.softmax(-1).tolist()
            assert predictions["model"][key] == probs
            expected = scores.tolist() if arm == "separate" else [w + d / 2 for w, d, _ in probs]
            assert predictions["ranking_scores"][key] == expected

    artifacts = {p: file_hash(p) for p in out.iterdir()}
    for old in (primary, out):
        with pytest.raises(FileExistsError):
            runner.run_experiment(primary, old)
    assert artifacts == {p: file_hash(p) for p in out.iterdir()}
    assert original == {p: file_hash(p) for p in original}


def test_matched_initialization_orders_steps_and_validation_invariance(primary, tmp_path, monkeypatch):
    # Exercise a separate optimizer step for each flat and fully censored panel.
    monkeypatch.setattr(runner.ranking, "BATCH_SIZE", 1)
    fit, step = runner._fit, torch.optim.Adam.step
    records, steps = [], []

    def observe(model, panels, orders, objective):
        assert torch.get_num_threads() == 1
        digest = dataset.state_hash({k: t.tolist() for k, t in model.state_dict().items()})
        records.append((objective, digest, dataset.state_hash(orders)))
        return fit(model, panels, orders, objective)

    def count(optimizer):
        steps.append(len(records))
        return step(optimizer)

    monkeypatch.setattr(runner, "_fit", observe)
    monkeypatch.setattr(torch.optim.Adam, "step", count)
    state, threads = torch.get_rng_state(), torch.get_num_threads()
    first = runner.run_experiment(primary, tmp_path / "first", seeds=(21, 22), epochs=2)
    assert torch.equal(torch.get_rng_state(), state) and torch.get_num_threads() == threads
    assert steps == [i for i in range(1, 7) for _ in range(6)]
    manifest = read(tmp_path / "first/manifest.json")
    assert manifest["training"]["optimizer_steps_per_model"] == 6
    for i, seed in enumerate((21, 22)):
        rng = torch.Generator(device="cpu").manual_seed(seed)
        orders = dataset.state_hash([torch.randperm(3, generator=rng).tolist() for _ in range(2)])
        digest = manifest["initial_weights_sha256"][str(seed)]
        assert records[3 * i:3 * i + 3] == [(arm, digest, orders) for arm in ARMS]
        assert manifest["epoch_orders_sha256"][str(seed)] == orders
    assert records[0][1] != records[3][1]

    data = dataset.load_dataset(primary)
    for panel in data["cases"]:
        if panel["spec"]["split"] == "validation":
            for candidate in panel["candidates"]:
                for row in candidate["outcomes"]:
                    row["time_limit"] = True
    changed = resave(tmp_path / "changed.json", data)
    second = runner.run_experiment(changed, tmp_path / "second", seeds=(21, 22), epochs=2)
    assert first["dataset_sha256"] != second["dataset_sha256"]
    assert second["validation"]["constant"]["ranking"]["undefined_cases"] == 3
    assert all(v is None for row in second["validation"]["aggregate"].values() for v in row.values())
    other = read(tmp_path / "second/manifest.json")
    for key in ("training", "runs", "artifacts_sha256", "initial_weights_sha256", "epoch_orders_sha256"):
        assert manifest[key] == other[key]


def test_reject_overlap_and_nonfinite_prediction(primary, tmp_path, monkeypatch):
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="reused root"):
        runner.run_experiment(primary, out, extra_train_datasets=[primary])
    assert not out.exists()
    forward = runner.DualHeadEvaluator.forward

    def corrupt(self, boards):
        logits, scores = forward(self, boards)
        if not self.training:
            scores[0] = torch.nan
        return logits, scores

    monkeypatch.setattr(runner.DualHeadEvaluator, "forward", corrupt)
    with pytest.raises(FloatingPointError):
        runner.run_experiment(primary, out, seeds=(21, 22), epochs=1)
    assert not (out / "manifest.json").exists() and not (out / "report.json").exists()


def test_changed_ranking_scores_abort_scoring(primary, tmp_path, monkeypatch):
    out = tmp_path / "out"
    write = runner.ablation._write

    def corrupt(path, value):
        write(path, value)
        if path.name == "manifest.json":
            target = out / value["runs"][2]["predictions"]
            data = read(target)
            next(iter(data["ranking_scores"].values()))[0] += 1
            target.write_text(json.dumps(data))

    monkeypatch.setattr(runner.ablation, "_write", corrupt)
    with pytest.raises(ValueError, match="frozen predictions"):
        runner.run_experiment(primary, out, seeds=(21, 22), epochs=1)
    assert not (out / "report.json").exists()
