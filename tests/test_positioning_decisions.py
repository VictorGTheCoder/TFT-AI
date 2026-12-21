"""Source-only decision protocol tests using the collector transport harness."""
from copy import deepcopy
import json
import random

import pytest

from test_combat_dataset import pool, task
from tft_ai import combat_dataset as ds, formation_pool
from tft_ai import positioning_decisions as decisions
from tft_ai.runtime import file_hash


def _freeze(directory, boards, evidence, seeds=(21, 22, 23)):
    directory.mkdir()
    runs, hashes = [], {}
    for seed in seeds:
        for objective in ("prediction", "coupled", "separate"):
            identity = dict(objective=objective, seed=seed)
            pt, pred = f"{objective}-{seed}.pt", f"{objective}-{seed}.json"
            (directory / pt).write_bytes(b"opaque")
            # Raw score averaging, probabilities or either other arm would favor index 0.
            scores = [1000, 0, 1, 2] if seed == seeds[0] or objective != "separate" else [0, 1, 2, 3]
            ds._write(directory / pred, {
                **identity, "classes": ["win", "draw", "loss"],
                "model": {cid: [[1, 0, 0]] + [[0, 0, 1]] * 3 for cid in boards},
                "ranking_scores": {cid: scores for cid in boards}})
            hashes.update({name: file_hash(directory / name) for name in (pt, pred)})
            runs.append({**identity, "checkpoint": pt, "predictions": pred})
    ds._write(directory / "manifest.json", {
        "schema": "tft.ai.dual_head_experiment.freeze.v1", **evidence, "runs": runs,
        "config": {"seeds": seeds, "objectives": ["prediction", "coupled", "separate"]},
        "artifacts_sha256": hashes})
    ds._write(directory / "report.json", {"manifest_sha256": file_hash(directory / "manifest.json"),
                                         "dataset_sha256": evidence["sources"][0]["dataset_sha256"]})


@pytest.fixture
def inputs(pool, task, tmp_path, monkeypatch):
    primary, extra, directory = [tmp_path / k for k in ("run", "extra", "models")]
    ds.run(pool, primary, train_cases=1, validation_cases=4, seeds=3, seed=42, consent=True)
    ds._write(tmp_path / "pool.json", pool)
    other = formation_pool.make_pool(195, 36, 9, 9, exclude_pools=[tmp_path / "pool.json"])
    ds.run(other, extra, train_cases=1, validation_cases=1, seeds=2, seed=43, consent=True)
    _, _, validation, evidence = decisions.ranking_experiment._load_sources(primary, [extra])
    _freeze(directory, validation.boards, evidence)
    task.fights.clear()
    task.reservations.clear()
    monkeypatch.setattr(decisions.stress, "FixedMatchup", task)
    monkeypatch.setattr(decisions, "verify_installed", lambda: None)
    return dict(dataset=primary, extra_train_datasets=[extra], models=directory, out=tmp_path / "out",
                seed=97, cases=3, evaluation_seeds=4, consent=True)


def test_cli_all_frozen_before_fights_and_paired_accounting(inputs, task, monkeypatch, capsys):
    primary, extra = map(ds.load_dataset, [inputs["dataset"], *inputs["extra_train_datasets"]])
    source = primary["cases"][1:4]
    previous = primary["seed_mapping"] | extra["seed_mapping"]
    out = inputs["out"]
    plans = []

    def evaluate(self, target, roots):
        plan = ds._read(out / "plan.json")
        assert plan.pop("plan_sha256") == ds.state_hash(plan)
        assert [c["spec"] for c in plan["cases"]] == [c["spec"] for c in source]
        assert all(set(c["methods"]) == set(decisions.METHODS) for c in plan["cases"])
        assert plan["seed_mapping"] == previous | {str(r): v for r, v in task.reservations.items()}
        assert len(set(plan["seed_mapping"].values())) == len(previous) + 12
        plans.append(plan)
        i = [c["reference_roots"] for c in plan["cases"]].index(roots)
        case = plan["cases"][i]
        j = [c["layout_hash"] for c in case["candidates"]].index(ds.layout_hash(target))
        task.fights.append((i, j, roots))
        self.combat_calls += len(roots)
        # First case has one all-method completion, second is all losses, last fully censored.
        winner = 1 if i == 0 and j == 3 else 2
        return [dict(seed=r, native_seed=self.seed_mapping[r], winner=winner,
                     reward=ds.teacher.REWARDS[winner],
                     time_limit=i == 2 or (i == 0 and j == 1 and k > 0))
                for k, r in enumerate(roots)]

    monkeypatch.setattr(task, "evaluate_layout", evaluate)
    argv = ["--dataset", str(inputs["dataset"]), "--extra-train-dataset",
            str(inputs["extra_train_datasets"][0]), "--models", str(inputs["models"]),
            "--out", str(out), "--cases", "3", "--seed", "97", "--allow-provisional-numeric"]
    decisions.main(argv)
    report = ds._read(out / "report.json")
    digest = report.pop("report_sha256")
    assert json.loads(capsys.readouterr().out)["report_sha256"] == digest == ds.state_hash(report)
    assert report["ready_for_search"] is False
    plan = report["plan"]
    assert plan == ds._read(out / "plan.json")
    assert plans and all(p == plans[0] for p in plans)
    assert plan["logical_evaluation_combats"] == 72
    assert plan["actual_selection_combats"] == 0
    assert plan["logical_selection_combats_per_case"] == {
        "authored": 0, "random": 0, "learned_direct": 0, "native_uniform": 4,
        "native_random_shortlist": 4, "native_learned_shortlist": 4}
    assert task.fights == [(i, j, c["reference_roots"]) for i, c in enumerate(plan["cases"])
                           for j in sorted(set(c["methods"].values()))]
    assert report["actual_combats"] == plan["planned_combats"] == 4 * len(task.fights) < 72
    for case, original in zip(plan["cases"], source, strict=True):
        assert case["proposal"]["direct"] == {"authored": 0, "random": 1, "learned_direct": 3}
        assert case["proposal"]["shortlists"] == {
            "native_uniform": [0, 1, 2, 3], "native_learned_shortlist": [3, 2],
            "native_random_shortlist": random.Random(case["proposal"]["proposal_seed"]).sample(range(4), 2)}
        for method, screen in case["screening"].items():
            depth = 1 if method == "native_uniform" else 2
            assert [r["index"] for r in screen["receipts"]] == case["proposal"]["shortlists"][method]
            assert sum(len(r["outcomes"]) for r in screen["receipts"]) == 4
            for row in screen["receipts"]:
                assert row["outcomes"] == original["candidates"][row["index"]]["outcomes"][:depth]
    summary = report["summary"]
    assert [c["completed_roots"] for c in report["cases"]] == [1, 4, 0]
    assert summary["flat_cases"] == summary["undefined_cases"] == 1
    assert summary["macro_case_scores"]["learned_direct"] == .5
    assert summary["macro_case_scores"]["authored"] == 0
    paired = summary["paired_vs"]["authored"]["learned_direct"]
    assert paired["mean_case_delta"] == .5 and paired["completed_pairs"] == 8
    assert paired["scored_cases"] == 2 and paired["excluded_pairs"] == 4
    assert summary["paired_vs"]["native_uniform"]["learned_direct"] == paired
    with pytest.raises(FileExistsError):
        decisions.main(argv)


def test_midranks_and_canonical_ties():
    vectors = [[8, 8, 4, 0], [-1, -1, 1, 1]]
    assert decisions._mean_ranks(vectors) == [2.5, 2.5, 2.25, 2.75]
    proposal = decisions._propose("v", [[0] * 4, [0] * 4], 1)
    assert proposal["shortlists"]["native_learned_shortlist"] == [0, 1]
    assert proposal["direct"]["learned_direct"] == 0


def test_screen_visibility_ties_censor_and_fallback():
    candidates = [{"outcomes": [{"winner": w, "time_limit": False} for w in pair] + [None]}
                  for pair in [(2, 1), (2, 1), (1, 2), (0, 0)]]
    screen = decisions._screen(candidates, [3, 2])
    assert screen["selected"] == 2 and not screen["fallback"]
    uniform = decisions._screen(candidates, [0, 1, 2, 3])
    assert uniform["selected"] == 2
    changed = deepcopy(candidates)
    changed[0]["outcomes"] = changed[1]["outcomes"] = [None] * 3
    assert decisions._screen(changed, [3, 2]) == screen
    candidates[2]["outcomes"][1]["time_limit"] = True
    assert decisions._screen(candidates, [3, 2])["selected"] == 3
    assert decisions._screen(candidates, [0, 1, 2, 3]) == uniform
    candidates[3]["outcomes"][0]["time_limit"] = True
    fallback = decisions._screen(candidates, [3, 2])
    assert fallback["fallback"] and fallback["selected"] == 0


def test_all_proposals_precede_screening_and_ignore_unused_rows(inputs, monkeypatch):
    _, _, validation, evidence = decisions.ranking_experiment._load_sources(
        inputs["dataset"], inputs["extra_train_datasets"])
    propose, screen = decisions._propose, decisions._screen
    proposed = []

    def record(cid, *args):
        proposed.append(cid)
        return propose(cid, *args)

    def check(*args):
        assert proposed == [c["spec"]["id"] for c in validation.cases[:3]]
        return screen(*args)

    monkeypatch.setattr(decisions, "_propose", record)
    monkeypatch.setattr(decisions, "_screen", check)
    first = decisions._plan(validation, evidence, inputs["models"], 3, 4, 97)
    proposed.clear()
    for case in validation.cases:
        for candidate in case["candidates"]:
            candidate["outcomes"][2] = None
    assert decisions._plan(validation, evidence, inputs["models"], 3, 4, 97) == first


@pytest.mark.parametrize("mode", ["extra_root", "extra_native", "fresh_native", "primary_root",
                                  "runtime", "layout", "fixed"])
def test_admission_failures_before_fights(inputs, task, monkeypatch, mode):
    extra = ds.load_dataset(inputs["extra_train_datasets"][0])
    old = extra["cases"][-1]["admission_root"]
    if mode.endswith("root"):
        if mode == "primary_root":
            old = ds.load_dataset(inputs["dataset"])["cases"][0]["reference_roots"][0]
        monkeypatch.setattr(decisions, "seed_for", lambda *a: old)
    else:
        reset = task.reset

        def changed(self, root):
            reset(self, root)
            if mode == "extra_native":
                self.seed_mapping[root] = extra["seed_mapping"][str(old)]
            elif mode == "fresh_native":
                self.seed_mapping[root] = 10
            elif mode == "runtime":
                self.runtime = {}
            elif mode == "fixed":
                self.fixed = "changed"
            else:
                self.original_layout = []

        monkeypatch.setattr(task, "reset", changed)
    with pytest.raises((RuntimeError, ValueError), match="reused|collide|admission"):
        decisions.run(**inputs)
    assert not task.fights


@pytest.fixture
def model_inputs(tmp_path):
    boards = {"validation-1": range(4)}
    sources = [{"path": role, "dataset_sha256": role, "seed_mapping_sha256": role,
                "pool": {"rosters": [{"id": role}]}} for role in ("primary", "extra_train")]
    return tmp_path / "models", {"sources": sources}, boards


def test_complete_custom_seed_ensemble(model_inputs):
    directory, evidence, boards = model_inputs
    _freeze(directory, boards, evidence, seeds=[90, 91])
    scores, provenance = decisions._models(*model_inputs)
    assert len(scores) == 2 and provenance["ensemble_seeds"] == [90, 91]


@pytest.mark.parametrize("mode", ["manifest", "dataset", "extra_missing", "pool", "mapping",
                                  "checkpoint", "prediction", "missing_seed", "duplicate", "seed",
                                  "objective", "classes", "case", "shape", "nan", "bool", "probability"])
def test_model_evidence_required(model_inputs, mode):
    directory, evidence, boards = model_inputs
    _freeze(directory, boards, evidence)
    manifest = ds._read(directory / "manifest.json")
    report = ds._read(directory / "report.json")
    if mode == "manifest":
        report["manifest_sha256"] = "changed"
    elif mode == "dataset":
        report["dataset_sha256"] = "changed"
    elif mode == "extra_missing":
        evidence["sources"].pop()
    elif mode == "pool":
        manifest["sources"][1]["pool"]["rosters"][-1]["id"] = "other"
    elif mode == "mapping":
        manifest["sources"][1]["seed_mapping_sha256"] = "changed"
    elif mode in ("checkpoint", "prediction"):
        (directory / ("coupled-21.pt" if mode == "checkpoint" else "separate-22.json")).write_bytes(b"{}")
    elif mode == "missing_seed":
        run = manifest["runs"].pop()
        for field in ("checkpoint", "predictions"):
            del manifest["artifacts_sha256"][run[field]]
    elif mode == "duplicate":
        manifest["runs"].append(manifest["runs"][-1])
    else:
        path = directory / "separate-21.json"
        value = ds._read(path)
        key = next(iter(value["model"]))
        if mode in ("seed", "objective", "classes"):
            value[mode] = None
        elif mode == "case":
            value["ranking_scores"]["test"] = value["ranking_scores"].pop(key)
        elif mode == "shape":
            value["ranking_scores"][key].pop()
        elif mode == "probability":
            value["model"][key][0] = [1, 1, 1]
        else:
            value["ranking_scores"][key][0] = True if mode == "bool" else float("nan")
        path.write_text(json.dumps(value))
        manifest["artifacts_sha256"][path.name] = file_hash(path)
    (directory / "manifest.json").write_text(json.dumps(manifest))
    if mode != "manifest":
        report["manifest_sha256"] = file_hash(directory / "manifest.json")
    (directory / "report.json").write_text(json.dumps(report))
    with pytest.raises(ValueError):
        decisions._models(*model_inputs)


def test_invalid_requests_and_no_test(inputs, task):
    for override in ({"cases": 5}, {"evaluation_seeds": 65}, {"consent": False},
                     {"extra_train_datasets": []}, {"seed": 2**64}):
        with pytest.raises(ValueError):
            decisions.run(**(inputs | override))
    data = ds.load_dataset(inputs["dataset"])
    data["cases"][-1]["spec"]["split"] = "test"
    data["plan_sha256"] = ds._plan_hash(data)
    del data["dataset_sha256"]
    data["dataset_sha256"] = ds.state_hash(data)
    path = inputs["dataset"].parent / "bad.json"
    ds._write(path, data)
    with pytest.raises(ValueError, match="schedule"):
        decisions.run(**(inputs | {"dataset": path}))
    assert not task.reservations and not task.fights


def test_mismatched_fresh_receipt(inputs, task, monkeypatch):
    def evaluate(self, target, roots):
        return [dict(seed=r, native_seed=self.seed_mapping[r] + 1,
                     winner=1, reward=1, time_limit=False) for r in roots]

    monkeypatch.setattr(task, "evaluate_layout", evaluate)
    with pytest.raises(RuntimeError, match="unpaired"):
        decisions.run(**inputs)
    assert (inputs["out"] / "plan.json").exists() and not (inputs["out"] / "report.json").exists()
