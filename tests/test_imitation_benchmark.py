"""Exercise frozen evidence against the source-only collector transport."""
from itertools import permutations
import json
import random
import sys
from types import SimpleNamespace

import pytest

from test_combat_dataset import pool, task
from tft_ai import combat_dataset as ds, formation_pool
from tft_ai import imitation_benchmark as bench
from tft_ai.runtime import file_hash


def _novel(case):
    target = ds._layout(ds.board_from_dict(case["candidates"][0]["board"]))
    original = {c["layout_hash"] for c in case["candidates"]}
    for cells in permutations(case["cells"], len(target)):
        layout = [dict(unit, col=x, row=y) for unit, (x, y) in zip(target, cells, strict=True)]
        if ds.layout_hash(layout) not in original:
            yield layout


def _freeze(directory, validation, evidence):
    directory.mkdir()
    runs, hashes = [], {}
    proposals = {c["spec"]["id"]: _novel(c) for c in validation.cases}
    for method in bench.MODELS:
        pt, pred = method + ".pt", method + ".json"
        (directory / pt).write_bytes(method.encode())
        layouts = {cid: next(stream) for cid, stream in proposals.items()}
        if method == "authored_imitation":
            cid = validation.cases[1]["spec"]["id"]
            layouts[cid] = ds._layout(validation.boards[cid][0])
        ds._write(directory / pred, dict(method=method, seed=21, layouts=layouts,
                                         layout_hashes={k: ds.layout_hash(v) for k, v in layouts.items()}))
        hashes.update({name: file_hash(directory / name) for name in (pt, pred)})
        runs.append(dict(method=method, seed=21, checkpoint=pt, predictions=pred))
    ds._write(directory / "manifest.json", dict(schema=bench.FREEZE, **evidence, runs=runs,
                                                config=dict(seed=21, epochs=20), artifacts_sha256=hashes))
    ds._write(directory / "report.json", dict(manifest_sha256=file_hash(directory / "manifest.json"),
                                              dataset_sha256=evidence["sources"][0]["dataset_sha256"]))


@pytest.fixture
def inputs(pool, task, tmp_path, monkeypatch):
    primary, extra, models = [tmp_path / name for name in ("run", "extra", "models")]
    ds.run(pool, primary, train_cases=1, validation_cases=4, seeds=3, seed=42, consent=True)
    ds._write(tmp_path / "pool.json", pool)
    other = formation_pool.make_pool(195, 36, 9, 9, exclude_pools=[tmp_path / "pool.json"])
    ds.run(other, extra, train_cases=1, validation_cases=1, seed=43, consent=True)
    validation, ledger, evidence = bench._sources(primary, [extra], None)
    assert evidence["seed_mapping_sha256"] == ds.state_hash(ledger)
    _freeze(models, validation, evidence)
    task.fights.clear()
    task.reservations.clear()
    monkeypatch.setattr(bench.stress, "FixedMatchup", task)
    monkeypatch.setattr(bench, "verify_installed", lambda: None)
    return dict(dataset=primary, extra_train_datasets=[extra], models=models, out=tmp_path / "out",
                seed=97, cases=3, evaluation_seeds=4, consent=True)


def _rewrite(directory, manifest, report=None):
    (directory / "manifest.json").write_text(json.dumps(manifest))
    if report is None:
        report = ds._read(directory / "report.json")
        report["manifest_sha256"] = file_hash(directory / "manifest.json")
    (directory / "report.json").write_text(json.dumps(report))


@pytest.fixture
def adaptive(inputs, monkeypatch):
    primary, extras = inputs["dataset"], inputs["extra_train_datasets"]
    _, ledger, evidence = bench._sources(primary, extras, None)
    ledger.update({"17": 17, "18": 18})
    path = primary.parent / "adaptive"
    artifact = dict(schema="tft.ai.adaptive_training.v1", sources=evidence["sources"],
                    seed_mapping=ledger, dataset_sha256="a" * 64)

    def load_adaptive(requested, dataset, extra_train_datasets=()):
        assert (requested, dataset, extra_train_datasets) == (path, primary, extras)
        return artifact

    monkeypatch.setitem(sys.modules, "tft_ai.adaptive_training", SimpleNamespace(load_adaptive=load_adaptive))
    manifest = ds._read(inputs["models"] / "manifest.json")
    manifest.update(adaptive_dataset_sha256=artifact["dataset_sha256"],
                    seed_mapping_sha256=ds.state_hash(ledger))
    _rewrite(inputs["models"], manifest)
    inputs["adaptive"] = path
    return artifact


def test_frozen_cli_and_paired_scores(inputs, adaptive, task, monkeypatch, capsys):
    out = inputs["out"]
    source = ds.load_dataset(inputs["dataset"])["cases"][1:4]
    frozen = []

    def evaluate(self, target, roots):
        plan = ds._read(out / "plan.json")
        assert plan.pop("plan_sha256") == ds.state_hash(plan)
        assert [c["spec"] for c in plan["cases"]] == [c["spec"] for c in source]
        assert plan["seed_mapping"] == adaptive["seed_mapping"] | {
            str(r): n for r, n in task.reservations.items()}
        assert len(set(plan["seed_mapping"].values())) == len(adaptive["seed_mapping"]) + 12
        assert all(set(c["methods"]) == set(bench.METHODS) for c in plan["cases"])
        frozen.append(plan)
        i = [c["reference_roots"] for c in plan["cases"]].index(roots)
        case = plan["cases"][i]
        digest = ds.layout_hash(target)
        assert case["layouts"][digest] == target
        task.fights.append((i, digest, roots))
        self.combat_calls += len(roots)
        # One jointly completed root, a flat loss, then a fully censored case.
        winner = 1 if i == 0 and digest == case["methods"]["search_imitation"] else 2
        return [dict(seed=r, native_seed=self.seed_mapping[r], winner=winner,
                     reward=ds.teacher.REWARDS[winner],
                     time_limit=i == 2 or (i == 0 and digest == case["methods"]["random"] and j > 0))
                for j, r in enumerate(roots)]

    monkeypatch.setattr(task, "evaluate_layout", evaluate)
    argv = ["--dataset", str(inputs["dataset"]), "--extra-train-dataset",
            str(inputs["extra_train_datasets"][0]), "--adaptive", str(inputs["adaptive"]),
            "--models", str(inputs["models"]), "--out", str(out), "--cases", "3",
            "--seed", "97", "--allow-provisional-numeric"]
    bench.main(argv)
    report = ds._read(out / "report.json")
    digest = report.pop("report_sha256")
    assert json.loads(capsys.readouterr().out)["report_sha256"] == digest == ds.state_hash(report)
    assert report["ready_for_search"] is False
    plan = report["plan"]
    assert plan == ds._read(out / "plan.json")
    assert frozen and all(p == frozen[0] for p in frozen)
    assert plan["logical_evaluation_combats"] == 72
    assert plan["actual_selection_combats"] == 0
    assert plan["logical_selection_combats_per_case"] == {
        "authored": 0, "random": 0, "authored_imitation": 0, "search_imitation": 0,
        "native_uniform": 4, "native_random_shortlist": 4}
    assert task.fights == [(i, h, c["reference_roots"]) for i, c in enumerate(plan["cases"])
                           for h in sorted(set(c["methods"].values()))]
    assert report["actual_combats"] == plan["planned_combats"] == 4 * len(task.fights) < 72
    for case, original, result in zip(plan["cases"], source, report["cases"], strict=True):
        methods = case["methods"]
        bank = [c["layout_hash"] for c in original["candidates"]]
        assert methods["authored"] == bank[0] and methods["random"] == bank[1]
        assert methods["search_imitation"] not in bank
        assert result["outcomes"].keys() == set(methods.values())
        assert case["proposal"]["shortlists"] == {
            "native_uniform": list(range(4)),
            "native_random_shortlist": random.Random(case["proposal"]["seed"]).sample(range(4), 2)}
        for method, screen in case["screening"].items():
            depth = 1 if method == "native_uniform" else 2
            assert methods[method] == bank[screen["selected"]]
            assert sum(len(r["outcomes"]) for r in screen["receipts"]) == 4
            for row in screen["receipts"]:
                assert row["outcomes"] == original["candidates"][row["index"]]["outcomes"][:depth]
    assert plan["cases"][1]["methods"]["authored"] == plan["cases"][1]["methods"]["authored_imitation"]
    summary = report["summary"]
    assert [c["completed_roots"] for c in report["cases"]] == [1, 4, 0]
    assert summary["flat_cases"] == summary["undefined_cases"] == 1
    assert summary["macro_case_scores"]["search_imitation"] == .5
    assert summary["macro_case_scores"]["authored"] == 0
    for ref in bench.REFERENCES:
        assert summary["paired_vs"][ref]["search_imitation"] == {
            "mean_case_delta": .5, "completed_pairs": 8, "excluded_pairs": 4,
            "scored_cases": 2, "better_cases": 1, "tied_cases": 1, "worse_cases": 0}
    with pytest.raises(FileExistsError):
        bench.main(argv)


@pytest.mark.parametrize("mode", ["manifest", "dataset", "extra", "pool", "mapping", "adaptive",
                                  "checkpoint", "prediction", "inventory", "duplicate", "run_seed",
                                  "method", "seed", "case", "hash", "roster", "cell", "overlap",
                                  "order", "incomplete", "fields"])
def test_freeze_integrity_including_unscored_tail(inputs, task, mode):
    directory = inputs["models"]
    manifest = ds._read(directory / "manifest.json")
    if mode in ("manifest", "dataset"):
        report = ds._read(directory / "report.json")
        report[mode + "_sha256"] = "changed"
        _rewrite(directory, manifest, report)
    elif mode in ("checkpoint", "prediction"):
        name = manifest["runs"][0]["checkpoint" if mode == "checkpoint" else "predictions"]
        (directory / name).write_bytes(b"{}")
    else:
        if mode == "extra":
            manifest["sources"].pop()
        elif mode == "pool":
            manifest["sources"][1]["pool"]["rosters"][0]["id"] = "changed"
        elif mode == "mapping":
            manifest["seed_mapping_sha256"] = "changed"
        elif mode == "adaptive":
            manifest["adaptive_dataset_sha256"] = "changed"
        elif mode == "inventory":
            manifest["artifacts_sha256"]["unused"] = "changed"
        elif mode == "duplicate":
            manifest["runs"].append(manifest["runs"][0])
        elif mode == "run_seed":
            manifest["runs"][0]["seed"] += 1
        else:
            path = directory / manifest["runs"][1]["predictions"]
            value = ds._read(path)
            cid = ds.load_dataset(inputs["dataset"])["cases"][-1]["spec"]["id"]
            target = value["layouts"][cid]
            if mode in ("method", "seed"):
                value[mode] = None
            elif mode == "case":
                for field in ("layouts", "layout_hashes"):
                    value[field]["test"] = value[field].pop(cid)
            elif mode == "hash":
                value["layout_hashes"][cid] = "changed"
            else:
                if mode == "roster":
                    target[0]["signature"][0] = "set19:unknown"
                elif mode == "cell":
                    target[0]["row"] = 99
                elif mode == "overlap":
                    target[0].update({k: target[1][k] for k in ("col", "row")})
                elif mode == "order":
                    target.reverse()
                elif mode == "incomplete":
                    target.pop()
                else:
                    target[0]["unitId"] = 123
                value["layout_hashes"][cid] = ds.layout_hash(target)
            path.write_text(json.dumps(value))
            manifest["artifacts_sha256"][path.name] = file_hash(path)
        _rewrite(directory, manifest)
    with pytest.raises(ValueError):
        bench.run(**inputs)
    assert not task.fights


@pytest.mark.parametrize("mode", ["primary_root", "extra_root", "adaptive_root", "fresh_root",
                                  "adaptive_native", "extra_native", "fresh_native", "missing",
                                  "fixed", "runtime", "admission", "layout", "cells"])
def test_bad_reservations_and_admission_before_fights(inputs, adaptive, task, monkeypatch, mode):
    extra = ds.load_dataset(inputs["extra_train_datasets"][0])
    old = extra["cases"][-1]["admission_root"]
    if mode == "missing":
        del adaptive["seed_mapping"][str(old)]
    elif mode.endswith("_root"):
        prior = {"primary_root": ds.load_dataset(inputs["dataset"])["cases"][0]["reference_roots"][0],
                 "extra_root": old, "adaptive_root": 18, "fresh_root": 19}
        monkeypatch.setattr(bench, "seed_for", lambda *args: prior[mode])
    else:
        reset = task.reset

        def changed(self, root):
            reset(self, root)
            if mode.endswith("_native"):
                self.seed_mapping[root] = {"adaptive_native": 17, "fresh_native": 19,
                                           "extra_native": extra["seed_mapping"][str(old)]}[mode]
            elif mode == "fixed":
                self.fixed = "wrong"
            elif mode == "runtime":
                self.runtime = {}
            elif mode == "layout":
                self.original_layout = []
            elif mode == "admission":
                if str(root) in adaptive["seed_mapping"]:
                    self.seed_mapping[root] += 1
            else:
                self.mask["entries"] = self.mask["entries"][:-1]

        monkeypatch.setattr(task, "reset", changed)
    with pytest.raises((ValueError, RuntimeError), match="admission|collide|reused|missing|cells"):
        bench.run(**inputs)
    assert not task.fights


def test_deterministic_prefix_proposals_before_screening(inputs, monkeypatch, task):
    validation, ledger, evidence = bench._sources(inputs["dataset"], inputs["extra_train_datasets"], None)
    propose, screen = bench._propose, bench.decisions._screen
    seen = []

    def record(case, *args):
        seen.append(case["spec"]["id"])
        return propose(case, *args)

    def check(*args):
        assert seen == [c["spec"]["id"] for c in validation.cases[:3]]
        return screen(*args)

    monkeypatch.setattr(bench, "_propose", record)
    monkeypatch.setattr(bench.decisions, "_screen", check)
    first, _ = bench._plan(validation, evidence, ledger.copy(), inputs["models"], 3, 4, 97)
    seen.clear()
    for case in validation.cases:
        for candidate in case["candidates"]:
            candidate["outcomes"][2] = None
    second, _ = bench._plan(validation, evidence, ledger.copy(), inputs["models"], 3, 4, 97)
    assert first == second
    assert first["adaptive_dataset_sha256"] is None
    assert not task.fights


def test_request_bounds_and_no_test(inputs, task, tmp_path):
    for i, override in enumerate([{"cases": 5}, {"consent": False}, {"seed": 1 << 64},
                                  {"evaluation_seeds": 0}, {"evaluation_seeds": 128},
                                  {"extra_train_datasets": []}]):
        with pytest.raises(ValueError):
            bench.run(**(inputs | override | {"out": tmp_path / str(i)}))
    for field in ("split", "own_roster"):
        data = ds.load_dataset(inputs["dataset"])
        data["cases"][-1]["spec"][field] = "test"
        data["plan_sha256"] = ds._plan_hash(data)
        del data["dataset_sha256"]
        data["dataset_sha256"] = ds.state_hash(data)
        path = tmp_path / (field + ".json")
        ds._write(path, data)
        with pytest.raises(ValueError, match="schedule"):
            bench.run(**(inputs | {"dataset": path}))
    assert not task.fights and not task.reservations


def test_bad_receipt_does_not_publish_report(inputs, task, monkeypatch):
    def evaluate(self, target, roots):
        return [dict(seed=r, native_seed=self.seed_mapping[r] + 1, winner=1, reward=1, time_limit=False)
                for r in roots]

    monkeypatch.setattr(task, "evaluate_layout", evaluate)
    with pytest.raises(RuntimeError, match="unpaired"):
        bench.run(**inputs)
    assert (inputs["out"] / "plan.json").exists()
    assert not (inputs["out"] / "report.json").exists()


def test_default_36_cases_with_losses_and_draws(pool, task, monkeypatch, tmp_path):
    primary, models = tmp_path / "run", tmp_path / "models"
    larger = formation_pool.make_pool(196, 36, 36, 9)
    ds.run(larger, primary, train_cases=1, validation_cases=36, seed=42, consent=True)
    validation, _, evidence = bench._sources(primary, [], None)
    _freeze(models, validation, evidence)
    task.fights.clear()
    task.reservations.clear()
    monkeypatch.setattr(bench.stress, "FixedMatchup", task)
    monkeypatch.setattr(bench, "verify_installed", lambda: None)

    def evaluate(self, target, roots):
        winner = 0 if target == self.original_layout else 2
        self.combat_calls += len(roots)
        return [dict(seed=r, native_seed=self.seed_mapping[r], winner=winner,
                     reward=ds.teacher.REWARDS[winner], time_limit=False) for r in roots]

    monkeypatch.setattr(task, "evaluate_layout", evaluate)
    report = bench.run(primary, models, tmp_path / "out", seed=2**64 - 1, consent=True)
    plan = report["plan"]
    assert [c["spec"] for c in plan["cases"]] == [c["spec"] for c in validation.cases]
    assert plan["logical_evaluation_combats"] == 864
    assert 36 * 3 * 4 <= report["actual_combats"] < 864
    assert report["summary"]["completed_roots"] == 144
    delta = report["summary"]["paired_vs"]["authored"]["search_imitation"]
    assert delta["worse_cases"] == 36 and delta["mean_case_delta"] == -.5
