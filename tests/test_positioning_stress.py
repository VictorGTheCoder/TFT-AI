"""Source-only stress confirmation using the collector's synthetic native transport."""
from copy import deepcopy
import json

import pytest

from test_combat_dataset import pool, task
from tft_ai import combat_dataset as ds
from tft_ai import positioning_stress as stress


@pytest.fixture
def data(pool, task, tmp_path, monkeypatch):
    source = tmp_path / "run"
    ds.run(pool, source, train_cases=1, validation_cases=9, candidates=3, seeds=3, consent=True)
    dataset = ds.load_dataset(source)
    task.fights.clear()
    task.reservations.clear()

    def evaluate(self, target, roots):
        plan = ds._read(tmp_path / "stress/plan.json")
        assert plan.pop("plan_sha256") == ds.state_hash(plan)
        assert all("outcomes" not in c for case in plan["cases"] for c in case["candidates"])
        expected = {str(r): n for r, n in task.reservations.items()}
        assert plan["seed_mapping"] == dataset["seed_mapping"] | expected
        index = [c["reference_roots"] for c in plan["cases"]].index(roots)
        candidate = self.combat_calls // len(roots)
        assert ds.layout_hash(target) == plan["cases"][index]["candidates"][candidate]["layout_hash"]
        task.fights.append((index, candidate, roots))
        self.combat_calls += len(roots)
        # Panel zero has a censored root, panel one goes flat, panel two loses all pairs.
        winner = 1 if index == 0 and candidate == 0 else 2
        return [dict(seed=r, native_seed=self.seed_mapping[r], winner=winner,
                     reward=ds.teacher.REWARDS[winner],
                     time_limit=candidate == 1 and (index == 2 or (index == 0 and i == 0)))
                for i, r in enumerate(roots)]

    monkeypatch.setattr(task, "evaluate_layout", evaluate)
    monkeypatch.setattr(stress, "FixedMatchup", task)
    return dataset


def _predictions(data):
    return {c["spec"]["id"]: [[1, 0, 0], [0, 0, 1], [0, 0, 1]]
            for c in data["cases"] if c["spec"]["split"] == "validation"}


def test_cli_paired_freeze_and_score(data, task, tmp_path, monkeypatch, capsys):
    source, out = tmp_path / "run", tmp_path / "stress"
    before = {p: p.read_bytes() for p in source.iterdir()}
    monkeypatch.setattr(stress, "verify_installed", lambda: None)
    argv = ["--dataset", str(source), "--out", str(out), "--seed", "91",
            "--allow-provisional-numeric"]
    stress.main(argv)
    report = ds._read(out / "report.json")
    assert json.loads(capsys.readouterr().out)["report_sha256"] == report["report_sha256"]
    plan = report["plan"]
    assert plan == ds._read(out / "plan.json")
    assert len(plan["screening"]) == 9
    assert sum(s["status"] == "flat" for s in plan["screening"]) == 3
    assert sum(s["spread"] is None for s in plan["screening"]) == 3
    assert all(s["completed_roots"] == 2 and s["spread"] == 1
               for s in plan["screening"] if s["selected"])
    assert task.fights == [(i, j, c["reference_roots"]) for i, c in enumerate(plan["cases"])
                           for j in range(3)]
    assert report["actual_combats"] == 54
    assert len(plan["seed_mapping"]) == len(set(plan["seed_mapping"].values())) == 40 + 18
    assert [c["status"] for c in report["cases"]] == ["comparable", "flat", "undefined"]
    assert [c["completed_roots"] for c in report["cases"]] == [5, 6, 0]
    assert report["summary"]["censored"] == 7

    ranking = stress.ev.ranking_metrics

    def check(*args, used_seeds, reference_seeds, **kwargs):
        assert {str(r): n for r, n in (used_seeds | reference_seeds).items()} == plan["seed_mapping"]
        return ranking(*args, used_seeds=used_seeds, reference_seeds=reference_seeds, **kwargs)

    monkeypatch.setattr(stress.ev, "ranking_metrics", check)
    scores = stress.score_frozen_predictions(data, report, _predictions(data))
    assert scores["macro_case"] == dict(pairwise_accuracy=1, top1_regret=0, shortlist_regret=0)
    assert [c["probability"]["completed"] for c in scores["cases"]] == [17, 18, 12]
    assert scores["probability_macro_case"]["brier"] == pytest.approx((0 + 2/3 + 1) / 3)
    assert scores["cases"][2]["ranking"]["pairwise_accuracy"] is None
    assert ds.load_dataset(source) == data
    assert before == {p: p.read_bytes() for p in source.iterdir()}
    with pytest.raises(FileExistsError):
        stress.main(argv)


def _screening_fixture(data, tmp_path, patterns):
    # Revalidate synthetic screening receipts through the real loader.
    sample = deepcopy(data)
    cases = sorted(sample["cases"][1:], key=lambda c: c["spec"]["id"])
    for i, case in enumerate(cases):
        for j, candidate in enumerate(case["candidates"]):
            for row, symbol in zip(candidate["outcomes"], patterns.get(i, "222"), strict=True):
                winner = int(symbol) if j == 0 and symbol != "-" else 2
                row.update(winner=winner, reward=ds.teacher.REWARDS[winner],
                           time_limit=j == 1 and symbol == "-")
    sample["summary"] = ds._report(sample)
    del sample["dataset_sha256"]
    sample["dataset_sha256"] = ds.state_hash(sample)
    path = tmp_path / "screen.json"
    ds._write(path, sample)
    return ds.load_dataset(path)


def test_threshold_ties_and_limit(data, tmp_path):
    sample = _screening_fixture(data, tmp_path, {0: "02-", 1: "02-", 2: "111", 3: "1--",
                                                4: "022", 5: "---"})
    plan = stress._plan(sample, max_panels=2, seeds=6, seed=77)
    assert plan == stress._plan(sample, max_panels=2, seeds=6, seed=77)
    rows = sorted(plan["screening"], key=lambda s: s["id"])
    assert [c["spec"]["id"] for c in plan["cases"]] == [rows[2]["id"], rows[0]["id"]]
    assert rows[0]["spread"] == rows[1]["spread"] == .25
    assert rows[1]["eligible"] and not rows[1]["selected"]
    assert rows[3]["spread"] == 1 and not rows[3]["eligible"]
    assert rows[4]["spread"] < .25 and not rows[4]["eligible"]
    assert rows[5]["status"] == "undefined" and rows[5]["spread"] is None
    assert rows[6]["status"] == "flat" and rows[6]["spread"] == 0


def test_empty_is_complete_without_resets(data, tmp_path, task):
    sample = _screening_fixture(data, tmp_path, {0: "1--"})
    out = tmp_path / "stress"
    report = stress.run(sample, out, seed=0, consent=True)
    assert report == ds._read(out / "report.json")
    assert report["status"] == "no_eligible_panels" and report["actual_combats"] == 0
    assert len(report["plan"]["screening"]) == 9
    assert not task.reservations and not task.fights
    assert all(v is None for v in stress.score_frozen_predictions(sample, report, {})["macro_case"].values())


@pytest.mark.parametrize("mode", ["train_admission", "validation_reference", "between_panels",
                                  "native_original", "native_between", "admission", "runtime", "layout"])
def test_preflight_fails_before_any_fight(mode, data, task, monkeypatch, tmp_path):
    admission = data["cases"][0]["admission_root"]
    if mode in ("train_admission", "validation_reference", "between_panels"):
        root = {"train_admission": admission, "validation_reference": data["cases"][2]["reference_roots"][0],
                "between_panels": 17}[mode]
        monkeypatch.setattr(stress, "seed_for", lambda *args: root)
    else:
        reset = task.reset

        def changed(self, root):
            reset(self, root)
            if mode == "native_original":
                self.seed_mapping[root] = data["seed_mapping"][str(admission)]
            if mode == "native_between" and str(root) not in data["seed_mapping"]:
                self.seed_mapping[root] = 42
            if mode == "admission" and str(root) in data["seed_mapping"]:
                self.seed_mapping[root] += 1
            if mode == "runtime":
                self.runtime = {"data": {}}
            if mode == "layout":
                self.original_layout = []

        monkeypatch.setattr(task, "reset", changed)
    out = tmp_path / "stress"
    with pytest.raises((ValueError, RuntimeError), match="collide|reused|admission"):
        stress.run(data, out, seed=91, seeds=1, consent=True)
    assert not task.fights and not (out / "report.json").exists()


def test_budget_consent_and_split(data, task, tmp_path):
    for overrides in ({"consent": False}, {"max_panels": stress.MAX_PANELS + 1},
                      {"seeds": 29}, {"seed": 2**64}, {"seeds": True}):
        with pytest.raises(ValueError):
            stress.run(data, tmp_path / "stress", **({"consent": True, "seed": 1} | overrides))
    data["cases"][1]["spec"]["split"] = "test"
    with pytest.raises(ValueError, match="train and validation"):
        stress.run(data, tmp_path / "stress", seed=1, consent=True)
    assert not task.fights and not task.reservations


def test_reject_bad_native_result(data, task, monkeypatch, tmp_path):
    original = task.evaluate_layout

    def changed(*args):
        rows = original(*args)
        rows[0]["time_limit"] = 1
        return rows

    monkeypatch.setattr(task, "evaluate_layout", changed)
    out = tmp_path / "stress"
    with pytest.raises(RuntimeError, match="unpaired"):
        stress.run(data, out, seed=91, consent=True)
    assert (out / "plan.json").exists() and not (out / "report.json").exists()


def test_rescoring_rejects_tampering_even_with_new_hashes(data, tmp_path):
    report = stress.run(data, tmp_path / "stress", seed=91, consent=True)
    predictions = _predictions(data)
    with pytest.raises(ValueError):
        stress.score_frozen_predictions(data, report, {})
    with pytest.raises(ValueError):
        stress.score_frozen_predictions(data, report, {k: v[:2] for k, v in predictions.items()})

    def reject(change):
        edited = deepcopy(report)
        plan = edited["plan"]
        case = edited["cases"][0]
        change(plan, case, case["candidates"][0]["outcomes"])
        del plan["plan_sha256"], edited["report_sha256"]
        plan["plan_sha256"] = ds.state_hash(plan)
        edited["report_sha256"] = ds.state_hash(edited)
        with pytest.raises(ValueError):
            stress.score_frozen_predictions(data, edited, predictions)

    reject(lambda p, c, r: p["cases"].reverse())
    reject(lambda p, c, r: p["cases"][0]["candidates"].reverse())
    reject(lambda p, c, r: p["cases"][0]["reference_roots"].reverse())
    reject(lambda p, c, r: p["seed_mapping"].update({str(r[0]["seed"]): next(iter(data["seed_mapping"].values()))}))
    reject(lambda p, c, r: c["candidates"].reverse())
    reject(lambda p, c, r: c["candidates"][0].update(board={}))
    reject(lambda p, c, r: r.reverse())
    reject(lambda p, c, r: r.pop())
    reject(lambda p, c, r: r[0].update(winner=True))
    reject(lambda p, c, r: r[0].update(extra=True))
    reject(lambda p, c, r: r[0].update(native_seed=0))
