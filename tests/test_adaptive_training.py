"""Source-only adaptive collection using the collector's synthetic native task."""
from copy import deepcopy
import json

import pytest

from test_combat_dataset import pool, task
from tft_ai import adaptive_training as adaptive, combat_dataset as ds, formation_pool
from tft_ai.ranking_objectives import prepare_panel


@pytest.fixture(scope="module", autouse=True)
def projected_traits(pool):
    # The same two fixture pools are re-admitted for every malformed artifact.
    # Share only the immutable source projections. Factories copy them on use.
    project = formation_pool._native_pilot_traits
    cache = {}

    def cached(root, ruleset, names):
        key = root, ds.state_hash(ruleset), names
        if key not in cache:
            cache[key] = project(root, ruleset, names)
        return cache[key]

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(formation_pool, "_native_pilot_traits", cached)
        yield


@pytest.fixture
def primary(pool, task, tmp_path, monkeypatch):
    evaluate = task.evaluate_layout

    def screen(self, target, roots):
        rows = evaluate(self, target, roots)
        if len(target) == 3:
            for row in rows:
                row["time_limit"] = False
        return rows

    monkeypatch.setattr(task, "evaluate_layout", screen)
    monkeypatch.setattr(adaptive, "verify_installed", lambda: None)
    monkeypatch.setattr(adaptive.stress, "FixedMatchup", task)
    path = tmp_path / "run"
    ds.run(pool, path, train_cases=6, validation_cases=3, seeds=3, seed=42, consent=True)
    return path


@pytest.fixture
def extra(primary, tmp_path):
    pool_path = tmp_path / "pool.json"
    ds._write(pool_path, ds.load_dataset(primary)["pool"])
    other = formation_pool.make_pool(195, 36, 9, 9, exclude_pools=[pool_path])
    path = tmp_path / "extra"
    ds.run(other, path, train_cases=6, validation_cases=3, seeds=3, seed=43, consent=True)
    return path / "dataset.json"


def followup(task, monkeypatch, out, *sources):
    task.fights.clear()
    task.reservations.clear()
    ledger = {}
    for path in sources:
        ledger.update(ds.load_dataset(path)["seed_mapping"])

    def evaluate(self, target, roots):
        plan = ds._read(out / "plan.json")
        assert plan.pop("plan_sha256") == ds.state_hash(plan)
        if not task.fights:
            assert plan["seed_mapping"] == ledger | {str(k): v for k, v in task.reservations.items()}
            assert all("selected_index" not in c and "outcomes" not in a
                       for c in plan["cases"] for a in c["candidates"])
        case = next(c for c in plan["cases"] if c["reference_roots"] == roots)
        index = self.combat_calls // len(roots)
        assert ds.layout_hash(target) == case["candidates"][index]["layout_hash"]
        task.fights.append((case["source_index"], case["spec"]["id"], index, roots))
        self.combat_calls += len(roots)
        # Novel wins outright, original #2 improves from loss to draw.
        # Four-unit panels remain flat. Five-unit panels time out.
        winner = {2: 0, 4: 1}.get(index, 2) if len(target) == 3 else 2
        return [dict(seed=r, native_seed=self.seed_mapping[r], winner=winner,
                     reward=ds.teacher.REWARDS[winner], time_limit=len(target) == 5)
                for r in roots]

    monkeypatch.setattr(task, "evaluate_layout", evaluate)


def test_pooled_cli_freeze_replay_and_yield(primary, extra, task, tmp_path, monkeypatch, capsys):
    out = tmp_path / "adaptive"
    originals = [ds.load_dataset(p) for p in (primary, extra)]
    followup(task, monkeypatch, out, primary, extra)
    argv = ["--dataset", str(primary), "--extra-train-dataset", str(extra),
            "--out", str(out), "--seed", str(2**64 - 1), "--allow-provisional-numeric"]
    adaptive.main(argv)
    report = json.loads(capsys.readouterr().out)
    data = adaptive.load_adaptive(out, primary, [extra])
    assert adaptive.load_adaptive(out / "dataset.json", primary, [extra]) == data
    assert ds._read(out / "dataset.json") == data
    assert report["schema"] == data["schema"] == "tft.ai.adaptive_training.v1"
    assert report["dataset_sha256"] == data["dataset_sha256"]
    assert report["actual_combats"] == data["actual_combats"] == 12 * 6 * 4
    assert data["sources"] == adaptive.ranking_experiment._load_sources(primary, [extra])[3]["sources"]
    assert originals == [ds.load_dataset(p) for p in (primary, extra)]
    ledger = data["seed_mapping"]
    assert len(ledger) == len(set(ledger.values())) == 2 * 9 * 4 + 12 * 4
    assert len({(c["source_dataset_sha256"], c["spec"]["id"]) for c in data["cases"]}) == 12
    assert len({c["spec"]["id"] for c in data["cases"]}) < 12
    assert task.fights == [(c["source_index"], c["spec"]["id"], j, c["reference_roots"])
                           for c in data["cases"] for j in range(6)]
    for c in data["cases"]:
        src = originals[c["source_index"]]
        old = next(x for x in src["cases"] if x["spec"] == c["spec"])
        assert c["spec"]["split"] == "train"
        assert c["screening_roots"] == old["reference_roots"]
        assert c["source_dataset_sha256"] == src["dataset_sha256"]
        assert c["proposal_families"] == ["authored"] + ["original_random"] * 3 + [
            "authored_swap", "independent_random"]
        assert len({x["layout_hash"] for x in c["candidates"]}) == 6
        panel = prepare_panel(c)
        assert panel.boards[:4] == prepare_panel(old).boards
        assert sum(a != b for a, b in zip(panel.boards[0].own, panel.boards[4].own)) == 2
        for candidate in c["candidates"]:
            assert [r["seed"] for r in candidate["outcomes"]] == c["reference_roots"]
        expected = {3: (2, "confirmed"), 4: (0, "authored_fallback"), 5: (None, "unscorable")}
        assert (c["selected_index"], c["selection_reason"]) == expected[c["team_size"]]
    summary = data["summary"]
    assert summary["eligible"] == summary["by_arm"]["targeted"]["panels"] == 4
    assert summary["by_arm"]["exploration"]["panels"] == 8
    assert summary["flat"] == summary["unscorable"] == 4
    assert summary["censored"] == 4 * 6 * 4
    assert summary["teachers"]["ranking_panels"] == 4
    for reason in ("confirmed", "authored_fallback", "unscorable"):
        assert summary["teachers"][reason] == 4
    with pytest.raises(FileExistsError):
        adaptive.main(argv)
    with pytest.raises(ValueError):
        adaptive.load_adaptive(out, extra, [primary])
    with pytest.raises(ValueError):
        adaptive.load_adaptive(out, primary)


def resave(data, path):
    data.pop("dataset_sha256")
    data["dataset_sha256"] = ds.state_hash(data)
    ds._write(path, data)
    return path


def test_validation_labels_cannot_change_sampling_or_streams(primary, extra, tmp_path):
    def schedule(paths):
        plan, _ = adaptive._plan(*paths, panels=6, seeds=4, seed=77)
        return [{k: v for k, v in c.items() if k != "source_dataset_sha256"} for c in plan["cases"]]

    changed = []
    for i, source in enumerate((primary, extra)):
        data = ds.load_dataset(source)
        for case in data["cases"]:
            if case["spec"]["split"] == "validation":
                for candidate in case["candidates"]:
                    for row in candidate["outcomes"]:
                        row.update(winner=0, reward=0, time_limit=False)
        data["summary"] = ds._report(data)
        changed.append(resave(data, tmp_path / f"changed-{i}"))
    before = schedule((primary, [extra]))
    assert before == schedule((changed[0], changed[1:]))
    assert [c["arm"] for c in before] == ["targeted"] * 3 + ["exploration"] * 3
    assert {c["source_index"] for c in before[:3]} == {0, 1}


def test_targeted_order_joint_threshold_and_exploration(primary, tmp_path):
    data = ds.load_dataset(primary)
    for i, case in enumerate(data["cases"][:6]):
        for j, candidate in enumerate(case["candidates"]):
            for k, row in enumerate(candidate["outcomes"]):
                # Case zero has spread one but only a single joint completion.
                win = j == 1 and k < [3, 1, 3, 2, 0, 0][i]
                row.update(winner=1 if win else 2, reward=1 if win else -1,
                           time_limit=i == 0 and j == 3 and k > 0)
    data["summary"] = ds._report(data)
    path = resave(data, tmp_path / "screen")
    plan, _ = adaptive._plan(path, (), panels=4, seeds=4, seed=11)
    rows = plan["screening"]
    assert rows[0]["spread"] == 1 and not rows[0]["eligible"]
    assert rows[1]["eligible"]
    assert [c["spec"]["id"] for c in plan["cases"][:2]] == [rows[i]["id"] for i in (2, 3)]
    for row in rows:
        row.update(eligible=False, spread=None)
    selection = adaptive._select(rows, 4, 11)
    assert all(arm == "exploration" for arm, _ in selection)
    assert len({r["team_size"] for _, r in selection}) == 3
    assert len({r["variant"] for _, r in selection}) == 2
    assert selection == adaptive._select(rows[::-1], 4, 11)


@pytest.mark.parametrize("mode", ["requested", "native", "cross_panel", "runtime", "authored"])
def test_preflight_rejects_before_fights(mode, primary, extra, task, monkeypatch, tmp_path):
    prior = ds.load_dataset(extra)["cases"][-1]  # extra validation is reserved too
    root = prior["reference_roots"][0]
    out = tmp_path / "followup"
    followup(task, monkeypatch, out, primary, extra)
    if mode in ("requested", "cross_panel"):
        generate = adaptive.seed_for

        def collide(seed, key, stream, i=0):
            if stream == "adaptive-reference" and i == 0:
                return root if mode == "requested" else 123
            return generate(seed, key, stream, i)

        monkeypatch.setattr(adaptive, "seed_for", collide)
    else:
        reset = task.reset

        def drift(self, r):
            reset(self, r)
            if mode == "native":
                self.seed_mapping[r] = root % 2**32
            elif mode == "runtime":
                self.runtime = {"data": {}}
            else:
                self.original_layout = []

        monkeypatch.setattr(task, "reset", drift)
    with pytest.raises((ValueError, RuntimeError)):
        adaptive.run(primary, out, extra_train_datasets=[extra], consent=True, seed=2)
    assert not task.fights and not (out / "plan.json").exists()


def test_teacher_needs_same_uncensored_original_in_both_phases():
    def stats(*scores):
        return [dict(completed_pairs=2, excluded_pairs=0, mean_score_delta=s) for s in scores]

    screen = stats(0, .5, 1, -.5)
    fresh = stats(0, .5, .25, 1, 1, 1)
    assert adaptive._teacher(screen, fresh) == (2, "confirmed")
    fresh[2].update(excluded_pairs=1)
    assert adaptive._teacher(screen, fresh) == (1, "confirmed")
    screen[1].update(completed_pairs=1)
    assert adaptive._teacher(screen, fresh) == (0, "authored_fallback")
    assert adaptive._teacher(screen, stats(0, 1, 0, 1, 1)) == (0, "authored_fallback")
    fresh[0].update(excluded_pairs=1)
    assert adaptive._teacher(screen, fresh) == (None, "unscorable")


def test_rehashed_forgery_and_bad_receipts(primary, task, monkeypatch, tmp_path):
    out = tmp_path / "adaptive"
    followup(task, monkeypatch, out, primary)
    data = adaptive.run(primary, out, panels=2, seed=31, consent=True)
    assert data["cases"][0]["selected_index"] == 2
    for i, mutate in enumerate([
        lambda d, c, rows: c.update(selected_index=4, selection_reason="confirmed"),
        lambda d, c, rows: c.update(selected_index=True),
        lambda d, c, rows: c["screening_vs_authored"][2].update(mean_score_delta=0),
        lambda d, c, rows: c["candidates"].reverse(),
        lambda d, c, rows: c["candidates"][5]["board"]["own"][0].__setitem__(2, 99),
        lambda d, c, rows: c["proposal_families"].pop(),
        lambda d, c, rows: c["spec"].update(split="validation"),
        lambda d, c, rows: rows.reverse(),
        lambda d, c, rows: rows.pop(),
        lambda d, c, rows: rows[0].update(winner=True, time_limit=True),
        lambda d, c, rows: rows[0].update(reward=1),
        lambda d, c, rows: rows[0].update(time_limit=0),
        lambda d, c, rows: rows[0].update(extra=1),
        lambda d, c, rows: rows[0].update(native_seed=99),
        lambda d, c, rows: d["seed_mapping"].pop(str(c["admission_root"])),
        lambda d, c, rows: d["sources"][0].update(path="different"),
        lambda d, c, rows: d.update(actual_combats=0),
        lambda d, c, rows: d["summary"]["teachers"].update(confirmed=42),
    ]):
        changed = deepcopy(data)
        case = changed["cases"][0]
        mutate(changed, case, case["candidates"][2]["outcomes"])
        path = resave(changed, tmp_path / f"bad-{i}.json")
        with pytest.raises(ValueError):
            adaptive.load_adaptive(path, primary)

    plan = ds._read(out / "plan.json")
    plan["cases"].reverse()
    (out / "plan.json").write_text(json.dumps(plan))
    with pytest.raises(ValueError, match="saved plan"):
        adaptive.load_adaptive(out, primary)
    assert adaptive.load_adaptive(out / "dataset.json", primary) == data
    (out / "dataset.json").write_text(json.dumps({**data, "actual_combats": 0}))
    with pytest.raises(ValueError, match="checksum"):
        adaptive.load_adaptive(out, primary)


def test_budget_consent_and_source_checks(primary, task, tmp_path):
    task.fights.clear()
    for i, options in enumerate([{"consent": False}, {"panels": 25}, {"seeds": 0},
                                 {"seed": 2**64}, {"seeds": 22}, {"panels": True},
                                 {"extra_train_datasets": [primary]}]):
        kwargs = {"consent": True, "seed": 5} | options
        with pytest.raises(ValueError):
            adaptive.run(primary, tmp_path / f"invalid-{i}", **kwargs)
    assert not task.fights


def test_exhausted_proposals_keep_originals_and_report_shortfall(primary, task, tmp_path, monkeypatch):
    out = tmp_path / "short"
    followup(task, monkeypatch, out, primary)
    decode = adaptive.decode_layout
    draws = []

    def duplicate(encoded, choices):
        # Every attempted new assignment decodes to authored.
        draws.append(choices)
        original = task.original
        return decode(encoded, [encoded["cells"].index([u["col"], u["row"]]) for u in original])

    admit = adaptive.stress._admit

    def capture(*args):
        instance, targets = admit(*args)
        task.original = instance.original_layout
        return instance, targets

    monkeypatch.setattr(adaptive.stress, "_admit", capture)
    monkeypatch.setattr(adaptive, "decode_layout", duplicate)
    data = adaptive.run(primary, out, panels=1, seeds=128, seed=9, consent=True)
    assert len(draws) > 64
    assert data["summary"]["candidate_shortfall"] == 2
    assert data["actual_combats"] == 4 * 128
    assert len(data["cases"][0]["candidates"]) == 4


def test_loader_rejects_coordinated_seed_change(primary, task, tmp_path, monkeypatch):
    out = tmp_path / "fresh"
    followup(task, monkeypatch, out, primary)
    data = adaptive.run(primary, out, panels=1, seed=13, consent=True)
    plan = ds._read(out / "plan.json")
    case = data["cases"][0]
    root = str(case["reference_roots"][0])
    assert 7 not in data["seed_mapping"].values()
    data["seed_mapping"][root] = plan["seed_mapping"][root] = 7
    for candidate in case["candidates"]:
        candidate["outcomes"][0]["native_seed"] = 7
    del plan["plan_sha256"]
    data["plan_sha256"] = ds.state_hash(plan)
    path = resave(data, tmp_path / "forged.json")
    with pytest.raises(ValueError, match="admission"):
        adaptive.load_adaptive(path, primary)
