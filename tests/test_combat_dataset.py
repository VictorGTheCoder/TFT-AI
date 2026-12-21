"""Exercise real factory, proposal and projection paths with synthetic native I/O."""
from dataclasses import asdict
import json
import sys

import pytest

from tft_ai import combat_dataset as ds
from tft_ai import formation_pool
from tft_ai.positioning_task import layout


@pytest.fixture(scope="module")
def pool():
    # Reuse the same verified source snapshot across malformed input checks.
    sources = formation_pool.sources()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(formation_pool, "sources", lambda: sources)
        yield formation_pool.make_pool(194, 36, 9, 9)


def inputs(scenario):
    players = []
    for index, team in enumerate(scenario["teams"], 1):
        public = [dict(championId=u["champion"], star=u["star"], **u["position"],
                       itemIds=[], health=100, mana=0) for u in team["units"]]
        players.append(dict(playerId=f"player-{index}", publicBoard=public, privateBench=[]))
    refs = [dict(unitId=i, championId=u["championId"], x=u["x"], y=u["y"], col=i, row=0)
            for i, u in enumerate(players[0]["publicBoard"])]
    obs = dict(schemaId="tft.observation.combat.v1", schemaVersion=1, globalRulesetId="fixture",
               players=players, observerPlayerId="player-1",
               positioning=dict(schemaId="tft.observation.positioning.v1", playerId="player-1",
                                units=refs))
    actions = [[0]] + [[5, r["unitId"], 1, 0, x, y] for r in refs
                       for x in range(len(refs)) for y in range(2)]
    mask = dict(schemaVersion=2, error="None", entries=[
        dict(id=i, action=a, legal=True) for i, a in enumerate(actions)])
    return obs, mask


@pytest.fixture
def task(monkeypatch, tmp_path):
    class Task:
        reservations = {}
        fights = []
        runtime = {"data": {"source": "fake"}}

        def __init__(self, scenario, *, admission_seed, allow_provisional_numeric):
            assert allow_provisional_numeric is True
            self.fixed = ds.state_hash(scenario)
            self.obs, self.mask = inputs(scenario)
            self.original_layout = layout(self.obs)
            self.seed_mapping = {}
            self.combat_calls = 0

        def reset(self, root):
            self.seed_mapping[root] = self.reservations[root] = root % 2**32

        def policy_inputs(self):
            return self.obs, self.mask

        def evaluate_layout(self, target, roots):
            if not self.fights:
                plan = json.loads((tmp_path / "run/plan.json").read_text())
                assert plan.pop("plan_sha256") == ds.state_hash(plan)
                assert plan["seed_mapping"] == {str(k): v for k, v in self.reservations.items()}
                assert all("outcomes" not in c for case in plan["cases"] for c in case["candidates"])
            self.fights.append((ds.layout_hash(target), roots))
            self.combat_calls += len(roots)
            # Three-unit panels vary, four-unit panels lose, five-unit panels time out.
            winner = 2 if target == self.original_layout or len(target) == 4 else 1
            result = []
            for i, root in enumerate(roots):
                self.reset(root)
                timeout = len(target) == 5 or (len(target) == 3 and winner == 1 and i == 0)
                result.append(dict(seed=root, native_seed=self.seed_mapping[root], winner=winner,
                                   reward=ds.teacher.REWARDS[winner], time_limit=timeout))
            return result

    original = ds.MatchupFactory.spec

    def development_only(factory, split, index):
        assert split in ("train", "validation")
        return original(factory, split, index)

    monkeypatch.setattr(ds.MatchupFactory, "spec", development_only)
    monkeypatch.setattr(ds, "FixedMatchup", Task)
    monkeypatch.setattr(ds, "identity", lambda: {"files_sha256": {}, "engine_implementation": {"fake": True}})
    return Task


def test_cli_freezes_before_fighting_and_loads(pool, task, tmp_path, monkeypatch, capsys):
    path, out = tmp_path / "pool.json", tmp_path / "run"
    path.write_text(json.dumps(pool))
    monkeypatch.setattr(sys, "argv", ["combat_dataset", "--pool", str(path), "--out", str(out),
                                      "--train-cases", "6", "--validation-cases", "6",
                                      "--candidates", "3", "--seeds", "2", "--seed", "42",
                                      "--allow-provisional-numeric"])
    ds.main()
    printed = json.loads(capsys.readouterr().out)
    data = ds.load_dataset(out)
    assert ds.load_dataset(out / "dataset.json") == data
    assert data["schema"] == "tft.ai.combat_dataset.v1"
    assert printed["dataset_sha256"] == data["dataset_sha256"]
    assert data["pool"] == pool
    assert "combat_dataset.py" in data["provenance"]["implementation"]["files_sha256"]
    assert len(data["seed_mapping"]) == len(set(data["seed_mapping"].values())) == 36
    assert data["actual_combats"] == printed["actual_combats"] == 72
    assert len(task.fights) == 36
    for split in ds.SPLITS:
        cases = [c for c in data["cases"] if c["spec"]["split"] == split]
        assert len({c["spec"]["own_roster"] for c in cases}) == 6
        summary = data["summary"][split]
        assert len(summary["coverage"]) == 6
        assert (summary["flat"], summary["informative"], summary["unscorable"]) == (2, 2, 2)
        assert (summary["wins"], summary["losses"], summary["draws"]) == (4, 16, 0)
        assert summary["censored"] == 16 and summary["excluded_roots"] == 6
    for case in data["cases"]:
        for c in case["candidates"]:
            assert task.fights.pop(0) == (c["layout_hash"], case["reference_roots"])
            board = ds.board_from_dict(c["board"])
            assert json.loads(json.dumps(asdict(board))) == c["board"]
            assert [row["seed"] for row in c["outcomes"]] == case["reference_roots"]
    with pytest.raises(FileExistsError):
        ds.main()


@pytest.mark.parametrize("kwargs", [
    {}, {"consent": True, "train_cases": 0}, {"consent": True, "validation_cases": False},
    {"consent": True, "seed": -1}, {"consent": True, "candidates": 33},
    {"consent": True, "seeds": 0}, {"consent": True, "candidates": 32, "seeds": 32},
])
def test_bounds_before_runtime(kwargs, tmp_path):
    with pytest.raises(ValueError):
        ds.run({}, tmp_path / "run", **kwargs)
    assert not list(tmp_path.iterdir())


def test_collision_aborts_before_first_fight(pool, task, tmp_path, monkeypatch):
    reset = task.reset

    def collide(self, root):
        reset(self, root)
        if len(self.reservations) == 5:
            self.seed_mapping[root] = next(iter(self.reservations.values()))

    monkeypatch.setattr(task, "reset", collide)
    with pytest.raises(ValueError, match="collide"):
        ds.run(pool, tmp_path / "run", consent=True)
    assert task.fights == []
    rejection = json.loads((tmp_path / "run/rejection.json").read_text())
    assert rejection["actual_combats"] == 0
    assert not (tmp_path / "run/dataset.json").exists()


def test_incomplete_panel_is_not_published(pool, task, tmp_path, monkeypatch):
    monkeypatch.setattr(task, "evaluate_layout", lambda *args: [])
    with pytest.raises(RuntimeError, match="incomplete"):
        ds.run(pool, tmp_path / "run", consent=True)
    assert (tmp_path / "run/plan.json").exists()
    assert not (tmp_path / "run/dataset.json").exists()


def test_reduced_proposal_space_and_flat_draws(pool, task, tmp_path, monkeypatch):
    proposals = ds.teacher._proposals
    monkeypatch.setattr(ds.teacher, "_proposals", lambda t, n, seed: proposals(t, 2, seed))
    evaluate = task.evaluate_layout

    def draws(*args):
        return [dict(row, winner=0, reward=0) for row in evaluate(*args)]

    monkeypatch.setattr(task, "evaluate_layout", draws)
    out = tmp_path / "run"
    data = ds.run(pool, out, consent=True, candidates=3, seeds=1)
    assert ds.load_dataset(out) == data
    assert data["actual_combats"] == 12
    for summary in data["summary"].values():
        assert summary["candidate_shortfall"] == 3
        assert summary["draws"] == 3 and summary["flat"] == 1
        assert summary["censored"] == 3 and summary["unscorable"] == 2


def test_loader_rejects_tampering_even_with_recomputed_hashes(pool, task, tmp_path):
    out = tmp_path / "run"
    ds.run(pool, out, consent=True, train_cases=1, validation_cases=1, candidates=2)
    raw = (out / "dataset.json").read_text()
    path = tmp_path / "changed.json"

    def reject(mutate):
        data = json.loads(raw)
        case = data["cases"][0]
        candidate = case["candidates"][0]
        mutate(data, case, candidate)
        data["plan_sha256"] = ds._plan_hash(data)
        del data["dataset_sha256"]
        data["dataset_sha256"] = ds.state_hash(data)
        path.write_text(json.dumps(data))
        with pytest.raises(ValueError):
            ds.load_dataset(path)

    reject(lambda d, c, a: d.update(schema="unknown"))
    reject(lambda d, c, a: d["cases"].pop())
    reject(lambda d, c, a: c.update(unknown=True))
    reject(lambda d, c, a: c["spec"].update(split="test"))
    reject(lambda d, c, a: c["spec"].update(index=9999))
    reject(lambda d, c, a: d["pool"]["rosters"].append(d["pool"]["rosters"][0]))
    reject(lambda d, c, a: d["provenance"]["implementation"].update(files_sha256={}))
    reject(lambda d, c, a: c.update(candidates=d["cases"][1]["candidates"]))
    reject(lambda d, c, a: c["candidates"].__setitem__(1, a))
    reject(lambda d, c, a: a.update(layout_hash="changed"))
    reject(lambda d, c, a: a["board"].update(seed=1))
    reject(lambda d, c, a: a["board"]["own"].reverse())
    reject(lambda d, c, a: a["board"]["own"][0].__setitem__(1, True))
    reject(lambda d, c, a: a["board"]["opponent"][0].__setitem__(0, "set19:unknown"))
    reject(lambda d, c, a: a["board"]["opponent"][0].__setitem__(3, -100))
    reject(lambda d, c, a: c["reference_roots"].__setitem__(0, c["admission_root"]))
    reject(lambda d, c, a: d["seed_mapping"].pop(str(c["admission_root"])))
    reject(lambda d, c, a: d["seed_mapping"].update({"000": 77}))
    reject(lambda d, c, a: d["seed_mapping"].update({
        str(c["admission_root"]): d["seed_mapping"][str(c["reference_roots"][0])]}))
    reject(lambda d, c, a: a["outcomes"].reverse())
    reject(lambda d, c, a: a["outcomes"].pop())
    reject(lambda d, c, a: a["outcomes"][0].update(winner=True, time_limit=True))
    reject(lambda d, c, a: a["outcomes"][0].update(native_seed=0))
    reject(lambda d, c, a: d.update(actual_combats=True))
    reject(lambda d, c, a: d["summary"]["train"].update(flat=100))

    changed = json.loads(raw)
    changed["actual_combats"] += 1
    path.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="checksum"):
        ds.load_dataset(path)
    plan = json.loads((out / "plan.json").read_text())
    plan["cases"].reverse()
    (out / "plan.json").write_text(json.dumps(plan))
    with pytest.raises(ValueError, match="saved plan"):
        ds.load_dataset(out)


def test_bad_artifact_bytes(tmp_path, monkeypatch):
    monkeypatch.setattr(ds, "MAX_BYTES", 128)
    path = tmp_path / "bad"
    for raw in (b" " * 129, b'{"schema":1,"schema":2}', b"\x80\x04", b"[]", b"{}"):
        path.write_bytes(raw)
        with pytest.raises(ValueError):
            ds.load_dataset(path)


def test_validation_cycle_is_deterministic_and_exhausts_rosters_first(pool, task):
    factory = ds.MatchupFactory(pool)
    config = ds._config(1, 18, 2, 1, 1234)
    cases = list(ds._schedule(factory, config))
    assert cases == list(ds._schedule(factory, config))
    first = {c["spec"]["own_roster"]: c["spec"]["variant"] for c in cases[1:10]}
    second = {c["spec"]["own_roster"]: c["spec"]["variant"] for c in cases[10:]}
    assert len(first) == len(second) == 9
    assert all(first[key] != second[key] for key in first)
    with pytest.raises(ValueError, match="insufficient"):
        list(ds._schedule(factory, dict(config, validation_cases=19)))


def test_changed_runtime_stops_before_combat(pool, task, tmp_path, monkeypatch):
    reset = task.reset

    def drift(self, root):
        reset(self, root)
        if (tmp_path / "run/plan.json").exists():
            self.runtime = {"data": {"source": "changed"}}

    monkeypatch.setattr(task, "reset", drift)
    with pytest.raises(RuntimeError, match="admission changed"):
        ds.run(pool, tmp_path / "run", consent=True, train_cases=1, validation_cases=1)
    assert task.fights == []
    assert not (tmp_path / "run/dataset.json").exists()
