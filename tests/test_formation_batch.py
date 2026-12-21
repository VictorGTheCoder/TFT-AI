"""Consumer transport tests with fakes; no native extension or gameplay claim."""
from copy import deepcopy
import hashlib
import json
from types import SimpleNamespace

import pytest

from tft_ai import formation_batch as batch
from tft_ai import formation_rl as learner
from tft_ai import formation_diagnostics as diagnostics


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


@pytest.fixture
def transport(monkeypatch):
    units = [{"signature": ["b", 1, []], "unitId": 102},
             {"signature": ["a", 1, []], "unitId": 101}]
    layouts = [[{"signature": ["b", 1, []], "col": 2, "row": 1},
                {"signature": ["a", 1, []], "col": 1, "row": 1}]] * 2
    task = SimpleNamespace(
        scenario={"ruleset": {"set": 19, "patch": "provisional-combat-v1"},
                  "metadata": {"generatorSeed": 5, "combatSeed": 42},
                  "teams": [{"units": [{"position": {"x": 1, "y": 2}, "name": "a"}]},
                            {"units": [{"position": {"x": 3, "y": 5}, "name": "b"}]}]},
        runtime={"data": {"manifest": "verified"}, "reward_policy_version": "native:win_loss"})
    calls, response = [], {}
    def evaluate(seed, scenario, formations, **kwargs):
        calls.append((seed, deepcopy(scenario), deepcopy(formations), kwargs))
        return deepcopy(response)
    facade = SimpleNamespace(formation_digest=digest, evaluate_formations=evaluate)
    package = SimpleNamespace(PositioningEnvironment=facade,
                              CombatScenarioConfig=SimpleNamespace,
                              PositioningRewardMode=SimpleNamespace(WIN_LOSS="win-loss"))
    monkeypatch.setattr(batch, "native_package", lambda: package)
    admitted = {"root": 17, "native_seed": 42,
                "native_batch": batch.admission_receipt(task, units)}
    response.update(schema="tft.formation_batch.v1", root=17, native_seed=42,
                    runtime_identity=deepcopy(task.runtime),
                    **{key: admitted["native_batch"][key]
                       for key in ("scenario_sha256", "runtime_sha256", "fixed_sha256")},
                    profile={"combat_calls": 2, "applied_moves": 2},
                    lanes=[{"index": i, "ok": True, "native_seed": 42, "winner": 1, "reward": 1.,
                            "time_limit": False, "moves": 1, "backend": "cpu",
                            "replay_sha256": f"{i:064x}"} for i in range(2)],
                    diagnostics={"schema": "tft.formation_phase_diagnostics.v1", "kind": "diagnostic",
                                 "seconds": {name: .001 for name in batch._NATIVE_PHASES}})
    return task, admitted, layouts, calls, response


def test_old_verified_wheel_fails_without_fallback(monkeypatch):
    monkeypatch.setattr(batch, "native_package",
                        lambda: SimpleNamespace(PositioningEnvironment=SimpleNamespace()))
    with pytest.raises(RuntimeError, match="current engine lock is unchanged"):
        batch.require_batch_api()


def test_one_call_maps_signatures_and_keeps_diagnostics_outside_receipts(transport):
    task, admitted, layouts, calls, response = transport
    frozen = deepcopy((task.scenario, admitted, layouts))
    records, phases = batch.evaluate_group(task, admitted, layouts, True, True)
    assert len(calls) == 1 and len(records) == 2
    seed, scenario, targets, options = calls[0]
    assert seed == 17 and scenario == task.scenario
    assert targets == [[[101, 1, 1], [102, 2, 1]]] * 2
    assert options["allow_provisional_numeric"] is True and options["collect_timings"] is True
    assert options["config"].ruleset_set == 19
    assert phases["native"] == response["diagnostics"]
    assert all("diagnostics" not in row for row in records)
    assert (task.scenario, admitted, layouts) == frozen
    assert "diagnostics" not in admitted["native_batch"]
    assert all(row["native_replay_sha256"] == response["lanes"][i]["replay_sha256"]
               for i, row in enumerate(records))


def test_transport_does_not_copy_native_board_legality(transport):
    task, admitted, layouts, calls, response = transport
    invalid = deepcopy(layouts)
    invalid[0][0]["col"] = 999
    response["lanes"][0] = {"index": 0, "ok": False, "error": "native invalid destination"}
    with pytest.raises(RuntimeError, match="lane 0: native invalid destination"):
        batch.evaluate_group(task, admitted, invalid, True)
    assert calls[0][2][0][1][1] == 999


@pytest.mark.parametrize("mutate,match", [
    (lambda r: r.update(root=True), "root receipt"),
    (lambda r: r.update(native_seed=43), "root receipt"),
    (lambda r: r.update(fixed_sha256="f"*64), "root receipt"),
    (lambda r: r["runtime_identity"]["data"].update(manifest="changed"), "root receipt"),
    (lambda r: r["lanes"].pop(), "incomplete"),
    (lambda r: r["lanes"].reverse(), "reordered"),
    (lambda r: r["lanes"][0].update(native_seed=43), "terminal"),
    (lambda r: r["lanes"][0].update(reward=True), "terminal"),
    (lambda r: r["lanes"][0].update(time_limit=0), "terminal"),
    (lambda r: r["lanes"][0].update(replay_sha256="bad"), "terminal"),
    (lambda r: r["profile"].update(combat_calls=True), "counters"),
    (lambda r: r["profile"].update(applied_moves=3), "counters"),
])
def test_mismatched_or_partial_group_never_supplies_rewards(transport, mutate, match):
    task, admitted, layouts, calls, response = transport
    mutate(response)
    with pytest.raises(RuntimeError, match=match):
        batch.evaluate_group(task, admitted, layouts, True)


@pytest.mark.parametrize("bad", [float("nan"), -1., True])
def test_invalid_requested_native_phase_is_rejected(transport, bad):
    task, admitted, layouts, calls, response = transport
    response["diagnostics"]["seconds"]["binding_total"] = bad
    with pytest.raises(RuntimeError, match="diagnostics"):
        batch.evaluate_group(task, admitted, layouts, True, True)


def test_stale_admission_and_bad_signature_fail_before_combat(transport):
    task, admitted, layouts, calls, response = transport
    task.scenario["teams"][1]["units"][0]["name"] = "changed-opponent"
    with pytest.raises(RuntimeError, match="unchanged pre-reward"):
        batch.evaluate_group(task, admitted, layouts, True)
    assert not calls
    with pytest.raises(ValueError, match="admitted roster"):
        batch.formation_targets(admitted["native_batch"]["units"], [layouts[0][:-1]])
    bad = deepcopy(layouts)
    bad[0][0]["row"] = True
    with pytest.raises(ValueError, match="integers"):
        batch.formation_targets(admitted["native_batch"]["units"], bad)


def test_individual_worker_does_not_require_new_api(monkeypatch):
    target = [{"signature": ["a", 1, []], "col": 0, "row": 0}]
    class Task:
        runtime = {"data": "same"}
        fixed = "fixed"
        seed_mapping = {17: 42}
        env = SimpleNamespace(observe=lambda observer: {})
        def reset(self, root):
            assert root == 17
        def place(self, layout):
            return 1
        def finish(self, root):
            return {"seed": root, "native_seed": 42, "winner": 1, "reward": 1., "time_limit": False}
    task = Task()
    monkeypatch.setattr(learner, "_task", lambda *args: (task, "scenario"))
    monkeypatch.setattr(learner, "layout", lambda observation: target)
    monkeypatch.setattr(learner, "require_batch_api", lambda: pytest.fail("default accessed new API"))
    admitted = {"spec": {"id": "a", "own_roster": 0, "opponent_roster": 1, "variant": 0, "index": 0},
                "root": 17, "native_seed": 42, "scenario_sha256": "scenario",
                "runtime_sha256": learner.state_hash(task.runtime), "fixed_sha256": "fixed",
                "encoded": {"own_count": 1}, "authored": target}
    response = learner._simulate((admitted, [target], True, "individual", False))
    assert response["diagnostics"] is None
    assert response["records"][0]["moves"] == 1
    assert response["records"][0]["seed"] == 17


def test_worker_dispatch_keeps_phase_data_outside_records():
    class Executor:
        def map(self, function, jobs):
            for admitted, layouts, consent, mode, collect in jobs:
                assert mode == "native-batch" and collect and consent
                yield {"records": [{"seed": admitted["root"], "native_seed": admitted["native_seed"]}],
                       "diagnostics": {"kind": "diagnostic", "seconds": {"worker_total": .1}}}
    phases = []
    result = learner.run_combats(Executor(), [{"root": 17, "native_seed": 42}], [[[]]], True,
                                 combat_mode="native-batch", diagnostics=phases)
    assert result == [[{"seed": 17, "native_seed": 42}]]
    assert learner.diagnostic_summary(phases)["worker_seconds_sum"]["worker_total"] == .1


def test_bounded_diagnostic_cold_warm_equivalence_and_order(monkeypatch, tmp_path):
    monkeypatch.setattr(diagnostics, "require_batch_api", lambda: None)
    monkeypatch.setattr(diagnostics, "MatchupFactory",
                        lambda pool: SimpleNamespace(spec=lambda fold, index: {"split": fold, "id": str(index)}))
    monkeypatch.setattr(diagnostics, "_random_layout", lambda admitted, seed: [])
    monkeypatch.setattr(diagnostics, "implementation",
                        lambda: {"files_sha256": {"source": "a"}, "engine_implementation": {"source": "b"}})
    class Allocator:
        def __init__(self, seed):
            self.groups = {"0": {"root": seed, "native_seed": 42}}
        def admit(self, executor, specs, consent):
            assert all(spec["split"] == "train" for spec in specs)
            return [{"root": 17, "native_seed": 42, "authored": []} for spec in specs]
    class Executor:
        def __init__(self, **kwargs):
            assert kwargs["max_workers"] == 1
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return False
    def combats(executor, admitted, layouts, consent, *, combat_mode, diagnostics):
        diagnostics.append({"seconds": {"worker_total": .1}})
        return [[{"seed": 17, "native_seed": 42, "winner": 1, "reward": 1.,
                  "native_replay_sha256": "a"*64, "combat_mode": combat_mode}
                 for target in group] for group in layouts]
    monkeypatch.setattr(diagnostics, "RootAllocator", Allocator)
    monkeypatch.setattr(diagnostics, "ProcessPoolExecutor", Executor)
    monkeypatch.setattr(diagnostics, "run_combats", combats)
    report = diagnostics.run({}, tmp_path/"diagnostic", consent=True)
    assert report["kind"] == "diagnostic" and report["throughput_claim"] is False
    assert report["combats"] == 24
    assert [s["mode"] for s in report["samples"] if s["repeat"] == 0] == [
        "individual", "native-batch", "native-batch", "individual"]
    assert len({s["logical_records_sha256"] for s in report["samples"]}) == 1
    assert (tmp_path/"diagnostic"/"diagnostics.json").is_file()
    with pytest.raises(ValueError, match="groups"):
        diagnostics.run({}, tmp_path/"invalid", consent=True, groups=5)
    assert not (tmp_path/"invalid").exists()


def test_cli_modes_are_explicit_and_default_is_individual(monkeypatch, capsys):
    import inspect
    import sys
    assert inspect.signature(learner.run_experiment).parameters["combat_mode"].default == "individual"
    monkeypatch.setattr(sys, "argv", ["formation", "--help"])
    with pytest.raises(SystemExit) as exit:
        learner.main()
    assert exit.value.code == 0
    help_text = capsys.readouterr().out
    assert "--combat-mode {individual,native-batch}" in help_text
    assert "--phase-diagnostics" in help_text


def test_native_admission_receipt_is_frozen_and_checked_before_rewards():
    class Executor:
        fixed = "original"
        def map(self, function, jobs):
            for spec, root, consent in jobs:
                yield {"spec": spec, "root": root, "native_seed": 42,
                       "scenario_sha256": "scenario", "runtime_sha256": "runtime", "fixed_sha256": "fixed",
                       "native_batch": {"fixed_sha256": self.fixed, "units": [{"unitId": 1}]}}
    executor = Executor()
    allocator = learner.RootAllocator(7)
    admitted = allocator.admit(executor, [{"id": "a"}], True)
    admitted[0]["native_batch"]["units"][0]["unitId"] = 999
    assert allocator.groups["a"]["native_batch"]["units"] == [{"unitId": 1}]
    executor.fixed = "changed"
    with pytest.raises(RuntimeError, match="seed/input receipt"):
        allocator.admit(executor, [{"id": "a"}], True)
