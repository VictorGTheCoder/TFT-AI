"""Source-only collector fixtures exercise the real policy and artifact formats."""
from copy import deepcopy
import json
import math
import sys
from types import ModuleType

import pytest
import torch

from test_combat_dataset import inputs, pool, task
from test_ranking_experiment import extra, primary, read, resave
from tft_ai import combat_dataset as ds, formation_imitation as im, ranking_experiment
from tft_ai.formation_policy import FormationPolicy, decode_layout, encode_formation
from tft_ai.native_api import state_hash
from tft_ai.positioning_task import layout_hash
from tft_ai.ranking_objectives import prepare_panel
from tft_ai.runtime import file_hash


@pytest.fixture
def admitted(primary, task, monkeypatch):
    monkeypatch.setattr(im, "verify_installed", lambda: None)
    monkeypatch.setattr(im.positioning_stress, "FixedMatchup", task)
    monkeypatch.setattr(task, "evaluate_layout", lambda *a: pytest.fail("trainer ran combat"))
    return primary


def test_cli_freeze_and_checkpoint_replay(admitted, tmp_path, capsys):
    out = tmp_path / "models"
    im.main(["--dataset", str(admitted), "--out", str(out), "--seed", "21", "--epochs", "2"])
    report, manifest = read(out / "report.json"), read(out / "manifest.json")
    assert json.loads(capsys.readouterr().out) == report
    assert report["manifest_sha256"] == file_hash(out / "manifest.json")
    assert report["ready_for_search"] is False and report["validation_cases"] == 3
    data = ds.load_dataset(admitted)
    assert report["dataset_sha256"] == data["dataset_sha256"]
    assert manifest["schema"] == "tft.ai.formation_imitation.freeze.v1"
    assert manifest["sources"] == ranking_experiment._load_sources(admitted, ())[3]["sources"]
    assert manifest["adaptive_dataset_sha256"] is None
    assert manifest["seed_mapping_sha256"] == state_hash(data["seed_mapping"])
    assert manifest["training"] == report["training"]
    assert manifest["training"]["labels"] == dict(weak=1, confirmed=0, authored_fallback=2, excluded=0)
    assert [r["method"] for r in manifest["runs"]] == ["authored_imitation", "search_imitation"]
    assert len(manifest["artifacts_sha256"]) == 4
    for name, digest in manifest["artifacts_sha256"].items():
        assert file_hash(out / name) == digest

    factory = ds.MatchupFactory(data["pool"])
    validation = [c for c in data["cases"] if c["spec"]["split"] == "validation"]
    public = [encode_formation(*inputs(factory.scenario(c["spec"]))) for c in validation]
    assert all(u["x"] == u["y"] == 0 for e in public for u in e["units"] if u["own"])
    for run in manifest["runs"]:
        checkpoint = out / run["checkpoint"]
        model = FormationPolicy.load(checkpoint)
        assert model.config == dict(width=32, layers=1, heads=4, ff=64)
        assert torch.load(checkpoint, weights_only=True)["metadata"] == {
            "method": run["method"], "seed": 21, "model_config": model.config}
        with torch.inference_mode():
            picks, *_ = model(model.tensorize(public), greedy=True)
        layouts = {c["spec"]["id"]: decode_layout(e, pick[0][:e["own_count"]])
                   for c, e, pick in zip(validation, public, picks.tolist(), strict=True)}
        assert read(out / run["predictions"]) == {
            "method": run["method"], "seed": 21, "layouts": layouts,
            "layout_hashes": {cid: state_hash(target) for cid, target in layouts.items()}}
        assert any(layout_hash(layouts[c["spec"]["id"]]) not in
                   {b["layout_hash"] for b in c["candidates"]} for c in validation)
    with pytest.raises(FileExistsError):
        im.run_experiment(admitted, out)


def test_mixed_lengths_masked_nll_padding_and_gradients(admitted):
    champions, examples, _, _, _ = im._prepare(admitted, (), None)
    model = FormationPolicy(champions, [], None, **im.MODEL_CONFIG)
    batch = model.tensorize([e.encoded for e in examples])
    assert batch[-1].tolist() == [3, 4, 5]
    forced = torch.tensor([[list(e.search) + [-1] * (5 - len(e.search))] for e in examples])
    picks, logp, *_ = model(batch, choices=forced)
    assert torch.equal(picks, forced)
    loss, units = im._loss(model, examples, "search_imitation")
    assert units == 12
    torch.testing.assert_close(loss, -logp.sum() / 12)
    for i, example in enumerate(examples):
        choices = torch.tensor([[example.search]])
        _, single, *_ = model(model.tensorize([example.encoded]), choices=choices)
        torch.testing.assert_close(logp[i], single[0])
    loss.backward()
    for name, parameter in model.named_parameters():
        if name.startswith("value_head"):
            assert parameter.grad is None
        else:
            assert torch.isfinite(parameter.grad).all()
    assert model.query[-1].weight.grad.norm() > 0
    for i, invalid in [(3, 0), (1, forced[0, 0, 0]), (1, 6), (1, -1)]:
        bad = forced.clone()
        bad[0, 0, i] = invalid
        with pytest.raises(ValueError, match="mask"):
            im._forward(model, [e.encoded for e in examples], bad)
    malformed = deepcopy(examples[0].encoded)
    malformed["units"][-1]["championId"] = "set19:unknown"
    with pytest.raises(ValueError, match="vocabulary"):
        im._forward(model, [malformed])


def test_screen_shared_roots_strict_improvement_and_ties(admitted):
    case = ds.load_dataset(admitted)["cases"][0]
    groups = [c["outcomes"] for c in case["candidates"]]
    assert im._screen(prepare_panel(case)) == 1
    groups[1][1]["time_limit"] = True
    assert im._screen(prepare_panel(case)) == 0  # One shared root, even for candidate 2.
    groups[1][1]["time_limit"] = False
    groups[1][1].update(winner=0, reward=0)
    assert im._screen(prepare_panel(case)) == 2
    for row in groups[0][1:]:
        row.update(winner=1, reward=1)
    assert im._screen(prepare_panel(case)) == 0


def test_matched_fits_pooled_sources_and_validation_invariance(extra, admitted, tmp_path, monkeypatch):
    fit, step = im._fit, torch.optim.Adam.step
    records, steps = [], []
    monkeypatch.setattr(im, "BATCH_SIZE", 4)

    def record(model, examples, orders, method):
        assert torch.get_num_threads() == 1
        records.append((state_hash({k: t.tolist() for k, t in model.state_dict().items()}),
                        deepcopy(orders), method))
        return fit(model, examples, orders, method)

    def count(optimizer):
        steps.append(len(records))
        return step(optimizer)

    monkeypatch.setattr(im, "_fit", record)
    monkeypatch.setattr(torch.optim.Adam, "step", count)
    state, threads = torch.get_rng_state(), torch.get_num_threads()

    def run(dataset, old, name):
        out = tmp_path / name
        im.run_experiment(dataset, out, extra_train_datasets=[old], seed=21, epochs=2)
        return read(out / "manifest.json")

    first = run(admitted, extra, "first")
    assert torch.equal(torch.get_rng_state(), state) and torch.get_num_threads() == threads
    assert steps == [1] * 4 + [2] * 4
    generator = torch.Generator(device="cpu").manual_seed(21)
    orders = [torch.randperm(6, generator=generator).tolist() for _ in range(2)]
    training = first["training"]
    assert training["epoch_orders_sha256"] == state_hash(orders)
    assert records == [(training["initial_weights_sha256"], orders, name) for name in im.METHODS]
    assert training["cases"] == training["examples"] == 6
    assert training["labels"]["weak"] == 2
    assert all(r["case_id"].startswith("train-") for r in first["labels"])
    for method in training["methods"].values():
        assert method["optimizer_steps"] == 4
        assert all(math.isfinite(x) for x in method["epoch_nll_per_unit"])
    assert run(admitted, extra, "repeat") == first

    def censor(source):
        data = ds.load_dataset(source)
        for case in data["cases"]:
            if case["spec"]["split"] == "validation":
                for candidate in case["candidates"]:
                    for row in candidate["outcomes"]:
                        row["time_limit"] = True
        return resave(tmp_path / (source.name + ".json"), data)

    changed = run(censor(admitted), censor(extra), "changed")
    assert first["sources"] != changed["sources"]
    for key in ("training", "runs", "artifacts_sha256"):
        assert changed[key] == first[key]


def test_adaptive_overrides_weak_by_source_and_excludes_unscorable(
        extra, admitted, tmp_path, monkeypatch):
    path = tmp_path / "followup"
    _, _, validation, evidence = ranking_experiment._load_sources(admitted, (extra,))
    sources = evidence["sources"]
    primary_train = ds.load_dataset(admitted)["cases"][:3]
    older = ds.load_dataset(extra)["cases"][0]
    mapping = {str(root): native for root, native in validation.ledger.items()}
    mapping["17"] = 17

    def record(source, case, index, reason):
        return dict(case, source_dataset_sha256=sources[source]["dataset_sha256"],
                    selected_index=index, selection_reason=reason)

    # Stub only the worker's validated return. The two weak winners become
    # a different confirmed target and an explicit authored fallback.
    records = [record(0, primary_train[0], 2, "confirmed"),
               record(1, older, 0, "authored_fallback"),
               record(0, primary_train[2], None, "unscorable")]
    data = dict(schema="tft.ai.adaptive_training.v1", sources=sources, cases=records,
                dataset_sha256="a" * 64, seed_mapping=mapping)
    module = ModuleType("tft_ai.adaptive_training")

    def load_adaptive(artifact, dataset, extra_train_datasets=()):
        assert (artifact, dataset, extra_train_datasets) == (path, admitted, (extra,))
        return deepcopy(data)

    module.load_adaptive = load_adaptive
    monkeypatch.setitem(sys.modules, module.__name__, module)
    _, examples, _, frozen, training = im._prepare(admitted, (extra,), path)
    assert training["labels"] == dict(weak=0, confirmed=1, authored_fallback=4, excluded=1)
    assert training["examples"] == len(examples) == 5
    assert frozen["adaptive_dataset_sha256"] == "a" * 64
    assert frozen["seed_mapping_sha256"] == state_hash(mapping)
    assert [label["index"] for label in frozen["labels"]] == [2, 0, None, 0, 0, 0]
    confirmed = decode_layout(examples[0].encoded, examples[0].search)
    assert layout_hash(confirmed) == primary_train[0]["candidates"][2]["layout_hash"]
    assert all(e.authored == e.search for e in examples[1:])

    ledger = {str(root): native for root, native in validation.ledger.items()}
    for invalid in (records[0], record(0, ds.load_dataset(admitted)["cases"][-1], 0, "authored_fallback")):
        data["cases"] = records + [invalid]
        with pytest.raises(ValueError, match="duplicate or non-training"):
            im._adaptive(path, admitted, (extra,), sources, ledger)
    panel = prepare_panel(primary_train[0])
    for change in (dict(cells=[]), dict(fixed_sha256="b" * 64),
                   dict(selected_index=True), dict(selected_index=-1),
                   dict(candidates=older["candidates"])):
        with pytest.raises(ValueError):
            im._replacement(primary_train[0], panel, {**records[0], **change})


def test_strict_source_and_native_admission(admitted, tmp_path):
    data = ds.load_dataset(admitted)
    out = tmp_path / "out"
    data["cases"][0]["candidates"][0]["outcomes"][0]["native_seed"] += 1
    broken = tmp_path / "broken.json"
    broken.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="checksum"):
        im.run_experiment(broken, out)
    # A rewritten dataset with consistent internal hashes still has to agree
    # with the actual admission mask and authored layout.
    for change in ("cells", "authored", "fixed"):
        data = ds.load_dataset(admitted)
        case = data["cases"][0]
        if change == "cells":
            case["cells"].append([6, 3])
        elif change == "authored":
            case["candidates"].reverse()
        else:
            case["fixed_sha256"] = "b" * 64
        with pytest.raises(RuntimeError, match="admission"):
            im.run_experiment(resave(broken, data), out, epochs=1)
        assert not out.exists()


def test_nonfinite_scores_and_optimizer_abort_freeze(admitted, tmp_path, monkeypatch):
    champions, examples, _, _, _ = im._prepare(admitted, (), None)
    model = FormationPolicy(champions, [], None, **im.MODEL_CONFIG)
    with torch.no_grad():
        model.query[-1].weight.zero_()
        model.query[-1].bias.fill_(1)
        model.cell_index.weight[0, 0] = -torch.inf
    # A single -inf at an available cell could otherwise look like a legal mask.
    with pytest.raises(FloatingPointError):
        im._forward(model, [examples[0].encoded])

    def corrupt(optimizer):
        p = optimizer.param_groups[0]["params"][0]
        optimizer.state[p]["step"] = torch.tensor(float("nan"))

    monkeypatch.setattr(torch.optim.Adam, "step", corrupt)
    with pytest.raises(FloatingPointError):
        im.run_experiment(admitted, tmp_path / "out", epochs=1)
    assert not (tmp_path / "out/manifest.json").exists()
    assert not (tmp_path / "out/report.json").exists()
