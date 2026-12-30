"""Architecture ablations: legal identity preservation, batching, training."""
import copy
import io

import pytest
import torch

from tft_ai.positioning_transformer import (EntityTransformer, VARIANTS, make_model, load_model,
                                            catalog_semantics)
from tft_ai.positioning_ppo import behavior_clone, ppo_update
from tft_ai.positioning_ablation import comparable, select_by_validation
from test_minimal_policy import fixture

SEMANTICS = {"a": ["Tank", 1], "b": ["Caster", 4], "c": ["Fighter", 1]}


def model_for(variant):
    return make_model(variant, ["a", "b", "c"], ["sword"],
                      SEMANTICS if variant.endswith("-semantic") else None,
                      **({"width": 32, "layers": 2, "heads": 4, "ff": 64}
                         if variant.startswith("transformer") else {}))


def row():
    obs, mask = fixture()
    return dict(observation=obs, legal_action_mask=mask, action=[5, 10, 1, 0, 1, 1],
                remaining_moves=6, max_moves=8)


@pytest.mark.parametrize("variant", VARIANTS)
def test_registry_legality_and_checkpoint(variant):
    torch.manual_seed(1)
    model = model_for(variant).eval()
    r = row()
    inputs = [r[k] for k in ("observation", "legal_action_mask", "remaining_moves", "max_moves")]
    a, logits, v = model(*inputs)
    assert len(a) == 3 and r["action"] in a and [5,10,1,0,6,3] not in a
    assert torch.isfinite(logits).all() and torch.isfinite(v)
    assert model.select_action(*inputs) in a
    b = io.BytesIO()
    model.save(b)
    b.seek(0)
    restored = load_model(b)
    a2, l2, v2 = restored(*inputs)
    assert a == a2
    torch.testing.assert_close(logits, l2)
    torch.testing.assert_close(v, v2)


@pytest.mark.parametrize("variant", ["transformer", "transformer-semantic"])
def test_batch_padding_permutation_and_hidden_invariance(variant):
    torch.manual_seed(2)
    model = model_for(variant).eval()
    first, other = row(), row()
    other["observation"]["players"][1]["publicBoard"].append(
        {"championId": "a", "star": 2, "x": 5, "y": 5, "itemIds": ["sword", "sword"]})
    other["legal_action_mask"]["entries"].pop(2)
    outputs = model.forward_batch([first, other])
    for r, (actions, logits, value) in zip([first, other], outputs):
        aa, ll, vv = model(r["observation"],r["legal_action_mask"],6,8)
        assert actions == aa
        torch.testing.assert_close(logits,ll,atol=2e-6,rtol=2e-5)
        torch.testing.assert_close(value,vv,atol=2e-6,rtol=2e-5)
    changed = copy.deepcopy(first)
    changed["observation"]["players"][0]["publicBoard"].reverse()
    changed["observation"]["positioning"]["units"].reverse()
    changed["observation"]["players"][0]["publicBoard"][0]["health"] = 99999
    changed["observation"]["seed"] = 999
    changed["legal_action_mask"]["entries"].reverse()
    a,l,v = model.forward_batch([changed])[0]
    assert a == outputs[0][0]
    torch.testing.assert_close(l,outputs[0][1],atol=2e-6,rtol=2e-5)
    torch.testing.assert_close(v,outputs[0][2],atol=2e-6,rtol=2e-5)


@pytest.mark.parametrize("variant", ["mlp-semantic","transformer","transformer-semantic"])
def test_bc_and_ppo_update(variant):
    torch.manual_seed(3)
    model = model_for(variant)
    r = row()
    initial = {k:p.detach().clone() for k,p in model.named_parameters()}
    history = behavior_clone(model,[r]*4,epochs=2,batch_size=2)
    assert history[-1]["loss"] < history[0]["loss"]
    model.eval()
    episode = []
    for reward in (-1.,1.):
        sample = copy.deepcopy(r)
        act = model.act(sample["observation"],sample["legal_action_mask"],6,8)
        sample.update(action=act["action"],old_log_prob=act["log_prob"],old_value=act["value"],
                      reward=reward,terminal=True)
        episode.append([sample])
    result = ppo_update(model,torch.optim.Adam(model.parameters(),lr=.0001),episode,epochs=1,minibatch_size=2)
    assert result["optimizer_steps"] == 1
    assert any(not torch.equal(p,initial[k]) for k,p in model.named_parameters())
    assert all(torch.isfinite(p).all() for p in model.parameters())


def test_semantic_validation_and_mask():
    with pytest.raises(ValueError):
        make_model("transformer-semantic", ["a"], [], {"a":["Tank", float("nan")]})
    m = model_for("transformer")
    r = row()
    r["legal_action_mask"]["entries"].append({"action":[1],"legal":True})
    with pytest.raises(ValueError):
        m.forward_batch([r])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device not available")
def test_cuda_batch_optimization():
    m = model_for("transformer-semantic").cuda()
    r = row()
    h = behavior_clone(m,[r]*4,epochs=1,batch_size=4)
    assert h[0]["optimizer_steps"] == 1
    assert next(m.parameters()).is_cuda


def test_ablation_budget_and_semantics_comparison():
    plans = {name: {"model_variant": name, "seed": 5, "bc_epochs": 10,
                    "semantic_features": SEMANTICS if name.endswith("-semantic") else None}
             for name in VARIANTS}
    assert comparable(plans) == {"seed": 5, "bc_epochs": 10}
    bad = copy.deepcopy(plans)
    bad["transformer"]["bc_epochs"] = 11
    with pytest.raises(ValueError, match="differ"):
        comparable(bad)
    bad = copy.deepcopy(plans)
    bad["mlp-semantic"]["semantic_features"] = {**SEMANTICS, "a": ["Caster", 4]}
    with pytest.raises(ValueError, match="identical"):
        comparable(bad)
    report = {"macro_roster_score": .5, "forced_pass_rate": 0., "mean_moves": 3.}
    reports = {name: dict(report) for name in VARIANTS}
    assert select_by_validation(reports) == "mlp"
    reports["transformer-semantic"]["macro_roster_score"] = .6
    assert select_by_validation(reports) == "transformer-semantic"
