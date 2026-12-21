"""Source-only checks with synthetic training receipts and real CPU gradients."""
from copy import deepcopy
from dataclasses import FrozenInstanceError, asdict, replace
import json
import math

import pytest
import torch
from torch.nn import functional as F

from test_combat_dataset import pool, task
from tft_ai import combat_dataset as ds
from tft_ai import combat_evaluator as ev
from tft_ai.evaluator_models import make_evaluator
from tft_ai.positioning_task import layout_hash
from tft_ai.ranking_objectives import OBJECTIVES, Panel, objective_loss, prepare_panel
from tft_ai.teacher_benchmark import REWARDS


def test_loaded_training_cases_match_collector_counts(pool, task, tmp_path):
    # The collector fixture replaces FixedMatchup with synthetic transport.
    out = tmp_path / "run"
    ds.run(pool, out, train_cases=6, validation_cases=1, candidates=3, seeds=3, consent=True)
    data = ds.load_dataset(out)
    panels = [prepare_panel(c) for c in data["cases"] if c["spec"]["split"] == "train"]
    summary = data["summary"]["train"]
    assert len(panels) == summary["cases"]
    assert sum(p.excluded_roots for p in panels) == summary["excluded_roots"]
    counts = [row for p in panels for row in p.class_counts]
    assert tuple(map(sum, zip(*counts))) == (summary["wins"], summary["draws"], summary["losses"])
    assert sum(bool(p.pairs) for p in panels) == 2


def case(*patterns, start=10):
    """Each string is one candidate's ordered results. '-' is a timed-out win."""
    def units(names, y):
        return tuple(ev.Unit("set19:" + name, 1, x, y) for x, name in enumerate(names))

    roots = list(range(start, start + len(patterns[0])))
    candidates = []
    for i, pattern in enumerate(patterns):
        board = ev.Board(units("abc", i), units("def", 6))
        outcomes = []
        for root, symbol in zip(roots, pattern, strict=True):
            winner = {"W": 1, "D": 0, "L": 2, "-": 1}[symbol]
            outcomes.append(dict(seed=root, native_seed=root + 100, winner=winner,
                                 reward=REWARDS[winner], time_limit=symbol == "-"))
        candidates.append(dict(board=json.loads(json.dumps(asdict(board))),
                               layout_hash=layout_hash(ds._layout(board)), outcomes=outcomes))
    return dict(spec={"split": "train", "id": f"case-{start}"}, reference_roots=roots,
                admission_root=start - 1, candidates=candidates,
                cells=[[x, y] for x in range(3) for y in range(len(patterns))])


def test_joint_scores_omit_exact_ties_but_count_individual_completions():
    data = case("WLW", "DDL", "WW-", "LLD")
    original = deepcopy(data)
    panel = prepare_panel(data)
    assert data == original
    assert isinstance(panel, Panel)
    assert panel.boards == tuple(ds.board_from_dict(c["board"]) for c in data["candidates"])
    assert panel.class_counts == ((2, 0, 1), (0, 2, 1), (2, 0, 0), (0, 1, 2))
    # The third candidate's timeout removes the only distinction between 0 and 1.
    assert (panel.completed_roots, panel.excluded_roots) == (2, 1)
    assert panel.pairs == ((2, 0), (0, 3), (2, 1), (1, 3), (2, 3))
    with pytest.raises(FrozenInstanceError):
        panel.pairs = ()


@pytest.mark.parametrize("split", ["validation", "test", "unknown"])
def test_reject_nontraining_before_reading_receipts(split, monkeypatch):
    data = case("WW", "LL")
    data["spec"]["split"] = split
    monkeypatch.setattr(ev, "outcome_label", lambda row: pytest.fail("read held-out label"))
    with pytest.raises(ValueError, match="train"):
        prepare_panel(data)


@pytest.mark.parametrize("mutate", [
    lambda c, a: c.update(reference_roots=[10, 10]),
    lambda c, a: c.update(reference_roots=[10.0, 11]),
    lambda c, a: c.update(admission_root=10),
    lambda c, a: a["outcomes"].pop(),
    lambda c, a: a["outcomes"].reverse(),
    lambda c, a: a["outcomes"][1].update(seed=10),
    lambda c, a: a["outcomes"][1].update(native_seed=999),
    lambda c, a: a["outcomes"][1].update(reward=0),
    lambda c, a: a["outcomes"][1].update(extra=True),
    lambda c, a: a["outcomes"][1].update(time_limit=1),
    lambda c, a: a["outcomes"][1].pop("winner"),
    lambda c, a: c["candidates"].pop(),
    lambda c, a: c["candidates"].append(a),
    lambda c, a: a.update(layout_hash="wrong"),
    lambda c, a: a.update(extra=True),
    lambda c, a: a["board"]["own"].reverse(),
    lambda c, a: a["board"]["opponent"][0].__setitem__(1, 2),
    lambda c, a: c["cells"].pop(),
])
def test_reject_changed_inputs_even_on_excluded_root(mutate):
    data = case("WW", "L-")
    mutate(data, data["candidates"][1])
    with pytest.raises(ValueError):
        prepare_panel(data)


def test_distinct_roots_cannot_share_native_seed():
    data = case("WW", "L-")
    for candidate in data["candidates"]:
        candidate["outcomes"][1]["native_seed"] = 110
    with pytest.raises(ValueError, match="collide"):
        prepare_panel(data)


@pytest.mark.parametrize("patterns,completed,receipts", [
    (("WL", "DD"), 2, 4), (("W", "L"), 1, 2), (("WW", "L-"), 1, 3),
    (("W-", "-L"), 0, 2), (("--", "--"), 0, 0),
])
def test_no_pairs_keeps_step_and_has_zero_rank_gradient(patterns, completed, receipts):
    panel = prepare_panel(case(*patterns))
    assert panel.pairs == () and panel.completed_roots == completed
    assert panel.excluded_roots == len(patterns[0]) - completed
    assert sum(map(sum, panel.class_counts)) == receipts
    logits = torch.zeros(2, 3, requires_grad=True)
    loss, prediction, ranking = objective_loss(logits, [panel], "ranking")
    assert loss.item() == ranking.item() == 0
    assert prediction.item() == pytest.approx(math.log(3) if receipts else 0)
    assert prediction.requires_grad
    loss.backward()
    assert torch.equal(logits.grad, torch.zeros_like(logits))
    combined, _, _ = objective_loss(logits, [panel], "combined")
    torch.testing.assert_close(combined, prediction)
    combined.backward()
    assert bool(logits.grad.any()) == bool(receipts)


def test_prediction_matches_repeated_cross_entropy_and_gradient_across_panels():
    panels = (prepare_panel(case("WWD", "L--")), prepare_panel(case("-L", "DD", start=20)))
    logits = torch.tensor([[2., 1., -1.], [1., 3., 0.], [0., 1., 1.], [0., 2., 0.]],
                          dtype=torch.float64, requires_grad=True)
    selected, prediction, _ = objective_loss(logits, panels, "prediction")
    expected = F.cross_entropy(logits[[0, 0, 0, 1, 2, 3, 3]], torch.tensor([0, 0, 1, 2, 2, 1, 1]))
    torch.testing.assert_close(selected, expected)
    torch.testing.assert_close(prediction, expected)
    torch.testing.assert_close(torch.autograd.grad(selected, logits)[0],
                               torch.autograd.grad(expected, logits)[0])


def test_rank_averages_pairs_then_informative_panels_with_local_indices():
    panels = [prepare_panel(case("LL", "WW")), prepare_panel(case("DD", "DD", start=20)),
              prepare_panel(case("WW", "DD", "LL", start=30))]
    probs = torch.tensor([[.1, .2, .7], [.5, .4, .1], [.8, .1, .1], [.1, .1, .8],
                          [.1, .4, .5], [.2, .4, .4], [.7, .2, .1]], dtype=torch.float64)
    logits = probs.log().requires_grad_()
    loss, prediction, ranking = objective_loss(logits, panels, "combined")
    first = math.log1p(math.exp(-4 * (.7 - .2)))
    last = sum(math.log1p(math.exp(-4 * gap)) for gap in (-.1, -.5, -.4)) / 3
    assert ranking.item() == pytest.approx((first + last) / 2)
    torch.testing.assert_close(loss, prediction + ranking)
    gradient = torch.autograd.grad(ranking, logits)[0]
    assert not gradient[2:4].any()


def test_prediction_tie_gets_a_directed_ranking_gradient():
    panel = prepare_panel(case("LL", "DD"))
    logits = torch.zeros(2, 3, requires_grad=True)
    loss, _, ranking = objective_loss(logits, [panel], "ranking")
    assert loss.item() == ranking.item() == pytest.approx(math.log(2))
    loss.backward()
    # Gradient descent raises win and lowers loss for the better (second) board.
    assert logits.grad[1, 0] < 0 < logits.grad[1, 2]
    torch.testing.assert_close(logits.grad[0], -logits.grad[1])


def test_invalid_batches_logits_and_local_pair_indices():
    panel = prepare_panel(case("WW", "LL"))
    logits = torch.zeros(2, 3)
    for invalid in (None, logits[0], logits.T, logits.unsqueeze(0), logits.long(),
                    logits.to_sparse(), logits.to(torch.complex64)):
        with pytest.raises(ValueError):
            objective_loss(invalid, [panel], "ranking")
    for invalid in ([], [None], [panel, panel], iter([panel])):
        with pytest.raises(ValueError):
            objective_loss(logits, invalid, "combined")
    with pytest.raises(ValueError):
        objective_loss(logits, [panel], "other")
    for value in (math.inf, -math.inf, math.nan):
        with pytest.raises(FloatingPointError):
            objective_loss(logits.fill_(value), [panel], "prediction")
    for pairs in (((-1, 0),), ((0, 2),), ((1, 1),), ((0, 1), (1, 0))):
        with pytest.raises(ValueError):
            replace(panel, pairs=pairs)


@pytest.mark.parametrize("objective", OBJECTIVES)
def test_real_cpu_adam_update_then_flat_step(objective):
    assert OBJECTIVES == ("prediction", "ranking", "combined")
    informative = prepare_panel(case("WW", "LL"))
    flat = prepare_panel(case("DD", "DD", start=20))
    with torch.device("cpu"), torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(21)
        model = make_evaluator("relational", ["set19:" + c for c in "abcdef"])
        optimizer = torch.optim.Adam(model.parameters(), lr=.001)
        before = [p.detach().clone() for p in model.parameters()]
        for step, panel in enumerate((informative, flat), 1):
            optimizer.zero_grad(set_to_none=True)
            components = objective_loss(model(panel.boards), [panel], objective)
            assert all(t.ndim == 0 and torch.isfinite(t) for t in components)
            components[0].backward()
            assert all(torch.isfinite(p.grad).all() for p in model.parameters())
            if step == 2 and objective == "ranking":
                assert all(not p.grad.any() for p in model.parameters())
            optimizer.step()
            assert all(torch.isfinite(p).all() for p in model.parameters())
            assert all(optimizer.state[p]["step"] == step for p in model.parameters())
            for state in optimizer.state.values():
                assert all(torch.isfinite(t).all() for t in state.values())
            if step == 1:
                assert any(not torch.equal(p, old) for p, old in zip(model.parameters(), before))
