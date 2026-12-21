"""Synthetic Board contracts only. No native outcomes or quality thresholds."""
from dataclasses import replace

import pytest
import torch

from tft_ai.combat_evaluator import Board, CLASSES, CombatEvaluator, Unit
from tft_ai.evaluator_models import VARIANTS, make_evaluator

CHAMPIONS = tuple(f"set19:{i}" for i in range(29))


def board(n=3):
    own = tuple(Unit(CHAMPIONS[i], 1, i, i % 4) for i in range(n))
    opponent = tuple(Unit(CHAMPIONS[6 + i], 2, i, 7 - i % 4) for i in range(n))
    return Board(own, opponent)


def change(b, side, **fields):
    team = getattr(b, side)
    return replace(b, **{side: (team[0]._replace(**fields), *team[1:])})


@pytest.fixture(autouse=True)
def seeded_cpu():
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(21)
        yield


def test_factory_and_parameter_budgets():
    assert VARIANTS == ("sum", "roster", "relational")
    assert type(make_evaluator("sum", CHAMPIONS)) is CombatEvaluator
    with pytest.raises(ValueError, match="variant"):
        make_evaluator("constant", CHAMPIONS)
    for variant, count in zip(VARIANTS, (1803, 1803, 6091), strict=True):
        model = make_evaluator(variant, CHAMPIONS)
        assert sum(p.numel() for p in model.parameters()) == count
        assert list(model.index) == list(CHAMPIONS)


@pytest.mark.parametrize("variant", VARIANTS)
def test_vocabulary_and_empty_batch(variant):
    for names in ([], CHAMPIONS * 2):
        with pytest.raises(ValueError, match="vocabulary"):
            make_evaluator(variant, names)
    model = make_evaluator(variant, CHAMPIONS)
    with pytest.raises(ValueError, match="empty"):
        model([])
    for side in ("own", "opponent"):
        with pytest.raises(KeyError, match="unknown"):
            model([board(), change(board(), side, champion="set19:unknown")])


@pytest.mark.parametrize("variant", ["roster", "relational"])
@pytest.mark.parametrize("invalid", [
    board(2), board(6), Board(board().own, board(4).opponent),
    change(board(), "own", x=-1), change(board(), "own", y=4),
    change(board(), "own", x=True), change(board(), "own", y=0.0),
    change(board(), "opponent", x=7), change(board(), "opponent", y=8),
    change(board(), "opponent", y=-1), change(board(), "opponent", x=float("nan")),
    change(board(), "own", x=1, y=1), change(board(), "opponent", champion=CHAMPIONS[7]),
    change(board(), "own", star=True), change(board(), "opponent", star=3),
])
def test_new_models_reject_malformed_boards_before_encoding(variant, invalid):
    with pytest.raises(ValueError):
        make_evaluator(variant, CHAMPIONS)([board(), invalid])


@pytest.mark.parametrize("variant", VARIANTS)
def test_mixed_batch_matches_single_boards_and_team_permutations(variant):
    model = make_evaluator(variant, CHAMPIONS).eval()
    boards = [board(n) for n in (4, 3, 5)]
    with torch.inference_mode():
        logits = model(boards)
        assert logits.shape == (len(boards), len(CLASSES))
        torch.testing.assert_close(logits, torch.cat([model([b]) for b in boards]))
        for side in ("own", "opponent"):
            permuted = [replace(b, **{side: getattr(b, side)[::-1]}) for b in boards]
            torch.testing.assert_close(logits, model(permuted))


def test_roster_matches_baseline_with_canonical_zeroed_teams_and_retains_signal():
    baseline = make_evaluator("sum", CHAMPIONS)
    model = make_evaluator("roster", CHAMPIONS)
    model.load_state_dict(baseline.state_dict(), strict=True)
    b = board()
    moved = change(change(b, "own", x=6, y=3), "opponent", x=6, y=4)
    moved = Board(moved.own[::-1], moved.opponent[::-1])
    stripped = Board(*(tuple(u._replace(x=0, y=0) for u in team)
                       for team in (b.own, b.opponent)))
    logits = model([b, moved, change(b, "own", star=2),
                    change(b, "opponent", champion=CHAMPIONS[-1])])
    assert torch.equal(logits[0], logits[1])
    torch.testing.assert_close(logits[0], baseline([stripped])[0])
    assert not torch.allclose(logits[0], logits[2])
    assert not torch.allclose(logits[0], logits[3])


def test_roster_repeated_layouts_keep_each_supervised_gradient():
    model = make_evaluator("roster", CHAMPIONS)
    b = board()
    boards = [b, change(b, "own", x=6), board(5), change(b, "opponent", y=4)]
    labels = torch.tensor([0, 1, 2, 2])

    def gradients(logits):
        loss = torch.nn.functional.cross_entropy(logits, labels)
        return torch.autograd.grad(loss, model.parameters())

    batched = gradients(model(boards))
    separate = gradients(torch.cat([model([item]) for item in boards]))
    torch.testing.assert_close(batched, separate)


@pytest.mark.parametrize("side", ["own", "opponent"])
@pytest.mark.parametrize("axis", ["x", "y"])
def test_relational_can_distinguish_position_assignments(side, axis):
    # Exchange one coordinate while preserving its team-wide distribution.
    b = board()
    first, second, third = getattr(b, side)
    swapped = (first._replace(**{axis: getattr(second, axis)}),
               second._replace(**{axis: getattr(first, axis)}), third)
    model = make_evaluator("relational", CHAMPIONS)
    original, alternative = model([b, replace(b, **{side: swapped})])
    assert not torch.allclose(original, alternative)


def test_relational_padding_preserves_gradients():
    model = make_evaluator("relational", CHAMPIONS).double()

    def gradients(boards):
        return torch.autograd.grad(model(boards)[0].square().sum(), model.parameters())

    single = gradients([board()])
    padded = gradients([board(), board(5)])
    torch.testing.assert_close(single, padded)


@pytest.mark.parametrize("variant", VARIANTS)
def test_finite_repeatable_supervised_step_and_checkpoint(variant, tmp_path):
    boards = (board(3), board(5), board(4))
    labels = torch.tensor([CLASSES.index(name) for name in ("win", "loss", "draw")])

    def train_step():
        torch.default_generator.manual_seed(21)
        model = make_evaluator(variant, CHAMPIONS)
        optimizer = torch.optim.Adam(model.parameters(), lr=.001)
        before = model.embedding.weight.detach().clone()
        loss = torch.nn.functional.cross_entropy(model(boards), labels)
        assert torch.isfinite(loss)
        loss.backward()
        assert all(torch.isfinite(p.grad).all() for p in model.parameters())
        optimizer.step()
        assert all(torch.isfinite(p).all() for p in model.parameters())
        assert not torch.equal(before, model.embedding.weight)
        return model.eval()

    trained = train_step()
    torch.testing.assert_close(trained.state_dict(), train_step().state_dict(), rtol=0, atol=0)
    path = tmp_path / "model.pt"
    torch.save(trained.state_dict(), path)
    restored = make_evaluator(variant, CHAMPIONS).eval()
    restored.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    with torch.inference_mode():
        torch.testing.assert_close(trained(boards), restored(boards), rtol=0, atol=0)
