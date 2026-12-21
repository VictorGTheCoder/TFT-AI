"""Source-contract fixtures only. No native combat or measured learning quality."""
from copy import deepcopy
from dataclasses import asdict
import math

import pytest
import torch

from tft_ai import combat_evaluator as ev
from tft_ai.positioning_task import layout


def fixture(own="abc", opponent="def"):
    def board(names, y):
        return [{"championId": "set19:" + name, "star": 1, "x": x, "y": y,
                 "health": 100, "mana": 0, "itemIds": []} for x, name in enumerate(names)]

    players = [{"playerId": "player-1", "publicBoard": board(own, 3), "privateBench": []},
               {"playerId": "player-2", "publicBoard": board(opponent, 6), "privateBench": []}]
    refs = [{"unitId": i + 10, "championId": u["championId"], "x": i, "y": 3,
             "col": i, "row": 0} for i, u in enumerate(players[0]["publicBoard"])]
    obs = {"schemaId": "tft.observation.combat.v1", "schemaVersion": 1,
           "observerPlayerId": "player-1", "globalRulesetId": "fixture", "players": players,
           "positioning": {"schemaId": "tft.observation.positioning.v1",
                           "playerId": "player-1", "units": refs}}
    actions = [[0]] + [[5, r["unitId"], 1, 0, x, y] for r in refs
                       for x in range(len(own)) for y in range(3)]
    mask = {"schemaVersion": 2, "error": "None", "entries": [
        {"id": i, "action": a, "legal": True} for i, a in enumerate(actions)]}
    return obs, mask, layout(obs)


def candidate(row=0, **kwargs):
    obs, mask, target = fixture(**kwargs)
    target[0]["row"] = row
    return ev.encode_candidate(obs, mask, target)


def test_projection_uses_actual_candidate_and_only_public_features():
    obs, mask, target = fixture()
    authored = ev.encode_candidate(obs, mask, target)
    target[0]["row"] = 1
    target.reverse()
    frozen = deepcopy((obs, mask, target))
    board = ev.encode_candidate(obs, mask, target)
    assert frozen == (obs, mask, target)
    assert board.schema == "tft.ai.combat_input.v1"
    assert board != authored
    assert board.own[0] == ("set19:a", 1, 0, 1)
    assert board.opponent[1] == ("set19:e", 1, 1, 6)
    assert set(asdict(board)) == {"schema", "own", "opponent"}
    assert board.own[0]._fields == ("champion", "star", "x", "y")

    obs.update(seed=123, winner=2, combat={"reward": -1}, replay="secret")
    obs["players"][1]["playerId"] = "other"
    for p in obs["players"]:
        p["publicBoard"].reverse()
        for u in p["publicBoard"]:
            u.update(mana=8, health=0, debug_seed=123, persistentStacks=99)
    for u in obs["players"][0]["publicBoard"]:
        u["y"] = 1
    for r in obs["positioning"]["units"]:
        r.update(unitId=r["unitId"] + 50, y=1, row=2)
    obs["positioning"]["units"].reverse()
    for entry in mask["entries"][1:]:
        entry["action"][1] += 50
        entry["id"] += 100
    assert ev.encode_candidate(obs, mask, target) == board
    obs["players"][1]["publicBoard"][0]["y"] = 5
    assert ev.encode_candidate(obs, mask, target) != board


def test_swap_changes_champion_locations_and_respects_common_cells():
    obs, mask, target = fixture()
    target[0]["col"], target[1]["col"] = 1, 0
    board = ev.encode_candidate(obs, mask, target)
    assert [u.x for u in board.own] == [1, 0, 2]
    for entry in mask["entries"]:
        if entry["action"] == [5, 10, 1, 0, 1, 0]:
            entry["legal"] = False
    with pytest.raises(ValueError, match="candidate"):
        ev.encode_candidate(obs, mask, target)


@pytest.mark.parametrize("change", [
    lambda o, m, t: o["players"][1]["privateBench"].append({}),
    lambda o, m, t: o["players"][0]["privateBench"].append(o["players"][0]["publicBoard"][0]),
    lambda o, m, t: o["players"][1]["publicBoard"][0].update(itemIds=["sword"]),
    lambda o, m, t: o["players"][1]["publicBoard"][0].update(star=3),
    lambda o, m, t: o["players"][1]["publicBoard"][0].update(championId="set18:d"),
    lambda o, m, t: o["players"][1]["publicBoard"].pop(),
    lambda o, m, t: o.pop("positioning"),
    lambda o, m, t: o["positioning"]["units"][0].update(unitId=11),
    lambda o, m, t: o["positioning"]["units"][0].update(x=99),
    lambda o, m, t: o["positioning"]["units"][0].update(championId="set19:b"),
    lambda o, m, t: m.update(error="invalid"),
    lambda o, m, t: m["entries"][1].update(id=0),
    lambda o, m, t: m["entries"][0].update(legal=False),
    lambda o, m, t: t.pop(),
    lambda o, m, t: t[0].update(col=1),
    lambda o, m, t: t[0].update(col=True),
    lambda o, m, t: t[0].update(row=3),
    lambda o, m, t: t[0]["signature"].__setitem__(1, True),
    lambda o, m, t: t[0].update(signature=t[1]["signature"]),
])
def test_invalid_or_unsupported_input(change):
    args = fixture()
    change(*args)
    with pytest.raises(ValueError):
        ev.encode_candidate(*args)


def test_whole_compositions_use_frozen_partitions_on_either_side():
    rosters = [{"id": names, "champions": ["set19:" + c for c in names], "split": split}
               for split, teams in zip(("train", "validation", "test"),
                                       (("abc", "def"), ("abd", "cef"), ("ace", "bdf")))
               for names in teams]
    obs, mask, _ = fixture("fed", "cba")
    obs["players"][0]["publicBoard"][0]["star"] = 2
    reversed_sides = ev.encode_candidate(obs, mask, layout(obs))
    validation = candidate(own="abd", opponent="cef")
    boards = [candidate(), validation, candidate(1), reversed_sides]
    assert ev.split_indices(boards, rosters) == {"train": [0, 2, 3], "validation": [1], "test": []}
    for opponent in ("abd", "bdf", "bcd", "abc"):
        with pytest.raises(ValueError, match="rosters"):
            ev.split_indices([candidate(opponent=opponent)], rosters)
    with pytest.raises(ValueError, match="composition"):
        ev.split_indices(boards, rosters + [dict(rosters[0], id="alias", split="test")])


def receipt(root, winner, timeout=False):
    return {"seed": root, "native_seed": root + 100, "winner": winner,
            "reward": {0: 0, 1: 1, 2: -1}[winner], "time_limit": timeout}


@pytest.mark.parametrize("field,bad", [
    ("winner", True), ("winner", 3), ("reward", True), ("reward", -1),
    ("reward", float("nan")), ("time_limit", 0), ("seed", -1), ("seed", 2**64),
    ("native_seed", True), ("native_seed", 2**32),
])
def test_invalid_receipts_even_if_censored(field, bad):
    row = receipt(1, 1, True)
    with pytest.raises(ValueError, match="receipt"):
        ev.outcome_label({**row, field: bad})
    del row[field]
    with pytest.raises(ValueError, match="receipt"):
        ev.outcome_label(row)


def test_probability_scores_and_censoring():
    rows = [receipt(1, 1), receipt(2, 0), receipt(3, 2), receipt(4, 1, True)]
    assert [ev.outcome_label(r) for r in rows] == [0, 1, 2, None]
    metrics = ev.probability_metrics([(1, 0, 0), (0, .5, .5), (1, 0, 0), (0, 0, 1)], rows)
    assert metrics == {"combats": 4, "completed": 3, "censored": 1,
                       "counts": {"win": 1, "draw": 1, "loss": 1},
                       "brier": pytest.approx(2.5 / 3),
                       "log_loss": pytest.approx(-math.log(.5e-15) / 3)}
    censored = ev.probability_metrics([[1, 0, 0]], rows[-1:])
    assert censored["brier"] is censored["log_loss"] is None
    with pytest.raises(ValueError):
        ev.probability_metrics([], [])
    with pytest.raises(ValueError):
        ev.probability_metrics([[1, 0, 0]], rows)


@pytest.mark.parametrize("bad", [(True, 0, 0), (.1, .2, .3), (1.1, 0, -.1), (1, 0),
                                 (float("nan"), 0, 0), (0, float("inf"), 0)])
def test_invalid_probabilities_even_if_censored(bad):
    with pytest.raises(ValueError, match="probabilities"):
        ev.probability_metrics([bad], [receipt(1, 0, True)])


@pytest.fixture
def panel():
    a, b, c = map(candidate, range(3))
    return dict(predictions={a: (.8, 0, .2), b: (.4, .6, 0), c: (.5, 0, .5)},
                references={a: [receipt(2, 2), receipt(3, 1), receipt(4, 1, True)],
                            b: [receipt(3, 1), receipt(2, 1), receipt(4, 2)],
                            c: [receipt(2, 0), receipt(3, 1), receipt(4, 2)]},
                used_seeds={1: 101}, reference_seeds={2: 102, 3: 103, 4: 104}, k=2)


def test_ranking_pairs_by_both_seeds_and_excludes_whole_incomplete_root(panel):
    result = ev.ranking_metrics(**panel)
    assert result["completed_roots"] == 2 and result["excluded_roots"] == 1
    assert result["censored_combats"] == 1
    assert result["top1_regret"] == .5 and result["shortlist_regret"] == 0
    assert result["pairwise_accuracy"] == pytest.approx(1 / 3)
    assert ev.ranking_metrics(**dict(panel, k=1))["shortlist_regret"] == .5
    for rows in panel["references"].values():
        rows[0]["time_limit"] = True
    empty = ev.ranking_metrics(**panel)
    assert empty["completed_roots"] == 0
    assert empty["top1_regret"] is empty["shortlist_regret"] is empty["pairwise_accuracy"] is None


def test_ties_do_not_let_outcomes_break_prediction_ties(panel):
    panel["predictions"] = dict.fromkeys(reversed(panel["predictions"]), (0, 1, 0))
    result = ev.ranking_metrics(**panel)
    assert result["top1_regret"] == .5
    assert result["prediction_ties"] == 3 and result["pairwise_accuracy"] == .5
    for rows in panel["references"].values():
        rows[:] = [receipt(i, 0) for i in (2, 3, 4)]
    result = ev.ranking_metrics(**panel)
    assert result["reference_ties"] == 3 and result["pairwise_accuracy"] is None
    assert result["top1_regret"] == result["shortlist_regret"] == 0


@pytest.mark.parametrize("change", [
    lambda p, rows: p.update(used_seeds={2: 999}),
    lambda p, rows: p.update(used_seeds={42: 102}),
    lambda p, rows: p.update(reference_seeds={2: 102, 3: 102, 4: 104}),
    lambda p, rows: p.update(used_seeds={True: 101}),
    lambda p, rows: p["references"].popitem(),
    lambda p, rows: p.update(predictions={"a": [], "b": []}, references={"a": [], "b": []}),
    lambda p, rows: p["references"].update({candidate(): None}),
    lambda p, rows: rows.pop(),
    lambda p, rows: rows.append(rows[0]),
    lambda p, rows: rows[2].update(native_seed=999),
    lambda p, rows: rows[0].update(seed=1, native_seed=101),
    lambda p, rows: p.update(k=True),
    lambda p, rows: p.update(k=4),
])
def test_mismatched_or_leaking_reference_panel(panel, change):
    change(panel, next(iter(panel["references"].values())))
    with pytest.raises(ValueError):
        ev.ranking_metrics(**panel)


def test_mixed_matchups_fail(panel):
    other = candidate(opponent="abd")
    panel["predictions"][other] = (.1, .2, .7)
    panel["references"][other] = next(iter(panel["references"].values()))
    with pytest.raises(ValueError, match="fixed matchup"):
        ev.ranking_metrics(**panel)


def test_finite_supervised_update_on_mixed_sizes():
    torch.manual_seed(21)
    boards = [candidate(), candidate(1), candidate(own="abcd", opponent="defg")]
    model = ev.CombatEvaluator(sorted({u.champion for b in boards for u in b.own + b.opponent}))
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    before = model.embedding.weight.detach().clone()
    logits = model(boards)
    assert logits.shape == (3, 3)
    assert not torch.allclose(logits[0], logits[1])
    torch.testing.assert_close(model(boards[:1])[0], logits[0])
    labels = [ev.outcome_label(receipt(i, w)) for i, w in enumerate((1, 0, 2))]
    loss = torch.nn.functional.cross_entropy(logits, torch.tensor(labels))
    assert torch.isfinite(loss)
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters())
    optimizer.step()
    assert not torch.equal(before, model.embedding.weight)
    assert all(torch.isfinite(p).all() for p in model.parameters())
