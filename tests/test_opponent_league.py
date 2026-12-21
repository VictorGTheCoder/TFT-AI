from collections import Counter
from dataclasses import FrozenInstanceError, asdict, replace
import hashlib
import json

import pytest

from tft_ai.opponent_league import League, Opponent


def population(prefix, size):
    return tuple(Opponent(f"{prefix}-{i}", "checkpoint" if i % 2 else "script",
                          hashlib.sha256(f"{prefix}-{i}".encode()).hexdigest())
                 for i in range(size))


TRAIN = population("train", 11)
EVAL = population("eval", 7)
LEAGUE = League(TRAIN, EVAL)
PLAN = dict(split="evaluation", seed=42, count=1)


def test_v1_receipt_frozen_across_training_updates_and_input_order():
    receipt = LEAGUE.schedule(**PLAN)
    assert hashlib.sha256(receipt.encode()).hexdigest() == (
        "bbe927a0bdc026e7d47abe9976a4ad32d0a9bde2c5030dac2336da1d50f27e3b"
    )
    entries = list(reversed(EVAL))
    updated = League(population("next", 13), entries)
    entries.clear()
    with pytest.raises(FrozenInstanceError):
        updated.evaluation[0].name = "renamed"
    assert updated.schedule(**PLAN) == receipt
    decoded = updated.verify(receipt, **PLAN)
    assert decoded["scope"] == "schedule_only"
    assert decoded["population"] == [asdict(p) for p in EVAL]
    decoded["population"].clear()
    assert updated.schedule(**PLAN) == receipt
    assert League(TRAIN[::-1], EVAL).schedule(split="train", seed=0, count=3) == (
        LEAGUE.schedule(split="train", seed=0, count=3)
    )


def test_windows_rotation_and_independent_streams():
    seeds = []
    for split, pool in (("train", TRAIN), ("evaluation", EVAL)):
        config = dict(split=split, seed=2**64 - 1)
        rows = json.loads(LEAGUE.schedule(**config, count=19))["lobbies"]
        assert rows[5:12] == json.loads(LEAGUE.schedule(**config, start=5, count=7))["lobbies"]
        assert rows[0] != json.loads(LEAGUE.schedule(split=split, seed=0, count=1))["lobbies"][0]
        learners = []
        lineups = set()
        for i, lobby in enumerate(rows):
            assert lobby["index"] == i
            seats = lobby["seats"]
            assert [s["seat"] for s in seats] == list(range(1, 9))
            players = [s["player"] for s in seats]
            assert len(set(players)) == 8
            assert players.count("learner") == 1
            learners.append(players.index("learner"))
            players.remove("learner")
            assert set(players) <= {p.name for p in pool}
            lineups.add(tuple(players))
            seeds.extend([lobby["game_seed"], lobby["assignment_seed"]])
            seeds.extend(s["policy_seed"] for s in seats)
        assert set(learners[:8]) == set(range(8))
        assert learners[:11] == learners[8:]
        assert sorted(Counter(learners).values()) == [2] * 5 + [3] * 3
        assert len(lineups) > 1
        assert set().union(*lineups) == {p.name for p in pool}
    assert all(type(s) is int and 0 <= s < 2**64 for s in seeds)
    assert len(seeds) == len(set(seeds))


@pytest.mark.parametrize("bad", [
    {"name": ""}, {"name": "learner"}, {"name": " Eval-0"}, {"name": "a/b"},
    {"name": None}, {"kind": "live"}, {"kind": []}, {"sha256": None},
    {"sha256": "A" * 64}, {"sha256": "g" * 64}, {"sha256": "0" * 63},
    {"sha256": "0" * 64 + "\n"},
])
def test_noncanonical_identity(bad):
    with pytest.raises(ValueError):
        replace(EVAL[0], **bad)


@pytest.mark.parametrize("existing", [TRAIN[0], EVAL[0]])
def test_duplicate_name_or_aliased_content_even_across_kinds(existing):
    with pytest.raises(ValueError, match="duplicate opponent name"):
        League(TRAIN + (replace(existing, sha256="1" * 64),), EVAL)
    with pytest.raises(ValueError, match="aliased opponent content"):
        League(TRAIN + (replace(existing, name="alias", kind="checkpoint"),), EVAL)


def test_verify_exact_policy_bytes():
    EVAL[0].verify_content(b"eval-0")
    TRAIN[1].verify_content(b"train-1")
    for bad in (b"eval-1", bytearray(b"eval-0"), "latest.pt"):
        with pytest.raises(ValueError, match="content mismatch"):
            EVAL[0].verify_content(bad)


@pytest.mark.parametrize("pool", [None, (), TRAIN[:6], TRAIN + ("latest.pt",)])
def test_invalid_population(pool):
    with pytest.raises(ValueError):
        League(pool, EVAL)


@pytest.mark.parametrize("bad", [
    {"split": "test"}, {"split": None}, {"count": 0}, {"count": True}, {"count": 1.5},
    {"start": -1}, {"start": False}, {"start": 2**64 - 1, "count": 2},
    {"seed": True}, {"seed": -1}, {"seed": 2**64}, {"seed": "42"},
])
def test_invalid_plan(bad):
    with pytest.raises(ValueError):
        LEAGUE.schedule(**(PLAN | bad))


@pytest.mark.parametrize("edit", [
    lambda r: r["lobbies"].pop(),
    lambda r: r["lobbies"][0]["seats"].pop(),
    lambda r: r["lobbies"][0]["seats"][0].update(seat=2),
    lambda r: r["lobbies"][0]["seats"][0].update(seat=True),
    lambda r: r["lobbies"][0]["seats"][0].update(player="learner"),
    lambda r: r["lobbies"][0]["seats"][0].update(player="train-1"),
    lambda r: r["lobbies"][0].update(game_seed=0),
    lambda r: r["population"][0].update(sha256="f" * 64),
    lambda r: r.update(schema="future"),
])
def test_reject_edited_schedule(edit):
    receipt = json.loads(LEAGUE.schedule(**PLAN))
    edit(receipt)
    edited = json.dumps(receipt, sort_keys=True, separators=(",", ":")) + "\n"
    with pytest.raises(ValueError, match="frozen league schedule"):
        LEAGUE.verify(edited, **PLAN)


def test_reject_valid_schedule_from_wrong_plan_or_snapshot():
    for changed in ({"split": "train"}, {"seed": 43}, {"count": 2}, {"start": 1}):
        with pytest.raises(ValueError):
            LEAGUE.verify(LEAGUE.schedule(**(PLAN | changed)), **PLAN)
    other = League(TRAIN, EVAL + (population("extra", 1)[0],))
    with pytest.raises(ValueError):
        other.verify(LEAGUE.schedule(**PLAN), **PLAN)
