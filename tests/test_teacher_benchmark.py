"""Development-selection tests with controlled outcome receipts, not game rules."""
from copy import deepcopy

import pytest

from tft_ai import teacher_benchmark as teacher


def layout(x):
    return [{"signature": ["a", 1, []], "col": x, "row": 0}]


ROOTS = {"screening": [11, 12], "confirmation": [21, 22], "evaluation": [31, 32]}


class Task:
    original_layout = layout(0)

    def __init__(self, outcomes=None, collision=False):
        self.seed_mapping = {}
        self.calls = []
        self.outcomes = outcomes or {}
        self.collision = collision

    def reset(self, root):
        self.seed_mapping[root] = 42 if self.collision else root + 100

    def policy_inputs(self):
        return {}, {}

    def evaluate_layout(self, target, roots):
        index = target[0]["col"]
        self.calls.append((index, tuple(roots)))
        rows = []
        for root in roots:
            winner, timeout = self.outcomes.get((index, root), (2 if index == 0 else 1, False))
            rows.append({"seed": root, "native_seed": self.seed_mapping[root],
                         "winner": winner, "reward": teacher.REWARDS[winner],
                         "time_limit": timeout})
        return rows


@pytest.fixture
def proposals(monkeypatch):
    def install():
        seq = iter([layout(0), layout(1), layout(1), layout(2)])
        monkeypatch.setattr(teacher, "random_layout", lambda *args: next(seq))
    install()
    return install


def select(task, ledger=None):
    if ledger is None:
        ledger = {}
    plan = teacher.select_teacher(task, roots=ROOTS, admission_root=1,
                                  candidates=3, proposal_seed=7, ledger=ledger)
    return plan, ledger


def test_screen_confirm_and_eval_are_separate(proposals):
    task = Task()
    plan, ledger = select(task)
    assert plan["selected_index"] == 1
    assert plan["methods"] == {"authored": 0, "random": 1, "sampled_teacher": 1}
    assert plan["selection_combats"] == 10
    assert len(set(plan["layout_hashes"])) == 3
    assert len(ledger) == 7
    assert all(not set(roots) & set(ROOTS["evaluation"]) for _, roots in task.calls)
    before = deepcopy(plan)
    results = teacher.evaluate_frozen(task, plan, ledger)
    assert plan == before
    # Teacher and random refer to the same layout: only one evaluation run.
    assert results["actual_combats"] == 4
    assert results["teacher_vs_authored"]["mean_score_delta"] == 1
    assert results["teacher_vs_random"]["mean_score_delta"] == 0
    assert task.calls[-2:] == [(0, (31, 32)), (1, (31, 32))]


@pytest.mark.parametrize("overrides,reason", [
    ({(1, 21): (2, False), (1, 22): (2, False)}, "no-confirmed-improvement"),
    ({(0, 11): (2, True)}, "censored-reference-or-confirmation"),
    ({(1, 22): (1, True)}, "censored-reference-or-confirmation"),
    ({(1, 11): (1, True), (2, 12): (1, True)}, "no-uncensored-alternative"),
])
def test_uncertain_or_failed_improvement_retains_authored(proposals, overrides, reason):
    task = Task(overrides)
    plan, _ = select(task)
    assert plan["selected_index"] == 0
    assert plan["selection_reason"] == reason


def test_screening_ties_do_not_switch_baseline(proposals):
    task = Task({(0, 11): (1, False), (0, 12): (1, False)})
    plan, _ = select(task)
    assert plan["selected_index"] == 0


def test_disjoint_native_roots_required_before_first_combat(proposals):
    task = Task(collision=True)
    with pytest.raises(ValueError, match="colli"):
        select(task)
    assert task.calls == []
    with pytest.raises(ValueError, match="root reused"):
        select(Task(), {"1": 101})


def test_bad_terminal_receipts_rejected(proposals):
    task = Task()
    original = task.evaluate_layout
    def wrong(target, roots):
        result = original(target, roots)
        result[0]["native_seed"] += 1
        return result
    task.evaluate_layout = wrong
    with pytest.raises(RuntimeError, match="unpaired"):
        select(task)


def test_censored_evaluation_reported_and_paired(proposals):
    task = Task({(1, 31): (1, True), (1, 32): (2, False)})
    plan, ledger = select(task)
    result = teacher.evaluate_frozen(task, plan, ledger)
    assert result["summaries"]["sampled_teacher"]["censored"] == 1
    delta = result["teacher_vs_authored"]
    assert delta["pairs"] == 2
    assert delta["completed_pairs"] == 1 and delta["excluded_pairs"] == 1
    assert delta["mean_score_delta"] == 0
    with pytest.raises(ValueError, match="pairs"):
        teacher.paired_difference(result["records"]["random"][::-1], result["records"]["authored"])


def test_changed_frozen_layout_fails_before_eval(proposals):
    task = Task()
    plan, ledger = select(task)
    plan["layouts"][1][0]["row"] = 1
    with pytest.raises(ValueError, match="changed"):
        teacher.evaluate_frozen(task, plan, ledger)


def test_budget_and_consent_fail_before_native():
    with pytest.raises(ValueError, match="consent"):
        teacher.run({}, "/unused")
    with pytest.raises(ValueError, match="budget"):
        teacher.run({}, "/unused", consent=True, groups=16, candidates=32,
                    screening=32, confirmation=64, evaluation=128)


def test_run_freezes_all_train_cases_before_any_evaluation(monkeypatch, tmp_path):
    events = []
    expected_roots = {}
    seed = 20261221

    class Factory:
        def __init__(self, pool):
            assert pool["counts"]["train"] == 2

        def spec(self, split, index):
            assert split == "train"
            case_id = f"train-{index:08d}"
            expected_roots[case_id] = teacher._roots(seed, case_id, 1, 1, 2)
            return {"id": case_id, "index": index, "split": split}

        def scenario(self, spec):
            return {"case": spec["id"]}

    class RunTask(Task):
        def __init__(self, scenario, *, allow_provisional_numeric, admission_seed):
            super().__init__()
            assert allow_provisional_numeric is True
            self.case = scenario["case"]
            self.fixed = "fixed-" + self.case
            self.runtime = {"fixture": True}

        def reset(self, root):
            self.seed_mapping[root] = root % (1 << 32)

        def evaluate_layout(self, target, roots):
            for root in roots:
                self.reset(root)
            events.append((self.case, tuple(roots)))
            return super().evaluate_layout(target, roots)

    monkeypatch.setattr(teacher, "MatchupFactory", Factory)
    monkeypatch.setattr(teacher, "FixedMatchup", RunTask)
    monkeypatch.setattr(teacher, "random_layout", lambda *_: layout(1))
    monkeypatch.setattr(teacher, "identity",
                        lambda: {"files_sha256": {}, "engine_implementation": {"fixture": True}})
    out = tmp_path / "audit"
    report = teacher.run({"counts": {"train": 2}}, out, consent=True,
                         groups=2, candidates=2, screening=1, confirmation=1,
                         evaluation=2, seed=seed)
    evaluation_events = [i for i, (case, roots) in enumerate(events)
                         if set(roots) & set(expected_roots[case]["evaluation"])]
    assert evaluation_events == list(range(8, 12))
    assert report["actual_combats"] == 16
    assert report["combat_budget_upper_bound"] == 20
    assert report["teacher_vs_authored"]["mean_case_delta"] == 1
    assert {p.name for p in out.iterdir()} == {
        "config.json", "pool.json", "frozen-selection.json", "seed-receipts.json", "results.json",
    }
    with pytest.raises(FileExistsError):
        teacher.run({"counts": {"train": 2}}, out, consent=True,
                    groups=2, candidates=2, screening=1, confirmation=1, evaluation=2, seed=seed)
