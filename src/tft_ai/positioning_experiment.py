"""Reproducible calibration, guided training and untouched evaluation of one matchup."""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import platform
import random
import shutil
import subprocess

from .positioning_task import (TASK_SCHEMA, FixedMatchup, calibrate, confirm_selection, layout,
                               layout_hash, random_layout, summary, teacher_action, write_json)
from .positioning_benchmark import _apply
from .native_api import state_hash
from ._positioning_report import _implementation_identity


def implementation_identity():
    from . import _native
    paths = [Path(__file__), Path(__file__).with_name("positioning_task.py"),
             Path(__file__).with_name("minimal_policy.py"),
             Path(__file__).with_name("positioning_ppo.py"), Path(_native.__file__)]
    files = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
    revision, status = None, None
    source_root = Path(__file__).resolve().parents[2]
    if (source_root / "pyproject.toml").is_file() and (source_root / ".git").exists():
        try:
            revision = subprocess.check_output(["git", "-C", str(source_root), "rev-parse", "HEAD"],
                                               text=True, stderr=subprocess.DEVNULL).strip()
            status = subprocess.check_output(["git", "-C", str(source_root), "status", "--porcelain"],
                                             text=True, stderr=subprocess.DEVNULL).splitlines()
        except (OSError, subprocess.CalledProcessError):
            pass
    return {"files_sha256": files, "engine_implementation": _implementation_identity(),
            "git_revision": revision, "git_status": status,
            "python": platform.python_version(), "platform": platform.platform()}


def restore_task(selection, consent):
    if selection.get("schema") != TASK_SCHEMA or not selection.get("selected"):
        raise ValueError("expected a selected calibrated matchup")
    if selection.get("engine_implementation") != _implementation_identity():
        raise ValueError("loaded engine differs from calibration; reconfirm the frozen target first")
    task = FixedMatchup(selection["scenario"], allow_provisional_numeric=consent)
    if (task.fixed != selection["fixed_input_hash"]
            or state_hash(task.runtime) != state_hash(selection["runtime_identity"])):
        raise ValueError("calibration/native runtime or fixed inputs changed")
    for key, value in selection["seed_mapping"].items():
        root = int(key)
        if value in task.reverse_seeds and task.reverse_seeds[value] != root:
            raise ValueError("calibration contains native seed collisions")
        task.seed_mapping[root] = value
        task.reverse_seeds[value] = root
    return task


def split_layouts(task, counts, seed, excluded):
    observation, mask = task.policy_inputs()
    used = set(excluded)
    result = {}
    for i, (name, count) in enumerate(counts.items()):
        if type(count) is not int or not 1 <= count <= 9000:
            raise ValueError("layout counts must be integers in [1, 9000]")
        rng = random.Random(seed + i)
        entries = []
        for _ in range(count * 200):
            if len(entries) == count:
                break
            candidate = random_layout(observation, mask, rng)
            key = layout_hash(candidate)
            if key not in used:
                used.add(key)
                entries.append(candidate)
        if len(entries) != count:
            raise ValueError("requested split exceeds the available distinct layouts")
        result[name] = entries
    return result


def episode(task, start, seed, target, max_moves, actor=None, *, demonstration=False,
            deterministic=True):
    """Execute complete native episode; forced pass is not a sampled PPO action."""
    if type(max_moves) is not int or max_moves < 1:
        raise ValueError("episode requires a positive integer move budget")
    task.reset(seed, start)
    rows, actions, visited = [], [], set()
    moves, repeats, forced = 0, 0, False
    terminal = None
    for _ in range(max_moves):
        observation, mask = task.policy_inputs()
        key = layout_hash(layout(observation))
        repeats += key in visited
        visited.add(key)
        remaining = max_moves - moves
        if demonstration:
            action = teacher_action(observation, mask, target)
            decision = None
        elif actor is None:
            action, decision = [0], None
        elif hasattr(actor, "act"):
            decision = actor.act(observation, mask, remaining, max_moves,
                                 deterministic=deterministic)
            action = decision["action"]
        else:
            action, decision = actor.select_action(observation, mask), None
        row = {"observation": observation, "legal_action_mask": mask, "action": action,
               "remaining_moves": remaining, "max_moves": max_moves,
               "reward": 0.0, "terminal": False}
        if decision is not None:
            row.update(old_log_prob=decision["log_prob"], old_value=decision["value"])
        rows.append(row)
        actions.append(action)
        if action == [0]:
            final_layout = layout(observation)
            terminal = task.finish(seed)
            break
        result = _apply(task.env, action)
        if result.get("done") is not False or result.get("reward") is not None:
            raise RuntimeError("native move violated the nonterminal reward contract")
        moves += 1
    if terminal is None:
        final_layout = layout(task.env.observe(1))
        terminal = task.finish(seed)
        forced = True
        actions.append([0])
    rows[-1].update(reward=float(terminal["reward"]), terminal=True)
    record = {**terminal, "start_layout_hash": layout_hash(start), "final_layout": final_layout,
              "target_restored": layout_hash(final_layout) == layout_hash(target),
              "moves": moves, "forced_pass": forced, "repeated_states": repeats, "actions": actions}
    return rows, record


def evaluate(task, starts, roots, target, max_moves, actor=None, demonstration=False):
    if len(starts) != len(roots) or len(set(roots)) != len(roots):
        raise ValueError("one unique combat root is required per evaluation start")
    records = [episode(task, start, root, target, max_moves, actor,
                       demonstration=demonstration)[1] for start, root in zip(starts, roots)]
    return {"summary": summary(records), "records": records}


def _rank(report):
    value = report["summary"]
    return value["win_rate"], value["target_restoration_rate"], -value["mean_moves"]


def train(selection_path, output, *, consent=False, train_layouts=256, validation_layouts=64,
          test_layouts=256, max_moves=8, bc_epochs=30, ppo_episodes=512,
          ppo_batch=32, seed=20261218):
    import torch
    from .minimal_policy import vocabularies
    from .positioning_ppo import PositioningActorCritic, behavior_clone, ppo_update
    if (type(max_moves) is not int or max_moves < 1 or type(bc_epochs) is not int or bc_epochs < 1
            or type(ppo_episodes) is not int or not 0 <= ppo_episodes <= 90000
            or type(ppo_batch) is not int or ppo_batch < 1):
        raise ValueError("invalid training budget")
    selection = json.loads(Path(selection_path).read_text())
    task = restore_task(selection, consent)
    target = selection["target_layout"]
    if max_moves <= len(target):
        raise ValueError("move budget must allow all target moves plus a policy-selected pass")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "selection.json", selection)
    task.reset(100000)
    splits = split_layouts(task, {"train": train_layouts, "validation": validation_layouts,
                                "test": test_layouts}, seed, [layout_hash(target)])
    roots = {"demonstration": list(range(200000, 200000 + train_layouts)),
             "validation": list(range(300000, 300000 + validation_layouts)),
             "ppo": list(range(400000, 400000 + ppo_episodes)),
             "test": list(range(600000, 600000 + test_layouts))}
    plan = {"schema": TASK_SCHEMA, "seed": seed, "max_moves": max_moves,
            "bc_epochs": bc_epochs, "ppo_episodes": ppo_episodes, "ppo_batch": ppo_batch,
            "splits": splits, "roots": roots, "implementation": implementation_identity(),
            "torch": str(torch.__version__), "reward": "native:win_loss; gamma=1; no shaping",
            "selection_rule": "validation win rate, then target restoration, then fewer moves",
            "limits": "One fixed matchup; unique owned signatures; no composition generalization claim."}
    write_json(output / "plan.json", plan)
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    observations = [task.env.observe(1)]
    champions, items = vocabularies(observations)
    model = PositioningActorCritic(champions, items)
    print(json.dumps({"stage": "collecting_demonstrations", "episodes": train_layouts}), flush=True)
    demonstrations, demonstration_records = [], []
    for index, (start, root) in enumerate(zip(splits["train"], roots["demonstration"])):
        rows, record = episode(task, start, root, target, max_moves, demonstration=True)
        if not record["target_restored"] or record["forced_pass"]:
            raise RuntimeError("teacher failed to restore the calibrated target")
        demonstrations.extend(rows)
        demonstration_records.append(record)
        if (index + 1) % 64 == 0:
            print(json.dumps({"stage": "demonstrations", "complete": index + 1}), flush=True)
    write_json(output / "demonstrations.json", {"schema": TASK_SCHEMA + ".bc-rows",
               "transitions": demonstrations, "episodes": demonstration_records,
               "note": "Native-validated task rows; not the generic tft.trajectory container."})
    best_path, best_report, best_stage = None, None, None
    candidates = []
    def checkpoint(stage):
        nonlocal best_path, best_report, best_stage
        model.eval()
        report = evaluate(task, splits["validation"], roots["validation"], target, max_moves, model)
        path = output / (stage + ".pt")
        model.save(path, {"stage": stage, "plan_sha256": state_hash(plan),
                         "validation": report["summary"], "seed": seed})
        write_json(output / (stage + "-validation.json"), report)
        candidates.append({"stage": stage, "checkpoint": path.name, "validation": report["summary"]})
        if best_report is None or _rank(report) > _rank(best_report):
            best_path, best_report, best_stage = path, report, stage
        print(json.dumps({"stage": stage, "validation": report["summary"],
                          "best_stage": best_stage}), flush=True)

    history = []
    # Small validation checkpoints, never consult test outcomes during training.
    done = 0
    while done < bc_epochs:
        count = min(10, bc_epochs - done)
        block = behavior_clone(model, demonstrations, epochs=count,
                               lr=.001, batch_size=32, seed=seed + done)
        history.extend({**row, "epoch": row["epoch"] + done} for row in block)
        done += count
        checkpoint("bc-" + str(done))
    write_json(output / "bc-history.json", history)
    bc_best = best_path
    model = PositioningActorCritic.load(bc_best)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)
    rng = random.Random(seed + 10)
    ppo_history, ppo_records = [], []
    for start_index in range(0, ppo_episodes, ppo_batch):
        episodes = []
        for root in roots["ppo"][start_index:start_index + ppo_batch]:
            start = rng.choice(splits["train"])
            rows, record = episode(task, start, root, target, max_moves, model, deterministic=False)
            episodes.append(rows)
            ppo_records.append(record)
        metrics = ppo_update(model, optimizer, episodes, epochs=3,
                             minibatch_size=32, seed=seed + start_index,
                             entropy_coef=.001, target_kl=.02)
        metrics.update(episodes_complete=start_index + len(episodes),
                       batch_win_rate=sum(r["winner"] == 1 for r in ppo_records[-len(episodes):]) / len(episodes))
        ppo_history.append(metrics)
        print(json.dumps({"stage": "ppo", **metrics}), flush=True)
        if ((start_index // ppo_batch + 1) % 4 == 0
                or start_index + len(episodes) == ppo_episodes):
            checkpoint("ppo-" + str(start_index + len(episodes)))
    write_json(output / "ppo-history.json", ppo_history)
    write_json(output / "ppo-episodes.json", ppo_records)
    shutil.copyfile(best_path, output / "best.pt")
    final_implementation = implementation_identity()
    if (final_implementation["files_sha256"] != plan["implementation"]["files_sha256"]
            or final_implementation["engine_implementation"] != plan["implementation"]["engine_implementation"]):
        raise RuntimeError("implementation changed during training")
    chosen = {"schema": TASK_SCHEMA, "stage": best_stage, "checkpoint": "best.pt",
              "plan_sha256": state_hash(plan), "selection_sha256": state_hash(selection),
              "checkpoint_sha256": hashlib.sha256((output / "best.pt").read_bytes()).hexdigest(),
              "bc_checkpoint": bc_best.name,
              "bc_checkpoint_sha256": hashlib.sha256(bc_best.read_bytes()).hexdigest(), "candidates": candidates,
              "selection": "validation only; test untouched", "validation": best_report["summary"],
              "seed_mapping": task.seed_mapping, "native_combats": task.combat_calls,
              "implementation": final_implementation}
    write_json(output / "training.json", chosen)
    return chosen


def test(run, output, *, consent=False):
    from .policies import FrontlinePolicy
    from .positioning_ppo import PositioningActorCritic
    run, output = Path(run), Path(output)
    plan = json.loads((run / "plan.json").read_text())
    chosen = json.loads((run / "training.json").read_text())
    selection = json.loads((run / "selection.json").read_text())
    current_implementation = implementation_identity()
    if (current_implementation["files_sha256"] != chosen["implementation"]["files_sha256"]
            or current_implementation["engine_implementation"] != chosen["implementation"]["engine_implementation"]):
        raise ValueError("evaluation implementation differs from the frozen training run")
    if (state_hash(plan) != chosen["plan_sha256"]
            or state_hash(selection) != chosen["selection_sha256"]):
        raise ValueError("frozen training plan or calibrated selection was modified")
    if hashlib.sha256((run / "best.pt").read_bytes()).hexdigest() != chosen["checkpoint_sha256"]:
        raise ValueError("frozen selected checkpoint was modified")
    if hashlib.sha256((run / chosen["bc_checkpoint"]).read_bytes()).hexdigest() != chosen["bc_checkpoint_sha256"]:
        raise ValueError("frozen imitation checkpoint was modified")
    output.mkdir(parents=True, exist_ok=False)
    task = restore_task(selection, consent)
    for root, native in chosen["seed_mapping"].items():
        root = int(root)
        if native in task.reverse_seeds and task.reverse_seeds[native] != root:
            raise ValueError("training contains a native seed collision")
        task.seed_mapping[root], task.reverse_seeds[native] = native, root
    roots, starts = plan["roots"]["test"], plan["splits"]["test"]
    if set(roots) & set(task.seed_mapping):
        raise ValueError("test combat roots were used during calibration or training")
    target, max_moves = selection["target_layout"], plan["max_moves"]
    methods = [("randomized_start", None, False), ("frontline", FrontlinePolicy(), False),
               ("target_teacher", None, True),
               ("imitation", PositioningActorCritic.load(run / chosen["bc_checkpoint"]), False),
               ("selected_model", PositioningActorCritic.load(run / "best.pt"), False)]
    write_json(output / "evaluation-plan.json", {"schema": TASK_SCHEMA,
               "implementation": implementation_identity(), "selected": chosen["stage"],
               "checkpoint_sha256": chosen["checkpoint_sha256"], "test_roots": roots,
               "test_layout_hashes": [layout_hash(value) for value in starts],
               "methods": [name for name, _, _ in methods],
               "note": "Unique independent root per start; paired across policies; no test-time search."})
    reports = {}
    for name, actor, is_teacher in methods:
        report = evaluate(task, starts, roots, target, max_moves, actor, demonstration=is_teacher)
        write_json(output / (name + ".json"), report)
        reports[name] = report
        print(json.dumps({"stage": "test", "policy": name, **report["summary"]}), flush=True)
    base = reports["randomized_start"]
    model = reports["selected_model"]
    reference = reports["target_teacher"]
    gap = reference["summary"]["win_rate"] - base["summary"]["win_rate"]
    gains = [int(a["winner"] == 1) - int(b["winner"] == 1)
             for a, b in zip(model["records"], base["records"])]
    result = {"schema": TASK_SCHEMA, "selected_stage": chosen["stage"],
              "summaries": {name: report["summary"] for name, report in reports.items()},
              "paired_model_improvement": sum(gains) / len(gains),
              "paired_wins_gained": sum(v == 1 for v in gains),
              "paired_wins_lost": sum(v == -1 for v in gains),
              "gap_recovered": ((model["summary"]["win_rate"] - base["summary"]["win_rate"]) / gap
                                if gap > 0 else None),
              "native_combats": task.combat_calls, "native_action_rejections": 0,
              "seed_mapping": task.seed_mapping, "runtime_identity": task.runtime,
              "implementation": implementation_identity(),
              "limits": "Same fixed matchup and provisional simulator; not live TFT or unseen-composition performance."}
    write_json(output / "results.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    calibration = commands.add_parser("calibrate")
    calibration.add_argument("--scenarios", type=Path, nargs="+", required=True)
    calibration.add_argument("--out", type=Path, required=True)
    calibration.add_argument("--layouts", type=int, default=48)
    calibration.add_argument("--allow-provisional-numeric", action="store_true")
    confirmation = commands.add_parser("confirm")
    confirmation.add_argument("--selection", type=Path, required=True)
    confirmation.add_argument("--out", type=Path, required=True)
    confirmation.add_argument("--allow-provisional-numeric", action="store_true")
    training = commands.add_parser("train")
    training.add_argument("--selection", type=Path, required=True)
    training.add_argument("--out", type=Path, required=True)
    for name, default in (("train-layouts", 256), ("validation-layouts", 64), ("test-layouts", 256),
                          ("max-moves", 8), ("bc-epochs", 30), ("ppo-episodes", 512),
                          ("ppo-batch", 32), ("seed", 20261218)):
        training.add_argument("--" + name, type=int, default=default)
    training.add_argument("--allow-provisional-numeric", action="store_true")
    testing = commands.add_parser("evaluate")
    testing.add_argument("--run", type=Path, required=True)
    testing.add_argument("--out", type=Path, required=True)
    testing.add_argument("--allow-provisional-numeric", action="store_true")
    args = vars(parser.parse_args())
    command, consent, out = args.pop("command"), args.pop("allow_provisional_numeric"), args.pop("out")
    if command == "calibrate":
        calibrate(args.pop("scenarios"), out, allow_provisional_numeric=consent, **args)
    elif command == "confirm":
        confirm_selection(args.pop("selection"), out, allow_provisional_numeric=consent)
    elif command == "train":
        train(args.pop("selection"), out, consent=consent, **args)
    else:
        test(args.pop("run"), out, consent=consent)


if __name__ == "__main__":
    main()
