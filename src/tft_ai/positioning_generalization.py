"""Train small positioning policies with whole-roster holdouts and native combat.

Synthetic source-pinned inputs are prepared by generate_positioning_generalization.
Only training scenarios receive searched demonstration targets. Validation selects
checkpoints; the test command authenticates the frozen winner before any test fight.
"""
from __future__ import annotations

import argparse
from collections import OrderedDict, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
import gzip
import hashlib
import io
import json
import multiprocessing
import os
from pathlib import Path
import random
import shutil
import time

from .positioning_experiment import episode, implementation_identity
from .positioning_task import FixedMatchup, layout_hash, random_layout, write_json
from .native_api import state_hash

SCHEMA = "tft.positioning-generalization.v1"
CORPUS_SCHEMA = "tft.positioning-generalization-corpus.v1"
SPLITS = ("train", "validation", "test")
_TASKS = OrderedDict()


def seed_for(namespace, case_id, stream, index=0):
    """Independent deterministic uint64 streams, unrelated to outcomes/order."""
    if type(namespace) is not int or namespace < 0 or type(index) is not int or index < 0:
        raise ValueError("seed namespace and index must be nonnegative integers")
    if not isinstance(case_id, str) or not case_id or not isinstance(stream, str) or not stream:
        raise ValueError("seed streams require explicit nonempty case and purpose names")
    encoded = json.dumps([SCHEMA, namespace, case_id, stream, index], separators=(",", ":"))
    return int.from_bytes(hashlib.sha256(encoded.encode()).digest()[:8], "big")


def merge_seed_mapping(ledger, mapping):
    """Check native collisions globally, including across worker processes."""
    reverse = {int(native): int(root) for root, native in ledger.items()}
    if len(reverse) != len(ledger):
        raise ValueError("existing ledger contains native seed collisions")
    for root, native in mapping.items():
        root = int(root)
        if type(native) is not int or not 0 <= native < (1 << 32) or not 0 <= root < (1 << 64):
            raise ValueError("invalid root/native seed mapping")
        if str(root) in ledger and ledger[str(root)] != native:
            raise ValueError("one root produced different native seeds")
        if native in reverse and reverse[native] != root:
            raise ValueError("distinct roots collide in the native combat stream")
        ledger[str(root)], reverse[native] = native, root


def validate_corpus(corpus, scenarios):
    """Recompute both actual roster keys; metadata alone cannot certify a split."""
    if corpus.get("schema") != CORPUS_SCHEMA:
        raise ValueError("unsupported generalization corpus")
    rosters, keys = {}, {}
    for row in corpus["rosters"]:
        key = tuple(sorted(row["champions"]))
        if (row["id"] in rosters or key in keys or row["split"] not in SPLITS
                or not key or len(key) != len(set(key))):
            raise ValueError("invalid or overlapping roster partitions")
        rosters[row["id"]], keys[key] = row, row["split"]
    seen = set()
    identities = {split: set() for split in SPLITS}
    actual_rosters = {split: set() for split in SPLITS}
    for case in corpus["scenarios"]:
        cid, split = case["id"], case["split"]
        if cid in seen or split not in SPLITS or cid not in scenarios:
            raise ValueError("duplicate, missing or invalid scenario")
        seen.add(cid)
        scenario = scenarios[cid]
        if (scenario.get("ruleset") != corpus["ruleset"]
                or scenario.get("ruleset", {}).get("set") != 19
                or scenario.get("bundleSha256") != corpus["bundleSha256"]
                or len(scenario.get("teams", [])) != 2):
            raise ValueError("scenario changed its source-pinned Set 19 identity")
        for team, field in zip(scenario["teams"], ("own_roster", "opponent_roster")):
            key = tuple(sorted(unit["champion"] for unit in team["units"]))
            declared = rosters.get(case[field])
            if (not declared or declared["split"] != split
                    or key != tuple(sorted(declared["champions"]))):
                raise ValueError("actual scenario roster differs from its declared split")
            # This version deliberately narrows the observation context to small
            # unique-unit boards without equipment or caller stat overrides.
            if not 3 <= len(key) <= 5 or len(key) != len(set(key)):
                raise ValueError("generalization v1 requires 3-5 distinct champions")
            for unit in team["units"]:
                if (unit.get("star") not in (1, 2)
                        or set(unit) - {"id", "champion", "star", "position"}):
                    raise ValueError("generalization v1 excludes equipment and unit overrides")
            identities[split].update(key)
            actual_rosters[split].add(key)
    if seen != set(scenarios) or not all(actual_rosters.values()):
        raise ValueError("corpus must contain exactly its declared nonempty partitions")
    for i, split in enumerate(SPLITS):
        for other in SPLITS[i + 1:]:
            if actual_rosters[split] & actual_rosters[other]:
                raise ValueError("actual roster leakage across partitions")
    unknown = (identities["validation"] | identities["test"]) - identities["train"]
    if unknown:
        raise ValueError("held-out identities absent from training: " + ", ".join(sorted(unknown)))
    return {"champions": sorted(identities["train"]), "items": [],
            "unknown_validation_test_champions": [],
            "rosters": {s: len(v) for s, v in actual_rosters.items()},
            "scenarios": {s: sum(c["split"] == s for c in corpus["scenarios"]) for s in SPLITS}}


def _read_case(directory, case):
    relative = Path(case["file"])
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("scenario file must stay inside its corpus")
    raw = (Path(directory) / relative).read_bytes()
    if hashlib.sha256(raw).hexdigest() != case["sha256"]:
        raise ValueError("frozen scenario hash changed: " + case["id"])
    return json.loads(raw)


def load_corpus(directory):
    directory = Path(directory).resolve()
    corpus = json.loads((directory / "corpus.json").read_text())
    scenarios = {case["id"]: _read_case(directory, case) for case in corpus["scenarios"]}
    coverage = validate_corpus(corpus, scenarios)
    return corpus, coverage


def identity():
    value = implementation_identity()
    for path in (Path(__file__), Path(__file__).with_name("positioning_transformer.py"),
                 Path(__file__).with_name("positioning_ablation.py")):
        value["files_sha256"][path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return value


def _same_implementation(expected):
    current = identity()
    if (current["files_sha256"] != expected["files_sha256"]
            or current["engine_implementation"] != expected["engine_implementation"]):
        raise ValueError("experiment implementation changed; start a new run")
    return current


def _write_gzip(path, value):
    with gzip.open(path, "xt", encoding="utf-8") as stream:
        json.dump(value, stream, separators=(",", ":"), allow_nan=False)


def _worker_init():
    # Native startup notes are repetitive, not per-episode evidence. Failures
    # propagate through futures with their traceback; stderr remains visible.
    fd = os.open(os.devnull, os.O_WRONLY)
    os.dup2(fd, 1)
    os.close(fd)
    import torch
    torch.set_num_threads(1)


def _pool(workers):
    if type(workers) is not int or not 1 <= workers <= 4:
        raise ValueError("use one to four bounded CPU worker processes")
    return ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
                               initializer=_worker_init)


def _task(directory, case, consent, namespace):
    key = (directory, case["id"], case["sha256"], consent, namespace)
    if key not in _TASKS:
        task = FixedMatchup(_read_case(directory, case), allow_provisional_numeric=consent,
                            admission_seed=seed_for(namespace, case["id"], "admission"))
        task.reset(seed_for(namespace, case["id"], "admission"))
        task.generalization_initial_inputs = task.policy_inputs()
        _TASKS[key] = task
        while len(_TASKS) > 8:
            _TASKS.popitem(last=False)
    task = _TASKS[key]
    _TASKS.move_to_end(key)
    if "fixed_input_hash" in case:
        if (task.fixed != case["fixed_input_hash"]
                or state_hash(task.runtime) != state_hash(case["runtime_identity"])):
            raise ValueError("prepared native input/runtime identity changed")
    return task


def _unique_layouts(task, count, seed, excluded=()):
    obs, mask = task.policy_inputs()
    rng, seen, result = random.Random(seed), set(excluded), []
    for _ in range(count * 200 + 1):
        if len(result) == count:
            return result
        candidate = random_layout(obs, mask, rng)
        key = layout_hash(candidate)
        if key not in seen:
            result.append(candidate)
            seen.add(key)
    raise ValueError("could not draw enough unique native-legal placements")


def _score(records):
    return sum({1: 1.0, 0: .5, 2: 0.0}[r["winner"]] for r in records) / len(records)


def _search_target(task, namespace, cid, candidates, screening, confirmation):
    task.reset(seed_for(namespace, cid, "admission"))
    proposed = [deepcopy(task.original_layout)] + _unique_layouts(
        task, candidates - 1, seed_for(namespace, cid, "teacher-layout"),
        [layout_hash(task.original_layout)])
    roots = [seed_for(namespace, cid, "teacher-screen", i) for i in range(screening)]
    screened = [task.evaluate_layout(candidate, roots) for candidate in proposed]
    # Always reconfirm the authored baseline. Screening noise must not remove
    # it; ties retain that simple layout instead of an arbitrary random target.
    alternative = max(range(1, candidates), key=lambda i: (_score(screened[i]), -i))
    confirm_roots = [seed_for(namespace, cid, "teacher-confirm", i) for i in range(confirmation)]
    confirmed = {i: task.evaluate_layout(proposed[i], confirm_roots) for i in (0, alternative)}
    winner = alternative if _score(confirmed[alternative]) > _score(confirmed[0]) else 0
    return proposed[winner], {"candidate_layouts": proposed, "screening": screened,
                              "confirmation": {str(i): rows for i, rows in confirmed.items()},
                              "selected_index": winner}


def _prepare_case(job):
    case, config = job["case"], job["config"]
    task = _task(job["corpus"], case, job["consent"], config["seed"])
    target, search = None, None
    if case["split"] == "train":
        target, search = _search_target(task, config["seed"], case["id"],
                                        config["candidates"], config["screening"], config["confirmation"])
        task.reset(seed_for(config["seed"], case["id"], "admission"))
    count = {"train": config["train_starts"], "validation": config["validation_starts"],
             "test": config["test_starts"]}[case["split"]]
    starts = _unique_layouts(task, count, seed_for(config["seed"], case["id"], "starts"),
                             [layout_hash(task.original_layout)] + ([layout_hash(target)] if target else []))
    return {**case, "fixed_input_hash": task.fixed, "runtime_identity": task.runtime,
            "original_layout": task.original_layout, "target": target, "teacher": search,
            "starts": starts, "seed_mapping": {str(root): native for root, native in task.seed_mapping.items()},
            "native_combats": task.combat_calls}


def _rollout(job):
    from .policies import FrontlinePolicy
    actor = None
    if job.get("weights") is not None:
        from .positioning_transformer import load_model
        actor = load_model(io.BytesIO(job["weights"]))
    if job["mode"] == "frontline":
        actor = FrontlinePolicy()
    result, ledger = [], {}
    for spec in job["specs"]:
        case = spec["case"]
        task = _task(job["corpus"], case, job["consent"], job["namespace"])
        start = spec.get("start")
        if start is None:
            obs, mask = task.generalization_initial_inputs
            start = random_layout(obs, mask, random.Random(seed_for(
                job["namespace"], case["id"], "ppo-layout", spec["index"])))
        if not job["deterministic"]:
            import torch
            torch.manual_seed(seed_for(job["namespace"], case["id"], "policy-sampling", spec["index"]))
        demonstration = job["mode"] in ("teacher", "authored")
        if job["mode"] == "teacher" and case["split"] != "train":
            raise ValueError("searched imitation targets are training-only")
        target = case["target"] if job["mode"] == "teacher" else case["original_layout"]
        rows, record = episode(task, start, spec["root"], target, job["max_moves"], actor,
                               demonstration=demonstration, deterministic=job["deterministic"])
        if demonstration and (not record["target_restored"] or record["forced_pass"]):
            raise RuntimeError("native teacher did not reach its frozen target")
        record.update(case_id=case["id"], own_roster=case["own_roster"],
                      opponent_roster=case["opponent_roster"], variant=case["variant"],
                      team_size=case["teamSizes"][0], index=spec["index"])
        result.append({"record": record, "rows": rows if job["collect"] else None})
        merge_seed_mapping(ledger, task.seed_mapping)
    return {"episodes": result, "seed_mapping": ledger}


def _run_job(job):
    try:
        return _prepare_case(job) if job["kind"] == "prepare" else _rollout(job)
    except Exception as error:
        name = job.get("case", {}).get("id", job.get("label", "rollout"))
        raise RuntimeError(name + ": " + str(error)) from error


def _jobs(pool, jobs, label, on_result=None):
    futures = {pool.submit(_run_job, job): i for i, job in enumerate(jobs)}
    outputs = [None] * len(jobs)
    try:
        for completed, future in enumerate(as_completed(futures), 1):
            index, result = futures[future], future.result()
            outputs[index] = result
            if on_result is not None:
                on_result(result, index)
            if label == "prepare" and (completed % 8 == 0 or completed == len(jobs)):
                print(json.dumps({"stage": label, "complete": completed, "total": len(jobs)}), flush=True)
    except BaseException:
        for future in futures:
            future.cancel()
        raise
    return outputs


def prepare(corpus_directory, output, *, consent=False, workers=4, seed=2026121802,
            candidates=12, screening=3, confirmation=4, train_starts=4,
            validation_starts=2, test_starts=8, resume=False):
    counts = (screening, confirmation, train_starts, validation_starts, test_starts)
    if any(type(v) is not int or not 1 <= v <= 1000 for v in counts) or not 2 <= candidates <= 1000:
        raise ValueError("invalid preparation budget")
    corpus_directory, output = Path(corpus_directory).resolve(), Path(output)
    corpus, coverage = load_corpus(corpus_directory)
    config = dict(seed=seed, candidates=candidates, screening=screening, confirmation=confirmation,
                  train_starts=train_starts, validation_starts=validation_starts, test_starts=test_starts)
    plan = {"schema": SCHEMA, "corpus": str(corpus_directory), "corpus_sha256": state_hash(corpus),
            "coverage": coverage, "config": config, "implementation": identity(),
            "selection": "All cases retained; searched targets only on training rosters; holdouts get no fights."}
    if resume:
        previous = json.loads((output / "prepare-plan.json").read_text())
        _same_implementation(previous["implementation"])
        if any(previous[k] != plan[k] for k in ("schema", "corpus", "corpus_sha256", "coverage", "config")):
            raise ValueError("resume parameters differ from the frozen preparation plan")
        if (output / "prepared.json").exists():
            raise ValueError("preparation already completed; use its existing evidence")
        plan = previous
    else:
        output.mkdir(parents=True, exist_ok=False)
        (output / "case-progress").mkdir()
        write_json(output / "prepare-plan.json", plan)
    ledger, cases, combats = {}, [None] * len(corpus["scenarios"]), 0
    started = time.monotonic()
    with _pool(workers) as pool:
        jobs = []
        for index, case in enumerate(corpus["scenarios"]):
            path = output / "case-progress" / (str(index).zfill(6) + ".json")
            if resume and path.exists():
                saved = json.loads(path.read_text())
                result = saved["result"]
                if (saved["plan_sha256"] != state_hash(plan)
                        or saved["result_sha256"] != state_hash(result)
                        or any(result[k] != v for k, v in case.items())):
                    raise ValueError("saved preparation case changed")
                cases[index] = result
            else:
                jobs.append({"kind": "prepare", "corpus": str(corpus_directory), "case": case,
                             "config": config, "consent": consent, "index": index})
        def retain(result, index):
            position = jobs[index]["index"]
            if state_hash(result) != state_hash(json.loads(json.dumps(result, allow_nan=False))):
                raise ValueError("preparation evidence changes identity across JSON serialization")
            write_json(output / "case-progress" / (str(position).zfill(6) + ".json"),
                       {"plan_sha256": state_hash(plan), "result_sha256": state_hash(result), "result": result})
            cases[position] = result
        _jobs(pool, jobs, "prepare", retain)
        for result in cases:
            merge_seed_mapping(ledger, result["seed_mapping"])
            combats += result["native_combats"]
    _same_implementation(plan["implementation"])
    write_json(output / "cases.json", cases)
    prepared = {"schema": SCHEMA, "plan_sha256": state_hash(plan), "cases_sha256": state_hash(cases),
                "seed_mapping": ledger, "native_combats": combats,
                "seconds": time.monotonic() - started}
    write_json(output / "prepared.json", prepared)
    print(json.dumps({"stage": "prepared", "cases": len(cases), "native_combats": combats,
                      "seconds": prepared["seconds"]}), flush=True)
    return prepared


def _load_prepared(directory):
    directory = Path(directory).resolve()
    plan = json.loads((directory / "prepare-plan.json").read_text())
    prepared = json.loads((directory / "prepared.json").read_text())
    cases = json.loads((directory / "cases.json").read_text())
    if (state_hash(plan) != prepared["plan_sha256"] or state_hash(cases) != prepared["cases_sha256"]):
        raise ValueError("prepared plan or cases changed")
    corpus, coverage = load_corpus(plan["corpus"])
    if state_hash(corpus) != plan["corpus_sha256"] or coverage != plan["coverage"]:
        raise ValueError("frozen corpus changed")
    _same_implementation(plan["implementation"])
    return plan, prepared, cases


def _pair_key(record):
    return (record["case_id"], record["seed"], record["native_seed"], record["start_layout_hash"])


def aggregate(records, baseline=None, *, bootstrap_seed=0):
    """Equal A-roster means, with descriptive A-cluster bootstrap intervals.

    The finite synthetic corpus reuses B rosters; these are not independent
    samples of real TFT opponents and the intervals do not claim that they are.
    """
    if not records:
        raise ValueError("cannot summarize an empty evaluation")
    indexed = {_pair_key(r): r for r in records}
    if len(indexed) != len(records):
        raise ValueError("duplicate paired episode")
    reference = None
    if baseline is not None:
        reference = {_pair_key(r): r for r in baseline}
        if len(reference) != len(baseline) or reference.keys() != indexed.keys():
            raise ValueError("paired evaluation inputs, starts or native seeds differ")
    grouped = defaultdict(lambda: defaultdict(list))
    for record in records:
        grouped[record["own_roster"]][record["case_id"]].append(record)
    groups = {}
    for roster, cases in sorted(grouped.items()):
        means, wins, deltas = [], [], []
        for rows in cases.values():
            means.append(_score(rows))
            wins.append(sum(r["winner"] == 1 for r in rows) / len(rows))
            if reference is not None:
                deltas.append(_score(rows) - _score([reference[_pair_key(r)] for r in rows]))
        groups[roster] = {"score": sum(means) / len(means), "win_rate": sum(wins) / len(wins),
                          "delta_score": sum(deltas) / len(deltas) if deltas else None}
    def interval(values):
        rng = random.Random(bootstrap_seed)
        samples = sorted(sum(rng.choices(values, k=len(values))) / len(values) for _ in range(2000))
        return [samples[49], samples[1949]]
    scores, wins = [g["score"] for g in groups.values()], [g["win_rate"] for g in groups.values()]
    result = {"episodes": len(records), "roster_groups": len(groups),
              "wins": sum(r["winner"] == 1 for r in records),
              "draws": sum(r["winner"] == 0 for r in records),
              "losses": sum(r["winner"] == 2 for r in records),
              "win_rate": sum(r["winner"] == 1 for r in records) / len(records),
              "macro_roster_score": sum(scores) / len(scores),
              "macro_roster_win_rate": sum(wins) / len(wins),
              "macro_roster_score_cluster95": interval(scores),
              "mean_moves": sum(r["moves"] for r in records) / len(records),
              "forced_pass_rate": sum(r["forced_pass"] for r in records) / len(records),
              "mean_repeated_states": sum(r["repeated_states"] for r in records) / len(records),
              "time_limits": sum(r.get("time_limit", False) for r in records),
              "groups": groups,
              "uncertainty_scope": "Descriptive resampling of A rosters in this finite corpus; B rosters reused."}
    if reference is not None:
        delta = [g["delta_score"] for g in groups.values()]
        result.update(macro_roster_score_delta=sum(delta) / len(delta),
                      macro_roster_score_delta_cluster95=interval(delta),
                      paired_wins_gained=sum(r["winner"] == 1 and reference[k]["winner"] != 1
                                            for k, r in indexed.items()),
                      paired_wins_lost=sum(r["winner"] != 1 and reference[k]["winner"] == 1
                                          for k, r in indexed.items()))
    return result


def _brief(value):
    return {k: v for k, v in value.items() if k not in ("groups", "uncertainty_scope")}


def _specs(cases, namespace, stream):
    return [{"case": case, "start": start, "root": seed_for(namespace, case["id"], stream, i),
             "index": i} for case in cases for i, start in enumerate(case["starts"])]


def _weights(model):
    if model is None:
        return None
    buffer = io.BytesIO()
    model.save(buffer)
    return buffer.getvalue()


def _collect(pool, workers, plan, specs, mode, max_moves, ledger, *, model=None,
             deterministic=True, collect=False, consent=False):
    if not specs:
        raise ValueError("empty episode collection")
    weights = _weights(model)
    jobs = [{"kind": "rollout", "label": mode, "corpus": plan["corpus"],
             "namespace": plan["config"]["seed"], "consent": consent, "max_moves": max_moves,
             "specs": specs[i::workers], "mode": mode, "weights": weights,
             "deterministic": deterministic, "collect": collect}
            for i in range(min(workers, len(specs)))]
    results = _jobs(pool, jobs, mode)
    episodes = []
    for result in results:
        merge_seed_mapping(ledger, result["seed_mapping"])
        episodes.extend(result["episodes"])
    order = {(s["case"]["id"], s["root"]): i for i, s in enumerate(specs)}
    episodes.sort(key=lambda e: order[(e["record"]["case_id"], e["record"]["seed"])])
    return [e["record"] for e in episodes], [e["rows"] for e in episodes] if collect else []


def _rank(report):
    return report["macro_roster_score"], -report["forced_pass_rate"], -report["mean_moves"]


def train(prepared_directory, output, *, consent=False, workers=4, max_moves=8,
          bc_epochs=30, ppo_episodes=4096, ppo_batch=128, seed=2026121803,
          variant="mlp", device="cpu"):
    import torch
    from .positioning_ppo import behavior_clone, ppo_update
    from .positioning_transformer import VARIANTS, catalog_semantics, make_model, load_model
    if variant not in VARIANTS or device not in ("cpu", "cuda"):
        raise ValueError("invalid architecture or training device")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA explicitly requested but unavailable; install CUDA PyTorch")
    if (type(max_moves) is not int or max_moves < 6 or type(bc_epochs) is not int or bc_epochs < 1
            or type(ppo_episodes) is not int or not 0 <= ppo_episodes <= 100000
            or type(ppo_batch) is not int or ppo_batch < 1):
        raise ValueError("invalid bounded training configuration")
    prep_plan, prepared, cases = _load_prepared(prepared_directory)
    semantics = catalog_semantics(prep_plan["coverage"]["champions"]) if variant.endswith("-semantic") else None
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    train_cases = [c for c in cases if c["split"] == "train"]
    val_cases = [c for c in cases if c["split"] == "validation"]
    namespace = prep_plan["config"]["seed"]
    plan = {"schema": SCHEMA, "prepared_directory": str(Path(prepared_directory).resolve()),
            "prepared_sha256": state_hash(prepared), "seed": seed, "max_moves": max_moves,
            "bc_epochs": bc_epochs, "ppo_episodes": ppo_episodes, "ppo_batch": ppo_batch,
            "coverage": prep_plan["coverage"], "implementation": identity(),
            "workers": workers, "bc_optimizer": {"kind": "Adam", "lr": .001, "batch_size": 32},
            "ppo_optimizer": {"kind": "Adam", "lr": .0001, "epochs": 3, "minibatch_size": 32,
                              "entropy_coef": .001, "target_kl": .02, "gamma": 1., "gae_lambda": .95},
            "torch": str(torch.__version__), "model_variant": variant, "device": device,
            "semantic_features": semantics, "initialization": "fresh random weights, training vocabulary only",
            "reward": "native terminal win/loss, gamma=1, no shaping",
            "selection": "validation macro A-roster score, then fewer forced passes, then fewer moves",
            "ppo_starts": "fresh uniform native-legal A layouts; balanced shuffled training cases",
            "test": "no test combats until evaluate authenticates frozen selected checkpoint"}
    write_json(output / "plan.json", plan)
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    model = make_model(variant, plan["coverage"]["champions"], [], semantics).to(device)
    ledger = dict(prepared["seed_mapping"])
    candidates, bc_history, ppo_history, ppo_records = [], [], [], []
    best_path, best_report, best_stage = None, None, None
    started, combats = time.monotonic(), 0
    with _pool(workers) as pool:
        print(json.dumps({"stage": "collecting_demonstrations", "cases": len(train_cases)}), flush=True)
        records, episodes = _collect(pool, workers, prep_plan,
            _specs(train_cases, namespace, "demonstration"), "teacher", max_moves, ledger,
            collect=True, consent=consent)
        demonstrations = [row for rows in episodes for row in rows]
        combats += len(records)
        _write_gzip(output / "demonstrations.json.gz", {"episodes": records, "transitions": demonstrations})
        del episodes
        val_specs = _specs(val_cases, namespace, "validation")
        baseline, _ = _collect(pool, workers, prep_plan, val_specs, "randomized_start", max_moves,
                                ledger, consent=consent)
        authored, _ = _collect(pool, workers, prep_plan, val_specs, "authored", max_moves,
                                ledger, consent=consent)
        combats += len(baseline) + len(authored)
        write_json(output / "validation-baselines.json", {"randomized_start": baseline, "authored": authored,
                   "summary": {"randomized_start": aggregate(baseline), "authored": aggregate(authored, baseline)}})
        print(json.dumps({"stage": "demonstrations_ready", "episodes": len(records),
                          "transitions": len(demonstrations), "validation_random": _brief(aggregate(baseline)),
                          "validation_authored": _brief(aggregate(authored, baseline))}), flush=True)

        def checkpoint(stage):
            nonlocal best_path, best_report, best_stage, combats
            model.eval()
            measured, _ = _collect(pool, workers, prep_plan, val_specs, "model", max_moves, ledger,
                                   model=model, consent=consent)
            combats += len(measured)
            report = aggregate(measured, baseline)
            path = output / (stage + ".pt")
            model.save(path, {"stage": stage, "plan_sha256": state_hash(plan)})
            write_json(output / (stage + "-validation.json"), {"summary": report, "records": measured})
            candidates.append({"stage": stage, "checkpoint": path.name, "validation": report})
            if best_report is None or _rank(report) > _rank(best_report):
                best_path, best_report, best_stage = path, report, stage
            print(json.dumps({"stage": stage, "validation": _brief(report), "best_stage": best_stage}), flush=True)

        optimizer = torch.optim.Adam(model.parameters(), lr=.001)
        for epoch in range(bc_epochs):
            history = behavior_clone(model, demonstrations, epochs=1, batch_size=32,
                                     seed=seed, optimizer=optimizer, epoch_offset=epoch)
            bc_history.extend(history)
            print(json.dumps({"stage": "behavior_cloning", **history[0]}), flush=True)
            if (epoch + 1) % 10 == 0 or epoch + 1 == bc_epochs:
                checkpoint("bc-" + str(epoch + 1))
        write_json(output / "bc-history.json", bc_history)
        bc_best = best_path
        del demonstrations
        model = load_model(bc_best, device)
        optimizer = torch.optim.Adam(model.parameters(), lr=.0001)
        rng, schedule = random.Random(seed + 1), []
        while len(schedule) < ppo_episodes:
            cycle = list(train_cases)
            rng.shuffle(cycle)
            schedule.extend(cycle)
        for offset in range(0, ppo_episodes, ppo_batch):
            selected = schedule[offset:min(ppo_episodes, offset + ppo_batch)]
            specs = [{"case": case, "index": i, "root": seed_for(namespace, case["id"], "ppo", i)}
                     for i, case in enumerate(selected, offset)]
            records, episodes = _collect(pool, workers, prep_plan, specs, "model", max_moves, ledger,
                                          model=model, deterministic=False, collect=True, consent=consent)
            combats += len(records)
            ppo_records.extend(records)
            metrics = ppo_update(model, optimizer, episodes, epochs=3, minibatch_size=32,
                                 seed=seed + offset, entropy_coef=.001, target_kl=.02)
            metrics.update(episodes_complete=offset + len(selected), batch_score=_score(records))
            ppo_history.append(metrics)
            print(json.dumps({"stage": "ppo", **metrics}), flush=True)
            if (offset + len(selected)) // 1024 > offset // 1024 or offset + len(selected) == ppo_episodes:
                checkpoint("ppo-" + str(offset + len(selected)))
        write_json(output / "ppo-history.json", ppo_history)
        write_json(output / "ppo-episodes.json", ppo_records)
    shutil.copyfile(best_path, output / "best.pt")
    current = _same_implementation(plan["implementation"])
    chosen = {"schema": SCHEMA, "stage": best_stage, "plan_sha256": state_hash(plan),
              "checkpoint": "best.pt", "checkpoint_sha256": hashlib.sha256((output / "best.pt").read_bytes()).hexdigest(),
              "bc_checkpoint": bc_best.name, "bc_checkpoint_sha256": hashlib.sha256(bc_best.read_bytes()).hexdigest(),
              "validation": best_report, "candidates": candidates, "seed_mapping": ledger,
              "native_combats": combats, "seconds": time.monotonic() - started,
              "implementation": current, "selection": "validation only; test untouched"}
    write_json(output / "training.json", chosen)
    print(json.dumps({"stage": "trained", "selected": best_stage, "native_combats": combats,
                      "seconds": chosen["seconds"]}), flush=True)
    return chosen


def evaluate(run_directory, output, *, consent=False, workers=4):
    from .positioning_transformer import load_model
    run, output = Path(run_directory), Path(output)
    plan = json.loads((run / "plan.json").read_text())
    chosen = json.loads((run / "training.json").read_text())
    _same_implementation(chosen["implementation"])
    if state_hash(plan) != chosen["plan_sha256"]:
        raise ValueError("frozen training plan changed")
    for name, expected in (("best.pt", chosen["checkpoint_sha256"]),
                           (chosen["bc_checkpoint"], chosen["bc_checkpoint_sha256"])):
        if hashlib.sha256((run / name).read_bytes()).hexdigest() != expected:
            raise ValueError("frozen model checkpoint changed")
    prep_plan, prepared, cases = _load_prepared(plan["prepared_directory"])
    if state_hash(prepared) != plan["prepared_sha256"]:
        raise ValueError("frozen preparation evidence changed")
    test_cases = [c for c in cases if c["split"] == "test"]
    specs = _specs(test_cases, prep_plan["config"]["seed"], "test")
    ledger = dict(chosen["seed_mapping"])
    if any(str(s["root"]) in ledger for s in specs):
        raise ValueError("test combat roots have already been consumed")
    output.mkdir(parents=True, exist_ok=False)
    eval_plan = {"schema": SCHEMA, "training_sha256": state_hash(chosen), "plan_sha256": state_hash(plan),
                 "methods": ["randomized_start", "frontline", "authored", "imitation", "selected_model"],
                 "cases": [c["id"] for c in test_cases],
                 "episodes_per_method": len(specs), "selection": "frozen before any test fight"}
    write_json(output / "evaluation-plan.json", eval_plan)
    reports, started = {}, time.monotonic()
    with _pool(workers) as pool:
        for method in eval_plan["methods"]:
            model = None
            if method in ("imitation", "selected_model"):
                model = load_model(run / (chosen["bc_checkpoint"] if method == "imitation" else "best.pt"))
            mode = "model" if model is not None else method
            records, _ = _collect(pool, workers, prep_plan, specs, mode, plan["max_moves"], ledger,
                                   model=model, consent=consent)
            baseline = reports.get("randomized_start", {}).get("records")
            report = {"summary": aggregate(records, baseline), "records": records}
            report["by_opponent_placement"] = {variant: aggregate(
                [r for r in records if r["variant"] == variant],
                [r for r in baseline if r["variant"] == variant] if baseline else None)
                for variant in sorted({r["variant"] for r in records})}
            report["by_team_size"] = {str(size): aggregate(
                [r for r in records if r["team_size"] == size],
                [r for r in baseline if r["team_size"] == size] if baseline else None)
                for size in sorted({r["team_size"] for r in records})}
            reports[method] = report
            write_json(output / (method + ".json"), report)
            print(json.dumps({"stage": "test", "method": method, "summary": _brief(report["summary"])}), flush=True)
    _same_implementation(chosen["implementation"])
    result = {"schema": SCHEMA, "evaluation_plan_sha256": state_hash(eval_plan),
              "selected_stage": chosen["stage"], "checkpoint_sha256": chosen["checkpoint_sha256"],
              "summaries": {name: report["summary"] for name, report in reports.items()},
              "seed_mapping": ledger, "native_combats": len(specs) * len(reports),
              "seconds": time.monotonic() - started,
              "scope": "Unseen synthetic 3-5-unit roster combinations of trained cost-1/2 identities; no items, augments or live-game fidelity claim."}
    write_json(output / "results.json", result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--corpus", type=Path, required=True)
    prep.add_argument("--seed", type=int, default=2026121802)
    prep.add_argument("--resume", action="store_true")
    for name, default in (("candidates", 12), ("screening", 3), ("confirmation", 4),
                          ("train-starts", 4), ("validation-starts", 2), ("test-starts", 8)):
        prep.add_argument("--" + name, type=int, default=default)
    training = sub.add_parser("train")
    training.add_argument("--prepared", type=Path, required=True)
    training.add_argument("--variant", choices=("mlp", "mlp-semantic", "transformer", "transformer-semantic"), default="mlp")
    training.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    for name, default in (("max-moves", 8), ("bc-epochs", 30), ("ppo-episodes", 4096),
                          ("ppo-batch", 128), ("seed", 2026121803)):
        training.add_argument("--" + name, type=int, default=default)
    testing = sub.add_parser("evaluate")
    testing.add_argument("--run", type=Path, required=True)
    for command in (prep, training, testing):
        command.add_argument("--out", type=Path, required=True)
        command.add_argument("--workers", type=int, default=4)
        command.add_argument("--allow-provisional-numeric", action="store_true")
    args = vars(parser.parse_args(argv))
    command, output = args.pop("command"), args.pop("out")
    args["consent"] = args.pop("allow_provisional_numeric")
    if command == "prepare":
        prepare(args.pop("corpus"), output, **args)
    elif command == "train":
        train(args.pop("prepared"), output, **args)
    else:
        evaluate(args.pop("run"), output, **args)


if __name__ == "__main__":
    main()
