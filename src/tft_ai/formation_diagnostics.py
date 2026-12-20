"""Bounded CPU transport diagnostics on a frozen workload, without training."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import platform
import time

from .formation_batch import MODES, require_batch_api
from .formation_pool import MatchupFactory
from .formation_rl import RootAllocator, _init_worker, _random_layout, implementation, run_combats
from .native_api import state_hash
from .positioning_task import write_json

SCHEMA = "tft.ai.formation_transport_diagnostics.v1"


def logical_records(groups):
    """Transport mode and clocks never participate in replay equivalence."""
    return [[{key: value for key, value in row.items() if key != "combat_mode"}
             for row in group] for group in groups]


def run(pool, output, *, consent=False, groups=1, candidates=2, warm_repeats=2,
        cold_replicates=2, seed=2026122091):
    if consent is not True:
        raise ValueError("explicit provisional numeric consent required")
    for name, value, minimum, maximum in (
            ("groups", groups, 1, 4), ("candidates", candidates, 2, 8),
            ("warm_repeats", warm_repeats, 1, 3), ("cold_replicates", cold_replicates, 1, 2)):
        if type(value) is not int or not minimum <= value <= maximum:
            raise ValueError(f"{name} must be an integer in [{minimum}, {maximum}]")
    require_batch_api()  # Fail before creating output when the locked wheel is older.
    factory = MatchupFactory(pool)
    specs = [factory.spec("train", index) for index in range(groups)]
    context = multiprocessing.get_context("spawn")
    # Preparation is outside the measurements. Neither validation nor test
    # rosters are admitted, and no policy or optimizer is trained.
    allocator = RootAllocator(seed)
    with ProcessPoolExecutor(max_workers=1, mp_context=context, initializer=_init_worker,
                             initargs=(pool, "native-batch")) as executor:
        admitted = allocator.admit(executor, specs, consent)
    layouts = [[a["authored"]] + [_random_layout(a, seed + index + 1)
                                 for index in range(candidates-1)] for a in admitted]
    workload = {"pool_sha256": state_hash(pool), "admitted": admitted, "layouts": layouts}
    out = Path(output).resolve()
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "workload.json", workload)
    samples, expected = [], None
    identity = implementation()
    for replicate in range(cold_replicates):
        order = MODES if replicate % 2 == 0 else tuple(reversed(MODES))
        for mode in order:
            startup = time.monotonic()
            with ProcessPoolExecutor(max_workers=1, mp_context=context, initializer=_init_worker,
                                     initargs=(pool, mode)) as executor:
                for repeat in range(warm_repeats+1):
                    before = startup if repeat == 0 else time.monotonic()
                    phases = []
                    records = run_combats(executor, admitted, layouts, consent,
                                          combat_mode=mode, diagnostics=phases)
                    elapsed = time.monotonic() - before
                    logical = logical_records(records)
                    if expected is None:
                        expected = logical
                    elif state_hash(logical) != state_hash(expected):
                        raise RuntimeError("cold/warm CPU paths differ in fixed-input replay or outcomes")
                    samples.append({
                        "mode": mode, "replicate": replicate, "repeat": repeat,
                        "phase": "fresh-worker-first-call" if repeat == 0 else "same-worker-repeat",
                        "wall_seconds": elapsed, "worker_diagnostics": phases,
                        "logical_records_sha256": state_hash(logical),
                    })
    current = implementation()
    if (current["files_sha256"] != identity["files_sha256"]
            or current["engine_implementation"] != identity["engine_implementation"]):
        raise RuntimeError("implementation changed during diagnostics")
    report = {
        "schema": SCHEMA, "kind": "diagnostic", "throughput_claim": False,
        "scope": "CPU formation transport, including caller/worker/native setup and validation; no training",
        "cold_scope": "fresh spawned worker; includes startup and task admission; OS and filesystem caches uncontrolled",
        "timing_scope": "wall time includes diagnostics; worker/native subphases overlap and are not additive",
        "individual_extra_work": "replay transfer and native digest for exact paired validation",
        "clock": "time.monotonic", "implementation": identity,
        "diagnostic_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "host": {"system": platform.system(), "machine": platform.machine(),
                 "python": platform.python_version(), "cpu_count": os.cpu_count()},
        "workload_sha256": state_hash(workload), "groups": groups, "candidates": candidates,
        "combats": len(samples) * groups * candidates,
        "root_receipts": allocator.groups, "logical_records": expected, "samples": samples,
    }
    write_json(out / "diagnostics.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", type=Path, required=True, help="Frozen pool; only its declared training fold is used")
    parser.add_argument("--out", type=Path, required=True, help="New diagnostic directory")
    parser.add_argument("--allow-provisional-numeric", action="store_true")
    for name, default in (("groups", 1), ("candidates", 2), ("warm-repeats", 2),
                          ("cold-replicates", 2), ("seed", 2026122091)):
        parser.add_argument("--" + name, type=int, default=default)
    args = vars(parser.parse_args())
    pool = json.loads(args.pop("pool").read_text())
    args["consent"] = args.pop("allow_provisional_numeric")
    report = run(pool, args.pop("out"), **args)
    print(json.dumps({"schema": report["schema"], "kind": report["kind"], "combats": report["combats"]}))


if __name__ == "__main__":
    main()
