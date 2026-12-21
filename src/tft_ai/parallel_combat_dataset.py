"""Process-isolated collection of the existing frozen development panel format."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
import time

from . import combat_dataset as ds
from .native_api import state_hash
from .positioning_generalization import _worker_init, merge_seed_mapping
from .runtime import file_hash, verify_installed

_FACTORY = None


def _init(pool, implementation):
    _worker_init()
    if ds._implementation() != implementation:
        raise RuntimeError("collector implementation differs in worker")
    global _FACTORY
    _FACTORY = ds.MatchupFactory(pool)


def _admit(job):
    entry, config = job
    ledger, runtimes = {}, {}
    case = ds._admit(_FACTORY, entry, config, ledger, runtimes)
    return case, ledger, runtimes


def _fight(job):
    case, ledger = job
    return case, ds._fight(_FACTORY, case, ledger)


def _merge(ledger, mapping, runtimes, identities):
    if ledger.keys() & mapping.keys():
        raise ValueError("reused admission/reference root across panels")
    merge_seed_mapping(ledger, mapping)
    for digest, runtime in identities.items():
        if state_hash(runtime) != digest or (digest in runtimes and runtimes[digest] != runtime):
            raise ValueError("invalid worker runtime receipt")
        runtimes[digest] = runtime


def _reserve_prior(paths, fresh):
    """Validate external reservation inventories, without pooling their outcomes."""
    prior = {}
    for path in paths:
        value = ds._read(path)
        mapping = value.get("seed_mapping", value)
        if not isinstance(mapping, dict) or any(not isinstance(r, str) or str(int(r)) != r for r in mapping):
            raise ValueError("invalid external seed ledger")
        # Historical reports can intentionally embed the same old reservations.
        merge_seed_mapping(prior, mapping)
    if prior.keys() & fresh.keys():
        raise ValueError("fresh dataset reuses a previously reserved root")
    merge_seed_mapping(prior, fresh)


def run(pool, output, *, train_cases, validation_cases, candidates, seeds, seed,
        workers=3, prior_ledgers=(), consent=False):
    if consent is not True:
        raise ValueError("explicit provisional numeric consent required")
    if type(workers) is not int or not 1 <= workers <= 4:
        raise ValueError("expected one to four isolated CPU workers")
    config = ds._config(train_cases, validation_cases, candidates, seeds, seed)
    verify_installed()
    factory = ds.MatchupFactory(pool)
    schedule = list(ds._schedule(factory, config))
    out = Path(output)
    out.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    implementation = ds._implementation()
    provenance = {"pool_sha256": state_hash(pool), "implementation": implementation, "runtimes": {}}
    ledger, cases = {}, []
    data = {"schema": ds.SCHEMA, "config": config, "pool": pool, "provenance": provenance,
            "seed_mapping": ledger, "cases": cases}
    prior = {str(path): file_hash(Path(path)) for path in prior_ledgers}
    code = file_hash(Path(__file__))
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
                             initializer=_init, initargs=(pool, implementation)) as executor:
        # No worker receives a fight job until ALL admissions have been checked.
        for case, mapping, runtimes in executor.map(_admit, ((e, config) for e in schedule)):
            _merge(ledger, mapping, provenance["runtimes"], runtimes)
            cases.append(case)
        ds._validate_plan(data, factory, schedule)
        _reserve_prior(prior_ledgers, ledger)
        if any(file_hash(Path(path)) != digest for path, digest in prior.items()):
            raise RuntimeError("prior seed evidence changed")
        data["plan_sha256"] = state_hash(data)
        ds._write(out / "plan.json", data)
        ds._write(out / "execution-plan.json", {"schema": "tft.ai.parallel_collection.v1",
                  "source_sha256": code, "plan_sha256": data["plan_sha256"], "workers": workers,
                  "start_method": "spawn", "prior_ledger_sha256": prior})
        print(f"Frozen {len(cases)} panels; {len(ledger)} roots; {workers} isolated workers", flush=True)
        actual, results = 0, []
        for case, count in executor.map(_fight, ((c, ledger) for c in cases)):
            actual += count
            results.append(case)
            if len(results) % 12 == 0 or len(results) == len(cases):
                print(f"Completed {len(results)}/{len(cases)} panels ({actual} combats)", flush=True)
        data["cases"] = results
    summary = ds._report(data)
    if (actual > config["combat_budget_upper_bound"] or actual != sum(s["combats"] for s in summary.values())
            or ds._plan_hash(data) != data["plan_sha256"] or ds._implementation() != implementation
            or file_hash(Path(__file__)) != code):
        raise RuntimeError("collection count, plan or implementation changed")
    data.update(actual_combats=actual, summary=summary)
    data["dataset_sha256"] = state_hash(data)
    ds._write(out / "dataset.json", data)
    if ds.load_dataset(out) != data:
        raise RuntimeError("parallel collection failed strict reload")
    ds._write(out / "execution.json", {"dataset_sha256": data["dataset_sha256"],
              "actual_combats": actual, "seconds": time.monotonic() - start,
              "execution_plan_sha256": file_hash(out / "execution-plan.json")})
    return data


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pool", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--prior-ledger", type=Path, action="append", default=[], dest="prior_ledgers")
    p.add_argument("--allow-provisional-numeric", action="store_true", dest="consent")
    for name, default in (("train-cases", 72), ("validation-cases", 36), ("candidates", 4),
                          ("seeds", 3), ("seed", 20261221), ("workers", 3)):
        p.add_argument("--" + name, type=int, default=default)
    args = vars(p.parse_args(argv))
    data = run(ds._read(args.pop("pool")), args.pop("out"), **args)
    print(json.dumps({k: data[k] for k in ("dataset_sha256", "plan_sha256", "actual_combats", "summary")}), flush=True)


if __name__ == "__main__":
    main()
