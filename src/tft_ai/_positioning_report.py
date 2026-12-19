"""Measured provenance and descriptive paired positioning comparisons."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import sys
from typing import Any, Dict, Mapping, Sequence, Tuple


def _file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _mapped_file_hash(path: Path, mapping: Sequence[int]) -> str:
    before = path.stat()
    if (os.major(before.st_dev), os.minor(before.st_dev), before.st_ino) != tuple(mapping):
        raise RuntimeError("loaded artifact mapping does not match its on-disk file: " + path.name)
    digest = _file_hash(path)
    after = path.stat()
    if (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns) != (
            after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns):
        raise RuntimeError("loaded artifact changed while hashing: " + path.name)
    return digest


def _implementation_identity() -> Dict[str, Any]:
    from . import _native
    directory = Path(__file__).parent
    native_path = Path(_native.__file__).resolve()
    libraries = []
    maps = Path("/proc/self/maps")
    if sys.platform.startswith("linux") and maps.is_file():
        paths = {}
        native_mapping = None
        for line in maps.read_text(encoding="utf-8").splitlines():
            fields = line.split(maxsplit=5)
            if len(fields) != 6 or not fields[5].startswith("/"):
                continue
            filename = fields[5].replace("\\040", " ")
            deleted = filename.endswith(" (deleted)")
            clean_name = filename[:-10] if deleted else filename
            path = Path(clean_name)
            is_native = path.resolve() == native_path or path.name == native_path.name
            is_tft_library = path.name.startswith("libtft_") and ".so" in path.name
            if not (is_native or is_tft_library):
                continue
            if deleted:
                raise RuntimeError("a loaded TFT/native artifact was deleted; restart before benchmarking: " + path.name)
            device = tuple(int(part, 16) for part in fields[3].split(":"))
            mapping = (*device, int(fields[4]))
            if is_native:
                if path.resolve() != native_path:
                    raise RuntimeError("loaded native extension path does not match its module file")
                if native_mapping is not None and native_mapping != mapping:
                    raise RuntimeError("native extension has inconsistent loaded file mappings")
                native_mapping = mapping
            else:
                resolved = path.resolve()
                if resolved in paths and paths[resolved] != mapping:
                    raise RuntimeError("TFT library has inconsistent loaded file mappings")
                paths[resolved] = mapping
        if native_mapping is None:
            raise RuntimeError("loaded native extension was not found in /proc/self/maps")
        native_digest = _mapped_file_hash(native_path, native_mapping)
        libraries = [{"name": path.name, "sha256": _mapped_file_hash(path, mapping)}
                     for path, mapping in sorted(paths.items())]
        coverage = ("on-disk hashes of native extension and observed libtft_ shared libraries; "
                    "loaded device/inode matched via /proc/self/maps; system libraries excluded")
    else:
        native_digest = _file_hash(native_path)
        coverage = "partial: on-disk native extension only; loaded shared libraries are not inspectable on this platform"
    return {
        "native_extension_sha256": native_digest,
        "loaded_tft_libraries": libraries,
        "coverage": coverage,
        "python_sha256": {
            name: _file_hash(directory / name)
            for name in ("positioning_benchmark.py", "_positioning_report.py", "search.py", "policies.py", "native_api.py", "runtime.py", "engine-lock.json")
        },
    }


def _paired_outcomes(cases: Sequence[Mapping[str, Any]], strategy: str) -> Dict[Tuple[Any, ...], float]:
    """Index native winner scores by immutable input, requested and actual seed."""
    indexed = {}
    seen_cases = set()
    for case in cases:
        case_id, input_hash = case["id"], case["input_sha256"]
        if not isinstance(case_id, str) or not case_id or case_id in seen_cases:
            raise ValueError("paired comparisons require unique nonempty case identities")
        seen_cases.add(case_id)
        seen_roots = set()
        for outcome in case["evaluation"][strategy]["outcomes"]:
            root, combat_seed = outcome["seed"], outcome["combat"]["seed"]
            if (type(root) is not int or not 0 <= root < (1 << 64) or
                    type(combat_seed) is not int or not 0 <= combat_seed < (1 << 32)):
                raise ValueError("paired comparisons require unsigned root and native combat seeds")
            if root in seen_roots:
                raise ValueError("paired comparison contains a duplicate case/root outcome")
            seen_roots.add(root)
            winner = outcome["combat"]["winningTeam"]
            if type(winner) is not int or winner not in (0, 1, 2):
                raise ValueError("paired comparison requires a native terminal winner")
            indexed[(case_id, input_hash, root, combat_seed)] = {0: 0.5, 1: 1.0, 2: 0.0}[winner]
        if not seen_roots:
            raise ValueError("paired comparisons require an outcome for each case")
    return indexed


def paired_comparisons(cases: Sequence[Mapping[str, Any]], strategies: Sequence[str]) -> Dict[str, Any]:
    """Describe paired differences without an independence or significance claim.

    Cases and seeds are reused across strategies. The explicit join avoids
    confusing outcome order, different actual RNG seeds or separate boards.
    Multiple seeds from one supplied composition do not create new independent
    compositions; these finite-corpus summaries carry no confidence intervals.
    """
    if not cases:
        raise ValueError("paired comparisons require at least one case")
    indexed = {strategy: _paired_outcomes(cases, strategy) for strategy in strategies}
    comparisons = {}
    for reference in ("original", "greedy"):
        if reference not in indexed:
            continue
        expected = indexed[reference]
        for strategy in strategies:
            if strategy in (reference, "original"):
                continue
            observed = indexed[strategy]
            if observed.keys() != expected.keys():
                raise RuntimeError("paired comparison cases, roots or native combat seeds do not match")
            pairs = [{
                "case_id": key[0], "input_sha256": key[1],
                "root_seed": key[2], "combat_seed": key[3],
                "reference_score": expected[key], "strategy_score": observed[key],
                "score_delta": observed[key] - expected[key],
            } for key in sorted(expected)]
            score_delta = sum(pair["score_delta"] for pair in pairs)
            win_delta = sum((observed[key] == 1.0) - (expected[key] == 1.0) for key in expected)
            comparisons[strategy + "_vs_" + reference] = {
                "strategy": strategy, "reference": reference,
                "case_count": len(cases), "paired_combats": len(pairs),
                "score_delta_sum": score_delta, "mean_score_delta": score_delta / len(pairs),
                "win_count_delta": win_delta, "win_rate_delta": win_delta / len(pairs),
                "improved": sum(pair["score_delta"] > 0 for pair in pairs),
                "unchanged": sum(pair["score_delta"] == 0 for pair in pairs),
                "worsened": sum(pair["score_delta"] < 0 for pair in pairs),
                "pairs": pairs,
            }
    return comparisons
