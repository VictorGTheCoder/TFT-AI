#!/usr/bin/env python3
"""Require real installed-package Set 19 replay and two-worker PPO integration."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest


def load_test(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-prefix", type=Path, required=True)
    parser.add_argument("--require-no-toolchain", action="store_true")
    parser.add_argument("--receipt", type=Path)
    args = parser.parse_args()
    source = Path(__file__).resolve().parents[1]
    if Path.cwd().is_relative_to(source):
        raise RuntimeError("run installed smoke from a directory outside the checkout")
    for name in ("TFT_DATA_DIR", "PYTHONPATH", "PYTHONHOME", "GH_TOKEN", "GITHUB_TOKEN", "TFT_AI_UNIT_SOURCE_ONLY"):
        if os.environ.get(name):
            raise RuntimeError("installed smoke requires a clean environment: " + name)
    found = [name for name in ("cmake", "cc", "c++", "gcc", "g++", "clang", "clang++") if shutil.which(name)]
    if args.require_no_toolchain and found:
        raise RuntimeError("native smoke found build tools: " + ", ".join(found))
    import tft_ai
    import torch
    from tft_ai import native_api
    from tft_ai._synthetic_scenarios import fresh_pilot_scenario
    from tft_ai.generalization_corpus import write_corpus
    from tft_ai.positioning_task import FixedMatchup
    from tft_ai.runtime import verify_installed
    prefix = args.expected_prefix.resolve()
    if not Path(tft_ai.__file__).resolve().is_relative_to(prefix):
        raise RuntimeError("TFT-AI was not imported from the expected installed virtual environment")
    if not torch.__version__.split("+")[0] == "2.10.0":
        raise RuntimeError("native training smoke requires the approved Torch 2.10.0")
    receipt = verify_installed()
    if not Path(receipt["root"]).is_relative_to(prefix):
        raise RuntimeError("native package is outside the expected virtual environment")
    package = native_api.native_package()
    scenario = fresh_pilot_scenario(native_api.package_root())
    try:
        FixedMatchup(scenario)
    except (ValueError, RuntimeError):
        pass
    else:
        raise AssertionError("provisional numeric input was admitted without consent")
    task = FixedMatchup(scenario, allow_provisional_numeric=True)
    with tempfile.TemporaryDirectory(prefix="tft-ai-native-smoke-") as temporary:
        root = Path(temporary)
        selected = root / "selection.json"
        selected.write_text(json.dumps({"scenario": scenario, "target_layout": task.original_layout}))
        corpus = root / "corpus"
        write_corpus(native_api.package_root(), corpus)
        os.environ["TFT_POSITIONING_SELECTION"] = str(selected)
        os.environ["TFT_GENERALIZATION_CORPUS"] = str(corpus)
        fixed = load_test(source / "tests/test_positioning_task.py", "_ai_native_fixed_tests")
        general = load_test(source / "tests/test_positioning_generalization.py", "_ai_native_general_tests")
        search = load_test(source / "tests/test_native_search_integration.py", "_ai_native_search_tests")
        formation = load_test(source / "tests/test_formation_native.py", "_ai_native_formation_tests")
        suite = unittest.TestSuite((
            unittest.defaultTestLoader.loadTestsFromTestCase(fixed.NativeFixedMatchupTests),
            unittest.defaultTestLoader.loadTestsFromTestCase(general.NativeGeneralizationWorkersTests),
            unittest.defaultTestLoader.loadTestsFromTestCase(search.NativeSearchIntegrationTests),
            unittest.defaultTestLoader.loadTestsFromTestCase(formation.NativeConstructiveFormationTests),
        ))
        result = unittest.TextTestRunner(verbosity=2).run(suite)
        if not result.wasSuccessful() or result.testsRun != 7 or result.skipped:
            raise RuntimeError("required native integration did not execute all seven tests successfully")
    ai_root = Path(tft_ai.__file__).resolve().parent
    distribution = importlib.metadata.distribution("tft-ai")
    direct = json.loads(distribution.read_text("direct_url.json") or "{}")
    wheel_hash = direct.get("archive_info", {}).get("hashes", {}).get("sha256")
    if not wheel_hash:
        raise RuntimeError("installed smoke requires a wheel installation with its pip archive digest")
    receipt.update({"ai_package": str(Path(tft_ai.__file__).resolve()),
                    "ai_version": distribution.version, "ai_wheel_sha256": wheel_hash,
                    "ai_module_sha256": {str(path.relative_to(ai_root)): hashlib.sha256(path.read_bytes()).hexdigest()
                                         for path in sorted(ai_root.rglob("*.py"))},
                    "engine_lock_sha256": hashlib.sha256((ai_root / "engine-lock.json").read_bytes()).hexdigest(),
                    "contract_tests_sha256": {name: hashlib.sha256((source / name).read_bytes()).hexdigest()
                                              for name in ("tests/test_positioning_task.py",
                                                           "tests/test_positioning_generalization.py",
                                                           "tests/test_native_search_integration.py",
                                                           "tests/test_formation_native.py",
                                                           "tools/native_smoke.py")},
                    "native_extension": str(Path(package._native.__file__).resolve()),
                    "torch": torch.__version__, "native_tests": result.testsRun,
                    "skipped": 0, "build_tools_visible": found,
                    "native_build_performed": False})
    if args.receipt:
        with args.receipt.open("x") as output:
            json.dump(receipt, output, indent=2, sort_keys=True)
            output.write("\n")
    print(json.dumps(receipt, sort_keys=True))


if __name__ == "__main__":
    main()
