"""Unit transport harness; actual schemas are loaded from the verified wheel.

Only the C++ compact-action validator is replaced by a no-op in this harness.
This suite tests AI algorithms, never claims native action admission, and never
loads the extension. The installed native smoke uses the real validator.
"""
import importlib.util
import os
import sys
import types

# Tiny model unit tests need one CPU thread; large thread pools dominate their
# arithmetic and obscure the source feedback time on many-core developer hosts.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import pytest
from tft_ai import native_api
from tft_ai.runtime import package_root, verify_installed

ALIASES = ("_tft_search_contract_tests", "_tft_benchmark_contract_tests",
           "_positioning_task_contract_tests", "_positioning_generalization_contract_tests",
           "_tft_baseline_contract_tests")
for alias in ALIASES:
    sys.modules[alias + ".native_api"] = native_api


@pytest.fixture(scope="session", autouse=True)
def unit_contract_source():
    if os.environ.get("TFT_AI_UNIT_SOURCE_ONLY") != "1":
        yield
        return
    verify_installed(source_only=True)
    package = types.ModuleType("_tft_ai_unit_native_contract")
    package.__path__ = [str(package_root())]
    package._native = types.SimpleNamespace(_validate_compact_action=lambda action: None)
    sys.modules[package.__name__] = package
    name = package.__name__ + ".trajectory"
    spec = importlib.util.spec_from_file_location(name, package_root() / "trajectory.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    original = native_api._contract_module
    native_api._contract_module = lambda: module
    yield
    native_api._contract_module = original
    assert "tft_simulator._native" not in sys.modules, "source-only suite loaded the extension"


def pytest_collection_modifyitems(items):
    for item in items:
        if item.cls and item.cls.__name__.startswith("Native"):
            item.add_marker(pytest.mark.native)
