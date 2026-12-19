"""Small, verified adapter to simulator-owned native and trajectory contracts."""
from __future__ import annotations

from functools import lru_cache
import importlib
from pathlib import Path

from .runtime import load_lock, package_root, verify_installed

_LEGACY_REVISION = "ff20093734e6f792fcbd2c8c3a7e3f0fdb94eed5"


@lru_cache(maxsize=1)
def native_package():
    receipt = verify_installed()
    package = importlib.import_module("tft_simulator")
    if Path(package.__file__).resolve().parent != Path(receipt["root"]):
        raise RuntimeError("a source checkout shadows the verified native package")
    native = package._native
    expected = load_lock()["artifact"]
    if Path(native.__file__).resolve() != Path(receipt["root"]).parent / expected["wheel"]["native_member"]:
        raise RuntimeError("loaded extension is outside the verified native package")
    if native.build_info() != expected["build_info"]:
        raise RuntimeError("loaded extension provenance differs from the engine lock")
    for name in ("CombatScenarioConfig", "PositioningEnvironment", "PositioningRewardMode"):
        if not hasattr(package, name):
            raise RuntimeError("native runtime lacks required facade " + name)
    for name in ("reset", "observe", "legal_actions", "step_action"):
        if not callable(getattr(package.PositioningEnvironment, name, None)):
            raise RuntimeError("native positioning protocol lacks " + name)
    if not callable(getattr(native, "_validate_compact_action", None)):
        raise RuntimeError("native runtime lacks canonical action validation")
    return package


def _projection_functions(module, revision):
    """Prefer public contracts; permit private aliases only for the pinned bridge."""
    public = (getattr(module, "training_observation", None),
              getattr(module, "training_mask", None))
    if all(callable(value) for value in public):
        return public
    if revision != _LEGACY_REVISION:
        raise RuntimeError("native trajectory projection API is unsupported; update the verified engine")
    legacy = (getattr(module, "_training_observation", None),
              getattr(module, "_training_mask", None))
    if not all(callable(value) for value in legacy):
        raise RuntimeError("pinned native trajectory protocol is incomplete")
    return legacy


@lru_cache(maxsize=1)
def _contract_module():
    package = native_package()
    module = importlib.import_module("tft_simulator.trajectory")
    for name in ("state_hash", "iter_transitions"):
        if not callable(getattr(module, name, None)):
            raise RuntimeError("native trajectory protocol lacks " + name)
    _projection_functions(module, package._native.build_info()["source_revision"])
    return module


def state_hash(value):
    return _contract_module().state_hash(value)


def iter_transitions(*args, **kwargs):
    return _contract_module().iter_transitions(*args, **kwargs)


def training_observation(value):
    observation, _ = _projection_functions(_contract_module(), load_lock()["artifact"]["source_revision"])
    return observation(value)


def training_mask(value):
    _, mask = _projection_functions(_contract_module(), load_lock()["artifact"]["source_revision"])
    return mask(value)


# Preserve local names in the extracted algorithms; the schema remains native.
_training_observation = training_observation
_training_mask = training_mask
