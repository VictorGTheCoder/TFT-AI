"""Independent AI experiments; importing this namespace does not load Torch/native.

Native facade names are resolved only when an experiment requests them, after
the installed runtime passes the checked-in engine identity and ABI lock.
"""

__version__ = "0.1.0.dev1"
_NATIVE_EXPORTS = frozenset({
    "CombatScenarioConfig", "EnvironmentCore", "PositioningEnvironment",
    "PositioningRewardMode", "VectorPositioningEnvironment", "_native",
})


def __getattr__(name):
    if name in _NATIVE_EXPORTS:
        from .native_api import native_package
        return getattr(native_package(), name)
    raise AttributeError(name)
