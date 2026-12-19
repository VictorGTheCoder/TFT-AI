"""The migration bridge cannot silently expand to an unknown native version."""
import types
from unittest.mock import patch

import pytest
from tft_ai import native_api
from tft_ai.runtime import load_lock, require_environment


def test_public_projection_api_takes_precedence():
    public_observation, public_mask = lambda value: value, lambda value: value
    module = types.SimpleNamespace(training_observation=public_observation,
                                   training_mask=public_mask,
                                   _training_observation=lambda value: None,
                                   _training_mask=lambda value: None)
    assert native_api._projection_functions(module, "future-qualified-revision") == (public_observation, public_mask)


def test_private_bridge_requires_exact_bootstrap_revision_and_complete_protocol():
    observation, mask = lambda value: value, lambda value: value
    module = types.SimpleNamespace(_training_observation=observation, _training_mask=mask)
    assert native_api._projection_functions(module, native_api._LEGACY_REVISION) == (observation, mask)
    with pytest.raises(RuntimeError, match="unsupported"):
        native_api._projection_functions(module, "0" * 40)
    del module._training_mask
    with pytest.raises(RuntimeError, match="incomplete"):
        native_api._projection_functions(module, native_api._LEGACY_REVISION)


def test_environment_mismatch_fails_before_native_import():
    lock = load_lock()
    wrong = dict(lock["artifact"]["environment"], machine="other-architecture")
    with patch("tft_ai.runtime.environment", return_value=wrong):
        with pytest.raises(RuntimeError, match="environment differs"):
            require_environment(lock)


def test_python_patch_runtime_is_explicitly_pinned():
    lock = load_lock()
    with patch("tft_ai.runtime.environment", return_value=lock["artifact"]["environment"]), \
            patch("tft_ai.runtime.platform.python_version", return_value="3.12.99"):
        with pytest.raises(RuntimeError, match="CPython 3.12.14"):
            require_environment(lock)
