"""Installing a newly pinned same-version wheel cannot reuse stale bytes."""
import importlib.util
import os
from pathlib import Path
import sys
from unittest.mock import patch

import pytest

SOURCE = Path(__file__).resolve().parents[1] / "tools/engine_runtime.py"
spec = importlib.util.spec_from_file_location("_ai_engine_installer_tests", SOURCE)
installer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(installer)


def test_install_replaces_same_version_and_scrubs_pip_targets(tmp_path):
    artifact = {"wheel": {"filename": "verified.whl"}}
    receipt = {"source_revision": "fixture"}
    with patch.object(sys, "argv", [str(SOURCE), "install", "--artifact-dir", str(tmp_path)]), \
            patch.object(sys, "prefix", str(tmp_path / "venv")), \
            patch.object(installer.runtime, "verify_artifact", return_value=artifact), \
            patch.object(installer.runtime, "verify_installed", return_value=receipt), \
            patch.object(installer, "require_space"), \
            patch.object(installer.subprocess, "run") as run, \
            patch.dict(os.environ, {"PIP_TARGET": "/wrong/location", "PIP_PREFIX": "/wrong/prefix",
                                    "GITHUB_TOKEN": "test-only-token", "PYTHONPATH": "/wrong/source"}):
        installer.main()
    command = run.call_args.args[0]
    assert command[-1] == str(tmp_path / "verified.whl")
    assert {"--force-reinstall", "--no-deps", "--no-index", "--only-binary=:all:"} <= set(command)
    environment = run.call_args.kwargs["env"]
    assert not {"PIP_TARGET", "PIP_PREFIX", "GITHUB_TOKEN", "PYTHONPATH"} & environment.keys()
    assert environment["PIP_CONFIG_FILE"] == os.devnull


def test_artifact_rejection_prevents_any_installer_or_build_execution(tmp_path):
    with patch.object(sys, "argv", [str(SOURCE), "install", "--artifact-dir", str(tmp_path)]), \
            patch.object(installer.runtime, "verify_artifact", side_effect=ValueError("wheel digest mismatch")), \
            patch.object(installer.subprocess, "run") as run:
        with pytest.raises(ValueError, match="wheel digest mismatch"):
            installer.main()
    run.assert_not_called()
