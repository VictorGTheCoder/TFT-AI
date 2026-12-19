"""Identity drift must fail before native execution; no native import needed."""
import hashlib
import json
from pathlib import Path
from unittest.mock import patch
import zipfile

import pytest
from tft_ai import runtime


def fixture_lock(tmp_path):
    root = tmp_path / "tft_simulator"
    root.mkdir()
    (root / "data/a").mkdir(parents=True)
    # Path-component order differs from wheel-name order for these two names.
    (root / "data/a/item").write_bytes(b"one")
    (root / "data/a.json").write_bytes(b"two")
    (root / "__init__.py").write_text("# fixture only\n")
    (root / "_native.fixture.so").write_bytes(b"not executable")
    build_info = {"source_revision": "1" * 40}
    (root / "_build_info.json").write_text(json.dumps(build_info))
    digest = hashlib.sha256()
    data = sorted(str(p.relative_to(tmp_path)) for p in (root / "data").rglob("*") if p.is_file())
    for name in data:
        digest.update(json.dumps([name, runtime.file_hash(tmp_path / name)],
                                 separators=(",", ":")).encode() + b"\n")
    lock = {"qualification": "test fixture", "python_files": {
        "tft_simulator/__init__.py": runtime.file_hash(root / "__init__.py")},
        "artifact": {"source_revision": "1" * 40, "build_info": build_info, "wheel": {
            "native_member": "tft_simulator/_native.fixture.so",
            "native_sha256": runtime.file_hash(root / "_native.fixture.so"),
            "data_file_count": 2, "data_sha256": digest.hexdigest()}}}
    return root, lock


def test_installed_identity_uses_wheel_name_order_and_detects_data_drift(tmp_path, monkeypatch):
    root, lock = fixture_lock(tmp_path)
    monkeypatch.delenv("TFT_DATA_DIR", raising=False)
    with patch.object(runtime, "load_lock", return_value=lock), \
            patch.object(runtime, "package_root", return_value=root):
        assert runtime.verify_installed(source_only=True)["source_revision"] == "1" * 40
        (root / "data/a/item").write_bytes(b"changed")
        with pytest.raises(RuntimeError, match="data differs"):
            runtime.verify_installed(source_only=True)


@pytest.mark.parametrize("filename, message", [
    ("__init__.py", "Python contract"), ("_native.fixture.so", "extension digest")])
def test_installed_code_drift_fails(tmp_path, monkeypatch, filename, message):
    root, lock = fixture_lock(tmp_path)
    monkeypatch.delenv("TFT_DATA_DIR", raising=False)
    (root / filename).write_bytes(b"changed")
    with patch.object(runtime, "load_lock", return_value=lock), \
            patch.object(runtime, "package_root", return_value=root):
        with pytest.raises(RuntimeError, match=message):
            runtime.verify_installed(source_only=True)


def test_external_data_override_rejected(tmp_path, monkeypatch):
    root, lock = fixture_lock(tmp_path)
    monkeypatch.setenv("TFT_DATA_DIR", str(tmp_path / "other-data"))
    with patch.object(runtime, "load_lock", return_value=lock), \
            patch.object(runtime, "package_root", return_value=root):
        with pytest.raises(RuntimeError, match="overrides"):
            runtime.verify_installed(source_only=True)


def test_release_manifest_and_wheel_corruption_rejected(tmp_path):
    wheel = tmp_path / "native.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr("tft_simulator/_build_info.json", "{}")
    executable = tmp_path / "TFTSimulator"
    executable.write_bytes(b"fixture")
    artifact = {"build_info": {}, "wheel": {"filename": wheel.name, "sha256": runtime.file_hash(wheel)},
                "executable": {"filename": executable.name, "sha256": runtime.file_hash(executable)}}
    manifest = tmp_path / runtime.MANIFEST
    manifest.write_text(json.dumps(artifact))
    lock = {"artifact": artifact, "manifest_sha256": runtime.file_hash(manifest)}
    with patch.object(runtime, "load_lock", return_value=lock):
        assert runtime.verify_artifact(tmp_path, source_only=True) == artifact
        wheel.write_bytes(b"corrupt")
        with pytest.raises(ValueError, match="wheel digest"):
            runtime.verify_artifact(tmp_path, source_only=True)
        manifest.write_text("{}")
        with pytest.raises(ValueError, match="manifest digest"):
            runtime.verify_artifact(tmp_path, source_only=True)
