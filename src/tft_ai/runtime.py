"""Fail-closed verification of a prebuilt native runtime; never builds source."""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import stat
import sys
import sysconfig
import zipfile

LOCK_PATH = Path(__file__).with_name("engine-lock.json")
MAX_WHEEL_BYTES = 64 * 1024 * 1024
MAX_EXPANDED_BYTES = 512 * 1024 * 1024
MAX_EXECUTABLE_BYTES = 512 * 1024 * 1024
MANIFEST = "native-python-artifact.json"


def load_lock():
    value = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
    if value.get("schema") != "tft.ai.engine-lock.v1":
        raise ValueError("unsupported TFT-AI engine lock schema")
    return value


def file_hash(path, *, limit=MAX_EXPANDED_BYTES):
    path = Path(path)
    if path.is_symlink() or not path.is_file() or path.stat().st_size > limit:
        raise ValueError("runtime input must be a bounded regular file: " + str(path))
    digest = hashlib.sha256()
    total = 0
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            total += len(block)
            if total > limit:
                raise ValueError("runtime input exceeded its byte limit")
            digest.update(block)
    return digest.hexdigest()


def environment():
    release = platform.freedesktop_os_release() if sys.platform == "linux" else {}
    return {
        "cache_tag": sys.implementation.cache_tag,
        "implementation": sys.implementation.name,
        "libc": list(platform.libc_ver()), "machine": platform.machine(),
        "os_release": {key: release[key] for key in ("ID", "VERSION_ID") if key in release},
        "platform": sys.platform, "python": "%d.%d" % sys.version_info[:2],
        "soabi": sysconfig.get_config_var("SOABI"),
    }


def require_environment(lock=None):
    lock = lock or load_lock()
    actual = environment()
    if actual != lock["artifact"]["environment"]:
        raise RuntimeError("native runtime environment differs from engine-lock.json: "
                           + json.dumps(actual, sort_keys=True))
    if platform.python_version() != lock["python_runtime"]:
        raise RuntimeError("native runtime requires CPython " + lock["python_runtime"])


def package_root():
    """Locate installed data/contracts without importing the native extension."""
    lock = load_lock()
    try:
        distribution = importlib.metadata.distribution(lock["distribution"])
    except importlib.metadata.PackageNotFoundError as error:
        raise RuntimeError("install the locked native wheel with tools/engine_runtime.py first") from error
    if distribution.version != lock["version"]:
        raise RuntimeError("installed native distribution version does not match the engine lock")
    root = Path(distribution.locate_file("tft_simulator")).resolve()
    if not (root / "__init__.py").is_file():
        raise RuntimeError("native distribution does not contain the expected package")
    return root


def verify_artifact(directory, *, source_only=False):
    """Verify immutable release assets before pip or any native code runs.

    Source-only verification permits pure contract tests on a different host;
    it does not admit the extension for execution.
    """
    directory = Path(directory)
    lock = load_lock()
    expected = lock["artifact"]
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError("artifact directory must be a real directory")
    if not source_only:
        require_environment(lock)
    if file_hash(directory / MANIFEST, limit=65536) != lock["manifest_sha256"]:
        raise ValueError("native artifact manifest digest does not match the engine lock")
    if json.loads((directory / MANIFEST).read_text()) != expected:
        raise ValueError("native artifact manifest contents do not match the engine lock")
    for key, maximum in (("wheel", MAX_WHEEL_BYTES), ("executable", MAX_EXECUTABLE_BYTES)):
        item = expected[key]
        if Path(item["filename"]).name != item["filename"]:
            raise ValueError("unsafe artifact filename")
        if file_hash(directory / item["filename"], limit=maximum) != item["sha256"]:
            raise ValueError(key + " digest does not match the engine lock")
    with zipfile.ZipFile(directory / expected["wheel"]["filename"]) as archive:
        entries = archive.infolist()
        names = [entry.filename for entry in entries]
        if len(names) != len(set(names)) or sum(e.file_size for e in entries) > MAX_EXPANDED_BYTES:
            raise ValueError("native wheel has duplicate members or exceeds expansion limit")
        for entry in entries:
            name = entry.filename
            path = Path(name)
            if path.is_absolute() or ".." in path.parts or "\\" in name or stat.S_ISLNK(entry.external_attr >> 16):
                raise ValueError("unsafe native wheel member")
        if json.loads(archive.read("tft_simulator/_build_info.json")) != expected["build_info"]:
            raise ValueError("wheel build identity differs from the engine lock")
    return expected


def verify_installed(*, source_only=False):
    """Bind installed Python, extension and data bytes to the original wheel."""
    lock = load_lock()
    if not source_only:
        require_environment(lock)
    root = package_root()
    parent = root.parent
    actual_python = {str(p.relative_to(parent)): file_hash(p)
                     for p in root.rglob("*.py")}
    if actual_python != lock["python_files"]:
        raise RuntimeError("native Python contract files differ from the locked wheel")
    expected = lock["artifact"]
    native = parent / expected["wheel"]["native_member"]
    if file_hash(native) != expected["wheel"]["native_sha256"]:
        raise RuntimeError("installed extension digest differs from the engine lock")
    if json.loads((root / "_build_info.json").read_text()) != expected["build_info"]:
        raise RuntimeError("installed native build identity differs from the engine lock")
    data_paths = sorted((p for p in (root / "data").rglob("*") if p.is_file()),
                        key=lambda path: str(path.relative_to(parent)))
    digest = hashlib.sha256()
    for path in data_paths:
        row = [str(path.relative_to(parent)), file_hash(path)]
        digest.update(json.dumps(row, separators=(",", ":")).encode() + b"\n")
    if (len(data_paths) != expected["wheel"]["data_file_count"] or
            digest.hexdigest() != expected["wheel"]["data_sha256"]):
        raise RuntimeError("installed native data differs from the engine lock")
    supplied_data = os.environ.get("TFT_DATA_DIR")
    if supplied_data and Path(supplied_data).resolve() != root / "data":
        raise RuntimeError("TFT_DATA_DIR overrides the locked packaged native data")
    return {"root": str(root), "source_revision": expected["source_revision"],
            "native_sha256": expected["wheel"]["native_sha256"],
            "data_sha256": expected["wheel"]["data_sha256"],
            "qualification": lock["qualification"], "source_only": source_only}
