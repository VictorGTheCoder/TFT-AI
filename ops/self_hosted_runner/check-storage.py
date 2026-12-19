#!/usr/bin/env python3
"""Refuse runner/daemon startup without the reviewed private ext4 image."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys
import uuid


def validate_mount(config, record, backing_file, image_size, available):
    mount = Path(config["mount"])
    expected_uuid = config.get("filesystem_uuid")
    if not isinstance(expected_uuid, str) or str(uuid.UUID(expected_uuid)) != expected_uuid:
        raise ValueError("the reviewed filesystem UUID has not been configured")
    if (record.get("target") != str(mount) or record.get("fstype") != "ext4"
            or str(record.get("uuid", "")).lower() != expected_uuid):
        raise ValueError("the expected ext4 filesystem is not mounted at the exact CI mount point")
    source = record.get("source", "")
    if not re.fullmatch(r"/dev/loop[0-9]+", source):
        raise ValueError("the CI mount is not backed by the expected loop image")
    if Path(backing_file).resolve() != Path(config["image"]).resolve():
        raise ValueError("the mounted loop device uses a different image")
    if image_size != config["image_bytes"]:
        raise ValueError("the CI backing image has changed size")
    options = set(record.get("options", "").split(","))
    if not {"rw", "nosuid", "nodev"}.issubset(options) or "noexec" in options:
        raise ValueError("the CI mount lacks its reviewed execution and isolation options")
    if available < 15 * 1024**3:
        raise ValueError("private CI volume has less than the existing 15 GiB free-space floor")
    return available < 50 * 1024**3


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: check-storage.py /etc/tft-ai-ci/storage.json")
    config = json.loads(Path(sys.argv[1]).read_text())
    if config.get("schema") != "tft.ai.runner-storage.v1":
        raise ValueError("unknown runner storage configuration")
    receipt_hash = config.get("storage_receipt_sha256")
    if not isinstance(receipt_hash, str) or not re.fullmatch(r"[0-9a-f]{64}", receipt_hash):
        raise ValueError("storage completion has not been reviewed")
    receipt = Path(config["storage_receipt"])
    if receipt.is_symlink() or not receipt.is_file() or receipt.stat().st_size > 1024 * 1024:
        raise ValueError("the reviewed storage receipt is unavailable")
    if hashlib.sha256(receipt.read_bytes()).hexdigest() != receipt_hash:
        raise ValueError("the storage completion receipt changed")
    mount = Path(config["mount"])
    image = Path(config["image"])
    if image.is_symlink() or not stat.S_ISREG(image.stat().st_mode):
        raise ValueError("CI image is not a regular owned image file")
    result = subprocess.run(
        ["findmnt", "--json", "--mountpoint", str(mount),
         "--output", "TARGET,SOURCE,FSTYPE,UUID,OPTIONS"],
        check=True, text=True, capture_output=True, timeout=10,
    )
    records = json.loads(result.stdout).get("filesystems", [])
    if len(records) != 1:
        raise ValueError("there is no unique exact CI mount")
    record = records[0]
    source = record.get("source", "")
    if not re.fullmatch(r"/dev/loop[0-9]+", source):
        raise ValueError("unexpected CI mount source")
    backing = (Path("/sys/class/block") / Path(source).name / "loop/backing_file").read_text().strip()
    available = shutil.disk_usage(mount).free
    warning = validate_mount(config, record, backing, image.stat().st_size, available)
    device = mount.stat().st_dev
    for name, value in config["paths"].items():
        path = Path(value)
        if (not path.is_dir() or path.is_symlink()
                or not path.resolve().is_relative_to(mount.resolve())
                or path.stat().st_dev != device):
            raise ValueError("CI path escapes the verified filesystem: " + name)
    if warning:
        print("warning: private CI volume is below the existing 50 GiB warning threshold", file=sys.stderr)
    print(json.dumps({"mount": str(mount), "uuid": record["uuid"],
                      "available_bytes": available, "verified": True}, sort_keys=True))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
        raise SystemExit("TFT-AI storage guard refused startup: " + str(error))
