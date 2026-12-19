#!/usr/bin/env python3
"""Recover only this runner's work/tool ownership before checkout, after crashes."""
from __future__ import annotations

import fcntl
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import time
import uuid


def selected_roots(config):
    mount = Path(config["mount"]).resolve()
    roots = [Path(config["paths"][key]).resolve() for key in ("work", "tools")]
    protected = [Path(config["paths"][key]).resolve() for key in ("docker", "containerd")]
    for path in roots:
        if path == mount or not path.is_relative_to(mount):
            raise ValueError("ownership repair escaped its dedicated work/tool subtree")
        if any(path.is_relative_to(other) or other.is_relative_to(path) for other in protected):
            raise ValueError("ownership repair overlaps a daemon data root")
    if roots[0].is_relative_to(roots[1]) or roots[1].is_relative_to(roots[0]):
        raise ValueError("work and tool roots are not distinct")
    return roots


def reject_nested_mounts(roots, mount_targets):
    for value in mount_targets:
        target = Path(value)
        if any(target.is_relative_to(root) for root in roots):
            raise ValueError("ownership repair refuses an unexpected nested/bind mount")


def docker_output(*arguments):
    return subprocess.run(["docker", *arguments], check=True, text=True,
                          capture_output=True, timeout=30).stdout.strip()


def remove_owned_container(identifier):
    if not re.fullmatch(r"[0-9a-f]{64}", identifier):
        raise ValueError("Docker did not return an exact task container ID")
    subprocess.run(["docker", "rm", "--force", identifier], check=True,
                   stdout=subprocess.DEVNULL, timeout=30)


def expected_command(config):
    return ["chown", "-hR", "--from=0", f"{config['runner_uid']}:{config['runner_gid']}",
            "--", "/repair/work", "/repair/tools"]


def is_owned_repair(item, config, roots):
    expected_mounts = {(str(path), "/repair/" + name) for name, path in zip(("work", "tools"), roots)}
    mounts = item.get("mounts", [])
    return (bool(re.fullmatch(r"/tft-ai-ownership-[0-9]+-[0-9a-f]{8}", item.get("name", "")))
            and item.get("image") == config["ownership_image"]
            and item.get("command") == expected_command(config)
            and item.get("label") == config["filesystem_uuid"]
            and len(mounts) == 2
            and all(entry.get("Type") == "bind" and entry.get("RW") for entry in mounts)
            and {(entry.get("Source"), entry.get("Destination")) for entry in mounts} == expected_mounts)


def cleanup_prior_repairs(config, roots):
    # The caller holds the dedicated lock. Matching repairs are leftovers of a
    # terminated hook, never a concurrently running healthy hook.
    identifiers = docker_output("ps", "--all", "--quiet", "--filter",
                                "label=tft.ai.runner.repair=" + config["filesystem_uuid"]).splitlines()
    template = ('{"id":{{json .Id}},"name":{{json .Name}},"image":{{json .Config.Image}},'
                '"command":{{json .Config.Cmd}},"mounts":{{json .Mounts}},'
                '"label":{{json (index .Config.Labels "tft.ai.runner.repair")}}}')
    for identifier in identifiers:
        item = json.loads(docker_output("inspect", "--format", template, identifier))
        if not is_owned_repair(item, config, roots):
            raise ValueError("a repair label belongs to an unexpected container; refusing to stop it")
        remove_owned_container(item["id"])


def refuse_active_workloads(roots):
    # JOB_STARTED precedes the current job's container startup in runner 2.339.1.
    # Inspect only mount metadata, never another container's environment.
    for identifier in docker_output("ps", "--quiet").splitlines():
        mounts = json.loads(docker_output("inspect", "--format", "{{json .Mounts}}", identifier))
        for entry in mounts:
            source = Path(entry.get("Source", ""))
            if source.is_absolute() and any(source.is_relative_to(root) or root.is_relative_to(source)
                                            for root in roots):
                raise ValueError("an active container still uses this runner's work/tools: " + identifier)


def run_owned_repair(config, roots):
    container_name = "tft-ai-ownership-" + str(os.getpid()) + "-" + uuid.uuid4().hex[:8]
    command = ["docker", "create", "--pull=never", "--network=none", "--read-only",
               "--cap-drop=ALL", "--cap-add=CHOWN", "--cap-add=DAC_OVERRIDE",
               "--name", container_name,
               "--label", "tft.ai.runner.repair=" + config["filesystem_uuid"]]
    for mount_name, path in zip(("work", "tools"), roots):
        command.extend(["--mount", f"type=bind,source={path},target=/repair/{mount_name}"])
    command.extend([config["ownership_image"], *expected_command(config)])
    identifier = None
    try:
        created = subprocess.run(command, check=True, text=True, capture_output=True, timeout=30)
        identifier = created.stdout.strip()
        if not re.fullmatch(r"[0-9a-f]{64}", identifier):
            raise ValueError("Docker did not return an exact repair container ID")
        subprocess.run(["docker", "start", "--attach", identifier], check=True, timeout=300)
    finally:
        # Killing only the attached client leaves daemon-side work alive. Stop
        # and remove exactly our created container on timeout/cancellation too.
        if identifier and re.fullmatch(r"[0-9a-f]{64}", identifier):
            remove_owned_container(identifier)
        else:
            # Creation can reach the daemon before a cancelled client receives
            # its ID. Recover only our unique name after checking its full scope.
            template = ('{"id":{{json .Id}},"name":{{json .Name}},"image":{{json .Config.Image}},'
                        '"command":{{json .Config.Cmd}},"mounts":{{json .Mounts}},'
                        '"label":{{json (index .Config.Labels "tft.ai.runner.repair")}}}')
            result = subprocess.run(["docker", "inspect", "--format", template, container_name],
                                    text=True, capture_output=True, timeout=30)
            if result.returncode == 0:
                item = json.loads(result.stdout)
                if item.get("name") != "/" + container_name or not is_owned_repair(item, config, roots):
                    raise ValueError("cancelled creation found an unexpected container; refusing removal")
                remove_owned_container(item["id"])
            elif not any(value in result.stderr.lower() for value in ("no such object", "no such container")):
                raise subprocess.CalledProcessError(result.returncode, result.args, stderr=result.stderr)


def cleanup_task_outputs(work):
    temporary = work / "_temp"
    if (not temporary.is_dir() or temporary.is_symlink()
            or temporary.stat().st_dev != work.stat().st_dev):
        raise ValueError("unexpected runner temp directory")
    removed = []
    for name in ("native-runtime", "ai-wheels", "ai-native-receipt.json"):
        path = temporary / name
        if path.is_symlink():
            path.unlink()
        elif path.is_dir():
            shutil.rmtree(path)
        elif path.is_file():
            path.unlink()
        else:
            continue
        removed.append(name)
    return removed


def cancelled(signum, frame):
    raise InterruptedError("ownership recovery was cancelled")


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: repair-ownership.py /etc/tft-ai-ci/storage.json")
    config_path = Path(sys.argv[1])
    subprocess.run([sys.executable, str(Path(__file__).with_name("check-storage.py")),
                    str(config_path)], check=True)
    config = json.loads(config_path.read_text())
    if (os.getuid(), os.getgid()) != (config["runner_uid"], config["runner_gid"]):
        raise ValueError("ownership hook is not running as the configured unprivileged runner")
    image = config.get("ownership_image")
    if not isinstance(image, str) or not re.fullmatch(r"ubuntu@sha256:[0-9a-f]{64}", image):
        raise ValueError("the preflighted official Ubuntu image digest is not configured")
    roots = selected_roots(config)
    listing = subprocess.run(["findmnt", "--json", "--list", "--output", "TARGET"],
                             check=True, text=True, capture_output=True, timeout=10)
    reject_nested_mounts(roots, [item["target"] for item in json.loads(listing.stdout)["filesystems"]])
    signal.signal(signal.SIGTERM, cancelled)
    started = time.monotonic()
    lock_path = Path(config["paths"]["data"]) / "ownership-repair.lock"
    descriptor = os.open(lock_path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    with os.fdopen(descriptor, "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        subprocess.run(["docker", "image", "inspect", image], check=True,
                       stdout=subprocess.DEVNULL, timeout=15)
        cleanup_prior_repairs(config, roots)
        refuse_active_workloads(roots)
        run_owned_repair(config, roots)
        removed = cleanup_task_outputs(roots[0])
    print(json.dumps({"ownership_repair_seconds": round(time.monotonic() - started, 3),
                      "removed_known_temp_outputs": removed, "before_checkout": True}))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, KeyboardInterrupt, subprocess.SubprocessError) as error:
        raise SystemExit("TFT-AI ownership hook refused job startup: " + str(error))
