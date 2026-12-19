#!/usr/bin/env python3
"""Download, verify or install the locked binary. No source build fallback."""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import urllib.parse
import urllib.request

SOURCE = Path(__file__).resolve().parents[1] / "src/tft_ai/runtime.py"
spec = importlib.util.spec_from_file_location("_tft_ai_runtime_installer", SOURCE)
runtime = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runtime)


class SafeRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, request, fp, code, msg, headers, new_url):
        if urllib.parse.urlparse(new_url).scheme != "https":
            raise ValueError("release redirects must use HTTPS")
        redirected = super().redirect_request(request, fp, code, msg, headers, new_url)
        if urllib.parse.urlparse(request.full_url).netloc != urllib.parse.urlparse(new_url).netloc:
            redirected.remove_header("Authorization")
        return redirected


def request(url, *, binary=False):
    headers = {"Accept": "application/octet-stream" if binary else "application/vnd.github+json",
               "X-GitHub-Api-Version": "2022-11-28"}
    token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN")
    if token:
        headers["Authorization"] = "Bearer " + token
    return urllib.request.build_opener(SafeRedirect()).open(
        urllib.request.Request(url, headers=headers), timeout=30)


def require_space(path):
    if shutil.disk_usage(path).free < 2 * 1024 ** 3:
        raise RuntimeError("native wheel installation requires 2 GiB free workspace space")


def download(destination):
    lock = runtime.load_lock()
    release = lock["release"]
    destination = Path(destination).resolve()
    if destination.exists():
        raise FileExistsError("download destination must not already exist")
    destination.parent.mkdir(parents=True, exist_ok=True)
    require_space(destination.parent)
    base = "https://api.github.com/repos/" + release["repository"]
    url = base + "/releases/tags/" + urllib.parse.quote(release["tag"], safe="")
    with request(url) as response:
        payload = response.read(1024 * 1024 + 1)
    if len(payload) > 1024 * 1024:
        raise ValueError("release metadata exceeds its bound")
    metadata = json.loads(payload)
    if metadata.get("draft") or metadata.get("prerelease") != release["prerelease"]:
        raise ValueError("release qualification does not match the engine lock")
    assets = {item["name"]: item for item in metadata["assets"]}
    bounds = {runtime.MANIFEST: 65536,
              lock["artifact"]["wheel"]["filename"]: runtime.MAX_WHEEL_BYTES,
              lock["artifact"]["executable"]["filename"]: runtime.MAX_EXECUTABLE_BYTES}
    with tempfile.TemporaryDirectory(prefix=".tft-native-", dir=destination.parent) as temporary:
        staging = Path(temporary)
        for name, maximum in bounds.items():
            asset = assets.get(name)
            if not asset or not 0 < asset["size"] <= maximum:
                raise ValueError("missing or oversized release asset: " + name)
            total = 0
            with request(base + "/releases/assets/" + str(asset["id"]), binary=True) as response:
                with (staging / name).open("xb") as output:
                    while block := response.read(1024 * 1024):
                        total += len(block)
                        if total > maximum:
                            raise ValueError("release asset exceeded its byte bound")
                        output.write(block)
            if total != asset["size"]:
                raise ValueError("release asset was truncated")
        runtime.verify_artifact(staging, source_only=True)
        staging.rename(destination)
    return {"artifact_dir": str(destination), "release": release,
            "qualification": lock["qualification"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("download", "verify", "install", "check-installed"))
    parser.add_argument("--artifact-dir", type=Path)
    parser.add_argument("--source-only", action="store_true",
                        help="unit contract source only; never admits native execution")
    args = parser.parse_args()
    if args.command == "check-installed":
        result = runtime.verify_installed(source_only=args.source_only)
    else:
        if not args.artifact_dir:
            parser.error("--artifact-dir is required")
        if args.command == "download":
            result = download(args.artifact_dir)
        else:
            result = runtime.verify_artifact(args.artifact_dir, source_only=args.source_only)
            if args.command == "install":
                if sys.prefix == sys.base_prefix:
                    parser.error("install into a virtual environment")
                require_space(Path(sys.prefix))
                environment = {k: v for k, v in os.environ.items()
                               if not k.startswith("PIP_") and k not in (
                                   "GH_TOKEN", "GITHUB_TOKEN", "PYTHONPATH", "PYTHONHOME", "TFT_DATA_DIR")}
                environment.update(PIP_CONFIG_FILE=os.devnull, PIP_DISABLE_PIP_VERSION_CHECK="1",
                                   PIP_NO_INPUT="1", PYTHONNOUSERSITE="1")
                # Different qualified source builds currently share version 0.1.0.
                # Reinstall the verified bytes instead of keeping a same-version wheel.
                subprocess.run([sys.executable, "-m", "pip", "install", "--force-reinstall",
                                "--no-deps", "--no-index", "--only-binary=:all:",
                                str(args.artifact_dir / result["wheel"]["filename"])],
                               env=environment, check=True)
                result = runtime.verify_installed(source_only=args.source_only)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
