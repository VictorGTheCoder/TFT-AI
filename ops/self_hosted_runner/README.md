# Dedicated TFT-AI runner support

This directory owns the storage guard and recovery hook for the private Linux
TFT-AI runner. The AI workflow consumes the pinned simulator binary; these
helpers do not configure or compile the engine. Keep the Ubuntu 26.04 job
container, pinned Python interpreter, installed native tests and
`--require-no-toolchain` gate when changing runner routing.

## Files and installation mapping

| Repository file | Reviewed host destination or purpose |
| --- | --- |
| `check-storage.py` | `/etc/tft-ai-ci/check-storage.py`; startup and per-job storage verification |
| `repair-ownership.py` | `/etc/tft-ai-ci/repair-ownership.py`; bounded recovery of this runner's work/tool files |
| `job-started.sh` | `/etc/tft-ai-ci/job-started.sh`; the `ACTIONS_RUNNER_HOOK_JOB_STARTED` hook |
| `examples/storage.json` | Adapt to `/etc/tft-ai-ci/storage.json` after verifying the existing private volume |
| `examples/docker-daemon.json` | Adapt to `/etc/docker/daemon.json` for the dedicated daemon |
| `examples/containerd-config.toml` | Adapt to `/etc/containerd/config.toml`; separate persistent data root |
| `examples/daemon-storage.conf` | Drop-in for both `docker.service` and `containerd.service` |
| `examples/runner-storage.conf` | Drop-in for the actual newly registered runner service |
| `test_storage_guard.py`, `test_runner_ownership.py` | Standard-library regression tests; no daemon or mount required |
| `ci-step.example.yml` | Unit-job step to insert after the managed interpreter is installed |

The example paths are illustrative. Keep every daemon, work, tool, cache,
interpreter and XDG path on the verified private ext4 volume. Update all
configuration files consistently when selecting another path. Derive the
literal mount-unit name instead of guessing its escaping:

```bash
systemd-escape --path --suffix=mount /srv/tft-ai-ci
```

The example UUID, receipt hash and ownership-container digest are deliberately
`null`; startup must refuse them. Populate them only from the reviewed storage
completion receipt, the actual mounted filesystem and the preflighted official
Ubuntu image digest. Verify the backing image path/size and set the runner UID
and GID from its actual account. The example `1000:1000` is not an account
selection rule. Keep filled deployment configuration, credentials, receipts and
logs on the host, outside Git.

## Deployment and operating contract

Inspect the target host and existing configuration before installation. Preserve
other runners, services, mounts and active training. Use the separately approved
private volume and dedicated daemon; these helpers contain no formatting or
mount-creation operation. Install the reviewed scripts and configuration as
root-owned regular files. Make the hook executable and readable by the runner.
Review any existing destination before replacing it.

The guard verifies the exact mount, ext4 UUID, loop backing image, image size,
receipt hash, mount options and all configured directories. It requires
`rw,nosuid,nodev` and executable storage, refuses below **15 GiB** free, and
warns below **50 GiB**. Both daemon services and the runner must retain their
storage preconditions and binding to the exact mount unit.

Use the authorized runner account and its reviewed access to the dedicated
Docker daemon. The runner is scoped to **TFT-AI**, with the additional
`tft-ai-runtime` label; do not reuse simulator routing labels. Register it with a
short-lived token that is never written to Git or service environment files.
The service uses explicit XDG, Docker and cache paths; it does not override
`HOME`. Checkout keeps `persist-credentials: false`, and the workflow keeps
`contents: read` with the download token scoped to its download step.

The service starts with `GIT_CONFIG_GLOBAL=/dev/null` as a fail-closed default.
Before checkout, each job creates a unique mode-0600 global Git file beneath
its actual shell `RUNNER_TEMP`, then exports its path and
`GIT_CONFIG_NOSYSTEM=1` through `GITHUB_ENV`. Checkout writes global
`safe.directory` configuration, so `/dev/null` cannot remain its writable
configuration target. Resolving the path inside each job supports both the
host and container paths without changing `HOME`; Git commands use the isolated
job configuration. The normal runner temp cleanup and ownership hook cover these
private job files.

Before starting jobs, validate the actual service configuration, mounted volume
and daemon data roots, then run the real Ubuntu 26.04 installed-runtime
preflight with its normal executable PATH. Record the image digest and
ownership-hook duration on the host. Local guard tests do not replace this
preflight or an executed GitHub job.

## Recovery behavior

The job-start hook verifies storage and serializes recovery with a dedicated
lock. It rejects nested mounts and unrelated active containers using the work
or tool roots. It repairs only those two roots with `chown --from=0`, using the
preflighted image with no network or pull. Timeout and ordinary cancellation
remove the exact owned repair container; interrupted creation is recovered only
by its unique name and verified image, command and mount scope. A later hook
can remove a matching abandoned repair while holding the same lock.

The runner's initial temp cleanup precedes this hook in [runner
2.339.1](https://github.com/actions/runner/blob/v2.339.1/src/Runner.Worker/JobRunner.cs).
After ownership repair, the hook removes only `native-runtime`, `ai-wheels` and
`ai-native-receipt.json` under the verified work directory's `_temp`. It preserves
current runner command files. Keep the workflow's normal final ownership
restoration, including `RUNNER_TEMP`, as well as this recovery path.

Reboot recovery is **manual and fail-closed**. These files install neither a
persistent mount unit nor an fstab entry. Remount the same already-formatted
image with its reviewed options, verify its identity with the guard, then start
the dedicated services. An absent or wrong mount must never fall back to an
ordinary root-filesystem directory. Do not rerun a formatter as recovery.

Keep exact installation and rollback receipts on the host. Coordinate any
rollback with active jobs; stop or remove only the newly provisioned task-owned
services and configuration. Preserve the backing image and unrelated data.

## Focused validation

From the TFT-AI repository root:

```bash
python3 -B -m unittest discover -s ops/self_hosted_runner -p 'test_*.py' -v
```

The 16 tests cover storage identity/options/free-space refusal, path ownership
boundaries, active-workload refusal, cancellation and timeout cleanup, and
preservation of live runner temp files. They use synthetic identities and mocked
Docker calls, and do not deploy services or poll CI.
