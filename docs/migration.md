# AI repository migration contract

## Ownership and dependency direction

TFT-AI depends on a verified `tft-simulator-native` wheel. The simulator does
not depend on TFT-AI. Native gameplay, environment facades, canonical legal
actions, observation/trajectory schemas, versioned runtime data, replay, and
native performance tooling remain in TFT-Simulator.

| Source in TFT-Simulator | Owner after coordinated cutover |
| --- | --- |
| `policies.py`, `search.py`, `evaluation.py` | `tft_ai` |
| `positioning_benchmark.py`, `_positioning_report.py` | `tft_ai` |
| `minimal_policy.py`, `positioning_ppo.py` | `tft_ai`; optional Torch |
| `positioning_task.py`, `positioning_experiment.py`, `positioning_generalization.py` | `tft_ai` |
| Positioning corpus generators and algorithm tests | TFT-AI |
| `_native`, data, `trajectory.py`, environment classes | TFT-Simulator |
| `benchmark.py`, `vector_benchmark.py`, `parallel.py`, PettingZoo adapters | TFT-Simulator |

The AI scenario-authoring fixture is a provenance-recorded fork of a small
native test helper. The native test helper remains native test infrastructure;
neither copy executes combat or owns runtime observation/action schemas.

## Preserved source lineage

The extraction input is the exact draft PR #1020 head
`93b29e3cd2fe2d220e7675eee929ce6df79871e5`, descended from staging
`e7ba484715ec9c9a1d824c3e284cc9d1f68caf81`. The imported PR commits are
`09da9f96`, `16874acc`, `73c0fdb0`, and `93b29e3c`. Original author metadata,
commit subjects, source paths, Git blob IDs, and original byte SHA-256 hashes
are recorded in [`migration-inputs.json`](migration-inputs.json). This is a
source-history reference, not a claim that newly generated commits retain the
simulator's original object IDs.

The migration changes namespace/imports, packaging, runtime admission, source
identity measurement, and corpus data location. Policy/model/PPO/search
algorithms and train/validation/test leakage boundaries remain the existing
implementation. Installed package identity is measured from its actual files;
an unrelated current working directory is never attributed as its Git source.

Active PR #1020 and its training checkout remain intact while this extraction
is validated. No active process, run directory, checkpoint, corpus, historical
result, or prepared selection is moved or retagged. Old evidence continues to
name the exact original implementation. New experiments use a new output
directory because the namespace and implementation hashes have changed.

## Native projection transition

`tft_ai.native_api` delegates hashing, transition reading, and training
projection to the simulator-owned trajectory module. It copies no native
schema validation or projection algorithm. Stable public aliases
`training_observation` and `training_mask` are preferred when supplied by a
qualified locked runtime. The temporary private-name fallback is allowed only
for the exact verified bootstrap source revision
`ff20093734e6f792fcbd2c8c3a7e3f0fdb94eed5`. Unsupported or incomplete native
protocols fail closed. Both public and legacy selection paths have focused
tests; native integration uses the real compact-action validator.

## Coordinated simulator cutover

The reviewable companion commit
[`561bb62ebe63ba2badf4dbafeacce57a0f472251`](https://github.com/VictorGTheCoder/TFT-Simulator/commit/561bb62ebe63ba2badf4dbafeacce57a0f472251)
is descended from the existing #1020 head and the #1021 artifact seam.
It removes the migrated research modules, their CMake package copies, optional
Torch extra, research generators, and algorithm tests from the simulator. It
removes old AI exports from `tft_simulator.__init__` and exposes the two public
trajectory aliases. It does not add imports or reverse compatibility shims
from the simulator into TFT-AI. Therefore there is one implementation owner
after cutover.

The companion is an integration delta, not a second PR carrying the #1020
implementation. Apply that delta through the existing #1020 branch lineage
only after this private repository and its reviewed native release are
published and the installed smoke passes. Keep #1020 draft while its existing
research review remains open. The simulator cutover also depends on the
native wheel/provenance seam in #1021. Do not merge the removal separately into
a state with no tested AI consumer.

The first transition smoke used the immutable ff200937 runtime, which retained
its historical Python research files. The final development candidate instead
pins clean cutover commit `561bb62ebe63ba2badf4dbafeacce57a0f472251` and contains
only the five native-owned Python modules. TFT-AI never imports historical
research implementations from an engine wheel. Old runtime bytes remain
immutable so existing receipts continue to identify what actually ran.

## Runtime distribution and qualification

The development release `native-561bb62e-dev.1` mirrors three unmodified producer
assets: native wheel, `TFTSimulator`, and `native-python-artifact.json`. It is a
private development prerelease, locally validated on the recorded runtime.
It has **not** earned successful-staging-CI qualification merely by being
mirrored. The immutable mirror is stored in the private TFT-Simulator
repository so making TFT-AI public does not publish the simulator wheel,
executable, or data. Public TFT-AI CI does not receive a token for the
simulator repository and does not download the native runtime.

To advance the lock, select a qualified successful staging producer artifact,
verify source revision, binary/data/Python-file hashes and environment, publish
a new immutable mirror tag, update the complete checked-in lock, and run both
source and installed integration gates. A wheel version string is insufficient.
Never silently relax the environment test or fall back to native source builds.

## CI execution contract

The public workflow runs on GitHub-hosted Ubuntu 24.04 with CPython 3.12.13 and
exercises policy, PPO, generalization-corpus validation, installer, adapter,
and runtime-lock tests. This Python build is for simulator-independent source
tests; the private native runtime remains locked to CPython 3.12.14. The
workflow skips while TFT-AI is private, so it consumes no paid hosted-runner
time, and activates automatically when TFT-AI becomes public. It has no
credential or dependency that grants access to the private simulator
repository. Search, benchmark, positioning-task, fixed-corpus, and native
integration suites remain for authorized maintainers with the private runtime;
public CI does not claim those results.

Official setup references reviewed for this workflow:
[Ubuntu container tags](https://hub.docker.com/_/ubuntu),
[uv managed Python](https://docs.astral.sh/uv/guides/install-python/),
[setup-uv](https://github.com/astral-sh/setup-uv),
[checkout](https://github.com/actions/checkout), and
[setup-python](https://github.com/actions/setup-python).
