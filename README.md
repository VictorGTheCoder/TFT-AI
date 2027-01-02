# TFT-AI

Python research for TFT positioning, independently packaged from the native
simulator. AI edits run Python tests and consume a verified prebuilt engine.
This repository has no native build system or compiler dependency.

The initial package is extracted from the existing simulator work at
[`93b29e3cd2fe2d220e7675eee929ce6df79871e5`](https://github.com/VictorGTheCoder/TFT-Simulator/commit/93b29e3cd2fe2d220e7675eee929ce6df79871e5),
including the still-draft [PR #1020](https://github.com/VictorGTheCoder/TFT-Simulator/pull/1020).
Its algorithm implementations and test contracts are retained. See
[the migration contract](docs/migration.md) for ownership, source hashes, active
run preservation, and the coordinated simulator cutover.

The [local validation record](docs/validation.md) includes the exact installed
wheel receipt, 140 passing source tests plus 131 subtests, and six passing
native integration tests. Hosted CI and release publication have separate
statuses from that local evidence.

## Quick start with the development runtime

The bootstrap runtime targets Linux x86-64, Ubuntu 26.04, glibc 2.43, and
CPython 3.12.14. Its full identity is in
[`src/tft_ai/engine-lock.json`](src/tft_ai/engine-lock.json). It is a locally
validated development candidate, **not** a qualified successful-staging-CI
artifact. It pins clean simulator cutover commit
[`561bb62ebe63ba2badf4dbafeacce57a0f472251`](https://github.com/VictorGTheCoder/TFT-Simulator/commit/561bb62ebe63ba2badf4dbafeacce57a0f472251).
The private TFT-Simulator release `native-561bb62e-dev.1` preserves its original wheel,
manifest, and CLI bytes. Version `0.1.0` alone is not a sufficient simulator pin.

From a compatible host, create a Python environment and install the locked
binary before the AI package:

```bash
uv python install 3.12.14
uv venv --python 3.12.14 --seed .venv
.venv/bin/python tools/engine_runtime.py download --artifact-dir artifacts/native
.venv/bin/python tools/engine_runtime.py install --artifact-dir artifacts/native
.venv/bin/python -m pip install --only-binary=:all: --index-url https://download.pytorch.org/whl/cpu torch==2.10.0
.venv/bin/python -m pip install --only-binary=:all: 'pytest>=8,<10' 'setuptools>=75,<81' wheel
.venv/bin/python -m pip install --no-deps --no-build-isolation -e .
```

Download requires read access to the private TFT-Simulator repository. Use a
normal authenticated GitHub token for that download process only. Public AI CI
does not receive a simulator token or download the native runtime. Existing
offline artifacts work without GitHub access:

```bash
.venv/bin/python tools/engine_runtime.py install --artifact-dir /absolute/path/to/native-artifact
```

The installer checks the exact manifest, wheel, matching CLI, source revision,
clean build profile, and environment. The runtime checks installed Python
contracts, extension, and all packaged data before native execution. Missing,
incompatible, stale, or modified artifacts fail with a concrete error; none of
these paths can compile the engine.

## Fast algorithm feedback

```bash
TFT_AI_UNIT_SOURCE_ONLY=1 .venv/bin/python -m pytest -q -m 'not native'
```

During an edit, select the owning files or a single test node; this avoids
waiting for unrelated corpus and model cases:

```bash
TFT_AI_UNIT_SOURCE_ONLY=1 .venv/bin/python -m pytest -q tests/test_positioning_search.py
TFT_AI_UNIT_SOURCE_ONLY=1 .venv/bin/python -m pytest -q tests/test_minimal_policy.py tests/test_positioning_ppo.py
```

The full source suite remains available to maintainers with access to the
private simulator runtime. These focused commands do not replace required
native integration for a boundary or runtime-lock change.

The public GitHub workflow runs policy, PPO, generalization-corpus validation,
installer, adapter, and runtime-lock tests that do not load the simulator. It
does not run search, benchmark, positioning-task, fixed-corpus, or native
integration tests, because those suites use simulator contracts, data, or
execution. Running those suites requires authorized access to the private
simulator runtime; they are not reported as public CI results. The workflow
skips while this repository is private and activates after it becomes public.

The source suite tests policies, search, benchmarking, corpus design, feature
projection use, task transport, leakage prevention, checkpointing, and PPO.
It loads the authentic Python trajectory contract from the verified wheel
without loading the extension. Its test double replaces only the native
compact-action validation call; actual action admission is exercised by the
separate native integration suite. A Linux x86-64 CPython 3.12 host with a
different libc or distribution may install these contract sources using
`install --source-only`. Other platforms need their own qualified runtime wheel.

Changes to runtime adapters, native protocol use, or the engine lock require
the installed smoke as well. Build a pure Python wheel, install it, and run
from an unrelated directory:

```bash
.venv/bin/python -m pip wheel --no-deps --no-build-isolation --wheel-dir dist .
.venv/bin/python -m pip install --force-reinstall --no-deps dist/tft_ai-0.1.0.dev1-py3-none-any.whl
cd /tmp
/absolute/path/to/TFT-AI/.venv/bin/python -I /absolute/path/to/TFT-AI/tools/native_smoke.py --expected-prefix /absolute/path/to/TFT-AI/.venv
```

That gate requires six real integration tests, zero skips, native consent
admission, supplied Set 19 board reset/move/swap/replay, two spawned workers,
eight preparation combats, two demonstration combats, two on-policy combats,
and an actual finite PPO optimizer update. The runtime CI container additionally
requires that CMake and C/C++ compilers are absent from its executable path.

See [10-HP Set 19 full-lobby self-play](docs/short_game_selfplay.md) for the new experimental complete-game RL consumer, dependencies and verification limitations.

## Experiments

Torch is optional for users of policies/search/evaluation. Training imports it
when requested; the approved training dependency is `torch==2.10.0`.

```bash
.venv/bin/python -m tft_ai.generalization_corpus --out runs/corpus
.venv/bin/python -m tft_ai.positioning_generalization --help
.venv/bin/python -m tft_ai.positioning_experiment --help
.venv/bin/python -m tft_ai.positioning_benchmark --help
```

### Early-game composition catalog

Generate a deterministic catalog of 1–3 cost Set 19 compositions and every
pairwise matchup in both board-side orientations:

```bash
.venv/bin/python -m tft_ai.early_game_corpus --out runs/early-game-corpus
```

The default catalog has 140 distinct 3–6 unit compositions, no 3-star units,
rare 3-cost 2-star units, and 0–5 native item components per composition with a
mean of 3. `catalog.json` holds compositions and provenance; `matchups.jsonl`
holds compact native matchup inputs to avoid repeating the large shared trait
fixture in every record. Use `materialize_scenario` from
`tft_ai.early_game_corpus` to restore the full native scenario before admission.

Set 19 supplied scenarios require explicit provisional numeric consent and
native admission. The locked engine disables legacy Set 18. Generated
experiments establish simulator results for their declared inputs; they do not
establish live-game fidelity or out-of-distribution performance. Existing run
directories, checkpoints, selection receipts, and prepared corpora remain
immutable; regenerate a new experiment when implementation identity changes.
