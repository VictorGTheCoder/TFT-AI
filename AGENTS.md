# TFT-AI

This repository owns research policies, search, evaluation, corpus design,
models, training, and experiment orchestration. Set 19 is the default target;
legacy Set 18 is an explicit separate capability and is disabled by this lock.

The simulator remains authoritative for gameplay, native environments, legal
actions, observation/trajectory schemas, and versioned data admission. Never
duplicate those rules here or add a simulator-to-AI dependency. Native data and
the wheel must match `src/tft_ai/engine-lock.json` before any experiment runs.

Read `docs/migration.md` before changing migrated code. Preserve the experiment
evidence and train/validation/test boundaries from upstream PR #1020. Do not
restart or mutate an active training run while updating repository structure.

Use `tools/engine_runtime.py` to verify/install an existing binary. There is no
CMake, compiler, native source checkout, or native build fallback in this repo.
Run the focused unit suite for algorithm changes; run `tools/native_smoke.py`
for native-boundary changes. The smoke must run from an unrelated directory
against a wheel-installed TFT-AI package. CI failures are not optional skips.

The bootstrap native release is a locally validated development candidate,
not a qualified staging CI release. Update its source/hash/environment lock
only after reviewing new producer provenance and the real installed smoke.

After the initial bootstrap publication, use task branches and pull requests
targeting `main`. This repository does not require a separate staging branch.
Preserve active runs and their pinned environments while making changes.
Report CI run links and the actual observed status. If CI is pending, report
pending or use its completion notification; do not poll repeatedly or treat a
scheduled/skipped check as successful execution.
