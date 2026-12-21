# Constructive formation imitation

This experiment asks whether a small policy can learn to place a whole roster
from search examples. The control learns the authored placements. Both arms
freeze before the separate benchmark runs any evaluation fights. Training NLL
measures how well the policy predicts its labels. It cannot establish a combat
gain, and the report always sets `ready_for_search` to `false`.

## Run

Use the locked runtime, Torch and a new output directory. Supply the same
primary and ordered extra sources used for adaptive collection.

```sh
python -m tft_ai.formation_imitation \
  --dataset /path/to/primary \
  --extra-train-dataset /path/to/older-run \
  --adaptive /path/to/adaptive-run \
  --out /path/to/new-models --seed 21 --epochs 20
```

Repeat `--extra-train-dataset` for additional disjoint sources. Omit it for a
single source. Omit `--adaptive` to run both arms using only original panels.
When supplied, the adaptive artifact requires the companion
`adaptive_training.load_adaptive` validator. Invalid evidence aborts the run.

## Data and admission

The [collector](combat-dataset.md) previously admitted each candidate through
the simulator. The strict dataset loader verifies the schedule, scenarios,
board and layout hashes, receipts and provenance. The ranking experiment's
source loader also checks whole-pool separation, shared vocabulary and runtime,
training budgets and global seed reservations. The trainer reads the same
checked sources again to recover the admission metadata missing from ranking
panels and verifies their dataset digests.

For each train panel and every primary validation panel, the trainer replays
the original admission with the positioning stress helper. It passes an empty
list of new fight roots. This costs native resets and checks the scenario,
fixed inputs, runtime, effective admission seed, authored layout, exact legal
cells and every candidate board. The trainer never calls combat. Extra-source
validation stays out of admission, training and prediction. No test matchup
is requested.

`encode_formation` supplies the ordered public units and common native cells.
Owned coordinates are zero, stars and champion IDs are retained, and the
opponent keeps its public coordinates. This pool has no items. Unknown
champions and equipment are rejected. Each label must round-trip through
`decode_layout` in roster order. Seeds, outcomes, source identity, old own
positions and candidate rankings never enter the model.

## One target per training case

A case key combines the dataset digest with its local ID. The two arms use
the same retained cases. `authored_imitation` always learns candidate zero.
For `search_imitation`, the following counts are mutually exclusive.

| Label | Selection rule |
| --- | --- |
| `weak` | Screening only. Drop a root if any candidate timed out. With at least two shared completed roots, select the highest win-plus-half-draw score if it strictly beats authored. Earlier candidates win ties. |
| `confirmed` | The validated adaptive record replaces screening with a confirmed original candidate for this exact matchup. |
| `authored_fallback` | Keep authored on ties, inadequate shared evidence, no improvement or a validated adaptive fallback. |
| `excluded` | An adaptive record with a null selection marks the case unscorable. Remove it from both arms. |

Adaptive records never add a second example. Unknown, duplicate or non-train
keys fail closed. The manifest records each original candidate index, the
number of completed screening roots and whether an adaptive record applied.
`excluded_roots` counts censored original screening roots separately from
excluded cases. No validation outcome affects a target, weight, shuffle,
checkpoint or prediction.

## Fitting and replay

The two copies of `FormationPolicy` share initial weights and shuffled panel
orders. Defaults are CPU, one thread, seed 21, 20 epochs, batches of 16,
Adam at 0.001, width 32, one encoder layer, four heads, feed-forward width 64
and no catalog semantics. The value head stays frozen. Each epoch includes
the final partial batch. Each arm takes one step per batch and keeps the
last epoch.

Teacher forcing uses the existing masked autoregressive decoder. Occupied
cells leave the mask after each assignment. Padding uses the decoder's
`-1` sentinel with zero log-probability contribution. Batch loss is the
negative sum of sequence log probabilities divided by the total active
owned units. Checks cover pointer scores before masking, outputs, losses,
gradients, parameters and optimizer state.

* `manifest.json` uses `tft.ai.formation_imitation.freeze.v1`. It pins source
  records, the optional `adaptive_dataset_sha256` (null when absent),
  `seed_mapping_sha256` over the combined string-keyed ledger, implementation,
  configuration, labels, training diagnostics and each run's artifact hashes.
* Each run names a `FormationPolicy.save` checkpoint and prediction JSON.
  Load the checkpoint with `FormationPolicy.load` and replay greedy decoding
  on the primary validation inputs in dataset order and the recorded batch
  size. The file contains `method`, `seed`, `layouts` and `layout_hashes`.
  Each case maps to a complete ordered list of signature, column (`col`) and
  row assignments. Greedy decoding may produce a layout outside the original
  candidate bank.
* `report.json` records the manifest file SHA-256, primary dataset digest,
  validation coverage and training diagnostics. Compare hashes before using
  the predictions for paired native evaluation. Preserve both arms.

## Executed development run (2026-12-21)

[Native receipt](adaptive-imitation-native-20261221.json): both arms
trained for 20 epochs on 252 admitted examples (320 optimizer steps each),
with matched initial weights and shuffles. The search arm used 38
screening-only labels, 4 independently confirmed labels and 210 authored
fallbacks. Both runs reduced training NLL; this is not a selection metric.
The frozen policies were evaluated in a separate 36-matchup benchmark.
No test-fold evaluation, checkpoint promotion or deployment was performed.
