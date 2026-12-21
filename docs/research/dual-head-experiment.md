# Direct placement ranking and combat probabilities

Does a separate scalar output improve within-matchup ordering while preserving
the quality of outcome probabilities? The [previous comparison](ranking-experiment.md)
found higher mean pairwise accuracy for the combined loss than for prediction
alone. Both had worse probability scores than the constant. This experiment
keeps those two controls and changes where the ranking loss enters the model.

## Fixed protocol

Choose the primary development dataset, ordered extra datasets and fit budget
before inspecting validation results. Use the verified locked installation
with Torch and a new output directory.

```sh
python -m tft_ai.dual_head_experiment --dataset PATH --extra-train-dataset EXTRA_PATH --out NEW_PATH --seeds 21 22 23 --epochs 50
```

Repeat `--extra-train-dataset` once per additional source or omit it.
Each path names a [collector](combat-dataset.md) directory or its
`dataset.json`. Directory loading also checks the saved plan. The runner
uses the original strict loader, source checks and training summary.
Integrity checks cover all receipts. Only train cases from the supplied
sources enter fitting. Only primary validation boards enter prediction.
Test rosters remain in the pool for overlap checks and test cases stay sealed.
The runner executes no fights.

Sources must share one runtime, collector implementation and ordered
vocabulary. Full pools must have disjoint roster IDs and compositions.
All admission and reference roots and effective native seeds must be disjoint,
including extra validation reservations. Scoring reserves the entire merged
ledger outside each reference panel. The pooled limit is 256 training cases
and 4,096 receipts including timeouts. At least one completed training
receipt and one strict training pair are required.

## What changes across arms

`DualHeadEvaluator` reuses the [sum model](evaluator-models.md) through its
32-unit hidden SiLU and keeps its original three-logit layer. A second
linear layer reads the same hidden vector and produces one unrestricted
score per candidate. A common bias would cancel in every gap, so this layer
has 32 weights and no bias. Both losses can update the shared representation.
In the separate arm each loss has a gradient path to only its own output
layer. Sharing the encoder means ranking updates can still affect calibration.

| Arm | Loss | Score for ordering |
| --- | --- | --- |
| `prediction` | Existing categorical loss | p(win) + 0.5 p(draw) |
| `coupled` | Existing combined loss, including scale 4 on probability-derived gaps | p(win) + 0.5 p(draw) |
| `separate` | Categorical loss plus direct pairwise loss with unit weight | Raw scalar output |

Fix the direct scale at **1.0** before fitting. One raw score unit gives
one unit at the softplus input. For each prepared pair use
`softplus(-(score_better - score_worse))`. Average pairs within each panel,
then average panels with pairs equally within the batch. Use the existing
[Panel rules](ranking-objectives.md) throughout. Only strict comparisons
on at least two jointly completed roots train ranking. Every individual
completion contributes to the receipt-mean categorical loss, including
completions on roots where another candidate timed out.

For vocabulary size V, each checkpoint contains 1,603 + 8V parameters.
The two controls freeze the rank head at initialization. Adam skips its
absent gradients, leaving 1,571 + 8V active parameters. With 29 champions
the counts are 1,835 total and 1,803 active in controls. All 1,835 are
active in the separate arm. This comparison changes effective capacity
as well as how ranking gradients reach the encoder.

For each seed, copy the complete initial model into all three arms. Replay
the same whole-panel permutations from a separate CPU generator seeded
identically. Use one CPU thread, Adam at 0.001 and batches of eight panels.
Keep flat, insufficient and fully censored panels and the final partial
batch. Missing terms give zero data gradients on active weights. Adam
still steps and can move weights through stored moments. Keep the final
update with no checkpoint selection or tuning. The defaults give nine fits.
The existing budget allows 2–8 unsigned 64-bit seeds with distinct low
32 bits and 1–100 epochs.

## Frozen evidence

All checkpoints, predictions and `manifest.json` are written before the
first validation comparison. Keep the original sources and previous runs.
A partial directory can remain after failure. Require `report.json`, check
its `manifest_sha256` against the manifest bytes and verify every file
listed in `artifacts_sha256`. The scorer checks prediction hashes on read.

* The `tft.ai.dual_head_experiment.freeze.v1` manifest records the ordered
  source identities, full pools, plan and seed ledger digests, local train
  IDs, training counts, runtime and implementation hashes. It also records
  the configuration, parameter counts, per-seed initialization and order
  hashes, and each run's filenames and epoch means over optimizer steps.
  `sources[0].dataset_sha256` identifies the primary collector state.
* Each `<objective>-<seed>.pt` holds the final CPU state, ordered champions,
  classes and fit identity. Load with `torch.load(path, map_location="cpu",
  weights_only=True)` and restore `state_dict` into
  `DualHeadEvaluator(saved["champions"])`. Replay each panel together on one
  CPU thread with the same software and board order.
* Each prediction JSON contains `objective`, `seed`, `classes` in win, draw,
  loss order, `model` and `ranking_scores`. Both maps use primary validation
  case IDs and original candidate order. The first holds softmax triples
  and the second holds finite scalar scores as defined above.

## Reading validation

Only the softmax triples enter model Brier error and log loss on individually
completed receipts. For `ranking_metrics` alone, sort the distinct scores
within a panel and map each to its zero-based index divided by the larger
of one and the number of distinct scores minus one. The adapter supplies
`(r, 0, 1-r)` so the existing ordering calculation recovers the ordinal
value r. This preserves exact ties and order. These rows carry no probability
interpretation and never enter probability metrics or prediction files.

Ranking uses every jointly completed validation root, even a single one.
Prediction ties receive half credit and canonical placement breaks selection
ties. Higher pairwise accuracy and lower top-one and top-two regret are
better. Top-two regret assumes perfect selection within the shortlist.
`validation.constant` reports the add-one training baseline and shared
coverage. Flat panels have joint completions with no strict pairs. Undefined
panels have no joint completions. Both are counted separately and excluded
from ranking means. Missing metrics are null.

`validation.runs` gives per-seed metrics. Compare arms within seed.
`macro_case` weights comparable cases equally and `macro_roster` averages
within own roster first. `validation.aggregate` gives means, sample standard
deviations, minima and maxima across training seeds on the same fights.
These measure fit variation. Search gains require a separate equal-budget
decision comparison. The report always sets `ready_for_search` to false.

## Executed native comparison — 2026-12-21

See [the native receipt](dual-head-decisions-native-20261221.json). The new
pool excludes 3,408 prior rosters. The collector executed 1,008 fights:
720 completed train labels and 287 completed validation labels, plus one
retained validation timeout. The three earlier datasets contribute only
their training cases. The resulting training set has 180 panels, 2,160
completed receipts, 73 informative panels and 288 strict ranking pairs.
Full pool and native-seed disjointness checks passed.

The nine matched fits used seeds 21–23 and 50 epochs, 1,150 Adam updates
per fit. The two control arms have 1,803 active parameters; the separate
arm has 1,835. The 24 fresh validation panels contain 11 comparable
panels (45 strict comparisons) and 13 flat panels. Means over fit seeds:

| Objective | Brier | Log loss | Pairwise accuracy | Top-one regret | Top-two regret |
| --- | ---: | ---: | ---: | ---: | ---: |
| Constant | 0.5004 | 0.6944 | 0.5000 | 0.2273 | 0.0909 |
| Prediction | 0.5295 | 0.7806 | 0.5399 | 0.3232 | 0.1414 |
| Coupled | 0.5644 | 0.8424 | 0.5535 | 0.2424 | 0.1515 |
| Separate | 0.5302 | 0.7565 | 0.5298 | 0.2828 | 0.1818 |

Separate improves mean log loss over coupled but not mean ranking accuracy
or selection regret. The simple constant remains stronger on mean
probability scores and regret. The direct head is an experimental candidate,
not a production selection. See the fresh paired decision evaluation in
[positioning-decisions.md](positioning-decisions.md).
