# Matched ranking-loss experiment

Does changing the loss improve placement ranking on fresh development
matchups? Choose the sources, model seeds and epoch count before inspecting
validation results. Use the locked installation with Torch and a new
output directory. This runner uses stored receipts and runs no fights.

```sh
python -m tft_ai.ranking_experiment \
  --dataset PATH \
  --extra-train-dataset OLD_PATH_1 \
  --extra-train-dataset OLD_PATH_2 \
  --out NEW_PATH --seeds 21 22 23 --epochs 50
```

The equivalent Python entry point returns the report dictionary.

```python
from tft_ai.ranking_experiment import run_experiment

report = run_experiment(primary, out, extra_train_datasets=[old_1, old_2],
                        seeds=(21, 22, 23), epochs=50)
```

## Which evidence enters the comparison

Use a freshly collected primary [development dataset](combat-dataset.md).
Exclude prior pools and corpora when generating its rosters. Pass zero or
more older datasets in a fixed order. Each path can name a collector
directory or its self-contained `dataset.json`. Passing a directory also
checks the separate plan.

| Evidence | Primary | Each extra |
| --- | --- | --- |
| Training receipts | All train cases | All train cases |
| Validation boards and scores | Prediction and evaluation | Excluded |
| Pool identities and seed reservations | Entire manifest and ledger | Entire manifest and ledger |

The runner verifies the installation and calls `combat_dataset.load_dataset`
on each path. Integrity checks read every split's receipts and recompute
diagnostics. The original schedule determines which cases can train.
Test rosters stay sealed in the pool manifests. The runner requires the
same ordered champion vocabulary, collector implementation and single
runtime identity throughout. It checks roster IDs and whole compositions
across all train, validation and test partitions, including unused rosters.
Every admission and reference root and every effective native seed must
be unique across datasets. Scoring reserves all roots outside the current
reference panel, including earlier validation roots.

The runner concatenates train panels in source order, preserving case and
candidate order within each source. Identify a train case by its source
dataset digest and local case ID. Repeated local IDs across pools are safe.
The runner never writes into a source or produces a merged collector file.
It can check overlap only against supplied inputs. Keep all original
datasets, plans and prior experiment evidence.

## Fixed training protocol

* Use at most 256 train cases and 4,096 train receipts in total, including
  timeouts. The original collector limits still apply to each source.
  Reject a training pool without individual completions or without strict
  training pairs.
* Defaults are three model seeds (21, 22, 23) and 50 epochs. Overrides allow
  2–8 unsigned 64-bit seeds with distinct low 32 bits and 1–100 epochs.
  Training seeds never generate fights.
* Initialize one unchanged `make_evaluator("sum", champions)` on one CPU
  thread per seed. Copy its initial weights for each arm. A separate CPU
  generator seeded with that same seed draws one permutation of whole
  train panels per epoch. Replay it across arms with Adam at 0.001 and
  batches of eight panels. Keep the last partial batch and final update.
* Use the [three fixed objectives](ranking-objectives.md). Prediction uses
  individually completed receipts. Ranking compares layouts within a case
  on jointly completed roots only, requiring at least two such roots and
  unequal scores. Combined adds the losses. Keep flat, insufficient and
  fully censored panels. A missing term has zero data gradient. Adam still
  steps on those batches and can move weights through its stored moments.
  Stop on nonfinite logits, losses, gradients, parameters, optimizer state
  or probabilities.
* The shared constant adds one count to each of win, draw and loss before
  normalizing the pooled completed train counts. Only public boards from
  primary validation enter model prediction. There is no checkpoint, seed
  or epoch selection.

## Freeze and verification

Before scoring any model, finish every fit and write all checkpoints,
predictions and the manifest. A failed run can leave partial files. Require
`report.json` and verify its `manifest_sha256` against the manifest bytes,
then check each file in `artifacts_sha256`. Use a fresh directory for a rerun.

| File | Contents |
| --- | --- |
| `manifest.json` | Ordered sources with original dataset, plan, pool and seed mapping digests, complete pool manifests, local train IDs and train summaries. Also records collector and runner identities, runtime, configuration, training totals, constant, initialization and order hashes, per-epoch step means for each loss, and artifact hashes. |
| `<objective>-<seed>.pt` | Final CPU state dictionary, ordered champions and classes, variant, objective and seed. Load as in the [ablation replay](evaluator-ablation.md). |
| `<objective>-<seed>.json` | Frozen probabilities under `model`, keyed by primary validation case ID in original candidate order. The scorer checks the file hash before reading probabilities. |
| `report.json` | Shared baseline and coverage, per-seed metrics, descriptive summaries, manifest digest and `ready_for_search: false`. |

Collector digests identify canonical states. File hashes identify bytes.
Reproduce a run with the same software, CPU, source order and configuration.
The logged epoch losses average optimizer steps equally, including partial
and zero-signal steps.

## Reading validation results

`validation.constant` includes shared coverage and baseline metrics.
Compare each objective within seed in `validation.runs`. Lower pooled Brier
error and log loss are better on individually completed validation combats.
**Pure ranking has no calibration guarantee.**

The existing validation metrics use every jointly completed root, even if
only one survives. A timeout removes that root for every candidate in the
ranking comparison. Flat cases have joint completions but no strict pairs.
Undefined cases have none completed jointly. Both are counted and excluded
from ranking means. `macro_case` gives comparable cases equal weight.
`macro_roster` averages within own roster first. Higher pairwise accuracy
is better and prediction ties receive half credit. Lower top-one and
top-two shortlist regret are better. The shortlist assumes perfect choice
within the two selected candidates. Absent metrics are JSON null.

`validation.aggregate` gives the mean, sample standard deviation, minimum
and maximum across model seeds. These describe training variation on one
fixed set of reference fights. They provide no independent replication of
the validation matchups. This development comparison cannot establish
search-policy gains. The runner always reports `ready_for_search` as false.

## Executed native comparison — 2026-12-21

See [the native receipt](ranking-objective-native-20261221.json). The new
pool excluded 3,156 prior rosters. All 864 new fights completed without
timeouts. Train/validation contain 48/24 matchups, four candidate layouts
and three shared combat roots per case. Only training cases from the two
previous disjoint datasets were reused, giving 120 training panels and
1,440 completed combat labels. Of these panels, 47 supplied 183 strict
ranking pairs and 73 were flat. All full roster pools and native seed
reservations were checked for overlap. Reserved test cases stayed sealed.

Nine fits used the unchanged 1,803-parameter sum model, seeds 21–23, identical
initial weights and per-seed panel orders, 50 epochs and 750 Adam steps per
fit. The fresh validation sample has 288 completed fights, 14 comparable
panels (53 comparable pairs) and 10 flat panels. Means across the three
training seeds:

| Objective | Brier | Log loss | Pairwise accuracy | Top-one regret | Top-two regret |
| --- | ---: | ---: | ---: | ---: | ---: |
| Constant | 0.5005 | 0.6950 | 0.5000 | 0.3810 | 0.1190 |
| Prediction | 0.6315 | 0.8792 | 0.4563 | 0.3889 | 0.1349 |
| Ranking | 0.8033 | 1.8337 | 0.4802 | 0.4048 | 0.1508 |
| Combined | 0.6412 | 0.9619 | 0.5464 | 0.3571 | 0.1270 |

Combined improved pairwise accuracy over prediction on all three matched
seeds. The mean advantage over constant is descriptive and modest. Probability
metrics remain worse than constant, and shortlist regret did not improve over
constant. Pure ranking does not supply calibrated probabilities. All methods
share a small fresh development validation sample; the training seeds are
not independent validation samples. Do not enable evaluator-guided search.

Next: prioritize more diverse independent training matchups, a direct
within-panel ranking head that does not force calibrated win probabilities,
and a predeclared equal-combat-budget teacher/search comparison including
authored and random baselines. Keep the combined objective as an experimental
reference, not a selected production model.
