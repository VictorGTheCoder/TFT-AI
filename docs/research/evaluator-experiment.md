# Development comparison for the fixed-board evaluator

Use a fresh [combat dataset](combat-dataset.md) from the same installed TFT-AI
implementation and locked Set 19 runtime. The CLI verifies the installation
and calls `combat_dataset.load_dataset` on the collector directory or its
`dataset.json`. It runs no fights. Choose the seed and epoch budget before
inspecting validation scores. For example, with a new output path run

```sh
python -m tft_ai.evaluator_experiment \
  --dataset runs/combat-development/dataset.json \
  --out runs/evaluator-21 --seed 21 --epochs 10
```

Only train and validation cases are admitted. The full pool manifest supplies
composition boundaries and the ordered vocabulary. The runner checks both
observed rosters against the scheduled fold and rejects test cases. The test
partition stays sealed. The collector owns schedule, board, layout and native
receipt admission. The runner also checks for duplicate candidates, reused
roots and native seed collisions. It accepts at most 256 cases, 2–32 candidates
per case and 4,096 combats across both folds.

## Frozen protocol

* Use every completed **train** receipt once per epoch, in win, draw, loss
  class order. Count and exclude time limits. Stop if no training combat
  completed. For the constant predictor, add one to each class count and
  divide by the completed total plus three.
* Fit the existing [CombatEvaluator](combat-evaluator.md) with cross-entropy
  and Adam at 0.001 on one CPU thread. The unsigned 64-bit seed initializes
  CPU weights and an independent CPU shuffle generator. Permute once per
  epoch, batch by 128, and keep the last partial batch. Use the final weights
  after exactly 1–100 requested epochs. Reject nonfinite losses, gradients,
  parameters, optimizer state and predictions. Repeatability assumes the same
  input order, software and CPU environment.
* Only the two public teams enter the model. Validation outcomes already
  exist in the validated dataset. Save the frozen weights and all validation
  probabilities before computing reference metrics. No validation-based
  checkpoint selection, tuning, or search takes place.

## Evidence and interpretation

The output directory must be new. A failed run can leave partial files.
Require a complete `report.json` and verify its artifact SHA-256 values
before using the evidence.

| File | Contents |
| --- | --- |
| `dataset.json` | Compact input snapshot, including provenance, seed ledger, boards, layout hashes and raw receipts |
| `model.pt` | CPU state dictionary, ordered champions and classes. Load with `torch.load(path, map_location="cpu", weights_only=True)` |
| `predictions.json` | Class order, constant vector, and model vectors by validation case ID in dataset candidate order |
| `report.json` | Dataset, plan, pool, source and artifact identities, configuration, training counts and losses, per-case and aggregate comparisons |

The dataset checksum follows the collector's state hash excluding its own
checksum field. The artifact digest covers the entire saved file. To reload
this snapshot, pass the evaluator's `dataset.json` file to `load_dataset`.
Directory loading expects the collector's separate pre-combat `plan.json`.
Preserve that original evidence as well.

`probability_metrics` reports multiclass Brier error and natural log loss
per case and pooled over individually completed validation combats. Lower
is better. For each case, `ranking_metrics` receives the paired reference
roots and all other reservations, including train and admission seeds.
A timeout removes that root across the entire case for ranking.

Higher pairwise accuracy and lower regret are better. The constant ties
every pair, earns half credit on comparable pairs, and uses canonical
placement to break selection ties. Top-two regret assumes perfect choice
inside the shortlist and is automatically zero with two candidates.

* **Undefined** cases have no jointly completed roots.
* **Flat** cases have joint completions but no unequal empirical scores.
  Their per-case zero regret carries no ranking evidence.
* **Comparable** cases alone contribute to ranking means. `macro_case`
  weights each such case equally. `macro_roster` averages these cases
  within each own roster first, then weights contributing rosters equally.
  A roster with no comparable case is flat if any case was flat, otherwise
  undefined. Empty means are JSON null.

`worse_than_constant` lists aggregate metrics where the model loses to the
baseline. An empty list can also mean no evidence. The report always sets
`ready_for_search` to false. These finite, potentially censored candidate
panels cannot establish realized search gains or full-game quality.

## Executed development comparison — 2026-12-21

See [the native pilot receipt](development-dataset-pilot-20261221.json).
The frozen plan used 24 train and 12 validation matchups, four layouts and
three native roots per matchup. All 432 fights completed, 288 train and
144 validation; no timeouts or test-fold fights. The training win rate was
40.3%, the validation win rate 16.7%. The 1,803-parameter model ran 50 epochs
(150 optimizer steps). Training loss decreased from 1.0502 to 0.3455.

Validation probability scores were worse than the constant model:
Brier 0.5001 vs 0.3985, log loss 0.7457 vs 0.6210. On the three informative
validation panels (nine comparable pairs), the model's macro pairwise
accuracy was 0.7778 vs 0.5000, top-one and shortlist regret 0.0556 vs 0.3889.
Nine panels were flat and excluded from ranking averages. These tiny
development comparisons cannot establish a reliable gain. Leave search
integration disabled. The next experiment should expand training coverage
and use a larger independently frozen position-sensitive validation panel;
keep the reserved test fold untouched.
