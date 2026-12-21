# Realized positioning decisions at equal screening cost

Does a frozen ranking head help choose a layout when each selector can
spend four combats? The [evaluator's shortlist regret](combat-evaluator.md)
assumes perfect choice within the shortlist. Here each method commits to
one layout, then plays fresh paired combats. Only selected layouts fight.

## Run on development validation

Choose the sources, model run, case count, root count and unsigned 64-bit
seed before inspecting outcomes. Use the verified locked runtime and data,
TFT-AI with Torch and a new output directory.

```sh
python -m tft_ai.positioning_decisions \
  --dataset PATH --extra-train-dataset OLD_PATH_1 --extra-train-dataset OLD_PATH_2 \
  --models FROZEN_RUN_DIR --out NEW_PATH \
  --cases 12 --evaluation-seeds 4 --seed 9701 --allow-provisional-numeric
```

Pass exactly the training extras used by the model run, in order. Omit
the flag for a primary-only run. Each input may be a collector directory
or its `dataset.json`. The [ranking loader](ranking-experiment.md) verifies
the [datasets](combat-dataset.md), shared runtime, collector, vocabulary,
whole roster partitions and complete root and effective seed ledgers.
Only the primary supplies decisions. Every primary validation case needs
four distinct candidate layouts and at least two original roots. Take the
first N validation cases in frozen stratified order, without filtering by
outcomes or replacing cases. Requesting more than available fails. Test
roster identities participate in overlap checks. Test cases stay sealed.

Require the dual-head run's `report.json`, `manifest.json` with schema
`tft.ai.dual_head_experiment.freeze.v1`, and every checkpoint and prediction
file. The reader checks the report's manifest byte digest and primary
dataset digest, source records including pool and ledger identities, and
all artifact byte hashes. Input paths may change. Predictions must match
run identity, win/draw/loss order, all primary validation IDs and original
panel lengths. Checkpoints are hashed without loading weights. No fitting,
tuning or selection by reported metrics occurs.

## Freeze the proposals and replay screening

For every configured training seed (defaults 21, 22, 23), rank the four
`separate` values in `ranking_scores` from highest to lowest. Tied values
share the average of their rank positions. Average these ranks equally
over seeds and prefer the lowest mean rank, then lowest original index.
All seeds are required. Probability vectors are validated and have no
role in ordering. Prepare every direct choice and shortlist before using
any screening scores. Integrity checks by the loader read all receipts.

| Method | Choice or shortlist | Original roots per layout | Logical selection combats per case |
| --- | --- | ---: | ---: |
| `authored` | Index 0 | 0 | 0 |
| `random` | Index 1, the first frozen sampled alternative | 0 | 0 |
| `learned_direct` | Ensemble top one | 0 | 0 |
| `native_uniform` | All four | First 1 | 4 |
| `native_random_shortlist` | Two distinct indices sampled from all four | First 2 | 4 |
| `native_learned_shortlist` | Ensemble top two | First 2 | 4 |

The random shortlist uses an independent `decision-proposal` stream per
case. Each paid method replays only its allotted stored native receipts.
A win scores 1, a draw 0.5 and a loss 0. Any timeout disqualifies that
candidate for that method. Choose the highest eligible mean, breaking
ties by lowest original index. If none qualify, use index 0. Screening
cost is a **logical selection budget**. It requires zero new fights.

## Fresh evidence and interpretation

Restore each original scenario through `MatchupFactory` and native
`FixedMatchup`. Recheck admission seed, fixed inputs, runtime, legal cells,
authored layout and all candidate boards and hashes. Reserve every
`decision-evaluation` root and its effective native seed across cases,
disjoint from every source admission and reference reservation, including
extra validation. Collisions abort before combat.

* `plan.json` freezes code, engine, dataset and model provenance, the
  combined ledger, proposals, screening receipts, method choices and costs
  before the first fresh fight. Within a case, `screening_roots` identifies
  the original prefix and `reference_roots` lists fresh evaluation roots.
* Every method gets the same fresh roots per case. Equal choices share
  one evaluation. Defaults give 288 logical evaluations and at most 192
  new fights. Reject plans above **384 actual fights** after deduplication.
  Resets consume no combat budget.
* `report.json` embeds the plan, per-index raw fresh receipts, individual
  method summaries, joint scores, paired differences, actual fight count
  and censoring. Retain flat, losing and fully censored cases. A partial
  directory or plan alone is incomplete evidence. Keep the printed digests
  separately. Checksums cannot authenticate replaced evidence or prove
  which board produced each vector in an externally supplied file.

`summary.macro_case_scores` averages over roots completed by **all selected
layouts** within each case, then weights scorable cases equally. Flat cases
have equal realized means across methods. For
`summary.paired_vs.native_uniform.native_learned_shortlist`, a positive
`mean_case_delta` favors the learned shortlist. Each contrast uses roots
completed by both methods, then averages their within-case differences
equally across contributing cases. Pairwise coverage can exceed all-method
coverage. Empty means are null. Check the reported denominators and counts
of better, tied and worse cases.

These are descriptive results on reused development matchups. Fresh seeds
do not provide independent roster evidence. Censoring and few roots can
affect the comparison. The benchmark makes no global optimality or live
performance claim and always reports `ready_for_search: false`.

## Executed equal-budget development comparison — 2026-12-21

See [the native receipt](dual-head-decisions-native-20261221.json).
The first twelve validation panels were selected without filtering on
outcomes. The three separate-head fits were frozen before the benchmark.
Each paid method replayed four logical selection fights per case. All
choices were frozen before fresh evaluation. Deduplication reduced 288
logical evaluations to 128 actual native combats, all completed. There
were four fresh paired roots per case and eight flat realized panels.

| Method | Logical selection fights/case | Mean combat score |
| --- | ---: | ---: |
| Authored | 0 | 0.5417 |
| Random | 0 | 0.3542 |
| Learned direct | 0 | 0.5417 |
| Native uniform | 4 | 0.5000 |
| Native random shortlist | 4 | 0.5000 |
| Native learned shortlist | 4 | 0.5417 |

Learned direct selected the authored layout in 8/12 cases; the learned
shortlist selected it in 11/12. Both tied authored's realized mean on
every case. Compared with uniform native selection, each improved one
case, tied eleven and lost none (mean paired delta +0.0417).
Compared with random shortlist, learned shortlist improved two cases,
tied nine and lost one (mean paired delta +0.0417). These are very small,
descriptive comparisons on reused development rosters, not a search
superiority result. Screening cost is a replayed logical budget, not
measured runtime. No test-fold access, model promotion or change to the
existing search/policy path occurred. Keep search disabled.

The next experiment should increase training-only position-sensitive
coverage and compare the frozen policy against authored and native
search on a larger independent development panel with paired seeds.
