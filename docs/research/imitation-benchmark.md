# Constructive imitation and native search on fresh development matchups

This benchmark compares two frozen constructive policies, two direct
baselines and two native searches. Each method commits to one complete
player-one layout per case. Generated formations can use legal placements
outside the four original candidates. Fresh outcomes only measure those
choices. The benchmark never picks a winning arm or checkpoint.

## Run

Use the verified locked wheel and data, TFT-AI with Torch, and a new output
directory. Predeclare the sources, count, model run and unsigned 64-bit seed.

```sh
python -m tft_ai.imitation_benchmark \
  --dataset PATH --extra-train-dataset EXTRA_1 --extra-train-dataset EXTRA_2 \
  --adaptive ADAPTIVE_PATH --models FROZEN_DIR --out NEW_PATH \
  --cases 36 --evaluation-seeds 4 --seed 9702 --allow-provisional-numeric
```

Supply exactly the trainer's primary and ordered training extras. Omit
`--extra-train-dataset` for a single source and `--adaptive` for models
trained without adaptive data. Use the original source paths when replaying
adaptive evidence. The [collector](combat-dataset.md) and
[ranking loader](ranking-experiment.md) validate the schedule, frozen
inputs, outcomes, runtime, vocabulary, roster IDs and whole compositions
across all supplied pools, including unused test roster identities.

Generate the new primary pool with all prior train, validation and test
compositions excluded. Include the prior pools in the pool generator's
exclusions even if some are absent from the training extras. The benchmark
can verify disjointness only against supplied pools and recorded exclusions.
It never schedules a test case. Only the primary provides scoring cases.
Take its first N validation cases in stored stratified order, with no
outcome filter or replacement. Require four distinct candidates and at
least two original roots for every primary validation case.

## Evidence contract

* `manifest.json` has schema `tft.ai.formation_imitation.freeze.v1`,
  ordered ranking source records, `adaptive_dataset_sha256` (null when
  absent), `seed_mapping_sha256`, `config.seed`, `artifacts_sha256` and
  exactly one run per imitation method. Each run supplies `method`, `seed`,
  `checkpoint` and `predictions`. All four artifact filenames must be
  distinct local names with matching file digests.
* The trainer's `report.json` binds `manifest_sha256` to the manifest bytes
  and `dataset_sha256` to the primary dataset. Model files are hashed.
  The benchmark consumes the frozen predictions without deserializing
  checkpoints. Checksums detect changes relative to supplied evidence.
  They cannot establish that a checkpoint produced a particular prediction
  if someone replaces the entire evidence set.
* Each prediction file contains `method`, `seed`, `layouts` and
  `layout_hashes`. Both maps cover exactly all primary validation IDs.
  Each target is a canonical list of rows with `signature`, `col` and
  `row`. The benchmark recreates every scenario through `MatchupFactory`
  and `FixedMatchup`, checks admission, fixed inputs, runtime, authored
  layout and allowed cells, and uses `encode_candidate` to verify all
  original and generated layouts, including predictions beyond the prefix.
* For adaptive runs, `load_adaptive(path, dataset, extra_train_datasets=...)`
  validates the training artifact. The manifest ledger digest covers the
  combined string-root to native-seed mapping before evaluation, including
  every source admission, original reference, extra validation and fresh
  adaptive reservation. The plan records this as `input_seed_mapping_sha256`.
  Its `seed_mapping` and `seed_mapping_sha256` include fresh evaluation
  reservations as well. Root reuse or native collisions abort before combat.

## Choices and costs

| Method | Frozen choice or screening rule | Logical selection fights per case |
| --- | --- | ---: |
| `authored` | Original index 0 | 0 |
| `random` | First stored alternative at index 1 | 0 |
| `authored_imitation` | Greedy layout from the authored-target fit | 0 |
| `search_imitation` | Greedy layout from the search-target fit | 0 |
| `native_uniform` | Four originals on the first stored root | 4 |
| `native_random_shortlist` | Two distinct originals on the first two stored roots | 4 |

Prepare all proposals before screening. The shortlist samples without
replacement from indices 0 through 3 using the case's `imitation-shortlist`
stream. Each search replays only its assigned stored native receipts.
A timeout disqualifies the candidate in that screen. Maximize mean score,
break ties by lowest original index and fall back to authored when no
candidate qualifies. At defaults this replays 144 logical fights per
search and costs **zero new selection fights**. There is no refinement
arm or measured latency comparison.

## Read the results

`plan.json` freezes provenance, proposals, original screening receipts,
method-to-layout hashes, selected targets and every effective seed before
fresh combat. Each case uses its own `imitation-evaluation` stream. The
same four fresh roots are shared by all six methods. Within a case each
distinct selected layout hash is evaluated once per root through
`FixedMatchup.evaluate_layout`, including native positioning moves. Defaults
give 864 logical evaluations. Plans above **1,024 actual fights** after
deduplication fail. Admission resets consume no fights.

`report.json` embeds the plan, raw outcomes by case and layout hash,
actual and censored fight counts, method summaries and contrasts.
Keep both printed digests. A plan alone is incomplete evidence.
Wins score 1, draws 0.5 and losses 0. Timeouts remain visible.

* `summary.macro_case_scores` averages over roots completed by every
  selected layout, then equally over cases with at least one such root.
* `summary.paired_vs` compares each method with `authored` and
  `native_uniform` on roots completed by both members of that pair.
  Pairwise coverage can exceed all-method coverage. A positive
  `mean_case_delta` favors the method. Inspect better, tied and worse
  case counts alongside completed and excluded pairs.
* Flat, negative and fully censored cases remain in the report. Empty
  means are null. Results describe this development sample only.
  Repeated opponents, few roots and censoring limit interpretation.
  The report always sets `ready_for_search` to false.

## Executed development run (2026-12-21)

See the [native receipt](adaptive-imitation-native-20261221.json).
All 596 distinct fresh combats completed (864 logical evaluations,
144 jointly completed case roots across 36 fresh validation cases).
Macro scores: authored 57.99%, random 54.51%, native uniform 61.11%,
native random shortlist 60.76%, authored imitation 63.19%, search
imitation 63.89%. Seventeen cases were flat across all methods.
Search imitation versus authored: +5.90 percentage points (9 better,
21 tied, 6 worse); versus native uniform: +2.78 points (8 better,
21 tied, 7 worse). The +0.70-point difference from the matched authored
imitation arm does not establish a reliable benefit from search labels.
Both models remain experimental; no winner is selected. Native-search
costs are logical replay budgets, not measured speedup. Generated
formations were outside the original banks in 36/36 authored-imitation
and 35/36 search-imitation cases.
