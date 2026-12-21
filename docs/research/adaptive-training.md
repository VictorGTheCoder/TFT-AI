# Adaptive training panels v1

This experiment asks how often a training layout that beat the authored
formation also wins the comparison on fresh combat roots. It adds two
proposal families to measure potential ranking signal. It supplies training
labels only. Outcome conditioning, repeated matchups, small samples and
provisional simulator data preclude claims about holdout performance,
production fidelity or deployment readiness.

## Collect and load

Use the locked installation with Torch, the original collector inputs and a
new directory. Choose the ordered sources and unsigned 64-bit seed up front.

```sh
python -m tft_ai.adaptive_training \
  --dataset PRIMARY --extra-train-dataset EXTRA_1 --extra-train-dataset EXTRA_2 \
  --out NEW_DIR --panels 24 --seeds 4 --seed 20261221 --allow-provisional-numeric
```

Extra sources are optional and repeatable. Each source can be a
[collector](combat-dataset.md) directory or its dataset file. Use exactly
the same paths in the same order for replay.

```python
from tft_ai.adaptive_training import load_adaptive

data = load_adaptive("NEW_DIR", "PRIMARY", extra_train_datasets=["EXTRA_1", "EXTRA_2"])
for case in data["cases"]:
    index = case["selected_index"]
    if index is not None:
        target = case["candidates"][index]["board"]
```

The Python collector is
`run(dataset, out, *, seed, extra_train_datasets=(), panels=24, seeds=4, consent=False)`.
Collection requires `consent=True`. Both functions return the
`tft.ai.adaptive_training.v1` dataset dictionary. Use
`load_adaptive(path, dataset, extra_train_datasets=())` before imitation.
It repeats the native admission resets on the locked provisional runtime
without fighting. It recomputes the schedule, boards, effective seed mapping,
teacher decisions and diagnostics from the checked sources and fresh receipts.
It checks the artifact and reconstructed plan digests. Passing a directory
also checks the separate saved plan. Keep the printed hashes independently.
Integrity checks cannot authenticate fabricated but internally consistent
combat results.

## Selection and coverage

The [ranking loader](ranking-experiment.md) validates each source, its
collector and shared runtime, ordered vocabulary, whole-pool roster
disjointness and all seed reservations. Its pooled limits apply, including
256 train cases and 4,096 train receipts. Supply four original layouts per
train case. All validation receipts undergo source integrity checks. Only
train cases enter the adaptive schedule, proposals and teacher comparison.
Test rosters remain sealed. Case identity combines dataset digest and local
ID. Seeds and tie breaks use source ordinal and local ID because the dataset
digest also covers validation labels.

1. Take up to the requested 1–24 distinct train panels. Reserve half the
   available slots, rounded down, for targeting. For each train panel score
   wins, draws and losses as 1, 0.5 and 0. Drop a screening root from this
   calculation if any original layout timed out. Require at least two joint
   completions and positive spread between the largest and smallest mean.
   Take the highest spreads first.
2. Fill every remaining slot from the unselected train cases, including
   any targeting shortfall and the odd slot. Exploration ignores outcomes,
   including eligibility and timeouts. For exploration and equal targeted
   spreads, prefer the least-used source, size and opponent-style combination
   within that arm, then lower combined marginal counts, fewer cases from
   that source and a seeded tie break. This is a coverage heuristic. A small
   or skewed pool can leave strata empty. Targeting takes priority on overlap.
3. Recreate each original factory scenario and check its hash, native fixed
   inputs, runtime, admission mapping, authored layout, common legal cells
   and every original layout hash and board. Preserve indices 0–3. Try the
   first distinct single swap in authored unit order, then a single move
   into a vacant common cell if all swaps duplicate existing layouts.
   Independently sample distinct cell assignments with up to 64 draws for
   one additional random layout. Use the native mask through the existing
   formation encoder, decoder and candidate projection. Skip duplicates,
   record the actual family in parallel `proposal_families` order and keep
   any shortfall. No role or combat behavior is inferred.
4. Reserve 1–128 fresh paired roots per case, disjoint in both requested
   and effective native seeds from all other panels and all supplied
   ledgers, including validation and admission. Require the selected panel
   count times six times the root count to fit 768 fights. Defaults allow
   at most 576. Freeze the complete plan before any new fight. Run every
   layout in each panel on its identical ordered roots, keeping timeouts,
   flat panels and panels with no joint completions.

## Reading the evidence

`plan.json` records the ranking source manifests, collector and runtime
identities, implementation hashes, train screening ledger, selected cases,
original comparisons, candidate boards and layout hashes, fresh roots,
combined seed mapping and planned count. `dataset.json` adds raw fresh
receipts, decisions, actual count, summary and checksum. An interrupted
directory can contain only a plan. Use a new directory for any rerun.

Compare each original candidate directly against authored index zero in
both phases. Require at least two paired roots per phase and no timeout
for either member across that phase. Other layouts' timeouts cannot veto
this comparison. Strictly positive mean score differences in both phases
qualify. Prefer the largest original difference and then lowest index
among qualifiers. These are descriptive comparisons with selection bias.

| selection_reason | selected_index | Imitation use |
| --- | --- | --- |
| confirmed | 1–3 | Original layout with strict improvement in both phases |
| authored_fallback | 0 | Valid reference without a confirmed challenger |
| unscorable | null | Skip when authored has a timeout or insufficient roots in either phase |

Novel layouts lack an independent screen and never qualify. Their fresh
labels remain in `candidates` for [ranking](ranking-objectives.md).
`summary.teachers` gives confirmed, fallback and unscorable counts plus
ranking yield. `by_arm` and `by_source` show the same counts by sampling
arm and ordered source. Ranking pairs require two or more fresh roots
completed jointly by the entire expanded bank. The collector diagnostics
in `summary` describe fresh fights only, including size/style coverage,
censored fights and excluded roots. Here `unscorable` means no fresh root
completed across the whole bank. `sources` retains the original train
counts separately. Preserve every source and plan for replay.

## Executed development run (2026-12-21)

[Native receipt](adaptive-imitation-native-20261221.json): across five
disjoint training sources, 252 panels were screened and 106 were eligible.
The 12 targeted and 12 exploration panels each received six candidates and
four fresh paired roots. All 576 fights completed. Targeting yielded 12
informative panels and 122 strict ranking pairs versus 3 and 21 for
exploration. Four original alternatives were independently confirmed; the
other 20 panels kept authored. The 48 additional swap/random candidates
were retained but not promoted as confirmed targets. This is a small
development experiment, not an estimate of production positioning quality.
