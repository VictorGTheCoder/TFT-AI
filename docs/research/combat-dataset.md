# Fixed-board combat dataset v1

This development collector uses the [combat evaluator](combat-evaluator.md)
input contract and the [teacher](teacher-validation.md) proposal sampler.
It covers synthetic Set 19 matchups with 3–5 distinct units per side,
costs 1/2, stars 1/2, no items and no augments. It measures sensitivity to
own placement on a fixed matchup. It cannot establish live-game coverage,
a global positioning optimum or a gain from model-guided search.

## Run a small panel

Use the verified locked wheel and data, TFT-AI with Torch, and a frozen
`formation_pool.make_pool` manifest. For fresh evidence, exclude previous
pools and corpora during pool construction. Choose a new output directory
and seed namespace. The following command uses the defaults and allows
at most 48 serial combats.

```sh
python -m tft_ai.combat_dataset --pool /path/to/pool.json \
  --out /path/to/new-run --train-cases 3 --validation-cases 3 \
  --candidates 4 --seeds 2 --seed 20261221 --allow-provisional-numeric
```

Each fold requires 1–128 cases. Training is limited to the first roster
cycle and validation to the two scheduled variants per roster. Request
2–32 candidates, 1–128 shared reference roots per case and an unsigned
64-bit seed. The product of total cases, candidates and roots cannot
exceed 4,096. Admission resets do not run combat. The consent flag is
required for collection on this development runtime.

## What gets frozen

1. `MatchupFactory` checks the complete source-pinned pool, including the
   partition boundaries. Training interleaves the available team sizes and
   structured/random opponent strata from its shuffled cycle. Validation
   rotates through sizes, alternating styles and visiting each own roster
   once before using the opposite variant. No test spec is requested.
2. Each case uses separate admission, proposal and reference streams.
   Native resets reserve all admission and reference roots and their actual
   32-bit combat seeds across both folds. The proposal seed only drives the
   sampler. Candidate zero is the authored formation. Unique alternatives
   come from the native mask. A short panel with at least two candidates
   is retained. An admission error or seed collision aborts collection and
   records the rejected spec in `rejection.json` without sampling replacements.
3. Before any reward, `plan.json` records the pool, config, provenance,
   ledger, schedule, cells, candidate boards, layout hashes and plan hash.
   The collector checks both compositions against the partitions and checks
   the scenario, fixed inputs and runtime again when restoring each case.
   Each candidate uses every reference root in the same order.
4. `dataset.json` adds raw receipts, actual combat count, per-fold summaries
   and a dataset hash. Keep the printed hashes with the experiment record.
   A plan alone is incomplete evidence. The collector never resumes or
   overwrites an existing directory.

## Read and interpret

```python
from tft_ai.combat_dataset import board_from_dict, load_dataset
from tft_ai.combat_evaluator import outcome_label

data = load_dataset("/path/to/new-run")
for case in data["cases"]:
    if case["spec"]["split"] != "train":
        continue
    for candidate in case["candidates"]:
        board = board_from_dict(candidate["board"])
        labels = [outcome_label(row) for row in candidate["outcomes"]]
        # Only board is model input. None labels are censored.
```

`load_dataset(path)` accepts a self-contained `dataset.json` or a directory
to also check the separate plan. It returns a JSON dictionary with schema
`tft.ai.combat_dataset.v1`. Files are limited to 16 MiB each. The loader
uses the same verified runtime and measured code hashes as collection.
It rederives the schedule, scenarios and root streams, checks the canonical
boards and layout hashes, validates the exact ledger and every receipt,
and recomputes the summaries. It runs no combats or resets. Embedded
hashes detect corruption. For independent verification, compare against
externally retained digests because a writer could replace both data and
checksums.

- `pool` preserves the frozen manifest. `provenance` contains its hash,
  measured implementation hashes and reset runtime identities keyed by hash.
  `seed_mapping` maps decimal root strings to integer native seeds, including
  admissions. Each case has its factory `spec`, integer `reference_roots`
  and ordered `candidates`.
- A candidate contains `board`, `layout_hash` and `outcomes`. The board is
  the JSON form of `asdict(Board)` with schema, own and opponent sequences
  of `[champion, star, x, y]`. Own coordinates are candidate col/row.
  Opponent coordinates are public x/y. Keep metadata outside the model.
- `summary` reports coverage by size and opponent style, candidate shortfall,
  completed wins/draws/losses and censored fights by fold. A timeout excludes
  that root for **all** candidates in ranking. With no joint completions the
  panel is `unscorable`. Equal mean scores (win 1, draw 0.5, loss 0) are
  `flat`. A difference is `informative` for ranking on this sample only.
  These counts never filter the dataset. Keep losses and lopsided panels,
  and reserve validation for development evaluation.
