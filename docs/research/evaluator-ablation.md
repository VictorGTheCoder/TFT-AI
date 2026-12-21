# Multi-seed comparison of compact combat evaluators

Choose the development dataset, training seeds and epoch count before reading
validation scores. Use a fresh output directory and a verified installation
with the [compact models](evaluator-models.md).

```sh
python -m tft_ai.evaluator_ablation --dataset PATH --out NEW_PATH --seeds 21 22 23 --epochs 50
```

This fits nine models and scores one shared constant. `PATH` can be the
[collector](combat-dataset.md) directory or its `dataset.json`. Directory
loading also checks the separately saved plan. The CLI verifies the installed
runtime and calls the original loader. This checks the schedule, provenance,
receipts and stored diagnostics, including validation outcomes. The comparison
runs no fights. It reuses the [original runner](evaluator-experiment.md) to
check boards, roster partitions and seed reservations. Test rosters remain
in the pool manifest for partition checks. Test cases are rejected.

## Paired training protocol

* Supply 2–8 unsigned 64-bit training seeds and 1–100 epochs. Seeds must
  differ in their low 32 bits because Torch CPU streams can otherwise
  coincide. These seeds control initialization and example order. They
  never supply reference fights.
* Use one CPU thread, at most 4,096 dataset combats, and only completed train
  receipts for fitting. The constant adds one to each win, draw and loss
  count and divides by the completed train total plus three.
* For each seed, use a separate CPU generator to permute the same training
  indices once per epoch. Replay those permutations for every variant,
  resetting CPU initialization to the seed each time. Use cross-entropy,
  Adam at 0.001 and batches of 128 including the last partial batch. Keep the
  final update. Nonfinite logits, loss, gradients, parameters, optimizer
  state or probabilities stop the comparison.
* Train the original `sum`, the position-blind `roster` and the
  interaction model `relational` for every seed. Only public boards enter
  prediction. Score all layouts of a matchup together. The roster control
  can learn composition and stars, but must tie all placements exactly.
  The relational model also changes capacity, normalization and coordinate
  scaling, so this comparison cannot isolate attention alone.

## Freeze and replay

All fits and validation predictions finish before the first reference
comparison. There is no checkpoint selection, tuning or seed selection.
Keep the collector evidence and the following files together.

| File | Contents |
| --- | --- |
| `dataset.json` | One compact, reloadable snapshot with collector provenance, ordered candidates and receipts |
| `<variant>-<seed>.pt` | CPU state dictionary, variant, seed, ordered champions and classes |
| `<variant>-<seed>.json` | Validation probabilities under `model`, keyed by case ID in dataset candidate order |
| `manifest.json` | Pre-scoring record of dataset, plan, pool, implementation and artifact hashes, protocol, constant probabilities, training counts, epoch order hashes, losses and parameter counts |
| `report.json` | Manifest digest, model count, shared constant and validation coverage, per-fit metrics and descriptive summaries |

A partial directory can survive failure. Require the final report. Check its
`manifest_sha256` against the manifest bytes, then verify every file named
in `artifacts_sha256`. The collector's `dataset_sha256` instead hashes the
dataset state excluding its own checksum. Reload the snapshot by file path.
For exact replay use the same software, CPU, thread count and board order.
For example, with `boards` in one validation case's candidate order,

```python
import torch
from tft_ai.evaluator_models import make_evaluator

torch.set_num_threads(1)
saved = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
with torch.device("cpu"):
    model = make_evaluator(saved["variant"], saved["champions"])
    model.load_state_dict(saved["state_dict"])
    model.eval().requires_grad_(False)
    with torch.inference_mode():
        probabilities = model(boards).softmax(-1).tolist()
```

## Reading the report

`validation.constant` gives the shared baseline and reference counts once.
Compare `validation.runs` by variant within each seed. Lower pooled Brier
error and log loss are better on individually completed validation combats.
Ranking drops a root for the whole panel if any layout timed out. Among
joint completions, unequal empirical scores define comparable pairs.
Prediction ties earn half credit. Higher pairwise accuracy and lower top-one
and top-two shortlist regret are better. The shortlist assumes perfect
selection within it. Both the constant and roster control use the same
canonical placement tie break.

Flat panels have joint completions but no comparable pairs. Undefined
panels have no joint completions. Both are excluded from ranking means.
`macro_case` averages comparable panels equally. `macro_roster` averages
those panels within own roster first and gives each contributing roster
equal weight. Absent metrics are JSON null. An empty `worse_than_constant`
can reflect missing evidence.

`validation.aggregate` reports mean, sample standard deviation, minimum and
maximum across training seeds for each variant and metric. These describe
sensitivity to fitting on **one fixed set of fights**. Repeating three fits
does not triple the independent game evidence. Inspect the comparable
panel and roster counts before interpreting any differences. The report
always sets `ready_for_search` to false.
