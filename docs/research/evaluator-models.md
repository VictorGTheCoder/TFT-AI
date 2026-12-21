# Compact combat evaluator ablation

The [first evaluator pilot](evaluator-native-pilot-20261221.json) had no
comparable validation pairs. In the [432-combat pilot](development-dataset-pilot-20261221.json),
the sum model beat the constant on ranking across just three comparable
panels (nine pairs). Nine panels were flat. Brier error and log loss were
both worse than the constant's. This motivates two questions. Does position
add information beyond the two rosters and stars? Does allowing entities to
interact before pooling help on held-out compositions?

## Model interface

```python
from tft_ai.evaluator_models import VARIANTS, make_evaluator

assert VARIANTS == ("sum", "roster", "relational")
model = make_evaluator(variant, pool["champions"])
logits = model(boards)  # [batch, 3] in CLASSES order (win, draw, loss)
```

Pass a nonempty sequence of admitted [Board](combat-evaluator.md) values.
Each board has two equally sized teams of 3–5 units. Sizes may differ
across boards. All models use the same ordered vocabulary and fail on
unknown champions. Save the variant, ordered champions and class order
alongside the state dictionary. Recreate the same variant before loading,
since the two controls have identical weight names and shapes.

The [dataset](combat-dataset.md) owns admission, provenance and split
checks. The two new models also check team sizes, stars, distinct champions
and cells per team, and integer coordinate bounds. The original baseline
retains its existing input checks. Only the simulator determines legality.
No seeds, outcome fields, starting own positions or private features enter
the models.

## What changes

| Variant | Parameters for vocabulary size V | V = 29 | Computation |
| --- | ---: | ---: | --- |
| `sum` | 1,571 + 8V | 1,803 | Original `CombatEvaluator` with raw coordinates |
| `roster` | 1,571 + 8V | 1,803 | Same layers with both coordinates zeroed on both teams |
| `relational` | 5,859 + 8V | 6,091 | Scaled coordinates, self-attention and layer normalization |

All three embed champion identity in eight dimensions and append the own-side
indicator, star and two coordinate channels. A shared linear layer with SiLU
produces 32 features per entity. The sum of entity vectors feeds a 32-unit
SiLU hidden layer and a three-logit output.

`roster` sorts each team after removing positions. Within a batch it scores
each distinct stripped board once and gathers the scores in input order.
This gives exact ties for layouts of the same matchup even if batched
floating-point arithmetic would otherwise break them. Each example still
contributes its own gradient. Scores can vary across matchups. The 64 weights
on the two zeroed inputs receive no data gradient despite the equal count.

`relational` follows the [formation encoder](../../src/tft_ai/formation_policy.py)
scales for candidate (col / 6, row / 3) and public opponent (x / 6, y / 7).
It assumes no mapping, symmetry or distance between frames. Four attention
heads operate across both teams on each board, with no sequence positions
or dropout. A residual connection and layer normalization precede sum pooling.
Padding is added after entity encoding, masked as keys and values, and
excluded from the sum for padded queries. Reordering either team leaves
predictions unchanged up to floating-point rounding.

## Interpretation

Compare against the smoothed constant on the same frozen development panels
using the [experiment protocol](evaluator-experiment.md). Fit on completed
train receipts only and leave test sealed. Score each case's candidates
together. Report flat and comparable panel counts alongside ranking metrics.
The relational comparison changes input scaling, capacity and normalization
as well as attention, so any gain cannot be attributed to attention alone.
The source tests check that changing coordinate assignments can affect logits.
They establish no predictive quality or benefit to search.
