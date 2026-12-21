# Matched training objectives for combat evaluators

Does training on placement order within a fixed matchup reduce validation
regret? Compare `OBJECTIVES = ("prediction", "ranking", "combined")` on the
same public boards with the same evaluator and win, draw, loss softmax head.
This is a proposed development comparison. The [earlier ablation](evaluator-ablation.md)
and [outcome-screened stress sample](positioning-stress.md) provide motivation
only. No native result for these objectives is available.

## Training panels

Use the verified runtime and [dataset loader](combat-dataset.md) for the
frozen schedule, roster partitions, provenance and full seed ledger. Pass
one validated **train** case at a time to `prepare_panel(case)`. The runner
keeps case IDs and dataset identity in source metadata. Only boards enter
the model. Validation and test cases are rejected before reading labels.

The frozen `Panel` preserves candidate order in `boards`, a tuple of
`combat_evaluator.Board` values. It checks layout hashes, matchup identity
and receipt coverage. Each candidate must have the ordered reference roots
and the same native seed per root, with distinct native seeds across roots.
The loader checks reservations across cases and against the source ledger.

* `class_counts[i]` is the tuple of completed wins, draws and losses for
  candidate `i`. A timeout contributes no label. Other candidates' completed
  receipts on that root still count.
* `completed_roots` counts roots completed by every candidate.
  `excluded_roots` counts roots with one or more timeouts. Compute each
  candidate's empirical mean on the shared completions only, scoring wins
  as 1, draws as 0.5 and losses as 0. With at least two shared completions,
  `pairs` contains each strict comparison once as local indices
  `(better_index, worse_index)`. Exact ties receive no pair. There is no
  spread cutoff. Flat, insufficient and fully censored panels stay in order.

## Fixed losses

`objective_loss(logits, panels, objective)` accepts a nonempty list or tuple
of panels. Concatenate boards in panel order and pass one finite floating
tensor of shape `[sum(len(p.boards) for p in panels), 3]`. The result is
`(loss, prediction_loss, ranking_loss)`, three scalar tensors. Backpropagate
through the first. The other two expose both components in every arm.

| Objective | Batch loss |
| --- | --- |
| `prediction` | Sum negative log-softmax values multiplied by class counts, divided by the total number of individual completions. Each completed receipt has equal weight. |
| `ranking` | For each pair compute `softplus(-4 * (score_better - score_worse))`. Average pairs within each informative panel, then average those panels equally. |
| `combined` | Add the two components with unit weights. |

The predicted score is `p(win) + 0.5 * p(draw)`. Its gap lies in
`[-1, 1]`. Fix the scale at **4** before fitting, so a quarter-point gap
has magnitude one at the softplus input. Keep this scale and both weights
fixed across seeds. Pure ranking constrains relative scores only. Its
probabilities are **not calibrated by construction**.

## Runner contract

Check supervision over the entire training partition before starting any
arm. The batch loss cannot infer coverage outside the current batch.

```python
from tft_ai.ranking_objectives import prepare_panel

training = tuple(prepare_panel(c) for c in data["cases"] if c["spec"]["split"] == "train")
if not any(sum(row) for panel in training for row in panel.class_counts):
    raise ValueError("no completed training receipts")
if not any(panel.pairs for panel in training):
    raise ValueError("no informative training pairs")
```

For each training seed, replay the same initialization, whole-panel
permutations, batch boundaries, optimizer settings and step count in all
three arms. Keep the last partial batch. A batch without strict pairs has
zero ranking data gradient. A batch without individual completions also
has zero prediction data gradient. Both zeros are differentiable. Run
backward and step even then, since Adam can still move parameters through
its stored moments. Stop on nonfinite values, including gradients, weights
and optimizer state.

Freeze fits and predictions before scoring fresh development validation
panels. Report training coverage, validation pairwise accuracy, top-one and
top-two regret, Brier error and log loss against shared references and the
constant baseline. Keep test sealed. Source-only checks establish loss and
gradient behavior. Ranking improvement and search readiness remain untested.
