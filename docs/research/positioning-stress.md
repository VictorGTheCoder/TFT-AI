# Position-sensitive development validation

This stress sample asks whether placement differences seen in the original
[combat dataset](combat-dataset.md) persist on fresh combat seeds. Selection
depends on observed validation outcomes. **The results cannot estimate
performance on an unbiased holdout.** The same matchups and layouts appear
in both stages. No test matchup is requested. No model is fit or tuned.

## Collect

Use the same verified engine, data and collector implementation as the
source dataset. Choose an unsigned 64-bit seed and a new output directory
before collection. For example, run

```sh
python -m tft_ai.positioning_stress \
  --dataset runs/combat-development --out runs/positioning-stress-91 \
  --max-panels 6 --seeds 6 --seed 91 --allow-provisional-numeric
```

The CLI uses `combat_dataset.load_dataset` on a collector directory or
`dataset.json`. Both counts default to six. Request 1–16 panels and 1–128
fresh roots per panel. The selected candidate count summed over panels
times the root count must fit **256 combats**. Over-budget requests fail
before any fight. No candidate or panel is dropped to meet the budget.

1. For each validation panel, exclude each root where any candidate timed
   out. Score wins, draws and losses as 1, 0.5 and 0. Spread is the highest
   candidate mean minus the lowest on those shared completions. Require at
   least two completed roots and spread at least 0.25. Take the largest
   spreads first, breaking ties by ascending case ID. The screening ledger
   retains every validation panel, including eligible panels beyond the cap.
2. Restore the original factory scenario and native admission. Check fixed
   inputs, runtime, admission seed mapping, authored layout, legal cells and
   candidate boards. Reserve fresh roots for all panels before combat.
   Requested roots and effective native seeds must be unique across panels
   and disjoint from the full original ledger, including train and admission
   reservations. Admission resets run no combat.
3. Freeze `plan.json` with the dataset and source digests, screening ledger,
   ordered boards, roots, combined seed mapping and plan hash. Run every
   candidate on all its panel's fresh roots in order. No model scores enter
   collection. Keep `report.json` with the embedded plan, raw outcomes,
   summaries and actual fight count. Retain the printed hashes separately.
   A plan alone is incomplete. Failures can leave a partial directory.

Fresh spread is undefined with no joint completions, flat at zero and
comparable above zero. Keep all three groups. The screening cutoffs only
apply to selection. With no eligible panel, both files record an empty
selection and the report says `no_eligible_panels` with zero fights.

## Score previously frozen predictions

Use predictions from the exact same dataset in original candidate order.
Freeze them before collecting fresh outcomes, using only board inputs.
For the [evaluator experiment](evaluator-experiment.md), check the saved
dataset and prediction digests against its report, then use

```python
import json
from pathlib import Path

from tft_ai.combat_dataset import load_dataset
from tft_ai.positioning_stress import score_frozen_predictions

dataset = load_dataset("runs/combat-development")
report = json.loads(Path("runs/positioning-stress-91/report.json").read_text())
predictions = json.loads(Path("runs/evaluator-21/predictions.json").read_text())
assert predictions["classes"] == ["win", "draw", "loss"]
scores = score_frozen_predictions(dataset, report, predictions["model"])
```

The scorer reconstructs selection, layout order and requested roots, checks
the combined ledger, receipts and hashes, and uses only fresh outcomes.
Ranking uses all other reservations and a top-two shortlist. `macro_case`
averages ranking metrics over comparable cases. `probability_macro_case`
averages Brier error and log loss over cases with any individually completed
fights. Each contributing case has equal weight. Empty means are null.

Checksums alone cannot authenticate rewritten evidence. Plain prediction
vectors cannot prove when they were frozen or which board produced each
vector. Keep the original artifacts and verify that correspondence separately.

## Executed fresh-seed stress diagnostic — 2026-12-21

See [the native receipt](positioning-stress-native-20261221.json) and the
[original architecture ablation](interaction-ablation-native-20261221.json).
Twelve of the 24 validation panels qualified at screening. Six were frozen
under the declared deterministic cutoff and tie-break. Every candidate
completed six fresh paired combats, 144 fights total, no timeouts. All six
remained comparable. Predictions and checkpoints from all nine fixed-budget
fits were hashed and frozen before fresh combat. No model was retrained.

Mean ranking metrics (case macro averages, then model-seed mean):

| Method | Pairwise accuracy | Top-one regret | Top-two regret |
| --- | ---: | ---: | ---: |
| Constant | 0.5000 | 0.4167 | 0.2500 |
| Sum | 0.4019 | 0.5000 | 0.2315 |
| Roster | 0.5000 | 0.4167 | 0.2500 |
| Relational | 0.4000 | 0.6111 | 0.1944 |

The shortlist result persists descriptively, but all learned models have
worse mean Brier and log loss, and positional models have worse top-one
regret. Do not enable evaluator-guided search on this evidence. These six
outcome-conditioned panels are not independent rosters or unbiased holdout
evidence. The test fold remained sealed.

Next investigation: predeclare a within-matchup ranking objective and a
matched probability/ranking ablation, with stronger training coverage and
separate fresh development panels. Compare against the existing native
search teacher under equal combat budgets before any deployment decision.
