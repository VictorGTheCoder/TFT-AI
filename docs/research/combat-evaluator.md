# Fixed-board combat evaluator

`tft_ai.combat_evaluator` predicts player one's win, draw and loss probabilities
conditional on combat completing. This supervised stage can score a proposed
formation before native search spends fights on it. It leaves teacher selection
and policy training unchanged. The source tests use synthetic receipts and
exercise one optimizer step. They establish no native performance or learning gain.

## Input and evidence boundary

Use only a verified Set 19 `MatchupFactory` pool and a pre-pass `FixedMatchup`
reset. Version `tft.ai.combat_input.v1` covers two equally sized public teams
of 3–5 distinct champions per side, stars 1–2, empty benches and no items.
Pool construction and native admission establish cost 1/2, supported traits,
no augments or overrides, and ruleset/data identity. An observation alone
cannot certify those conditions or establish when it was collected.

`encode_candidate(observation, mask, target)` applies the native training
projections and the existing formation encoder/decoder. Its immutable `Board`
contains only the schema and two canonical sequences of champion, star and
position. Own coordinates are the proposed **col, row** from common native
candidate cells. Enemy coordinates are the observed public **x, y**. The model
distinguishes sides and assumes no conversion between the two frames. Native
placement remains authoritative. Starting own positions, action and unit IDs,
seeds, health, mana, private state, outcomes and provenance stay out of the
model. There is no full-game health damage or placement target.

`split_indices(boards, pool["rosters"])` returns indices for train, validation
and test using both actual champion compositions. It rejects unknown, mixed
or overlapping partitions. Reversing teams, changing stars, sampling another
layout or repeating a seed cannot create a new split. Check the returned fold
against the scheduled spec before consuming labels. Keep every variant of a
roster within that fold.

## Joining the sampled teacher

Use the [teacher audit](teacher-validation.md) on a fresh pool excluding
previous corpora and pools. Preserve the original artifacts. Verify the pool,
frozen selection and seed ledger hashes against the audit. For each train case
recreate the scheduled scenario from its spec and check scenario, fixed and
runtime hashes. Reset at `selection["admission_root"]` before collecting inputs.

```python
from tft_ai.combat_evaluator import encode_candidate, outcome_label
from tft_ai.positioning_task import layout_hash

obs, mask = task.policy_inputs()
examples = []
for target, digest, rows in zip(selection["layouts"], selection["layout_hashes"],
                                selection["screening"], strict=True):
    if layout_hash(target) != digest:
        raise ValueError("changed teacher layout")
    board = encode_candidate(obs, mask, target)
    for root, row in zip(selection["roots"]["screening"], rows, strict=True):
        if (row["seed"], row["native_seed"]) != (root, ledger[str(root)]):
            raise ValueError("unpaired teacher receipt")
        examples.append((board, outcome_label(row)))
```

Keep case, split, phase, layout hash, root/native seed, raw receipt and
implementation identities in a separate audit trail. Labels index
`("win", "draw", "loss")` in that order. Count and omit `None` labels
(time limits) from cross-entropy. Validate even censored receipts. Use all
screened alternatives. Confirmation is selection-dependent and evaluation
covers only frozen methods, sometimes sharing one layout. Neither supplies
an independent reference panel over the full candidate set.

## Bounded next experiment

1. On the verified runtime with explicit provisional numeric consent, run the
   linked teacher command in a new directory (4 train cases, at most 384
   fights). Freeze the pool, seed reservations, code hashes and protocol.
2. With Torch seed 21, fit `CombatEvaluator(pool["champions"])` on completed
   screening examples only. The pool requires all vocabulary identities in
   the train partition. Use 10 full-batch Adam steps at 0.001, cross-entropy
   on `model(boards)`, and stop on empty evidence or nonfinite updates.
   Freeze weights before reference combat. A tiny sample may leave many
   embeddings untrained.
3. Use validation specs 0 and 2. Freeze the authored and up to seven unique
   `random_layout` alternatives per case before rewards. Check at least two
   distinct boards and no duplicate keys before building maps. Save
   `model(boards).softmax(-1).tolist()` in evaluation mode. Reserve 16 fresh
   roots per case with `seed_for` and `task.reset`. Check root uniqueness and
   use `merge_seed_mapping` across the audit, admissions and both panels before
   combat. Call `task.evaluate_layout` on the same roots for every candidate
   in a case. This adds at most 256 fights, or 640 total. Leave test sealed.
4. Report each case and the number of scorable cases. Compare to a constant
   train-frequency predictor on the same candidates. Keep all timeouts,
   negative and flat results in a new evidence directory.

`probability_metrics(predictions, receipts)` pairs rows in order and reports
mean three-class summed Brier error and natural log loss (true probability
floored at 1e-15), counts and censoring. Scores are missing when none finish.

`ranking_metrics(predictions, references, used_seeds=prior, reference_seeds=panel, k=2)`
takes matching maps from Board to probabilities and Board to receipts for one
fixed case. Both seed maps use integer roots and native seeds. Include all
other reservations in `prior`, converting JSON root keys to integers. Each
candidate must cover exactly the predeclared panel. A timeout excludes that
root for everyone. No joint completions means missing ranking scores.

Rank by win probability plus half draw probability. Break exact prediction
ties by canonical own placement. Pairwise accuracy gives prediction ties half
credit and excludes empirical ties, returning no accuracy for a flat panel.
Regret subtracts the best empirical score inside the predicted top one or
top k from the best over all candidates. This empirical oracle is noisy and
optimistic because it maximizes over finite samples. Shortlist regret assumes
perfect selection inside the shortlist. It cannot measure the realized gain
of a budgeted selector. Joint censoring can bias the comparison, and the
sampled alternatives do not establish a global optimum.

## Executed native smoke — 2026-12-21

The [pilot receipt](evaluator-native-pilot-20261221.json) records an offline
CPU run using the exact verified development-candidate native wheel. The
existing teacher audit supplied 16 completed screening labels (10 wins,
6 losses). Ten optimizer updates on a 1,803-parameter baseline completed
with finite losses. Two distinct validation matchups used three candidate
layouts and two independent shared combat roots each: 12 additional fights.
The test fold remained sealed.

The model's validation Brier error (0.5928944) and log loss (0.8604594)
were worse than the smoothed constant training-frequency predictor
(0.3157895 and 0.5465437). Every validation outcome was a win, so there
were no comparable candidate ranking pairs. Zero empirical regret on these
flat panels is uninformative. This confirms the native observation, label,
optimization and metric pipeline, not predictive quality or search gains.
Retain the raw pilot script, model, plans, evidence and checksums in the
operator-owned artifact directory recorded in the receipt.

Next, use a predeclared larger development panel spanning balanced,
lopsided and positioning-sensitive matchups; report flat panels explicitly.
Compare the constant predictor and a compact entity model before using
predictions to shortlist search. Do not tune on the reserved test fold.
