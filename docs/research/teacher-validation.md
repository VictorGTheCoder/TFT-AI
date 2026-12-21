# Sampled positioning teacher: development gate

Additive to draft TFT-AI PR #5; existing pure grouped REINFORCE and PPO
training are unchanged. The immediate goal is to establish whether bounded
native search produces useful formation labels before investing in imitation
or a learned evaluator.

Use a frozen Set 19 formation pool produced by the existing pool machinery;
only the train fold is used. For a new research corpus, exclude the prior
corpora and pools when constructing it. Do not use the existing test results
to choose settings. This is a development diagnostic, not final evaluation.

Run on the compatible, verified native runtime:

    python -m tft_ai.teacher_benchmark --pool /path/to/pool.json \
      --out /path/to/new/teacher-audit --allow-provisional-numeric \
      --groups 4 --candidates 8 --screening 4 --confirmation 8 \
      --evaluation 16 --seed 20261221

The default upper bound is 384 combats. The module uses the existing
FixedMatchup, native legal masks, random_layout, and native reward receipts.
The authored role-based formation is candidate zero, and candidate one
becomes the random reference before any fight. Candidate generation is
bounded and deduplicated. Every case reserves distinct root and effective
native combat seeds. A sampled challenger must improve strictly on both
screening and confirmation to replace the authored layout. Censored or
incomplete evidence cannot qualify a challenger. All cases are selected
before evaluation begins; evaluation uses separate paired seeds, reports
censoring and retains negative and flat results. Equal frozen layouts
share evaluation receipts, so actual combat count can be below the upper
bound. Config, pool, seed mapping, frozen selection and per-case outcomes
are saved in a new directory. Mean per-case score deltas are descriptive,
not confidence intervals or a claim of improvement against real players.

The next native experiment is to run this bounded audit against a fresh
development corpus on the verified runtime. Compare matched-budget greedy,
beam and policy-guided search only after validating the first baseline.
If teacher quality is useful, generate imitation candidates with alternatives
and uncertainty, separately from on-policy RL updates.

Subsequent gates: versioned combat predictor and ranking evaluation;
legal full-game Set 19 adapter; strategic/tactical policy ablation;
placement-reward training, frozen-opponent league, then joint fine-tuning.
Do not infer full-game readiness from the current fixed-board experiment.
The batch producer simulator PR #1050 is merged, but adoption still
requires a verified consumer runtime-lock advance. This module uses the
existing individual native path without changing that lock.
