# Modular Set 19 player and opponent league

Draft TFT-AI PR #5 gains an offline schedule only. The learner is a seat label.
There is no match runner, matchmaking by win rate, policy update or client
connection. Existing pure formation grouped REINFORCE and PPO remain independent
baselines. Keep their evidence, checkpoints and corpus boundaries intact.

## What can run

The [engine lock](../../src/tft_ai/engine-lock.json) pins simulator
`561bb62e`, a locally validated development candidate. Its installed
`_build_info.json` reports `full_game=true`, `rl=true`, `set18=false`.
The installed Python package exports `FullGameEnvironment`. Its optional
`parallel.py` calls eight-seat reset, `decision_boundary` and `joint_step`.
These symbols establish the interface only.

The [locked reset implementation](https://github.com/VictorGTheCoder/TFT-Simulator/blob/561bb62ebe63ba2badf4dbafeacce57a0f472251/src/environment/FullGameEnvironment.cpp#L205-L214)
accepts only historical Set 18 / 18.3b for 2, 4 or 8 seats. That runtime is
disabled here. The local simulator `origin/staging` snapshot at `ae77d4ca8`
retains the reset restriction. Its [profile documentation](https://github.com/VictorGTheCoder/TFT-Simulator/blob/ae77d4ca87c170de07c169403b1061897189a387/docs/full_game_actions.md#full-game-environment-facade)
describes provisional Set 19 profile work and the historical facade. **Set 19
full-game training is blocked.** Set 19 focused positioning and combat on an
admitted runtime remain the available path. Installed `trajectory.collect_episode`
and strict replay cover focused positioning with full-game rules inapplicable.
This audit inspected sources without executing the native extension.

## Freeze and replay a schedule

Use one self-contained immutable bundle per opponent. Hash the exact bytes
including inference code, weights where applicable, and behavior settings.
Keep labels, timestamps and paths outside those bytes. Define each population
as a list of records with `name`, `kind` (`script` or `checkpoint`) and lowercase
hex `sha256`. Use at least seven distinct opponents per split. Names and
digests must be unique across both splits. Different encodings of equivalent
policies require a separate lineage review. Keep related variants together.

Given precommitted lists of records and a store of frozen bytes keyed by digest,
the following prepares an evaluation window and checks it before use.

```python
from tft_ai.opponent_league import League, Opponent

league = League(tuple(Opponent(**row) for row in train_records),
                tuple(Opponent(**row) for row in evaluation_records))
plan = dict(split="evaluation", seed=20261221, start=0, count=16)
receipt = league.schedule(**plan)
# Archive the exact UTF-8 text, including its final newline.
checked = league.verify(receipt, **plan)
bundles = {}
for opponent in league.evaluation:
    content = frozen_bytes[opponent.sha256]
    opponent.verify_content(content)
    bundles[opponent.name] = content
```

Pin both manifests and plan independently of incoming receipts. Verification
regenerates the complete canonical JSON, including every seat. Consume the same
verified bytes. Never follow a moving checkpoint path. Preserve unsigned 64-bit
integers when decoding. Each receipt embeds only the selected population and
its SHA-256. New training snapshots leave evaluation unchanged.

In v1, each block of eight indices visits every learner seat once, starting
from a seeded offset. Absolute indices allow separate windows to reproduce
one longer schedule. Split and stream tags separate game, assignment and
per-seat policy seeds. Hash ranking samples seven opponents uniformly without
replacement per lobby. Mix archived checkpoints and diverse scripts in the
training pool. Keep the evaluation pool, seats and seeds fixed for paired
comparisons. Use train-only development opponents and validation cases for
selection. Reserve held-out evaluation for a locked comparison, with no
feedback into training, promotion or tuning.

## Integration and experiment gates

1. **Admit the simulator profile.** Require a producer-supported Set 19 patch,
   rules, data and composition identity, eight-seat reset and bounded joint
   decisions. Review producer provenance, advance the lock separately and pass
   installed smoke on the exact environment. Replay seeded scripted matches
   end to end. Check seat-private observations, legal candidate masks, choices,
   closed-seat waits, elimination, truncation and eight unique final places.
   Require simulator-owned full-game trajectory and replay support. Record
   effective seed mappings and check collisions across windows and splits.
2. **Pretrain separately.** Train a compact tactical policy for positioning
   and item allocation using legal labels. Start with the
   [formation teacher gate](teacher-validation.md) and defer item labels until
   supported. Train a compact strategic policy for economy, shop, leveling,
   roster and offers from admitted scripted or search trajectories. Route
   decisions using current native candidates. Pretrain a separate combat
   evaluator from repeated seeded fights. Test calibration and pairwise layout
   ranking on unseen validation matchups, reporting censored fights. Require
   gains over simple baselines at equal combat budgets before using it to
   shortlist tactical proposals. Keep privileged replay state out of policies.
3. **Align on placement.** Freeze the evaluator and opponents first. Compare
   each policy frozen in turn, then update both from the learner's own actions.
   Start with the historical `tft.parallel.placement.v1` convention as a
   proposed baseline, zero until native finalization then `(9 - 2 * place) / 7`
   once. Track unfinished seats separately and exclude incomplete games from
   paired placement estimates. Compare Monte Carlo returns with a public and
   own-seat observation critic predicting expected terminal return. Check
   validation error and advantage variance. Combat predictions provide no
   placement labels. Test any auxiliary loss separately.
4. **Compare policy sharing.** Match inputs, total parameter and inference
   budgets, pretraining data, rollout counts and search costs for two separate
   policies versus one shared encoder with two heads. Pair learner seats,
   opponents and seeds across runs. Predeclare mean placement as primary,
   report paired uncertainty across independent seeds, top-four and win rates,
   cost and completion rates. Select on validation only. Require a reproducible
   placement gain without worse completion or budget overruns before expanding
   the league or jointly fine-tuning the evaluator.
