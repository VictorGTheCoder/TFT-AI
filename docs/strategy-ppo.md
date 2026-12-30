# Strategy PPO prototype

This is a CPU reference implementation for testing the training loop. It does
not yet play TFT. The economy fixture uses synthetic champions, shops,
opponent strengths, simplified pairing and an interest/streak system. Eight
seats receive a synthetic placement, with a 48-round cap. Results cannot be
interpreted as actual TFT placements.

## Run

Install the project's `train` extra, then from the repository root run

```bash
python -m tft_ai.strategy_ppo --updates 10 --episodes 4 --seed 42 --out runs/strategy-smoke
python -m unittest discover -s tests -p test_strategy_ppo.py
```

The output directory must be new. The checkpoint contains the actor/critic
weights, width and fixture schema. Printed evaluation uses fixed seeds outside
the training seeds. These are smoke-test scores, not evidence of strength.

## Design

The policy encodes shop, bench and board slots with a two-layer transformer
and global features. A masked categorical head selects legal actions. The
critic estimates state value. PPO uses clipped ratios, GAE, a value loss,
entropy regularization and gradient clipping. The fixture allows ending a
round, rerolling, buying XP, buying, selling and swapping units. A per-round
move cap ensures termination.

The fixture returns terminal synthetic placement utility only. It does not implement a full
placement reward or native TFT rules. In particular, its fixed slot and
action schema is provisional.

## Next integration

1. Implement a verified full-game adapter with actual round phases, shared
   shop pool, levels, items, augments, carousel, matchmaking and elimination.
   Confirm the native runtime exposes these contracts or extend it first.
2. Replace fixture IDs, global features and masks with a versioned projection
   of the player's observable state. Do not expose future shops or hidden
   opponent information.
3. Resolve fights using the verified native simulator or a calibrated model.
   Train on complete games with terminal placement utility, including losses
   and streak income. Do not reward gold or HP independently in production.
4. Evaluate against fixed opponent pools on held-out seeds, with placement,
   top-four rate, HP/gold at stage boundaries and streak statistics. Compare
   random and scripted baselines at equal budgets.
5. Use the PR 9 corpus only after native execution and validation. Its
   synthetic board comparisons do not supply economy trajectories.

The existing positioning API is separate from a full-game strategy API.
This prototype intentionally does not assume it provides the latter.
