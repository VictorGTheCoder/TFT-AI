# Experimental Set 19 short-game self-play (10 HP)

**Status:** Research prototype; no native full-game episode or Torch training run
has been verified. Source-only policy and fake-native contract tests cannot
establish that the model learns strong boards.

## Purpose and ownership

Eight native players start at **10 HP**, shortening early-game experiments.
Normal TFT starts at its independently authored health value (100 in the
currently pinned provisional profile) and is unchanged. `tft_ai` contains only
policy selection, actor training and experiment bookkeeping; the native
`FullGameEnvironment.reset_authored`, `decision_boundary` and `joint_step`
own all shops, RNG, legal actions, combat, progression and placements.

This experiment uses **REINFORCE** (on-policy policy gradient), **not PPO**,
not imitation learning, and not precomputed demonstrations. The shared 64-wide
MLP scores native legal choices from public features: actor health/gold/level,
shop prices and hashed champion IDs, board makeup, action type and parameters.
Action candidates are sampled per native action family before the network
runs, preserving exactly the native legality and commands. The policy can
choose the same champion across players but cannot read hidden shops, opponent
inventories, or privileged `snapshot()` state. Moves and units that are not
sampled are not considered by this particular policy; that is an exploration
limitation, not an expanded native legal-action mask.

Every completed eight-seat game supplies true native placements. Rewards are
`(9 - 2*placement) / 7` and are centered within the lobby. No reward is
fabricated for an aborted episode, an unverified identity, a missing legal
command, or a native safety stop. A per-round joint-action cap attempts the
**native** legal pass, and otherwise fails explicitly. The learner's policy
parameters are updated once per successfully completed lobby. Baseline
comparison uses separate eight-player lobbies with the same seeds and a
rotating learner seat, seven random opponents, and a disjoint evaluation seed
range. Recorded max board size is descriptive, not a strong-board metric on
its own; more meaningful board-quality evaluation is a follow-up.

## Dependencies and admission

- The assembled complete Set 19 profile from
  `TFT-Simulator/data/candidates/set19/augment-integration-profile.json`.
  All declared suppliers/resources and their SHA-256 pins are retained.
- The large-profile 10-HP admission fix following simulator draft
  [#1059](https://github.com/VictorGTheCoder/TFT-Simulator/pull/1059). It
  permits **only** an `initialHealth` edit against that exact source profile.
- A **qualified** prebuilt simulator wheel with the complete authored API,
  installed and pinned through `engine-lock.json`, passing the existing strict
  installed smoke. Current TFT-AI lock predates draft #1059 and is intentionally
  **not advanced** here. It must reject a premature run rather than quietly
  switch runtimes.
- CPU `torch==2.10.0` (existing optional `train` extra). No GPU necessary.

## Command after producer qualification

```bash
python -m tft_ai.short_game_selfplay \
  --profile /absolute/path/to/augment-integration-profile.json \
  --hp 10 --seed 20261222 --episodes 32 --evaluate 8 \
  --output runs/short-game-10hp-first
```

The output directory must not exist. `result.json` records immutable source
and modified profile digests, the native reset identity, train/evaluation
seeds, placement outcomes and losses. `policy.pt` contains the policy weights,
the actual native reset identity and the modified profile digest. Neither
artifact implies live-game fidelity or success against human players.

## Acceptance and validation still required

1. Qualify simulator #1059 and the 10-HP native profile-only admission delta,
   then advance the consumer lock with the real matching wheel and data.
2. Run source unit tests, native installed smoke and the simulator authored
   native/Python parity suite against the current reviewed heads.
3. Complete several full 10-HP eight-player episodes without safety stops or
   invalid actions, compare repeated seeds, and benchmark complete lobbies/s.
4. Train and report held-out placement against seven random players; repeat
   against a stronger reproducible heuristic and verify positive early-board
   outcomes before claiming that the agent learned a useful strategy.
5. Evaluate regular-health transfer separately; short-game performance cannot
   be interpreted as normal TFT performance.

Validation without installed native wheel:

```bash
PYTHONPATH=src python -m unittest discover -s tests -p test_short_game_selfplay.py -v
```
