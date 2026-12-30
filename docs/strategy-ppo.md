# Strategy PPO and eight-seat lobby

The PPO trainer collects trajectories from eight seats using a frozen shared
policy, then updates its transformer actor/critic. Each seat receives its own
terminal placement utility. Evaluation uses one seat against seven independent
random test policies, on separate seeds. This is a smoke benchmark.

## Run

Install the project's train extra, then run

```bash
python -m tft_ai.strategy_ppo --updates 10 --episodes 4 --seed 42 --out runs/strategy-lobby
python -m unittest discover -s tests -p test_strategy_ppo.py
```

The output directory must be new. Training is CPU-first and performs serial
inference. It can be slow; batch inference and parallel rollouts are future
performance work. The checkpoint schema is `tft.strategy-lobby.v2`. Earlier
fixture weights are incompatible with the new observation and action spaces.

## Economy and lobby

Each seat owns its gold, XP, level, HP, signed streak, shop, bench and board.
Purchases reserve real copies from a shared synthetic champion pool. Rerolls,
sales and elimination return copies. Three matching units combine. Board
capacity follows level. Interest is calculated on gold before income, streaks
reset on a change of result, and PvP wins have a separate gold bonus.

Planning occurs in sequence and combat is resolved after all surviving seats
finish. Pairing prefers avoiding the previous PvP opponent; odd lobbies use a
ghost. Eliminations receive placements, including a deterministic simultaneous
elimination tie break. Public summaries are frozen during planning. Hidden
shops and future random results are not observations.

The calendar starts at 2-1 and distinguishes PvP, carousel and PvE rounds.
Neutral rounds preserve the PvP streak. Carousel rewards and PvE loot are
not implemented. Neutral streak income is configurable.

## Scope and calibration

`EconomyRules` contains provisional defaults for income, streak thresholds,
shop odds, XP, pool sizes and costs. These are not a verified Set 19.2 rules
table. Confirm every constant, timing, sale price and round schedule against
the pinned set/patch before interpreting training as TFT strategy. The shop
uses 50 synthetic identities and samples available copies. Sold units return
their full synthetic purchase value. Initial gold and round limits are
synthetic. Public scouting is limited to aggregate features.

The default combat resolver estimates power and damage from synthetic units.
It can be replaced with a callable implementing `CombatResolver`, returning
the winner and HP damage. Native champion mechanics, items, hex positioning,
augments, carousel choices and PvE rewards remain to integrate. No result here
establishes real TFT playing strength.

The PPO objective uses final placement, without directly rewarding gold or HP.
GAE decays across rounds, with no decay between actions within one round.
Training logs include stage 2 end-state summaries for surviving seats.
The PR 9 matchup corpus can be connected after native execution and validation.

For historical context on changes to streak rules, see Riot's
[14.1 notes](https://teamfighttactics.leagueoflegends.com/en-us/news/game-updates/teamfight-tactics-patch-14-1-notes/)
and [14.8 notes](https://teamfighttactics.leagueoflegends.com/en-us/news/game-updates/teamfight-tactics-patch-14-8-notes/).
These historical notes do not validate the current patch defaults.
