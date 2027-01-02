# Native strategy PPO

TFT-AI uses the simulator's `FullGameEnvironment` joint decision boundary.
Economy, shops, combat, choices, placements and legality belong to C++.
There is no Python game engine or duplicate economy in this module.

The currently locked native revision supports the historical **18 / 18.3b**
full-game profile. Set 19 is not supported by that native reset contract.
Do not interpret this profile as a Set 19 training environment. A qualified
Set 19 native profile and a new verified engine lock are required for Set 19.

## Run

Install the exact locked native wheel and the project's train extra. Then run

```bash
python -m tft_ai.strategy_ppo --set 18 --patch 18.3b --updates 1 --episodes 1 --out runs/native-smoke
python -m unittest discover -s tests -p test_strategy_ppo.py
TFT_TEST_NATIVE_STRATEGY=1 python -m unittest discover -s tests -p test_strategy_ppo.py
```

The last command runs the optional native full-match integration test and can
be expensive. A new output directory is required. Unsupported profiles and
native safety stops fail explicitly. Incomplete matches are not used as
placement labels.

## Design

The native joint boundary supplies each seat's observation and legal
candidates. The adapter sends the selected canonical command, an offer ID
for a choice, or null for a closed planner. PPO collects all eight seats
under a frozen shared policy. Each seat receives its native terminal placement
utility. GAE decays between rounds and not between actions within a round.

The initial transformer uses deterministic hashed observation features and a
variable candidate scorer. Hash collisions and the simple representation
limit model quality. The model is CPU-first and serial. Native combat runs
inside the joint step, so benchmark actual throughput before choosing hardware.

The unit tests exercise the adapter with scripted transport responses. They
do not establish native runtime compatibility or playing strength. Run the
opt-in integration test on the exact locked wheel before training.
