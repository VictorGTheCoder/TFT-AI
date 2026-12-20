# Fixed-board positioning search and training

This research contract was migrated from simulator PR #1020 at the exact
revision recorded in [migration-inputs.json](migration-inputs.json). Commands
below assume the verified TFT-AI environment is active. Native ownership and
current qualification are described in [migration.md](migration.md).

This is the first model-development milestone: Python runs native Set 19
combats, deterministic baselines provide a comparison, and bounded search
selects a board placement. The search is an offline teacher. It is not a
trained neural network or a full-game policy.

## Native runtime and admission

Use the existing `EnvironmentCore` or `PositioningEnvironment` with an explicit
Set 19 scenario and current-caller numeric consent:

```python
from tft_ai import CombatScenarioConfig, PositioningEnvironment

config = CombatScenarioConfig()
config.ruleset_set = 19
config.ruleset_patch = "provisional-combat-v1"
env = PositioningEnvironment(config, allow_provisional_numeric=True)
initial = env.reset(101, scenario)
terminal = env.step_action([0])
```

The scenario must select the registered provisional ruleset, assert its exact
`bundleSha256`, and supply every native context required by its champions,
traits, items and augments. A saved `numericDataPolicy` field cannot grant
current-caller consent. Missing consent, stale pins, unsupported content and
illegal board positions fail explicitly. The provisional bundle contract and
production-admission gates remain unchanged.

`reset(seed, scenario)` returns a copied, normalized replay input and measured
`runtime_identity`. The identity distinguishes the constructor configuration
from the effective scenario ruleset and records the numeric policy, manifest
hash and loaded resource hashes. Combat seeds derive through the native match
RNG hierarchy. The caller's scenario remains unchanged. Each evaluation resets
fresh battle state; native process-wide registries remain serialized by the
existing runtime lock.

Use supplied boards for this milestone. Automatic Set 19 roster generation is
not admitted: the historical generator does not construct all current trait
and persistent-state inputs. Existing Set 18 defaults remain available only
through the explicit historical build and data contracts. The new benchmark
requires Set 19 and cannot silently fall back to them.

## Search contract

```python
from tft_ai.search import search_positioning

result = search_positioning(
    lambda: PositioningEnvironment(config, allow_provisional_numeric=True),
    scenario,
    search_seeds=[101, 102, 103, 104],
    max_candidates=32,
    proposal_seed=7,
)
chosen_scenario = result["scenario"]
```

Search starts with the supplied placement. It proposes legal moves and swaps
from the native action mask, applies them through `step_action`, and evaluates
the resulting placement on the same search seeds. The original placement
counts toward the candidate budget. Strict score improvements are accepted;
ties keep the incumbent. Proposal order uses a separate seeded Python RNG.
Search does not change champions, stars, equipment, opponents or other scenario
inputs. Python does not reimplement combat or board geometry.

The default `strategy="greedy"` preserves the original first-improvement
search. It cannot cross a plateau that requires several coordinated moves when
the intermediate moves do not improve the sampled win score.

Use `strategy="beam"`, `beam_width=4`, and `beam_branching=4` to explore
multi-move plans. Each layer expands the current frontier in round-robin order,
with at most `beam_branching` previously unseen children per parent. The next
frontier retains up to `beam_width` newly evaluated placements, ranked by score
and then candidate index. Tied and worse intermediate placements can remain in
this frontier, allowing later moves to recover or improve their score. The
globally selected plan still changes only on strict improvement; exploration
does not replace the original layout with an equally scoring alternative.

Both strategies count the original board and every evaluated placement against
the same `max_candidates` bound. Beam depth is therefore bounded by the budget;
it does not evaluate a complete first neighborhood before exploring deeper
plans. Candidate parent indices and action sequences preserve the path through
intermediate layouts. Deduplication prevents repeated placement evaluations;
it does not reuse stored combat outcomes for a new placement.

More candidates or a wider beam do not guarantee a better placement, and
retaining the original does not prove it is optimal. Damage or timing can
change while the win/draw/loss score stays tied. The sampled objective remains
win/draw/loss; there is no damage-based tie-break reward.

The objective is mean match score: win = 1, draw = 0.5, loss = 0. The report
retains complete native combat results, including time-limit information.
Reported pure win rate counts wins only. Search has a hard candidate bound;
combat cost is the number of evaluated candidates multiplied by the number of
search seeds. Reset/setup work and wall-clock timing are additional costs.
Early exhaustion can use less than the requested budget.

This API deliberately receives the replay scenario to run counterfactual
combats. It is separate from `BaselinePolicy.select_action`, whose contract
permits only the observation and legal mask. Do not feed replay/debug inputs
to a deployable policy as if they were its observation.

## Paired benchmark

`tft_ai.positioning_benchmark` freezes three placements per scenario:

- **Original:** leave the supplied placement unchanged.
- **Random:** take a bounded, seeded sequence of native-legal board moves.
- **Search:** retain the search-selected placement.

It then evaluates all three on identical held-out seeds. Search seeds and
evaluation seeds must be distinct, unique unsigned 64-bit integers. The
benchmark also checks their actual derived native combat seeds for collisions.
Neither held-out results nor held-out seeds select search candidates. Random
and search proposals use independently derived policy streams.

Set `compare_search=True` in Python, or pass `--compare-search` to the CLI, to
freeze **original**, **random**, **greedy**, and **beam** plans together. Greedy
and beam receive the same board-derived proposal seed through independent RNG
instances, the same search seeds, and equal configured candidate limits. Random
placement keeps its separate proposal stream. Early termination can still make
actual combat counts differ, so compare the recorded budgets and timings too.
`--beam-width` and `--beam-branching` configure the beam; the defaults are four.

Comparison reports retain each algorithm's full search history and paired
per-board and aggregate differences against the original and greedy plans.
Pairs join the case identity, root seed, and actual native combat seed. Score
deltas use win = 1, draw = 0.5, loss = 0; pure win-rate deltas are reported
separately. These are descriptive measurements on the supplied corpus, without
an independence assumption or a claim of statistical significance. Layouts of
the same matchup are related observations, not independent sampled games.

```bash
python -m tft_ai.positioning_benchmark \
  --scenario /absolute/path/to/board.json \
  --search-seeds 101,102,103,104 \
  --evaluation-seeds 1001,1002,1003,1004,1005,1006,1007,1008 \
  --max-candidates 32 --proposal-seed 7 --random-moves 8 \
  --compare-search --beam-width 4 --beam-branching 4 \
  --allow-provisional-numeric \
  --build-identity "$(git rev-parse HEAD)" \
  --output /absolute/path/to/positioning-report.json
```

Repeat `--scenario` for additional boards. Seeds may also use inclusive
`START:STOP[:STEP]` ranges. The report contains the replay scenarios, action
sequences, explicit root and combat seeds, search history, per-seed raw native
outcomes, aggregate comparisons, runtime/data identities and implementation
hashes. Timing lives outside the logical comparison fields. Repeating an
unchanged run must reproduce decisions and outcomes; elapsed times may differ.
The CLI writes JSON incrementally to the output file, avoiding an additional
whole-report string during serialization. The in-memory API still retains all
raw outcomes; budget memory and disk space for larger experiments.

`--build-identity` is a caller-declared revision label. It does not prove the
source revision compiled into a binary. The report measures the extension and
Python source hashes separately; on Linux it also records loaded TFT shared
libraries discovered through `/proc/self/maps`. Its identity-coverage fields
state the inspection boundary on other platforms.

Elapsed measurements include native reset, data activation/validation, binding
conversion and simulation. They are end-to-end costs for this implementation,
not isolated combat-kernel throughput. A shared machine is not a controlled
performance laboratory. Use the recorded costs before deciding whether
simulation, data activation, Python overhead or model inference needs work.

## Frozen synthetic corpus

`tools/generate_positioning_corpus.py` supplies eight declared layouts across
four distinct matchups, with two to four units per side and mixed one/two-star
rosters. The hypotheses cover frontline screening, exposed backliners, grouped
versus separated ranged units, and proximity to a source-authored trait anchor.
Each matchup retains both layouts and a fixed opponent. These are designed
test inputs; names such as `protected` and `exposed` do not assert an observed
ranking or a real-game optimal formation.

```bash
python3 tools/generate_positioning_corpus.py \
  --out runs/positioning-corpus
```

The destination must be new. The generator takes no combat outcomes or
evaluation seeds and never replaces an existing corpus. It reads the current
pinned provisional manifest, champion resources and native mechanic enrollment,
then reuses the existing fresh scenario and complete trait-projection helpers.
It retains the selected champions' complete trait rows, including inactive or
unsupported dispositions, and rejects required augment layers that its fixture
cannot supply. It does not edit champion values or supply an alternative combat
implementation. Source hashes are checked again before generation completes so
concurrent source changes cannot silently produce a mixed snapshot.

`corpus.json` records the blueprint, matchup families, source and generator
hashes, exact champion declarations, and scenario file hashes. `SHA256SUMS`
covers that manifest and all eight input files. Native reset remains the final
admission check; generation alone does not validate compiled content or prove
mechanic fidelity. Use separate development seeds to check admission and
position sensitivity, retain all declared boards even when their results are
flat, and freeze the manifest before running held-out evaluation. Search,
development and evaluation seeds must remain separate. Pass each generated
scenario to the benchmark with its own `--scenario` argument.

## Install and verify

Follow [the package README](../README.md) to install the exact locked native
wheel and TFT-AI into a virtual environment. AI development does not configure
or compile the native engine. Run the algorithm suite with:

```bash
TFT_AI_UNIT_SOURCE_ONLY=1 .venv/bin/python -m pytest -q -m 'not native'
```

The installed native gate in `tools/native_smoke.py` retains supplied-board
admission and replay, search budgets, coordinated beam/greedy comparisons,
fixed-input episode transport, and two-worker native PPO integration. Simulator
facade and Python/CLI parity checks remain in TFT-Simulator. Historical Set 18
AI evaluation checks are retained under `tests/legacy/baseline_evaluation.py`
for a future explicitly qualified historical runtime; the current lock disables
that capability.

For a fresh synthetic smoke board, use the packaged AI fixture author against
the locked native data without changing archived evidence:

```bash
.venv/bin/python - <<'PY'
import json
from pathlib import Path
from tft_ai._synthetic_scenarios import fresh_pilot_scenario
from tft_ai.native_api import package_root
destination = Path("runs/positioning-smoke.json")
destination.parent.mkdir(parents=True, exist_ok=True)
with destination.open("x") as output:
    json.dump(fresh_pilot_scenario(package_root()), output, indent=2)
print(destination)
PY
```

This constructor pins the current manifest and complete pilot trait projection.
Its Gwen/Zeri board is an integration fixture, not a representative game corpus.
An archived scenario must keep its original pins and is expected to fail when
incompatible with the active bundle.

## Interpretation and next milestone

Including the original placement guarantees only that the chosen search
estimate does not decrease. Held-out performance can worsen. Distinct combat
seeds measure robustness on the supplied boards; generalization requires
distinct board compositions and opponent configurations as well. Improvements
in this simulator do not establish equivalent improvements in real TFT.

For a flat result, compare the recorded native `observedUnits.initialHex`,
combat facts and event timelines with the frozen plans. This distinguishes
position changes that leave the outcome unchanged from a broken replay path.
Keep zero and negative results in the evaluation record, and validate teacher
quality on a broader, position-sensitive corpus before imitation training.

M0–M2 deliver a reproducible source of positioning decisions and outcomes. A
subsequent imitation-learning milestone can use the selected actions as teacher
labels while retaining the scenario, data and executable identities. Neural
training, full-game economy decisions, eight-player self-play, unrestricted
Set 19 scenario generation and cross-set transfer are outside this milestone.

## Experimental minimalist neural policy (#1019)

The optional `tft_ai.minimal_policy` module implements the first
identity-only positioning behavior-cloning baseline. It reads the public
boards and native legal mask only: champion and item identities, stars,
coordinates and ownership. It deliberately ignores numerical champion stats,
ability definitions, bench/shop state, hidden replay data and combat seeds.
Cost/trait metadata is not exposed by this focused observation contract and
is deferred rather than fabricated. Numeric unit IDs only resolve actions.
The model uses a shared unit MLP, pooled side context and a candidate scorer
that retains the individual moving unit and destination occupant (for swaps).
It is not an all-game policy and cannot learn unobserved mechanics. Unknown
champion/item IDs map to index zero; cross-set transfer is not validated.

Install PyTorch in an isolated training environment (not the core package's
runtime dependencies). With the native package available, collect compatible
teacher episodes through the existing trajectory collector and run:

```sh
python -m tft_ai.minimal_policy \
  --train train/*.jsonl --validation validation/*.jsonl \
  --epochs 10 --seed 42 --output minimal-positioning.pt
```

The CLI uses the existing validated training projection and rejects identical
episode content across splits. The caller must split by board/matchup family
before collection to prevent related layouts leaking between train and
validation; action accuracy is not a combat win-rate measurement. Checkpoints
record data-file hashes, vocabulary, seed and learning curve. Load trusted
checkpoints using `MinimalPositioningPolicy.load(path)`, then call
`select_action(observation, legal_actions)` through the existing policy seam.
The first evaluation must use held-out native combat scenarios and seeds,
compare against no-op, random, frontline and search, and cap the number of
moves before passing. No competitive performance is claimed.

Run the optional synthetic model tests with
`python tests/test_minimal_policy.py` in an environment with PyTorch.

## Controlled fixed-matchup learning experiment

`tft_ai.positioning_experiment` implements the next deliberately narrow
experiment: choose one complete Set 19 A-versus-B scenario, keep B and every
non-position input fixed, shuffle A, and learn to recover a strong placement.
This is a capacity and integration test on one opponent. Recovering the same
successful arrangement does not demonstrate adaptation to other compositions.
It does not require documented full games.

### Calibration and task contract

The calibration command admits each supplied scenario through the native
facade, deduplicates identical matchups, and samples distinct A layouts using
the native legal mask. Champions, stars, items, traits, progression and B's
positions remain unchanged. Existing-cell destinations are allowed as stays;
every actual move or swap still goes through native validation/application.
The initial implementation requires distinguishable owned units: two A units
with identical champion, star and item signatures are rejected explicitly.

Screening compares layouts on common development seeds, then rechecks three
promising layouts on a separate confirmation seed set. A separate randomized
placement sample measures task difficulty. The default eligibility thresholds
are at least 90% measured target wins and a 20-percentage-point advantage over
random placements. These are development selection criteria, not guarantees
about the true win probability. All candidate results, including flat or losing
matchups, are retained. An incompatible archived scenario fails admission; its
bundle hash and missing state are never silently rewritten.

The `confirm` command can independently recheck a previously frozen target
against 64 fresh target combats and 64 fresh randomized placements. It binds
the selection to measured loaded native-extension/shared-library hashes and
existing adapter hashes. Training rejects mismatched engine/data identities;
reconfirmation is an explicit new development experiment, not a fidelity claim.

```sh
python -m tft_ai.positioning_experiment calibrate \
  --scenarios /absolute/path/to/scenario-a.json /absolute/path/to/scenario-b.json \
  --out /absolute/path/to/new-calibration --layouts 48 \
  --allow-provisional-numeric

# Optional independent confirmation; required for an older unbound selection.
python -m tft_ai.positioning_experiment confirm \
  --selection /absolute/path/to/new-calibration/selection.json \
  --out /absolute/path/to/new-confirmation --allow-provisional-numeric
```

### Imitation warm start and bounded PPO

The optional `training` package extra declares PyTorch; core imports still have
no Torch dependency. Use an isolated environment and select the CPU wheel when
appropriate for the machine. CMake copies all four experimental Python modules
into the development package when `TFT_BUILD_PYTHON=ON`.

`PositioningActorCritic` retains the minimalist champion/item/star/coordinate
features and adds the remaining move-budget fraction to the actor and value
function. The default width is 64. Legal candidate scoring is vectorized, with
the v1 actor parameter shapes and checkpoint format preserved. Actor/critic
checkpoints use a separate `tft.positioning-actor-critic.v2` schema. No target
layout, replay state, combat seed, raw champion stats or ability definition is
a model feature. Numeric unit IDs only resolve native action references.

The runner freezes disjoint initial layouts for training, validation and test
before learning. The teacher restores the frozen target from each training
start through legal moves/swaps, then passes. It matches public unit signatures,
not transport IDs. Native-validated demonstrations include the terminal pass;
the network learns those actions by behavior cloning. The task's BC rows reuse
the existing allowlisted observation/mask projection but have an explicit
task-specific container, not the generic `tft.trajectory.v1` format.

PPO starts from the best imitation checkpoint. It samples fresh complete
episodes on the training starts, using new combat roots, and optimizes only
native win/loss reward: win +1, draw 0, loss -1. There is no positioning or
damage reward shaping. The implementation uses gamma 1, GAE lambda 0.95,
clipped probability ratios, an entropy term, a learned value function, gradient
clipping and a KL early-stop guard. Its logs retain actual optimizer steps,
entropy, clipping, losses, gradient norms and early-stop measurements.

An episode ends when the policy passes or exhausts its move budget (eight by
default). At the budget limit the wrapper executes exactly one native pass and
assigns its combat reward to the final sampled move. The forced pass is recorded
in the execution plan and statistics, never fabricated as a sampled PPO action.
Nonterminal native `reward=None` becomes zero in the learning rows.

```sh
python -m tft_ai.positioning_experiment train \
  --selection /absolute/path/to/new-confirmation/selection.json \
  --out /absolute/path/to/new-training \
  --train-layouts 256 --validation-layouts 64 --test-layouts 256 \
  --max-moves 8 --bc-epochs 30 --ppo-episodes 512 --ppo-batch 32 \
  --seed 20261218 --allow-provisional-numeric

python -m tft_ai.positioning_experiment evaluate \
  --run /absolute/path/to/new-training \
  --out /absolute/path/to/new-evaluation --allow-provisional-numeric
```

All output directories must be new. Training selects checkpoints by validation
win rate, then target restoration, then fewer moves. It freezes `best.pt` before
the final test. PPO is not presumed to improve an already strong imitation
policy: the selected checkpoint can remain an earlier imitation checkpoint.
This pipeline does not run a pure-PPO-from-random comparison.

### Evaluation, evidence and interpretation

The final comparison uses the same shuffled starts and one unique combat root
per start for randomized-start/pass, the existing frontline policy, the frozen
target teacher, the best imitation checkpoint and the selected model. Roots
are paired across policies, but distinct across episodes. The runner rejects
root/native-seed collisions and reused calibration/training/test roots.
The evaluation consumes no test-time search and authenticates the frozen plan,
selection and both reported model checkpoints before running.

Reports include wins/draws/losses, Wilson intervals for the fixed task's win
rate, paired wins gained/lost, the fraction of the randomized-to-target gap
recovered, moves, target-restoration rate, repeated states, forced passes and
time limits. Any rejected action or changed fixed input stops the run. A
finite 100% observed win rate never establishes a true 100% probability.

The test's initial layouts are disjoint from training and validation initial
layouts, and its combat roots are unused during learning/selection. Shared
intermediate states and the common target are intentional. This does not
establish complete state novelty or composition-level generalization; some
test starts may also coincide with development calibration layouts.

`plan.json`, `selection.json`, demonstration rows, checkpoint validation files,
PPO episode/action records, `training.json`, and evaluation `results.json`
retain the actual budgets, source/data identities, Python/native implementation
hashes, seed mappings and checkpoint hashes. Large run artifacts and weights
belong outside Git. Preserve the run directory to reproduce the same experiment.

Run the optional model and task tests in the training environment:

```sh
python tests/test_minimal_policy.py
python tests/test_positioning_ppo.py
TFT_POSITIONING_SELECTION=/absolute/path/to/new-confirmation/selection.json \
  python tests/test_positioning_task.py -v
```

Without `TFT_POSITIONING_SELECTION`, the task suite runs its transport/algorithm
tests and explicitly skips the two native integration cases. The native cases
check deterministic restoration/replay, fixed B and equipment, exactly one
terminal combat, policy-selected pass and forced-horizon reward assignment.

## Generalization across compositions

`tools/generate_positioning_generalization.py` and the optional
`tft_ai.positioning_generalization` runner extend that controlled task
to multiple native-admitted scenarios. The earlier single-matchup experiment
remains available separately. This is a small-board simulator experiment, not
full-game learning or evidence of live-game fidelity.

### Freeze whole compositions before collecting outcomes

The default corpus contains 120 distinct rosters: 80 training, 20 validation
and 20 test. Each roster has 3–5 different champions, including a tank and a
caster or marksman. Both sides come from the same partition. Each roster faces
two same-sized opponents, each with structured and randomized B placements,
giving 320/80/80 scenarios. Both teams have the same number of two-star units;
nearby source-cost totals are a pairing heuristic, not a combat-power guarantee.

Composition identity is the sorted champion multiset. Stars, items, positions,
unit IDs, team order and opponent choices cannot move a composition into another
partition. The loader independently compares both actual scenario rosters with
the manifest declarations. Consequently a team cannot appear in training and
then return as a supposedly unseen test opponent. Individual champion identities
are shared: every validation/test identity must occur in training. This tests
new combinations of known champions, not unseen-champion transfer.

The first broad corpus uses source-enrolled cost-1/2 champions, stars 1/2, no
equipment and no augments. The generator uses the existing complete native
trait projection and records source hashes and explicit input-contract
exclusions. Champions whose traits require an owned augment layer outside that
projection are excluded before partitioning. Effects and persistent-owner rows
are never removed to force admission. Native admission still runs on every case;
an unsupported input stops preparation instead of being silently dropped.

No combat outcome selects the corpus, splits or test opponents. All cases,
including flat, weak or already-winning matchups, remain in the evaluation.

```sh
python tools/generate_positioning_generalization.py \
  --seed 2026121801 --out /absolute/path/to/new-generalization-corpus

python -m tft_ai.positioning_generalization prepare \
  --corpus /absolute/path/to/new-generalization-corpus \
  --out /absolute/path/to/new-preparation --seed 2026121802 \
  --candidates 12 --screening 3 --confirmation 4 \
  --train-starts 4 --validation-starts 2 --test-starts 8 \
  --workers 4 --allow-provisional-numeric
```

Preparation searches targets only for training cases. It compares the authored
A layout and eleven native-legal random layouts on common screening roots.
Fresh confirmation always includes the authored layout and the best screened
alternative; a tie retains the authored layout. All training cases remain,
regardless of the selected target's win rate. Validation and test preparation
performs admission and draws starts, with no combat outcomes.

Output directories are exclusive. Completed preparation cases are saved as
they finish. To recover an interrupted preparation, repeat its exact command
with `--resume`; it authenticates the saved plan, cases, inputs and implementation
before reusing them. A completed preparation is consumed directly, not resumed.

### Train and select using validation only

The model retains champion/item embeddings, stars, board coordinates and the
explicit remaining action budget. It receives no raw stats, detailed abilities,
source metadata, target layout, reward history or hidden combat seed. A new
generalization run starts with fresh weights and a training-only vocabulary;
it does not inherit the earlier fixed-matchup checkpoint.

The defaults collect four complete searched-teacher demonstrations per training
scenario, then run 30 behavior-cloning epochs. BC keeps one Adam optimizer across
epoch/checkpoint boundaries. PPO starts from the best BC checkpoint and uses
4,096 complete episodes, fresh uniformly randomized A starts, and balanced
shuffled training scenarios. Its native terminal win/loss objective, horizon
handling and legal-action requirements are the same as the fixed task above.
The common eight-decision budget accommodates all five owned units and a pass.

```sh
python -m tft_ai.positioning_generalization train \
  --prepared /absolute/path/to/new-preparation \
  --out /absolute/path/to/new-generalization-training \
  --seed 2026121803 --bc-epochs 30 --ppo-episodes 4096 --ppo-batch 128 \
  --max-moves 8 --workers 4 --allow-provisional-numeric

python -m tft_ai.positioning_generalization evaluate \
  --run /absolute/path/to/new-generalization-training \
  --out /absolute/path/to/new-generalization-evaluation \
  --workers 4 --allow-provisional-numeric
```

Validation occurs every ten BC epochs and approximately every 1,024 PPO
episodes. Selection maximizes the mean score across A-roster groups (win=1,
draw=0.5, loss=0), then prefers fewer forced passes and fewer moves. It never
uses target restoration or test results. The selected checkpoint can remain
an imitation model if PPO does not improve validation.

Up to four spawned CPU workers run native combats. Each PPO batch uses one
frozen model snapshot; all episodes finish before the parent updates weights.
Per-episode action sampling and layout seeds do not depend on worker scheduling.
The parent checks the actual native 32-bit seed mappings globally, across
workers and phases, rather than assuming distinct 64-bit roots cannot collide.
Set `OMP_NUM_THREADS=1` and `MKL_NUM_THREADS=1` for bounded CPU operation.

### Measure unseen-composition performance

The evaluation command authenticates the prepared corpus, training plan,
implementation, selected checkpoint and best BC checkpoint before running
test fights. All five methods use the same starts and native combat roots:
randomized-start/pass, frontline, authored role-based A layout, best imitation
checkpoint and selected model. The authored layout is a simple baseline,
not an optimal placement or an upper bound. There is no test-time search or
model update. Do not use these test results for another tuning cycle while
continuing to call the same test set untouched.

Reports retain individual outcomes/actions, wins/draws/losses, moves, forced
passes, repeated states and time limits, plus breakdowns by B placement and
team size. Pairing checks scenario, root, actual native seed and starting-layout
hash. Scores are averaged first within a scenario, then within its A roster,
then equally across rosters. The paired improvement over randomized starts is
reported on the same basis. Descriptive bootstrap intervals resample A-roster
groups; reused B rosters and the synthetic scope prevent interpreting them as
independent samples of all TFT games. More shuffled fights do not create more
independent compositions.

The experiment records input, data, source-code, loaded-native and checkpoint
identities. Large corpora, compressed demonstration rows, training histories
and model weights belong outside Git. One training seed and this restricted
roster pool do not establish robustness to items, augments, larger boards,
unseen champion identities, another patch or simulator inaccuracies.

Focused additional checks:

```sh
python tests/test_positioning_generalization_corpus.py
python tests/test_positioning_generalization.py
python tests/test_positioning_ppo.py
```

With `TFT_GENERALIZATION_CORPUS` set to a frozen corpus directory, the
generalization suite also runs its optional two-worker native integration case
on two training scenarios only (twelve combats including one PPO update).

## Entity-attention architecture / role-range ablation (TFT-AI #2)

The existing 64-wide actor/critic is the control. `positioning_transformer.py`
adds four variants: `mlp`, `mlp-semantic`, `transformer`,
`transformer-semantic`. The semantic variants append six one-hot source
combat roles and normalized base attack range to the unit features, loaded
from the verified installed native catalog. They exclude health, damage,
mana, ability descriptions, hidden state and the teacher target. The
Transformer uses 128-wide tokens, four 4-head attention blocks, 512-wide FFNs,
a budget/summary token and candidate-to-board attention. No sequence-index
embedding or transport IDs are used as features. Padding and native legal
actions are masked. The actor and critic share the entity representation.
Dropout is disabled to keep PPO probabilities consistent. Variable boards and
candidate lists are batched for gradient updates; CPU workers load frozen
checkpoint weights for native rollouts. The MLP fallback is retained.

Use an exact locked runtime, not an old simulator worktree. Rebuild preparation
under the new AI/runtime identity; do not repin or mutate past evidence.
The corpus generator can exclude all compositions in previous corpora
(including their training and validation rosters), without looking at outcomes:

```bash
python -m tft_ai.generalization_corpus --seed 2026121904 \
  --exclude-corpus /path/to/previous/corpus --out /path/to/fresh-corpus
python -m tft_ai.positioning_generalization prepare \
  --corpus /path/to/fresh-corpus --out /path/to/prepared \
  --workers 2 --allow-provisional-numeric
python -m tft_ai.positioning_ablation --prepared /path/to/prepared \
  --out /path/to/ablation --device cpu --workers 2 --allow-provisional-numeric
```

`--device cuda` moves the learner (not simulation workers) onto a CUDA device.
Install the CUDA build of the same Torch version in the compatible environment
and verify `torch.cuda.is_available()` before requesting it. No silent fallback
is permitted. The optional CUDA test exercises an actual batched update.
CPU and CUDA numerical results need not be bit-identical; all four models must
use the same device and budget within one comparison.

The ablation runner trains all four from fresh weights with matching budgets,
seed and preparation identities. It verifies frozen checkpoint hashes and
compares validation macro-roster score, then forced passes and moves; exact ties
favor the earlier, simpler variant. It writes the selection receipt before
running the winning variant's reserved test. Do not individually evaluate the
four variants on the reserved test partition and then select a winner. Use
a separate new run directory for any subsequent experiment. The earlier
generalization test has already been observed and cannot be reused for
architecture selection.

The first corpus is still limited to 3–5 units, cost-1/2 identities and
no items/augments. Expanding it, testing multiple model seeds, comparing with
stronger search, and establishing live-game fidelity are separate work.
These architectures are not evidence of improved playing strength until
held-out evaluation actually runs.

## Direct formation reinforcement learning (TFT-AI #4)

This follow-up keeps the completed four-way ablation immutable. A fresh
compact roster pool excludes the complete composition keys of the previous
corpora. Default splits are 2,000/200/200 train/validation/test rosters.
Matchups are generated on demand with a balanced shuffled A-roster schedule,
same-size opponents with nearby source costs, independent star assignments
with equal upgrade counts, and structured/random opponent placements.
Validation/test each use two opponent layouts per A roster. The complete
trait context is generated using the existing source-pinned fixture author;
unsupported augment-layer owners remain excluded. Every matchup is admitted
by the native facade, and both sides remain inside their declared fold.
The pool manifest and deterministic schedule replace thousands of JSON files.
Use repeatable `--exclude-pool /path/to/previous/pool.json` arguments to exclude
all rosters from earlier constructive experiments, including smoke pools.

The constructive model omits A's initial coordinates. Its 128-wide four-layer
entity encoder represents allies and enemies, with public role and range.
The autoregressive pointer decoder chooses a distinct native-mask-derived hex
for each owned unit, conditioning on previous assignments via a recurrent
summary. It samples all K formations for each of B matchups together on the
requested device. Each complete assignment is realized through native-legal
moves/swaps and verified before exactly one native combat. No teacher search
or imitation targets are generated.

The group-reinforce algorithm uses one update per batch with a leave-one-out
reward baseline within each matchup. Pure PPO treats the complete formation
as one composite action (sum of conditional log probabilities) with a critic,
clipped joint probability ratio and at most three update epochs. Both start
from the same fresh random initialization and use identical matchup schedules
and native combat budgets. Every group uses a common combat root for all
formations; seed collisions across different groups are resolved before
combat, never using outcomes. Groups with uniform rewards provide no
relative-policy-gradient signal. We record their fraction and phase timings.

```bash
python -m tft_ai.formation_rl \
  --exclude-corpus /path/to/first/corpus \
  --exclude-corpus /path/to/ablation/corpus \
  --out /path/to/new-run --device cuda --workers 4 \
  --train-rosters 2000 --validation-rosters 200 --test-rosters 200 \
  --groups-per-update 16 --candidates 8 --updates 128 --eval-every 32 \
  --allow-provisional-numeric
```

This is a 16,384-training-combat pilot per algorithm, not the planned
100,000-combat scale experiment. Each algorithm covers all 2,000 A rosters
before the second training cycle. The native engine still executes on CPU;
only inference and optimizer updates are GPU-batched. Each group is dispatched
to a CPU worker. The default `--combat-mode individual` keeps the existing
native facade and pinned runtime compatible. `--combat-mode native-batch`
selects the simulator's complete-formation API explicitly; it requires a
verified wheel that exports that API and fails clearly if the current lock
still names an older wheel. Full device combat remains a separate simulator
milestone tracked by TFT-Simulator #1036.

The runner records validation baselines, initial and periodic checkpoints,
all training layouts/outcomes, per-group seed/input receipts and phase timings.
It selects by validation macro-roster score only and freezes selection before
test admissions or combats. It tests only the selected model against the
authored and random baselines, with matching combat roots. A fresh test pool
is required after using these outcomes to design another experiment. The
run is not an exact optimizer-state resume implementation. Single-seed
results on small, low-cost boards do not establish real-game fidelity or
generalization to items, augments, larger boards or unseen champions.


### Native formation transport and phase diagnostics

The optional native batch mode sends all candidates for one admitted matchup
and its common root in one evaluation call. Before rewards, admission records
the exact native UnitIds behind the public signatures. The adapter uses the
same signature order as the individual move loop; native code performs the
moves, swaps, legality checks and independent combats. The group allocator
still reserves distinct actual native combat seeds before execution. A failed,
missing, reordered or mismatched lane rejects the complete reward group.

Existing trajectory input/runtime/fixed hashes remain in the receipts. Native
batch hashes use the native JSON encoder and are stored separately, together
with the admission-time unit mapping. The adapter verifies native root, seed,
scenario, fixed input, runtime identity, counters and terminal reward; each
outcome retains its native replay hash and CPU backend evidence. Transport
IDs and receipt hashes do not enter model features. The engine lock and all
previous environments and runs remain unchanged. Activating this option
requires the qualified producer artifact and installed smoke described in
[migration.md](migration.md); a source checkout is never a native fallback.

Add --phase-diagnostics to a new learner run to record per-training-update
worker phases outside logical root receipts and outcomes. Existing
admission/inference/combat/optimizer metrics are learner wall times. Individual
workers report reset, placement and terminal costs. Batch workers additionally
report native binding decode/encode, lock wait, group admission, placement,
combat setup/simulation and terminal capture. Native totals contain those
subphases; accumulated worker times overlap across processes and must not be
added to learner wall time. These instrumented diagnostics do not establish
production throughput or a speedup.

A bounded CPU comparison freezes admitted training-fold matchups and complete
layouts, checks identical native replay hashes/outcomes across both paths,
alternates path order, and separates first calls in fresh spawned workers
from repeats in the same worker:

~~~bash
python -m tft_ai.formation_diagnostics \
  --pool /path/to/frozen-diagnostic-pool.json --out /path/to/new-diagnostic \
  --groups 1 --candidates 2 --warm-repeats 2 --cold-replicates 2 \
  --allow-provisional-numeric
~~~

The default executes 24 combats and performs no training, model selection or
held-out evaluation. Limits are four groups, eight candidates, three warm
repeats and two fresh-worker replicates. First-call wall time includes worker
startup and task admission; operating-system and filesystem caches are
uncontrolled. Individual-path replay transfer and digest validation are
recorded overhead. Output includes the frozen workload, identities, raw
receipts and diagnostic phase samples, without throughput ratios. This
diagnostic entry point preserves native provisional consent and data
admission; it does not waive the simulator's production benchmark gates.
