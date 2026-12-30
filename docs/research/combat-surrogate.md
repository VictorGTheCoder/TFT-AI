# Neural combat surrogate

This research pipeline learns a joint distribution over the native winner and
surviving unit counts from explicit Set 19 scenarios. The Transformer processes
both teams and scenario context. Training and batched inference support CUDA
through PyTorch. The native engine still generates the labels on CPU.

## Dependencies and scope

- Stack this change on PR #9, which supplies `early_game_corpus` and its
  materializer. Use the Python version and native wheel prescribed by
  `src/tft_ai/engine-lock.json`; retain all runtime verification.
- Set 19 numeric data is provisional. Collection and native benchmarking
  require explicit consent.
- The catalog is synthetic and restricted to early boards. Board IDs are
  disjoint across train, validation and test. Cross-split pairs are discarded.
  This does not establish generalization to real games or later stages.
- The model returns winner and survivor counts. These are useful research
  targets. Full-game settlement also consumes native combat facts and rewards.
  No full-game resolver is replaced by this module.

## Run

Install the repository's locked native runtime using its existing instructions,
then install the training extra with a PyTorch build suitable for your GPU.
From the repository root, using the same virtual environment throughout,

```bash
python -m tft_ai.early_game_corpus --out runs/early-catalog
python -m tft_ai.combat_surrogate collect \
  --corpus runs/early-catalog \
  --out runs/combat-data --repeats 3 --allow-provisional-numeric
python -m tft_ai.combat_surrogate train \
  --data runs/combat-data --out runs/combat-model \
  --device cuda --batch-size 64 --epochs 20
python -m tft_ai.combat_surrogate evaluate \
  --data runs/combat-data --checkpoint runs/combat-model/best.pt --device cuda
python -m tft_ai.combat_surrogate benchmark \
  --data runs/combat-data --checkpoint runs/combat-model/best.pt \
  --device cuda --batch-size 64 --limit 100 --allow-provisional-numeric
```

Both commands default to the installed native package resource root. Use
`--source-root` to specify a different root containing the pinned `data/`
directory. Inspect `tft_ai.native_api.package_root()` for the default path.
Output directories must be new. An interrupted collection can leave an
incomplete directory without a manifest; use a new output path for a retry.

Collection is CPU-bound. Repeated seeds are shared across the two orientations
of a pair. The manifest records the corpus checksums, split identities, native
runtime identity and engine lock. Dataset loading verifies checksums and split
membership. Examples are indexed on disk to avoid loading all encoded tensors
into memory. Training selects the checkpoint by validation joint NLL and
reports held-out winner accuracy, Brier score, calibration error and survivor
MAE. The benchmark includes Python encoding and GPU synchronization and compares
against sequential native reset and step on the same held-out scenarios.
It excludes full-game orchestration. GPU speedup depends on batch size and
hardware and must be measured.

## Batched inference

```python
import torch
from tft_ai.combat_surrogate import load_model

model, checkpoint = load_model("runs/combat-model/best.pt", "cuda")
# scenarios must be complete canonical native combat scenarios.
probabilities = model.predict(scenarios)
rng = torch.Generator(device="cuda").manual_seed(42)
outcomes = model.sample(scenarios, generator=rng)
```

Samples contain `winningTeam`, `survivorsLeft` and `survivorsRight`.
Team 0 is a draw. Counts are generated jointly with the winner. The output is
an approximation and can include physically implausible combinations.

## Full-game PPO integration

The current native full-game facade resolves combat inside `joint_step`.
It does not expose a batched external combat resolver. The C++ match controller
has a resolver interface, but a Python callback alone cannot intercept that
facade. A subsequent native change must expose a transactional batch boundary,
preserve the native outcome and settlement contracts, and qualify a new wheel
before advancing the AI engine lock. In particular, native combat facts,
rewards and duration cannot be fabricated from the current model's counts.
Keep native evaluation as the reference and compare held-out policies before
using a surrogate for training. The existing positioning PPO remains unchanged.
