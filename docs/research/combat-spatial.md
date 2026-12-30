# Spatial combat surrogate

The v2 model uses dedicated champion, item and trait embeddings, absolute hex
embeddings and learned relative spatial attention. The default is width 256,
five layers and eight heads. Width 512 can be tested with the same data.

The existing native dataset records winner and survivor counts. V2 predicts
winner probabilities and separate count distributions conditional on the
winner. The two count distributions are conditionally independent. This
factorization reduces the number of output classes but can sample implausible
combinations. Player-health damage is not a label in this dataset. Do not
derive it from an assumed patch formula. Adding a damage head requires a
native settlement label contract and a new dataset version.

## Native experiment

Use the exact installed runtime specified by `engine-lock.json`, as described
in the root README. The expansion requires the native runtime and explicit
provisional numeric consent. Every added label comes from native reset/step.
The variants permute existing hexes within each team. This adds positioning
coverage while keeping all variants in their parent board split. It does not
add completed items, augments or later-game compositions.

Run in fresh directories with sufficient disk space. These commands can be
CPU intensive. Start with a small catalog to check runtime and storage.

```bash
python -m tft_ai.early_game_corpus --out runs/spatial-catalog --seed 20261230 --compositions 180
python -m tft_ai.combat_surrogate collect --corpus runs/spatial-catalog \
  --out runs/spatial-base --repeats 3 --allow-provisional-numeric
python -m tft_ai.combat_expand --data runs/spatial-base --out runs/spatial-expanded \
  --variants 1 --seed 20261230 --allow-provisional-numeric
python -m tft_ai.combat_surrogate train --data runs/spatial-expanded \
  --out runs/spatial-baseline --device cuda --epochs 20
python -m tft_ai.combat_transformer train --data runs/spatial-expanded \
  --out runs/spatial-v2 --device cuda --width 256 --epochs 20
python -m tft_ai.combat_compare --data runs/spatial-expanded \
  --baseline runs/spatial-baseline/best.pt --spatial runs/spatial-v2/best.pt --device cuda
```

Use `--device cpu` when no CUDA device is available. Compare winner accuracy,
Brier score and survivor MAE on the same held-out split. Both checkpoints must
bind to the same dataset manifest. Select width and other settings using
validation data, and reserve test data for the final comparison. Repeat with
multiple training seeds before making a deployment decision.

The original corpus is synthetic early-game data with components only and
no special augments. A larger catalog and position variants do not establish
generalization to real matches. Verify the model on later stages, completed
items, augments and independent recorded fights before replacing native combat.

## Source-only tests

```bash
PYTHONPATH=src python -m pytest -q tests/test_combat_surrogate.py tests/test_combat_transformer.py
```

These tests use small synthetic fixtures and do not measure TFT combat accuracy.
