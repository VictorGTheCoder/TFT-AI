# Process-isolated combat dataset collection

The existing serial collector remains the data contract. The optional
parallel runner uses spawn-isolated CPU workers to admit every panel, joins
all native seed and runtime receipts in one coordinator, validates the exact
serial plan and freezes it before sending any combat job. Results are kept
in the original frozen order. Every output is reloaded by the unchanged
strict serial loader. A failed run leaves no completed execution receipt.

Example:

    python -m tft_ai.parallel_combat_dataset --pool pool.json --out NEW_PATH \
        --train-cases 72 --validation-cases 36 --candidates 4 --seeds 3 \
        --seed 202612211837 --workers 3 --allow-provisional-numeric

Optional repeated prior-ledger arguments accept JSON reservation maps or
documents containing seed_mapping. They check for collisions with the new
plan, including effective 32-bit native seeds. Historical documents may
contain the same reservations; conflicting mappings fail. They supply no
training outcomes or model features. The caller must supply the complete
historical reservation inventory relevant to its experiment.

The output uses the existing dataset and plan format, with separate hashed
execution-plan.json and execution.json receipts. One to four workers,
the original 4,096-combat ceiling, and explicit provisional consent apply.
No native batch API, CUDA capability, altered combat semantics or measured
speedup is implied by this runner. Worker failures propagate; never reuse a
partial directory or bypass the repository's runtime lock.

## Executed development collection (2026-12-21)

See the [native receipt](adaptive-imitation-native-20261221.json).
Three isolated spawned CPU workers collected 1,296 combats in 262.03
seconds, with 72 training and 36 validation panels. Every fight
completed and the strict loader validated the final artifact. The
frozen plan excluded 3,696 earlier roster identities and reserved seeds
against prior ledgers. The training pool totals 252 panels and 3,024
completed original combat labels across five sources. This is a bounded
low-cost, itemless development scope, not a full Set 19 roster corpus.
