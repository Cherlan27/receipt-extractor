# Review: store-receipts-postgres

## Round 1

Base `main` @ 0d04850 · Head 4ae966f · 2026-11-21 · Reviewer: claude-opus-5-5

### Summary
The change implements every scenario of `receipt-storage` with tests, matches the ADR and design, and keeps the classification endpoints stateless. One minor inconsistency: the 201 body is built from unrounded in-memory amounts, so it can differ from the stored row and from the 200 replay. `trail check` reports one conflict, which is a false positive (no prompt change).

### Verification
| step | result |
|---|---|
| `make check` | ✅ 259 passed; pre-commit all passed; openspec 4/4 |
| `trail check` | ⚠️ 1 conflict at `CLAUDE.md:108` (prompt-tuning learning); false positive: the line only documents `classify_text()` delegating to `classify_text_with_raw()`, the prompt is unchanged |
| manual check 7.2 (tasks.md) | ✅ recorded: 201 then 200, 1 receipt + 11 items, 6 categories |
| probe `ReceiptStore.add()` + `to_response()` with `price`/`total` `1.999` | 201 body shows `1.999`; column is `NUMERIC(10, 2)` |

### Findings

#### R1 · MINOR · `src/receipt_extractor/api/router/receipts.py:80`
The 201 body comes from the in-memory `Receipt` (`expire_on_commit=False`), not from the stored row. `Money` has no 2-decimal limit, so a model number like `1.999` passes validation. Postgres stores `2.00`, but the 201 body says `1.999`; the 200 replay of the same image says `2.0`. This breaks "second is HTTP 200 with the same id and content" for such amounts. Proof: probe above (201 body `"price":1.999,"total":1.999`). Rare on receipts (design risk 1), but the client sees a value that was never stored.

- Recommendation: decide — rounding vs rejecting changes behavior.
- Option A: quantize `price`/`total` to 2 decimals (`ROUND_HALF_UP`) in `ReceiptStore.add()` and test 201 == 200 body — keeps the upload working, response equals the row / silently rounds (exact value stays in `raw_model_output`).
- Option B: reject amounts with more than 2 decimals in `ReceiptItem`/`ReceiptClassification` (502) — no silent rounding / also changes `/classify_*` (spec `receipt-classification`), so a spec delta is needed.
- Decision: fix — Option A (round `price`/`total` to 2 decimals, `ROUND_HALF_UP`, in `ReceiptStore.add()`; test 201 body == 200 body)
- Status: fixed

### Nits
- N1 · `CLAUDE.md:83` — Architecture list has two items numbered `6.` (Database, Main Entry Point).
  - Decision: fix
  - Status: fixed
- N2 · `CLAUDE.md:123` — "and `classification_router` (classification) and `receipts_router`": first "and" should be a comma.
  - Decision: fix
  - Status: fixed
