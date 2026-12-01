Every implementation task: failing test first, then the minimal code, then refactor. Scenario names refer to `specs/receipt-storage/spec.md`. All tests use a mocked SQLAlchemy session or Alembic offline mode; no Postgres in `make check`.

## 1. ADR and dependencies

- [x] 1.1 Write `docs/adr/0001-postgres-sqlalchemy-alembic.md` (Status: Accepted, Context, Decision, Consequences) from design.md decisions 1, 3, 5, 6. Status is Accepted before group 2 starts.
- [x] 1.2 Add `sqlalchemy` (2.x), `alembic`, `psycopg[binary]` to `pyproject.toml` via `poetry add`; `make check` still passes.

## 2. Schema and migrations

- [x] 2.1 ORM models in `src/receipt_extractor/db/models.py` (`receipts`, `receipt_items`, `categories`; money `Numeric(10, 2)`; `image_sha256` unique; `purchased_on`/`purchased_time`; `source` limited to `upload`/`email`) and `db/session.py` (engine/sessionmaker from a URL). Test: column types and constraints on the table metadata.
- [x] 2.2 Alembic setup (`alembic.ini`, `alembic/env.py` reading `DATABASE_URL`, offline mode supported) and the first migration. "Categories are seeded from the Category set": test renders `alembic upgrade head --sql` and checks the six seed rows, the unique SHA-256 constraint and `NUMERIC(10, 2)` (money part of "Money is stored exactly").
- [x] 2.3 Delete `src/receipt_extractor/services/__init__db.py`; add `docker-compose.yml` (Postgres service, named volume, credentials from `.env`) and `DATABASE_URL` to a committed `.env.example`.

## 3. Classifier raw output

- [x] 3.1 `ReceiptClassifier.classify_text_with_raw()` returns the result and the unmodified model output; `classify_text()` delegates and keeps its behavior (existing tests stay green).

## 4. Receipt store

- [x] 4.1 `services/receipt_store.py` `ReceiptStore.add()`: "Successful upload is stored" (one receipt, items in order, SHA-256, raw text, raw output, source `upload`), "Items reference the category lookup table", "Missing metadata is stored as null", value part of "Money is stored exactly" (mocked session).
- [x] 4.2 `ReceiptStore.find_by_sha256()` and the mapping back to a response: "Purchase time survives storage".

## 5. Endpoint

- [x] 5.1 Session provider in `api/deps.py` and engine in the `lifespan` (none when `DATABASE_URL` is unset): "Database not configured" (503, OCR not called) and "Classification without a database" (no session opened for `/classify_*`).
- [x] 5.2 `api/router/receipts.py` `POST /receipts`, included in `app.py`: "Successful upload is stored" (201 response body).
- [x] 5.3 "Same image uploaded twice" (200, same body, no write, OCR/LLM once).
- [x] 5.4 "Concurrent duplicate upload" (unique violation at commit → rollback, 200 with the other receipt).
- [x] 5.5 "Unreadable image is not stored" (422) and "Invalid model output is not stored" (502): no `add`, no `commit`.
- [x] 5.6 "Database unreachable" (connection error → 503, rollback).

## 6. Documentation

- [x] 6.1 `CLAUDE.md`: Architecture (`db/`, `ReceiptStore`, `receipts_router`, session dependency, data flow for `/receipts`), Configuration (`DATABASE_URL`), dependencies, commands (`docker compose up -d db`, `alembic upgrade head`); remove `services/__init__db.py` from the stub list.

## 7. Verification

- [x] 7.1 `make check` passes twice in a row.
- [x] 7.2 Manual check "Migration on an empty database" (needs Docker; the upload part needs the GPU, real models and port 8080): `docker compose up -d db`, `alembic upgrade head` on the empty database, check the three tables and six categories, start the server, upload `data/aldi_quittung.jpeg` to `/receipts` twice (201, then 200), check one `receipts` row and its `receipt_items` in `psql`. Record the result here.
  Result (2026-11-21, real models, port 8080 and GPU were free):
  - `docker compose down -v && docker compose up -d db --wait`, then `poetry run alembic upgrade head` on the empty database: `\dt` shows `receipts`, `receipt_items`, `categories` (+ `alembic_version`); `categories` has 6 rows (Süßigkeiten, Obst, Gemüse, Fleisch, Brot, Anderes).
  - `poetry run python -m src.receipt_extractor.main`, then `curl -F "image=@aldi_quittung.jpeg" http://127.0.0.1:8080/receipts` twice: first `201`, second `200` with an identical body (`purchased_at` 2026-02-25T19:33:00, store ALDI, total 21.89).
  - `psql`: one `receipts` row (id 1, `purchased_on` 2026-02-25, `purchased_time` 19:33:00, `source` upload) and 11 `receipt_items` (positions 0-10, categories joined by name).
- [x] 7.3 Stop the server and the database container; port 8080 and the GPU are free.
