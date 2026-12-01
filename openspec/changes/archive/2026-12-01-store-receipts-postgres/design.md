## Context

See proposal.md (Why). Today nothing is persisted. `services/__init__db.py` imports a missing `services.database` and calls `create_all`. `ReceiptClassifier.classify_text()` returns only the parsed result; the raw model output is available only on `ClassificationError`. Routers are `async def` and call the models synchronously.

## Goals / Non-Goals

**Goals:** one write path (`POST /receipts`), exact money, idempotent uploads, schema under migrations, tests without Postgres.

**Non-Goals:** read/list endpoints, reclassification job, `parent_id` hierarchy logic (column only), async DB driver, connection tuning.

## Decisions

### 1. PostgreSQL + SQLAlchemy 2.x (sync) + Alembic + psycopg 3
Choice: sync `Engine`/`sessionmaker` built in the FastAPI lifespan from `DATABASE_URL` (`postgresql+psycopg://…`); one `Session` per request via `api/deps.py`. Recorded in the ADR.
Why: the routes already block on model calls; async adds a second driver and test style for no gain. psycopg 3 is the maintained driver.
Rejected: `asyncpg`/`AsyncSession`; SQLite (Grafana target is Postgres); `create_all` (no schema history).

### 2. Layout and layering
Choice: `db/models.py` (ORM `Receipt`, `ReceiptItem`, `CategoryRow`), `db/session.py` (engine/sessionmaker factory), `services/receipt_store.py` (`ReceiptStore`: `find_by_sha256`, `add`), `api/router/receipts.py` (`receipts_router`). Alembic in `alembic/` with `alembic.ini` at the repo root; `env.py` reads `DATABASE_URL`.
Why: matches the existing split; `services/` and `db/` stay free of FastAPI.

### 3. Duplicates: `200` with the stored receipt, checked before OCR
Choice: hash the bytes, look up `image_sha256` first; a hit returns `200` without OCR/LLM. A new receipt returns `201`. A unique violation at commit (concurrent upload) → rollback, re-read, `200`.
Why: upload is idempotent for the client, and a repeat costs no GPU time.
Rejected: `409` (client needs a second request to get the receipt; a retry after a timeout looks like an error).

### 4. Raw model output from the classifier
Choice: `ReceiptClassifier.classify_text_with_raw(text) -> tuple[ReceiptClassification, str]`; `classify_text()` delegates to it. Stored unmodified in `receipts.raw_model_output`.
Rejected: a `raw_output` field on `ReceiptClassification` (would leak into `/classify_*` responses).

### 5. `purchased_at` as `DATE` + `TIME`
Choice: columns `purchased_on DATE NULL` and `purchased_time TIME NULL`; the response rebuilds `date` or `datetime`.
Why: a single `TIMESTAMP` cannot tell `2026-02-25` from `2026-02-25T00:00:00`, so a duplicate response would differ from the first. Grafana can use `purchased_on + coalesce(purchased_time, '00:00')`.
Rejected: `TIMESTAMP` plus a `has_time` flag (two columns anyway, less readable).

### 6. Categories by lookup, seeded in the migration
Choice: `categories(id, name UNIQUE, parent_id NULL → categories)`; the first migration inserts the six `Category` values. `ReceiptStore.add` maps names to ids with one `SELECT`. A missing name is a server error, not a fallback.
Why: new categories (#5) are a data migration, not an `ALTER TYPE`.
Rejected: Postgres `ENUM`; free-text category column.

### 7. Tests without Postgres
Choice: router tests override the session dependency with `MagicMock(spec=Session)` and assert `add`/`commit`/`rollback`. Schema tests render `alembic upgrade head --sql` (offline mode) and check `NUMERIC(10, 2)`, the unique constraint and the seed rows. Manual check against docker-compose covers the real database.

### 8. No `DATABASE_URL` → `503` only on `/receipts`
Choice: lifespan creates no engine when unset; the session dependency raises `503`. Other endpoints never request a session.
Why: prompt iteration via `/classify_*` must work without a database.

## Risks / Trade-offs

- [Model reports an amount with more than 2 decimals; `NUMERIC(10,2)` rounds it] → rare on receipts; the exact value stays in `raw_model_output`.
- [Sync DB calls block the event loop] → same as the existing model calls; single-user home service.
- [ORM models drift from migrations] → apply writes the migration from the models (`alembic revision --autogenerate`), then reviews it by hand.
- [Hash ignores visually identical but re-encoded images] → accepted; email import (later issue) can add its own key.

## Migration Plan

New tables only. Deploy: `docker compose up -d db`, set `DATABASE_URL`, `alembic upgrade head`, start the server. Rollback: `alembic downgrade base` drops the tables; the API without `/receipts` keeps working.
