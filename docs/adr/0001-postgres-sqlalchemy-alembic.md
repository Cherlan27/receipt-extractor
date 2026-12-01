# 0001. PostgreSQL, SQLAlchemy 2.x and Alembic for receipt storage

Status: Accepted

## Context

Classified receipts are returned to the client and then lost. Spending per store, date and category must be analyzed over time, and Grafana will read the data later. The routes already block on model calls. Issue #15.

## Decision

- **Database and access:** PostgreSQL, accessed with a sync SQLAlchemy 2.x `Engine`/`sessionmaker` and the psycopg 3 driver (`postgresql+psycopg://`). The engine is built in the FastAPI lifespan from `DATABASE_URL`. One `Session` per request comes from `api/deps.py`.
- **Schema:** managed only by Alembic migrations, never by `create_all` at startup.
- **Duplicates:** `POST /receipts` hashes the image bytes (SHA-256) and looks it up before OCR. A hit returns `200` with the stored receipt and no GPU work. A new receipt returns `201`. A unique violation at commit (concurrent upload) rolls back, re-reads and returns `200`.
- **Purchase time:** stored as `purchased_on DATE` and `purchased_time TIME`, both nullable. A single `TIMESTAMP` cannot tell `2026-02-25` from `2026-02-25T00:00:00`.
- **Categories:** a `categories` lookup table (`id`, `name` unique, `parent_id` nullable), seeded from the `Category` set in the first migration. Items reference it by id.
- **Money:** `NUMERIC(10, 2)`, exact decimals.

## Consequences

- New categories are a data migration, not an `ALTER TYPE`.
- Sync DB calls block the event loop, like the existing model calls. Accepted for a single-user home service.
- `NUMERIC(10, 2)` rounds amounts with more than two decimals. The exact model output stays in `receipts.raw_model_output`.
- Images that look the same but have different bytes are stored twice.
- Tests use a mocked session and Alembic offline SQL. A manual check against docker-compose Postgres covers the real database.

## Rejected

- `asyncpg` / `AsyncSession`: a second driver and test style for no gain.
- SQLite: the Grafana target is Postgres.
- `create_all`: no schema history.
- `409` for duplicates: a retry after a timeout would look like an error.
- Postgres `ENUM` or a free-text category column: new categories would need `ALTER TYPE` or break consistency.
- `TIMESTAMP` plus a `has_time` flag: two columns anyway, less readable.
