## Why

Classified receipts are returned to the client and then lost. To monitor spending per category over time, they must be stored in a database that Grafana can read later. Closes #15.

## What Changes

- New endpoint `POST /receipts`: multipart image upload, runs OCR and classification, stores the result and returns the stored receipt (`201`).
- Same image again (byte-identical, SHA-256): no second receipt, no OCR or LLM run; responds `200` with the stored receipt.
- OCR (`422`) or classification (`502`) errors store nothing. Database errors respond `503` and store nothing.
- PostgreSQL in `docker-compose.yml` (home network only), connection from `DATABASE_URL` in `.env`.
- SQLAlchemy 2.x models and Alembic migrations for `receipts`, `receipt_items` and a `categories` lookup table seeded from the `Category` enum. Money is `NUMERIC(10,2)`.
- Stored per receipt: `raw_text` and the raw model output, so receipts can be reclassified later without OCR.
- `/classify_text` and `/classify_receipt` stay stateless and keep working without a database.
- Removes the broken `services/__init__db.py` stub (`create_all` on a module that does not exist).
- ADR in `docs/adr/` for database, ORM and migrations.

## Capabilities

### New Capabilities
- `receipt-storage`: storing classified receipt uploads in PostgreSQL, duplicate detection, error behavior, and the migration-managed schema.

### Modified Capabilities
<!-- None: classification behavior is unchanged; statelessness is stated in receipt-storage. -->

## Impact

- **Code**: new `db/` package (ORM models, engine/session), `services/receipt_store.py` (repository), `api/router/receipts.py`, `api/deps.py` (session provider), `api/app.py` (engine in lifespan, router), `services/classifier.py` (also return the raw model output). Delete `services/__init__db.py`.
- **APIs**: new `POST /receipts`. Existing endpoints unchanged.
- **Dependencies**: `sqlalchemy`, `alembic`, `psycopg[binary]`.
- **Config/infra**: `DATABASE_URL`; `docker-compose.yml`; `alembic.ini` and `alembic/` migrations.
- **Tests**: mocked SQLAlchemy session and Alembic offline SQL; no Postgres in `make check`. Manual check against the docker-compose Postgres.
- **Docs**: `docs/adr/0001-…`, `CLAUDE.md` (Architecture, env var, endpoint, modules).
- **Out of scope**: editing categories, email import, auth.
