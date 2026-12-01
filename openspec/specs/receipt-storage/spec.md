# receipt-storage Specification

## Purpose

Stores classified receipt uploads in PostgreSQL, so spending per store, date and category can be analyzed later without running OCR or the language model again.

## Requirements

### Requirement: Store an uploaded receipt
The system SHALL expose `POST /receipts` accepting a multipart upload with an `image` field. It SHALL extract the text via OCR and classify it with the same behavior as `/classify_receipt`. On success it SHALL store, in one transaction, one receipt with `purchased_at`, `store`, `total`, the SHA-256 of the image bytes, the OCR text, the unmodified model output and source `upload`, plus one item row per classified item (`product`, `quantity`, `price`, category reference) in receipt order. It SHALL respond with HTTP 201 and `{"id": <receipt id>, "purchased_at": ..., "store": ..., "total": ..., "items": [...], "raw_text": "<OCR text>"}`, with the same field formats as `/classify_receipt`.

#### Scenario: Successful upload is stored
- **WHEN** a client uploads a receipt image to `/receipts` and the model returns three items
- **THEN** the system responds with HTTP 201 and the stored receipt with its `id`, and exactly one receipt with three items in receipt order is committed, holding the image SHA-256, `raw_text`, the raw model output and source `upload` (test with a mocked session)

#### Scenario: Money is stored exactly
- **WHEN** the model reports item prices `0.1` and `0.2` and `total` `0.3`
- **THEN** the stored values are the exact decimals `0.1`, `0.2` and `0.3`, and the price and total columns are `NUMERIC(10,2)` (test with a mocked session and the migration's SQL)

#### Scenario: Items reference the category lookup table
- **WHEN** a classified item has category `Obst`
- **THEN** the stored item references the `categories` row named `Obst`

#### Scenario: Missing metadata is stored as null
- **WHEN** the classification result has `purchased_at`, `store` and `total` `null`
- **THEN** the receipt is stored with these values empty and the response returns them as `null`

#### Scenario: Purchase time survives storage
- **WHEN** a receipt is stored with `purchased_at` `2026-02-25` and another with `2026-02-25T19:33:00`
- **THEN** returning each stored receipt yields `"2026-02-25"` and `"2026-02-25T19:33:00"` respectively

### Requirement: The same image is stored once
An upload whose image bytes have the same SHA-256 as a stored receipt SHALL NOT create a second receipt. The system SHALL respond with HTTP 200 and the stored receipt in the same shape as the HTTP 201 response, without running OCR or the language model.

#### Scenario: Same image uploaded twice
- **WHEN** a client uploads the same image to `/receipts` twice
- **THEN** the first response is HTTP 201, the second is HTTP 200 with the same `id` and content, nothing is written on the second upload, and OCR and the language model run only once (test with a mocked session)

#### Scenario: Concurrent duplicate upload
- **WHEN** storing a receipt fails because another request stored the same image SHA-256 in the meantime
- **THEN** the transaction is rolled back and the system responds with HTTP 200 and the receipt stored by the other request (test with a mocked session)

### Requirement: Failed processing stores nothing
When OCR yields no text or the model output is invalid, `POST /receipts` SHALL respond like `/classify_receipt` (HTTP 422 or HTTP 502, same error detail) and SHALL NOT write anything to the database.

#### Scenario: Unreadable image is not stored
- **WHEN** a client uploads a file to `/receipts` from which OCR extracts no text
- **THEN** the system responds with HTTP 422, the language model is not invoked, and nothing is added or committed

#### Scenario: Invalid model output is not stored
- **WHEN** the model output for an upload to `/receipts` cannot be parsed
- **THEN** the system responds with HTTP 502 and nothing is added or committed

### Requirement: Database errors are reported
When `DATABASE_URL` is not set or the database cannot be reached or rejects the write, `POST /receipts` SHALL respond with HTTP 503 and an error detail stating that the database is unavailable. A failed write SHALL be rolled back.

#### Scenario: Database not configured
- **WHEN** the server runs without `DATABASE_URL` and a client uploads to `/receipts`
- **THEN** the system responds with HTTP 503 and does not run OCR or the language model

#### Scenario: Database unreachable
- **WHEN** the database raises a connection error during an upload to `/receipts`
- **THEN** the system responds with HTTP 503 and the session is rolled back (test with a mocked session)

### Requirement: Classification endpoints stay stateless
`POST /classify_text` and `POST /classify_receipt` SHALL NOT read or write the database and SHALL work when `DATABASE_URL` is not set.

#### Scenario: Classification without a database
- **WHEN** the server runs without `DATABASE_URL` and a client posts to `/classify_text` or `/classify_receipt`
- **THEN** the system responds as specified in `receipt-classification` and no database session is opened

### Requirement: Schema is managed by migrations
The database schema SHALL be created and changed only by Alembic migrations, never by creating tables at application startup. The migrations SHALL create `receipts` (with a unique image SHA-256), `receipt_items` and `categories`, and SHALL seed `categories` with every value of the `Category` set.

#### Scenario: Categories are seeded from the Category set
- **WHEN** the migrations are rendered as SQL (Alembic offline mode)
- **THEN** the SQL inserts one `categories` row for each of `Süßigkeiten`, `Obst`, `Gemüse`, `Fleisch`, `Brot`, `Anderes`, and declares the image SHA-256 column unique

#### Scenario: Migration on an empty database
- **WHEN** `alembic upgrade head` runs against an empty docker-compose Postgres (manual check)
- **THEN** it succeeds, the three tables exist, `categories` has six rows, and a following upload of a sample image to `/receipts` stores one receipt with its items
