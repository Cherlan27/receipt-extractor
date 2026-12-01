# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Receipt Extractor is a FastAPI-based service that extracts text from receipt images using the GLM-OCR model from HuggingFace, classifies the purchased products into categories with a local LLM, and additionally exposes a generic local LLM chat-completion endpoint. It uses PyTorch and transformer models to perform OCR on receipt images and to run a separate causal-LM (default `Qwen/Qwen3.5-9B`) for classification and general text generation.

## Setup and Dependencies

### Package Manager
This project uses **Poetry** for dependency management (`poetry@2.3.2` or later). The project requires **Python 3.12+** (up to <3.15).

### Installation
```bash
# Install dependencies
poetry install

# Activate virtual environment
poetry shell
```

### Key Dependencies
- **FastAPI & Uvicorn**: REST API framework and server (fastapi@0.135, uvicorn@0.42)
- **PyTorch + CUDA**: Deep learning framework with GPU support (torch@2.10, torchvision@0.25, torchaudio@2.10)
  - PyTorch wheels are sourced from `https://download.pytorch.org/whl/cu128` (CUDA 12.8 GPU support)
- **Transformers**: HuggingFace model loading and inference (from main branch)
- **Pillow**: Image processing (pillow@12.1)
- **Accelerate**: GPU acceleration (accelerate@1.12)
- **load-dotenv**: Loads `.env` into the environment (used by `LlmClient` to read `LLM_MODEL_PATH`)
- **SQLAlchemy 2.x, Alembic, psycopg 3** (`psycopg[binary]`): PostgreSQL persistence (sync engine/session), schema migrations and driver for `POST /receipts`
- **LangChain** (`langchain`, used via `langchain_core`): classification prompt (`ChatPromptTemplate`) and output parsing (`PydanticOutputParser`) only — the model itself is still loaded through `transformers`

### Development Dependencies
- **Pre-commit**: Code quality hooks (ruff check/format, isort, trailing-whitespace, merge-conflict detection)
- **IPykernel**: Jupyter notebook kernel

## Commands

### Running the Application
```bash
# Start the FastAPI server (runs on http://0.0.0.0:8080)
poetry run python -m src.receipt_extractor.main

# From within the src/receipt_extractor directory:
cd src/receipt_extractor && python main.py
```

### Database
```bash
# Start PostgreSQL (credentials from .env, see .env.example)
docker compose up -d db

# Create or update the schema (reads DATABASE_URL)
poetry run alembic upgrade head
```

### Code Quality

```bash
# Run pre-commit hooks (ruff check/format, isort, trailing-whitespace, etc.)
pre-commit run --all-files

# Run ruff linter/formatter
poetry run ruff check --fix src/
poetry run ruff format src/

# Run isort for import sorting
poetry run isort src/
```

### Testing
Currently, there are minimal tests in the `tests/` directory. No test runner is configured. Consider adding pytest for automated testing of the `ReceiptExtractor`/`LlmClient` classes and API endpoints.

## Architecture

### High-Level Flow
1. **API Layer** (`src/receipt_extractor/api/`): FastAPI application with CORS middleware
2. **Dependency Injection** (`src/receipt_extractor/api/deps.py`): FastAPI `Depends` providers that pull shared singletons (`ReceiptExtractor`, `LlmClient`, `ReceiptClassifier`) off `request.app.state`; `get_session` opens one SQLAlchemy `Session` per request from `app.state.session_factory` and closes it afterwards (`503` when no database is configured)
3. **Routing** (`src/receipt_extractor/api/router/`): one router module per feature area, each declaring its own `APIRouter` and included in `app.py`
4. **Services / LLM clients** (`src/receipt_extractor/services/`, `src/receipt_extractor/llm/`): model-loading and inference logic, kept independent of FastAPI
5. **Models** (`src/receipt_extractor/models/`): Pydantic request/response schemas shared between routers and clients
6. **Database** (`src/receipt_extractor/db/`): SQLAlchemy ORM models and engine/session factories, independent of FastAPI; the schema is managed only by Alembic (`alembic/`, `alembic.ini`), never by `create_all`
7. **Main Entry Point** (`src/receipt_extractor/main.py`): Starts Uvicorn server with the FastAPI app

### Key Components

#### ReceiptExtractor (`src/receipt_extractor/services/extractor.py`)
- **Purpose**: Loads and manages the GLM-OCR model, performs text extraction from images
- **Model**: `zai-org/GLM-OCR` (image-to-text model from HuggingFace), loaded with `device_map="auto"`
- **Key Methods**:
  - `__init__()`: Loads the model and processor on initialization
  - `get_text(image: bytes) -> str`: Takes raw image bytes, builds a chat-template prompt (`{"type": "image", ...}` + OCR instruction), generates up to 8192 tokens, and returns the decoded text with special tokens removed (GLM-OCR ends its answer with the end-of-turn token `<|user|>`, which must not leak into the OCR text). `skip_special_tokens=True` is not enough on its own: `<|begin_of_box|>`/`<|end_of_box|>` are listed as special but still decoded, so `strip_special_tokens()` removes every token in `tokenizer.all_special_tokens` afterwards
    - Returns `""` on `UnidentifiedImageError`/unexpected errors instead of raising; the image is fully loaded (`img.load()`) inside the `try`, so truncated/corrupt files are rejected up front

#### LlmClient (`src/receipt_extractor/llm/client.py`)
- **Purpose**: Task-agnostic wrapper around a local causal-LM, independent of the OCR pipeline. It knows nothing about receipts or prompts.
- **Model path**: `LLM_MODEL_PATH` env var (local path or HuggingFace id, loaded via `load_dotenv()`), defaulting to `Qwen/Qwen3.5-9B`; loaded with `torch_dtype=torch.float16` and `device_map="auto"` (inputs are moved to `model.device`)
- **Key Methods**:
  - `chat(messages: list[dict], max_new_tokens: int, do_sample: bool = False) -> str`: Applies the tokenizer's chat template (`enable_thinking=False`), generates greedily by default (deterministic), and returns only the newly generated text
  - `generate(req: PromptData) -> dict`: Thin wrapper over `chat()` for `/llm/generate`; passes exactly the client's messages (no injected system prompt) and returns `{"response": <decoded text>}`

#### ReceiptClassifier (`src/receipt_extractor/services/classifier.py`)
- **Purpose**: Classifies receipt text into categorized line items; owns the prompt and the output parser. Independent of FastAPI.
- **Prompt**: `CLASSIFY_PROMPT` in `src/receipt_extractor/llm/prompts/classify_prompt.py` — a LangChain `ChatPromptTemplate` (German system prompt + `{receipt_text}`); the `{{ }}` in the JSON example are template escapes, and `{format_instructions}` is filled from the parser's schema
- **Key Methods**:
  - `classify_text_with_raw(text: str) -> tuple[ReceiptClassification, str]`: Same as `classify_text()` but also returns the unmodified model output (stored by `POST /receipts`)
  - `classify_text(text: str) -> ReceiptClassification`: Delegates to `classify_text_with_raw()`. Renders the prompt, calls `LlmClient.chat()` (`CLASSIFY_MAX_NEW_TOKENS = 4096`), and parses the output (Markdown code fences are tolerated). Logs a warning (no response field) when `total` is set and differs from the sum of the item prices. Raises `ClassificationError` (carrying the raw model output) if the output is not valid

#### Database (`src/receipt_extractor/db/`, `services/receipt_store.py`)
- `db/models.py`: ORM `Receipt` (`receipts`: `purchased_on DATE`, `purchased_time TIME` (both nullable), `store`, `total`, unique `image_sha256`, `raw_text`, `raw_model_output`, `source` = `upload`/`email`), `ReceiptItem` (`receipt_items`: `position`, `product`, `quantity`, `price`, `category_id`) and `CategoryRow` (`categories`: `name` unique, `parent_id` unused so far). Money is `NUMERIC(10, 2)`
- `db/session.py`: `create_db_engine(url)` and `create_session_factory(engine)`. The engine connects lazily
- `alembic/versions/0001_*`: creates the three tables and seeds `categories` with the six `Category` values. New categories are a data migration
- `ReceiptStore` (`services/receipt_store.py`): `find_by_sha256()` and `add()` (items in receipt order, category rows looked up by name; an unknown name raises `UnknownCategoryError`). It never commits; the router owns the transaction. `add()` rounds `total` and item prices to 2 decimals (half up), so the `201` body equals the stored row and the `200` replay; `raw_model_output` stays unmodified. `to_response()` rebuilds the response, with `purchased_at` as a `date` unless a time is stored

#### Pydantic Schemas
- `models/llm_message.py`: `ChatMessage` (`{role, content}`), `PromptData` (`{messages: list[ChatMessage], max_new_tokens: int = 8192}`, body of `/llm/generate`); `Word`, `TopicRequest` are not wired up to any endpoint
- `models/receipt.py`: `Category` (`Süßigkeiten`, `Obst`, `Gemüse`, `Fleisch`, `Brot`, `Anderes`), `ReceiptItem` (`product` is trimmed and non-blank, `quantity` positive integer, default `1` (`null`/missing → `1`; `0`, negatives, fractions, booleans rejected), `price` the **line total** (quantity × unit price) as an exact `Decimal` that is serialized as a JSON number, `category`; `parse_price` returns a `Decimal` and accepts `1,99`, `1.99`, `1.234,56`, `1,234.56` with optional surrounding whitespace/`€`/`$`/`£`/`EUR` and rejects anything ambiguous such as `2 x 1,99` or `1e3`, NaN/inf and booleans, which ends up as a 502; categories match case-insensitively, anything unknown falls back to `Anderes`), `ReceiptClassification` (`{purchased_at, store, total, items: [...]}`; the three metadata keys are always present and `null` when missing, `null` or blank in the model output; `purchased_at` is a `date`, or a naive `datetime` when a time is printed, parsed from ISO `YYYY-MM-DD[T| ]HH:MM[:SS]` or German `DD.MM.YY[YY][ HH:MM[:SS]]`; `store` is trimmed text; `total` follows the `price` rules; unparseable values end up as a 502), `ReceiptClassificationResponse` (adds `raw_text`), `StoredReceiptResponse` (adds `id`), `ClassifyTextRequest` (`{text}`, must be non-blank)

#### FastAPI App (`src/receipt_extractor/api/app.py`)
- **Lifespan Management**: `ReceiptExtractor` and `LlmClient` are each instantiated once on startup (loading their models) and shared across requests via `app.state.extractor` / `app.state.llm_client`; `ReceiptClassifier` is built on top of the shared `LlmClient` (`app.state.classifier`). When `DATABASE_URL` is set, one engine and session factory are created (`app.state.session_factory`, `None` otherwise). All are torn down on shutdown (the engine is disposed)
- **CORS**: Allows all origins, credentials, methods, and headers
- **Routers**: Includes `process_router` (OCR), `llm_router` (LLM generation), `classification_router` (classification) and `receipts_router` (storage)

#### Routers (`src/receipt_extractor/api/router/`)
- `receipt_processing.py` — `process_router`: **POST /extract_text** accepts a multipart image upload, reads the bytes, and delegates to `ReceiptExtractor.get_text()` via `Depends(get_extractor)`
- `generate.py` — `llm_router` (prefix `/llm`): **POST /llm/generate** accepts a `PromptData` body and delegates to `LlmClient.generate()` via `Depends(get_llm_client)`
- `classification.py` — `classification_router`:
  - **POST /classify_text** accepts `{"text": ...}` and returns `{"purchased_at", "store", "total", "items": [{product, quantity, price, category}, ...]}` (no OCR involved — useful for iterating on the prompt with saved OCR text)
  - **POST /classify_receipt** accepts a multipart image upload, runs OCR, then the same classification, and returns `{"purchased_at", "store", "total", "items": [...], "raw_text": ...}`
  - Errors: `422` if the text is blank or OCR yields no text (the LLM is not called); `502` if the model output cannot be parsed (the raw output is logged, not returned)

- `receipts.py` — `receipts_router`: **POST /receipts** accepts a multipart image upload, hashes the bytes (SHA-256) and looks the hash up first. A known image returns `200` with the stored receipt (no OCR/LLM, no write). Otherwise it runs OCR and `classify_text_with_raw()`, stores the receipt with its items in one transaction and returns `201` with `{"id", "purchased_at", "store", "total", "items": [...], "raw_text"}`
  - Errors: `422`/`502` as for `/classify_receipt` (nothing is stored); `503` if `DATABASE_URL` is unset (checked before OCR) or the database is unreachable or rejects the write (rolled back). A unique violation at commit (concurrent upload of the same image) is rolled back and answered with `200` and the other receipt
  - `/classify_text` and `/classify_receipt` stay stateless and work without a database

#### Logging (`src/receipt_extractor/logging_config.py`)
- Simple INFO-level logging with timestamp, level, logger name, and message

### Data Flow

OCR pipeline:
```
Client Request (image file)
        ↓
    process_router (POST /extract_text)
        ↓
    ReceiptExtractor.get_text()
        ↓
    GLM-OCR Model (HuggingFace)
        ↓
    Extracted Text (string) → API Response
```

Storage pipeline:
```
Client Request (image file)
        ↓
    receipts_router (POST /receipts)  ── SHA-256 known? ──→ 200 + stored receipt
        ↓ no
    ReceiptExtractor.get_text() → ReceiptClassifier.classify_text_with_raw()
        ↓
    ReceiptStore.add() + session.commit()  (PostgreSQL)
        ↓
    {"id", "purchased_at", "store", "total", "items": [...], "raw_text"} (201) → API Response
```

Classification pipeline:
```
Client Request (image file)                     Client Request ({"text": ...})
        ↓                                                  ↓
    classification_router                        classification_router
    (POST /classify_receipt)                     (POST /classify_text)
        ↓                                                  ↓
    ReceiptExtractor.get_text()  ── raw_text ──┐           │
                                               ↓           ↓
                                      ReceiptClassifier.classify_text()
                                               ↓
                                      LlmClient.chat() + PydanticOutputParser
                                               ↓
                              {"purchased_at", "store", "total", "items": [...]} (+ "raw_text" for images) → API Response
```

LLM generation pipeline:
```
Client Request (PromptData: messages + max_new_tokens)
        ↓
    llm_router (POST /llm/generate)
        ↓
    LlmClient.generate()
        ↓
    Local causal-LM (path from LLM_MODEL_PATH)
        ↓
    {"response": <generated text>} → API Response
```

### Configuration
- Environment variables are defined in `.env` and loaded via `load_dotenv()`:
  - `USERNAME`, `PASSWORD`, `DOWNLOAD_FOALDER` — for the IMAP/email-download integration (see `notebooks/read_mails.ipynb`); not yet wired into the API
  - `DATABASE_URL` — SQLAlchemy URL of the PostgreSQL database (`postgresql+psycopg://user:password@host:port/db`), used by the API and Alembic. Optional for the API: without it only `POST /receipts` answers `503`. `POSTGRES_USER`, `POSTGRES_PASSWORD`, `POSTGRES_DB` (and optional `POSTGRES_PORT`, `POSTGRES_BIND`) configure the container in `docker-compose.yml`. See `.env.example`
  - `LLM_MODEL_PATH` — filesystem path or HuggingFace id of the local causal-LM used by `LlmClient` (default `Qwen/Qwen3.5-9B`). The classification prompt is tuned for Qwen; pointing this at another model (e.g. OpenChat) may degrade output quality
- Debug configuration available in `.vscode/launch.json` for debugpy

### Work in progress / stub modules
These exist on disk but are currently empty or reference modules that don't exist yet — don't assume they're functional without checking first:
- `src/receipt_extractor/config.py` — empty
- `src/receipt_extractor/utils/` — empty directory

## Notes for Development

### GPU Support
The project is configured for CUDA 12.8. Verify GPU availability with the `ReceiptExtractor.get_gpu_state()` static method (currently prints to stdout). Update PyTorch wheel source in `pyproject.toml` if using different CUDA version. `LlmClient` loads with `device_map="auto"`, which spreads layers across available GPUs and offloads to CPU when VRAM runs out. The 9B LLM alone needs about 18 GB in fp16 (9B parameters × 2 bytes), plus GLM-OCR on top; both run together on an RTX 5090 (32 GB). On smaller GPUs expect CPU offload and much slower inference.

### Model Loading
Both the GLM-OCR model and the local LLM are loaded once at FastAPI startup (in `lifespan`), so the first request after boot doesn't pay the load cost — but server startup itself will be slow and requires the model weights to be available (HuggingFace cache for GLM-OCR, local path at `LLM_MODEL_PATH` for the LLM).

### Notebooks
- `src/receipt_extractor/notebooks/image_to_text.ipynb` — experimental testing of the OCR pipeline
- `src/receipt_extractor/notebooks/read_mails.ipynb` — experimental IMAP email reading (related to the `USERNAME`/`PASSWORD`/`DOWNLOAD_FOALDER` env vars)

### Testing Data
Sample receipt images are in `data/` directory (aldi_quittung.jpeg, test.jpg, etc.) for manual testing of the extraction service.

## Workflow

Full workflow: `CONTRIBUTING.md`. Project contract: `.claude/workflow.yaml`. Rules agents need most:

- One issue = one OpenSpec change = one worktree and branch (`issue-<number>-<short-name>`) = one PR with `Closes #<issue>`. Never develop in the main checkout. Exception: the Trivial track (docs/config, at most 2 files) has no OpenSpec change.
- Each phase is its own agent session with the model from `.claude/workflow.yaml`. A coordinator (`/agent-workflow:orchestrate-issue`) picks a track (Full, Small, Trivial; see `CONTRIBUTING.md`) and stops for a human after propose, after review, and before merge/deploy. Do only your phase.
- When the cloud models (claude/codex) are at their token limit, run the same flow on the local model: `/agent-workflow:orchestrate-issue <issue> --local`. Every phase (including the review) uses `local.model`; the review round is marked in `review.md` as a local-model review and you decide each finding at Gate 2. See `CONTRIBUTING.md`.
- A phase is done when the `check` command passes (twice in a row after apply and fixes). Tick a task only after its test or command passed in your session. Tests must be deterministic (no equality of two clock reads).
- Never delete, skip, or loosen a test, or weaken the check, to make it pass. If you are blocked or a test looks wrong, stop and report it; do not work around it.
- Review (`/agent-workflow:review-change`) writes findings to `openspec/changes/<change>/review.md` and changes no code; fixes implement only findings with `Decision: fix`.
- Run `/opsx:archive` on the branch before merging.
- A fresh worktree needs the `setup` command from `.claude/workflow.yaml` (here: `poetry install && trail build`).
- Port 8080 and the GPU are shared — only one worktree at a time may run the server or real-model checks.
- Never edit generated OpenSpec skills/commands in `.claude/` or `.opencode/`; put project rules in `openspec/config.yaml`.
- Style: simple technical English, short sentences, no filler. Reports at most 5 lines.
- After a shipped issue, `/agent-workflow:adjust-workflow <issue>` records workflow changes in `docs/workflow-retros.md`.
