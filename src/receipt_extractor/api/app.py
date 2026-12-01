import os
from contextlib import asynccontextmanager

from fastapi import FastAPI
from starlette.middleware.cors import CORSMiddleware

from receipt_extractor.api.router.classification import classification_router
from receipt_extractor.api.router.generate import llm_router
from receipt_extractor.api.router.receipt_processing import process_router
from receipt_extractor.api.router.receipts import receipts_router
from receipt_extractor.db.session import create_db_engine, create_session_factory
from receipt_extractor.llm.client import LlmClient
from receipt_extractor.services.classifier import ReceiptClassifier
from receipt_extractor.services.extractor import ReceiptExtractor


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.extractor = ReceiptExtractor()
    app.state.llm_client = LlmClient()
    app.state.classifier = ReceiptClassifier(app.state.llm_client)
    database_url = os.getenv("DATABASE_URL")
    engine = create_db_engine(database_url) if database_url else None
    app.state.session_factory = create_session_factory(engine) if engine else None
    yield
    if engine is not None:
        engine.dispose()
    del app.state.session_factory
    del app.state.classifier
    del app.state.extractor
    del app.state.llm_client


app = FastAPI(title="ReceiptExtractor", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


app.include_router(process_router)
app.include_router(llm_router)
app.include_router(classification_router)
app.include_router(receipts_router)
