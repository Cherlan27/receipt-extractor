from collections.abc import Iterator

from fastapi import HTTPException, Request
from sqlalchemy.orm import Session

from receipt_extractor.llm.client import LlmClient
from receipt_extractor.services.classifier import ReceiptClassifier
from receipt_extractor.services.extractor import ReceiptExtractor

DATABASE_UNAVAILABLE = "Database is unavailable"


def get_llm_client(request: Request) -> LlmClient:
    return request.app.state.llm_client


def get_extractor(request: Request) -> ReceiptExtractor:
    return request.app.state.extractor


def get_classifier(request: Request) -> ReceiptClassifier:
    return request.app.state.classifier


def get_session(request: Request) -> Iterator[Session]:
    """One database session per request; 503 when no database is configured."""
    session_factory = request.app.state.session_factory
    if session_factory is None:
        raise HTTPException(status_code=503, detail=DATABASE_UNAVAILABLE)
    session = session_factory()
    try:
        yield session
    finally:
        session.close()
