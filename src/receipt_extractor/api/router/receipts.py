import hashlib

from fastapi import APIRouter, Depends, HTTPException, Response, UploadFile
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session

from receipt_extractor.api.deps import (
    DATABASE_UNAVAILABLE,
    get_classifier,
    get_extractor,
    get_session,
)
from receipt_extractor.models.receipt import StoredReceiptResponse
from receipt_extractor.services.classifier import ClassificationError, ReceiptClassifier
from receipt_extractor.services.extractor import ReceiptExtractor
from receipt_extractor.services.receipt_store import ReceiptStore, to_response

receipts_router = APIRouter()


def _database_unavailable(session: Session) -> HTTPException:
    session.rollback()
    return HTTPException(status_code=503, detail=DATABASE_UNAVAILABLE)


@receipts_router.post("/receipts", status_code=201)
async def store_receipt(
    image: UploadFile,
    response: Response,
    session: Session = Depends(get_session),
    extractor: ReceiptExtractor = Depends(get_extractor),
    classifier: ReceiptClassifier = Depends(get_classifier),
) -> StoredReceiptResponse:
    data = await image.read()
    image_sha256 = hashlib.sha256(data).hexdigest()
    store = ReceiptStore(session)

    try:
        existing = store.find_by_sha256(image_sha256)
    except SQLAlchemyError:
        raise _database_unavailable(session)
    if existing is not None:
        response.status_code = 200
        return to_response(existing)

    text = extractor.get_text(data)
    if not text.strip():
        raise HTTPException(
            status_code=422, detail="No text could be extracted from the image"
        )
    try:
        classification, raw_output = classifier.classify_text_with_raw(text)
    except ClassificationError:
        raise HTTPException(
            status_code=502, detail="Classification model returned invalid output"
        )

    try:
        receipt = store.add(
            image_sha256=image_sha256,
            raw_text=text,
            raw_model_output=raw_output,
            classification=classification,
        )
        session.commit()
    except IntegrityError:
        # Another request may have stored the same image in the meantime.
        session.rollback()
        try:
            existing = store.find_by_sha256(image_sha256)
        except SQLAlchemyError:
            raise _database_unavailable(session)
        if existing is None:
            raise _database_unavailable(session)
        response.status_code = 200
        return to_response(existing)
    except SQLAlchemyError:
        raise _database_unavailable(session)

    return to_response(receipt)
