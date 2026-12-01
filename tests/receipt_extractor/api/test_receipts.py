import hashlib
import io
from datetime import date
from decimal import Decimal
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.exc import IntegrityError, OperationalError
from sqlalchemy.orm import Session

from receipt_extractor.api.app import app
from receipt_extractor.api.deps import get_session
from receipt_extractor.db.models import CategoryRow, Receipt, ReceiptItem
from receipt_extractor.models.receipt import Category, ReceiptClassification
from receipt_extractor.services.classifier import ClassificationError

IMAGE = b"fake-image-bytes"
SHA = hashlib.sha256(IMAGE).hexdigest()
CATEGORY_ROWS = [
    CategoryRow(id=i, name=c.value) for i, c in enumerate(Category, start=1)
]
CLASSIFICATION = ReceiptClassification.model_validate(
    {
        "purchased_at": "25.02.26",
        "store": "ALDI",
        "total": "2,98",
        "items": [
            {"product": "Apfel", "price": "1,99", "category": "Obst"},
            {
                "product": "Gummibärchen",
                "quantity": 2,
                "price": "0,99",
                "category": "Süßigkeiten",
            },
            {"product": "Milch", "price": "0,00", "category": "Anderes"},
        ],
    }
)
RAW_OUTPUT = "```json\n{...}\n```"
EXPECTED_BODY = {
    "id": 42,
    "purchased_at": "2026-02-25",
    "store": "ALDI",
    "total": 2.98,
    "items": [
        {"product": "Apfel", "quantity": 1, "price": 1.99, "category": "Obst"},
        {
            "product": "Gummibärchen",
            "quantity": 2,
            "price": 0.99,
            "category": "Süßigkeiten",
        },
        {"product": "Milch", "quantity": 1, "price": 0.0, "category": "Anderes"},
    ],
    "raw_text": "OCR TEXT",
}


def _upload(content: bytes = IMAGE):
    return {"image": ("receipt.png", io.BytesIO(content), "image/png")}


def _assign_id(receipt):
    receipt.id = 42


@pytest.fixture
def session(client):
    """A mocked SQLAlchemy session; no row exists yet and `add` assigns id 42."""
    mock = MagicMock(spec=Session)
    mock.scalars.return_value.first.return_value = None
    mock.scalars.return_value.all.return_value = CATEGORY_ROWS
    mock.add.side_effect = _assign_id
    client.app.dependency_overrides[get_session] = lambda: mock
    yield mock
    client.app.dependency_overrides.pop(get_session)


@pytest.fixture
def pipeline(mock_extractor, mock_classifier):
    mock_extractor.get_text.return_value = "OCR TEXT"
    mock_classifier.classify_text_with_raw.return_value = (CLASSIFICATION, RAW_OUTPUT)
    return mock_extractor, mock_classifier


def _stored_receipt() -> Receipt:
    receipt = Receipt(
        id=42,
        purchased_on=date(2026, 2, 25),
        store="ALDI",
        total=Decimal("2.98"),
        image_sha256=SHA,
        raw_text="OCR TEXT",
        raw_model_output=RAW_OUTPUT,
        source="upload",
    )
    by_name = {row.name: row for row in CATEGORY_ROWS}
    rows = [
        ("Apfel", 1, "1.99", "Obst"),
        ("Gummibärchen", 2, "0.99", "Süßigkeiten"),
        ("Milch", 1, "0.00", "Anderes"),
    ]
    receipt.items = [
        ReceiptItem(
            position=position,
            product=product,
            quantity=quantity,
            price=Decimal(price),
            category=by_name[category],
        )
        for position, (product, quantity, price, category) in enumerate(rows)
    ]
    return receipt


class TestStoreReceipt:
    def test_stores_the_receipt_and_returns_201(self, client, session, pipeline):
        response = client.post("/receipts", files=_upload())

        assert response.status_code == 201
        assert response.json() == EXPECTED_BODY
        session.commit.assert_called_once_with()
        session.rollback.assert_not_called()

    def test_commits_one_receipt_with_hash_texts_and_items(
        self, client, session, pipeline
    ):
        client.post("/receipts", files=_upload())

        session.add.assert_called_once()
        receipt = session.add.call_args.args[0]
        assert receipt.image_sha256 == SHA
        assert receipt.raw_text == "OCR TEXT"
        assert receipt.raw_model_output == RAW_OUTPUT
        assert receipt.source == "upload"
        assert [i.product for i in receipt.items] == ["Apfel", "Gummibärchen", "Milch"]

    def test_runs_ocr_on_the_uploaded_bytes_and_classifies_the_text(
        self, client, session, pipeline
    ):
        extractor, classifier = pipeline

        client.post("/receipts", files=_upload())

        extractor.get_text.assert_called_once_with(IMAGE)
        classifier.classify_text_with_raw.assert_called_once_with("OCR TEXT")

    def test_missing_metadata_is_returned_as_null(self, client, session, pipeline):
        _, classifier = pipeline
        classifier.classify_text_with_raw.return_value = (
            ReceiptClassification(items=[]),
            RAW_OUTPUT,
        )

        response = client.post("/receipts", files=_upload())

        body = response.json()
        assert response.status_code == 201
        assert (body["purchased_at"], body["store"], body["total"]) == (
            None,
            None,
            None,
        )
        receipt = session.add.call_args.args[0]
        assert (receipt.purchased_on, receipt.store, receipt.total) == (
            None,
            None,
            None,
        )

    def test_exact_decimals_reach_the_session(self, client, session, pipeline):
        _, classifier = pipeline
        classification = ReceiptClassification.model_validate(
            {
                "total": 0.3,
                "items": [
                    {"product": "A", "price": 0.1, "category": "Obst"},
                    {"product": "B", "price": 0.2, "category": "Obst"},
                ],
            }
        )
        classifier.classify_text_with_raw.return_value = (classification, RAW_OUTPUT)

        client.post("/receipts", files=_upload())

        receipt = session.add.call_args.args[0]
        assert [i.price for i in receipt.items] == [Decimal("0.1"), Decimal("0.2")]
        assert receipt.total == Decimal("0.3")


class TestRoundedAmounts:
    def test_created_body_shows_the_stored_amounts_and_matches_the_replay(
        self, client, session, pipeline
    ):
        _, classifier = pipeline
        classification = ReceiptClassification.model_validate(
            {
                "total": 1.999,
                "items": [{"product": "A", "price": 1.999, "category": "Obst"}],
            }
        )
        classifier.classify_text_with_raw.return_value = (classification, RAW_OUTPUT)

        first = client.post("/receipts", files=_upload())
        # The database returns what was stored: the receipt that was added.
        session.scalars.return_value.first.return_value = session.add.call_args.args[0]
        second = client.post("/receipts", files=_upload())

        assert (first.status_code, second.status_code) == (201, 200)
        assert first.json()["total"] == 2.0
        assert first.json()["items"][0]["price"] == 2.0
        assert second.json() == first.json()


class TestDuplicateUpload:
    def test_second_upload_returns_200_without_ocr_llm_or_write(
        self, client, session, pipeline
    ):
        extractor, classifier = pipeline

        first = client.post("/receipts", files=_upload())
        session.scalars.return_value.first.return_value = _stored_receipt()
        session.add.reset_mock()
        session.commit.reset_mock()
        second = client.post("/receipts", files=_upload())

        assert (first.status_code, second.status_code) == (201, 200)
        assert second.json() == first.json()
        session.add.assert_not_called()
        session.commit.assert_not_called()
        extractor.get_text.assert_called_once()
        classifier.classify_text_with_raw.assert_called_once()

    def test_duplicate_skips_ocr_and_returns_the_stored_receipt(
        self, client, session, pipeline
    ):
        extractor, _ = pipeline
        session.scalars.return_value.first.return_value = _stored_receipt()

        response = client.post("/receipts", files=_upload())

        assert response.status_code == 200
        assert response.json() == EXPECTED_BODY
        extractor.get_text.assert_not_called()

    def test_concurrent_duplicate_rolls_back_and_returns_the_other_receipt(
        self, client, session, pipeline
    ):
        session.scalars.return_value.first.side_effect = [None, _stored_receipt()]
        session.commit.side_effect = IntegrityError("INSERT", {}, Exception("unique"))

        response = client.post("/receipts", files=_upload())

        assert response.status_code == 200
        assert response.json() == EXPECTED_BODY
        session.rollback.assert_called_once_with()


class TestFailedProcessingStoresNothing:
    def test_unreadable_image_is_422(self, client, session, pipeline):
        extractor, classifier = pipeline
        extractor.get_text.return_value = "   "

        response = client.post("/receipts", files=_upload())

        assert response.status_code == 422
        assert response.json() == {
            "detail": "No text could be extracted from the image"
        }
        classifier.classify_text_with_raw.assert_not_called()
        session.add.assert_not_called()
        session.commit.assert_not_called()

    def test_invalid_model_output_is_502(self, client, session, pipeline):
        _, classifier = pipeline
        classifier.classify_text_with_raw.side_effect = ClassificationError("bad", "x")

        response = client.post("/receipts", files=_upload())

        assert response.status_code == 502
        assert response.json() == {
            "detail": "Classification model returned invalid output"
        }
        session.add.assert_not_called()
        session.commit.assert_not_called()


class TestDatabaseErrors:
    def test_not_configured_is_503_and_skips_ocr_and_llm(
        self, client, mock_extractor, mock_classifier
    ):
        response = client.post("/receipts", files=_upload())

        assert response.status_code == 503
        assert "database" in response.json()["detail"].lower()
        mock_extractor.get_text.assert_not_called()
        mock_classifier.classify_text_with_raw.assert_not_called()

    def test_unreachable_on_lookup_is_503_and_rolled_back(
        self, client, session, pipeline
    ):
        extractor, _ = pipeline
        session.scalars.side_effect = OperationalError("SELECT", {}, Exception("down"))

        response = client.post("/receipts", files=_upload())

        assert response.status_code == 503
        assert "database" in response.json()["detail"].lower()
        session.rollback.assert_called_once_with()
        extractor.get_text.assert_not_called()

    def test_unreachable_on_commit_is_503_and_rolled_back(
        self, client, session, pipeline
    ):
        session.commit.side_effect = OperationalError("INSERT", {}, Exception("down"))

        response = client.post("/receipts", files=_upload())

        assert response.status_code == 503
        assert "database" in response.json()["detail"].lower()
        session.rollback.assert_called_once_with()

    def test_rejected_write_without_a_stored_duplicate_is_503(
        self, client, session, pipeline
    ):
        session.commit.side_effect = IntegrityError("INSERT", {}, Exception("check"))

        response = client.post("/receipts", files=_upload())

        assert response.status_code == 503
        session.rollback.assert_called()


@pytest.fixture
def configured_client(monkeypatch):
    """TestClient whose lifespan sees DATABASE_URL; engine and factory are mocks."""
    monkeypatch.setenv("DATABASE_URL", "postgresql+psycopg://u:p@db/receipts")
    with (
        patch("receipt_extractor.api.app.ReceiptExtractor"),
        patch("receipt_extractor.api.app.LlmClient"),
        patch("receipt_extractor.api.app.ReceiptClassifier"),
        patch("receipt_extractor.api.app.create_db_engine") as create_engine,
        patch("receipt_extractor.api.app.create_session_factory") as create_factory,
    ):
        with TestClient(app) as test_client:
            yield test_client, create_engine, create_factory


class TestSessionLifecycle:
    def test_engine_is_created_once_from_database_url(self, configured_client):
        _, create_engine, create_factory = configured_client

        create_engine.assert_called_once_with("postgresql+psycopg://u:p@db/receipts")
        create_factory.assert_called_once_with(create_engine.return_value)

    def test_engine_is_disposed_on_shutdown(self, monkeypatch):
        monkeypatch.setenv("DATABASE_URL", "postgresql+psycopg://u:p@db/receipts")
        with (
            patch("receipt_extractor.api.app.ReceiptExtractor"),
            patch("receipt_extractor.api.app.LlmClient"),
            patch("receipt_extractor.api.app.ReceiptClassifier"),
            patch("receipt_extractor.api.app.create_db_engine") as create_engine,
            patch("receipt_extractor.api.app.create_session_factory"),
        ):
            with TestClient(app):
                create_engine.return_value.dispose.assert_not_called()

        create_engine.return_value.dispose.assert_called_once_with()

    def test_no_engine_without_database_url(self, client):
        assert client.app.state.session_factory is None

    def test_classification_endpoints_open_no_session(self, configured_client):
        test_client, _, create_factory = configured_client
        state = test_client.app.state
        state.extractor.get_text.return_value = "OCR TEXT"
        state.classifier.classify_text.return_value = CLASSIFICATION

        text = test_client.post("/classify_text", json={"text": "Apfel 1,99"})
        image = test_client.post("/classify_receipt", files=_upload())

        assert (text.status_code, image.status_code) == (200, 200)
        create_factory.return_value.assert_not_called()

    def test_receipts_opens_one_session_and_closes_it(self, configured_client):
        test_client, _, create_factory = configured_client
        state = test_client.app.state
        state.extractor.get_text.return_value = "OCR TEXT"
        state.classifier.classify_text_with_raw.return_value = (
            CLASSIFICATION,
            RAW_OUTPUT,
        )
        session = create_factory.return_value.return_value
        session.scalars.return_value.first.return_value = None
        session.scalars.return_value.all.return_value = CATEGORY_ROWS
        session.add.side_effect = _assign_id

        response = test_client.post("/receipts", files=_upload())

        assert response.status_code == 201
        create_factory.return_value.assert_called_once_with()
        session.close.assert_called_once_with()
