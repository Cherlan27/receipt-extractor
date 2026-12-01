from datetime import date, datetime, time
from decimal import Decimal
from unittest.mock import MagicMock

import pytest
from sqlalchemy.orm import Session

from receipt_extractor.db.models import CategoryRow, Receipt, ReceiptItem
from receipt_extractor.models.receipt import Category, ReceiptClassification
from receipt_extractor.services.receipt_store import (
    ReceiptStore,
    UnknownCategoryError,
    to_response,
)

SHA = "a" * 64
CATEGORY_ROWS = [
    CategoryRow(id=i, name=c.value) for i, c in enumerate(Category, start=1)
]


def _classification(**overrides) -> ReceiptClassification:
    data = {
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
    return ReceiptClassification.model_validate({**data, **overrides})


@pytest.fixture
def session():
    mock = MagicMock(spec=Session)
    mock.scalars.return_value.all.return_value = CATEGORY_ROWS
    return mock


@pytest.fixture
def store(session):
    return ReceiptStore(session)


def _add(store, classification=None, raw_output="RAW"):
    return store.add(
        image_sha256=SHA,
        raw_text="OCR TEXT",
        raw_model_output=raw_output,
        classification=classification or _classification(),
    )


class TestAdd:
    def test_adds_one_receipt_with_items_in_order(self, store, session):
        receipt = _add(store)

        session.add.assert_called_once_with(receipt)
        assert [(i.position, i.product, i.quantity) for i in receipt.items] == [
            (0, "Apfel", 1),
            (1, "Gummibärchen", 2),
            (2, "Milch", 1),
        ]

    def test_stores_hash_texts_and_source(self, store):
        receipt = _add(store, raw_output='```json\n{"items": []}\n```')

        assert receipt.image_sha256 == SHA
        assert receipt.raw_text == "OCR TEXT"
        assert receipt.raw_model_output == '```json\n{"items": []}\n```'
        assert receipt.source == "upload"

    def test_stores_metadata(self, store):
        receipt = _add(store)

        assert receipt.purchased_on == date(2026, 2, 25)
        assert receipt.purchased_time is None
        assert receipt.store == "ALDI"
        assert receipt.total == Decimal("2.98")

    def test_does_not_commit(self, store, session):
        _add(store)

        session.commit.assert_not_called()
        session.rollback.assert_not_called()

    def test_items_reference_the_category_rows(self, store):
        receipt = _add(store)

        by_name = {row.name: row for row in CATEGORY_ROWS}
        assert [i.category for i in receipt.items] == [
            by_name["Obst"],
            by_name["Süßigkeiten"],
            by_name["Anderes"],
        ]

    def test_looks_up_categories_with_one_select(self, store, session):
        _add(store)

        session.scalars.assert_called_once()

    def test_unknown_category_row_is_an_error_not_a_fallback(self, store, session):
        session.scalars.return_value.all.return_value = [
            row for row in CATEGORY_ROWS if row.name != "Obst"
        ]

        with pytest.raises(UnknownCategoryError):
            _add(store)

        session.add.assert_not_called()

    def test_missing_metadata_is_stored_as_null(self, store):
        receipt = _add(
            store, _classification(purchased_at=None, store=None, total=None)
        )

        assert receipt.purchased_on is None
        assert receipt.purchased_time is None
        assert receipt.store is None
        assert receipt.total is None

    def test_purchase_time_is_split_into_date_and_time(self, store):
        receipt = _add(store, _classification(purchased_at="2026-02-25T19:33:00"))

        assert receipt.purchased_on == date(2026, 2, 25)
        assert receipt.purchased_time == time(19, 33)

    def test_money_is_stored_as_exact_decimals(self, store):
        classification = _classification(
            total=0.3,
            items=[
                {"product": "A", "price": 0.1, "category": "Obst"},
                {"product": "B", "price": 0.2, "category": "Obst"},
            ],
        )

        receipt = _add(store, classification)

        assert [i.price for i in receipt.items] == [Decimal("0.1"), Decimal("0.2")]
        assert receipt.total == Decimal("0.3")

    def test_amounts_are_rounded_to_two_decimals(self, store):
        classification = _classification(
            total=1.999,
            items=[
                {"product": "A", "price": 1.999, "category": "Obst"},
                {"product": "B", "price": 1.005, "category": "Obst"},
                {"product": "C", "price": 1.004, "category": "Obst"},
            ],
        )

        receipt = _add(store, classification)

        assert [str(i.price) for i in receipt.items] == ["2.00", "1.01", "1.00"]
        assert str(receipt.total) == "2.00"

    def test_rounding_leaves_the_raw_model_output_unmodified(self, store):
        receipt = _add(
            store, _classification(total=1.999), raw_output='{"total": 1.999}'
        )

        assert receipt.raw_model_output == '{"total": 1.999}'


class TestFindBySha256:
    def test_returns_the_stored_receipt(self, store, session):
        stored = Receipt(id=3)
        session.scalars.return_value.first.return_value = stored

        assert store.find_by_sha256(SHA) is stored

    def test_returns_none_when_unknown(self, store, session):
        session.scalars.return_value.first.return_value = None

        assert store.find_by_sha256(SHA) is None


def _stored(purchased_on, purchased_time) -> Receipt:
    receipt = Receipt(
        id=7,
        purchased_on=purchased_on,
        purchased_time=purchased_time,
        store="ALDI",
        total=Decimal("1.99"),
        image_sha256=SHA,
        raw_text="OCR TEXT",
        raw_model_output="RAW",
        source="upload",
    )
    receipt.items = [
        ReceiptItem(
            position=0,
            product="Apfel",
            quantity=1,
            price=Decimal("1.99"),
            category=CategoryRow(id=2, name="Obst"),
        )
    ]
    return receipt


class TestToResponse:
    def test_date_only_purchase_stays_a_date(self):
        response = to_response(_stored(date(2026, 2, 25), None))

        assert response.model_dump(mode="json")["purchased_at"] == "2026-02-25"

    def test_purchase_time_survives_storage(self):
        response = to_response(_stored(date(2026, 2, 25), time(19, 33)))

        assert response.purchased_at == datetime(2026, 2, 25, 19, 33)
        assert response.model_dump(mode="json")["purchased_at"] == "2026-02-25T19:33:00"

    def test_midnight_is_not_confused_with_a_date_only_purchase(self):
        response = to_response(_stored(date(2026, 2, 25), time(0, 0)))

        assert response.model_dump(mode="json")["purchased_at"] == "2026-02-25T00:00:00"

    def test_missing_purchase_is_null(self):
        response = to_response(_stored(None, None))

        assert response.purchased_at is None

    def test_maps_the_rest_of_the_receipt(self):
        response = to_response(_stored(date(2026, 2, 25), None))

        assert response.model_dump(mode="json") == {
            "id": 7,
            "purchased_at": "2026-02-25",
            "store": "ALDI",
            "total": 1.99,
            "items": [
                {"product": "Apfel", "quantity": 1, "price": 1.99, "category": "Obst"}
            ],
            "raw_text": "OCR TEXT",
        }
