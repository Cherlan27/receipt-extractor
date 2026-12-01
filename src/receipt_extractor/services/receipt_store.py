from datetime import datetime
from decimal import ROUND_HALF_UP, Decimal

from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from receipt_extractor.db.models import CategoryRow, Receipt, ReceiptItem
from receipt_extractor.models.receipt import (
    ReceiptClassification,
    StoredReceiptResponse,
)

CENT = Decimal("0.01")


def _round_money(amount: Decimal | None) -> Decimal | None:
    """Round to the 2 decimals of the `NUMERIC(10, 2)` columns."""
    return None if amount is None else amount.quantize(CENT, rounding=ROUND_HALF_UP)


class UnknownCategoryError(Exception):
    """A classified item has a category that is missing from the categories table."""


class ReceiptStore:
    """Reads and writes receipts. The caller owns the transaction (commit/rollback)."""

    def __init__(self, session: Session):
        self.session = session

    def find_by_sha256(self, image_sha256: str) -> Receipt | None:
        return self.session.scalars(
            select(Receipt)
            .where(Receipt.image_sha256 == image_sha256)
            .options(selectinload(Receipt.items).joinedload(ReceiptItem.category))
        ).first()

    def add(
        self,
        *,
        image_sha256: str,
        raw_text: str,
        raw_model_output: str,
        classification: ReceiptClassification,
        source: str = "upload",
    ) -> Receipt:
        """
        Add a receipt with its items (in receipt order) to the session.

        Nothing is flushed or committed here. `total` and item prices are rounded to
        2 decimals (half up), so the returned receipt equals the stored row.

        Raises:
            UnknownCategoryError: If an item's category has no row in `categories`
        """
        names = {item.category.value for item in classification.items}
        rows = {
            row.name: row
            for row in self.session.scalars(
                select(CategoryRow).where(CategoryRow.name.in_(names))
            ).all()
        }
        missing = names - rows.keys()
        if missing:
            raise UnknownCategoryError(f"No categories row for {sorted(missing)}")

        purchased_at = classification.purchased_at
        has_time = isinstance(purchased_at, datetime)
        receipt = Receipt(
            purchased_on=purchased_at.date() if has_time else purchased_at,
            purchased_time=purchased_at.time() if has_time else None,
            store=classification.store,
            total=_round_money(classification.total),
            image_sha256=image_sha256,
            raw_text=raw_text,
            raw_model_output=raw_model_output,
            source=source,
            items=[
                ReceiptItem(
                    position=position,
                    product=item.product,
                    quantity=item.quantity,
                    price=_round_money(item.price),
                    category=rows[item.category.value],
                )
                for position, item in enumerate(classification.items)
            ],
        )
        self.session.add(receipt)
        return receipt


def to_response(receipt: Receipt) -> StoredReceiptResponse:
    """Rebuild the API response; `purchased_at` is a date unless a time is stored."""
    purchased_at = receipt.purchased_on
    if purchased_at is not None and receipt.purchased_time is not None:
        purchased_at = datetime.combine(purchased_at, receipt.purchased_time)
    return StoredReceiptResponse.model_validate(
        {
            "id": receipt.id,
            "purchased_at": purchased_at,
            "store": receipt.store,
            "total": receipt.total,
            "items": [
                {
                    "product": item.product,
                    "quantity": item.quantity,
                    "price": item.price,
                    "category": item.category.name,
                }
                for item in receipt.items
            ],
            "raw_text": receipt.raw_text,
        }
    )
