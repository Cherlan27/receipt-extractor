from datetime import date, datetime, time
from decimal import Decimal

from sqlalchemy import (
    CheckConstraint,
    Date,
    DateTime,
    ForeignKey,
    Integer,
    Numeric,
    String,
    Text,
    Time,
    UniqueConstraint,
    func,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

# Money is exact: NUMERIC(10, 2), mapped to Decimal.
Money = Numeric(10, 2)


class Base(DeclarativeBase):
    pass


class CategoryRow(Base):
    __tablename__ = "categories"

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(64), unique=True)
    parent_id: Mapped[int | None] = mapped_column(
        ForeignKey("categories.id"), nullable=True
    )


class Receipt(Base):
    __tablename__ = "receipts"
    __table_args__ = (
        CheckConstraint("source IN ('upload', 'email')", name="ck_receipts_source"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    purchased_on: Mapped[date | None] = mapped_column(Date, nullable=True)
    purchased_time: Mapped[time | None] = mapped_column(Time, nullable=True)
    store: Mapped[str | None] = mapped_column(Text, nullable=True)
    total: Mapped[Decimal | None] = mapped_column(Money, nullable=True)
    image_sha256: Mapped[str] = mapped_column(String(64), unique=True)
    raw_text: Mapped[str] = mapped_column(Text)
    raw_model_output: Mapped[str] = mapped_column(Text)
    source: Mapped[str] = mapped_column(String(16))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    items: Mapped[list["ReceiptItem"]] = relationship(
        back_populates="receipt",
        order_by="ReceiptItem.position",
        cascade="all, delete-orphan",
    )


class ReceiptItem(Base):
    __tablename__ = "receipt_items"
    __table_args__ = (UniqueConstraint("receipt_id", "position"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    receipt_id: Mapped[int] = mapped_column(
        ForeignKey("receipts.id", ondelete="CASCADE")
    )
    position: Mapped[int] = mapped_column(Integer)
    product: Mapped[str] = mapped_column(Text)
    quantity: Mapped[int] = mapped_column(Integer)
    price: Mapped[Decimal] = mapped_column(Money)
    category_id: Mapped[int] = mapped_column(ForeignKey("categories.id"))

    receipt: Mapped[Receipt] = relationship(back_populates="items")
    category: Mapped[CategoryRow] = relationship()
