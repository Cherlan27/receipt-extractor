from sqlalchemy import CheckConstraint, Date, Numeric, Time, UniqueConstraint

from receipt_extractor.db.models import Base, CategoryRow, Receipt, ReceiptItem
from receipt_extractor.db.session import create_db_engine, create_session_factory


def _unique_columns(table):
    return {
        tuple(c.name for c in constraint.columns)
        for constraint in table.constraints
        if isinstance(constraint, UniqueConstraint)
    }


class TestTables:
    def test_table_names(self):
        assert set(Base.metadata.tables) == {"receipts", "receipt_items", "categories"}

    def test_money_columns_are_numeric_10_2(self):
        columns = [
            Receipt.__table__.c.total,
            ReceiptItem.__table__.c.price,
        ]
        for column in columns:
            assert isinstance(column.type, Numeric)
            assert (column.type.precision, column.type.scale) == (10, 2)
            assert column.type.asdecimal

    def test_purchase_time_is_split_into_date_and_time(self):
        table = Receipt.__table__
        assert isinstance(table.c.purchased_on.type, Date)
        assert isinstance(table.c.purchased_time.type, Time)
        assert table.c.purchased_on.nullable
        assert table.c.purchased_time.nullable
        assert "purchased_at" not in table.c

    def test_receipt_metadata_is_nullable_and_raw_data_is_required(self):
        table = Receipt.__table__
        assert table.c.store.nullable
        assert table.c.total.nullable
        for name in ("image_sha256", "raw_text", "raw_model_output", "source"):
            assert not table.c[name].nullable

    def test_image_sha256_is_unique(self):
        assert ("image_sha256",) in _unique_columns(Receipt.__table__)

    def test_source_is_limited_to_upload_and_email(self):
        checks = [
            str(c.sqltext)
            for c in Receipt.__table__.constraints
            if isinstance(c, CheckConstraint)
        ]
        assert len(checks) == 1
        assert "'upload'" in checks[0] and "'email'" in checks[0]

    def test_category_name_is_unique_and_parent_is_optional(self):
        table = CategoryRow.__table__
        assert ("name",) in _unique_columns(table)
        assert table.c.parent_id.nullable
        assert {fk.target_fullname for fk in table.c.parent_id.foreign_keys} == {
            "categories.id"
        }

    def test_items_reference_receipt_and_category(self):
        table = ReceiptItem.__table__
        targets = {
            column.name: {fk.target_fullname for fk in column.foreign_keys}
            for column in table.c
            if column.foreign_keys
        }
        assert targets == {
            "receipt_id": {"receipts.id"},
            "category_id": {"categories.id"},
        }
        assert not table.c.receipt_id.nullable
        assert not table.c.category_id.nullable

    def test_items_keep_receipt_order(self):
        table = ReceiptItem.__table__
        assert not table.c.position.nullable
        assert ("receipt_id", "position") in _unique_columns(table)


class TestSessionFactory:
    def test_builds_sessions_from_a_url_without_connecting(self):
        engine = create_db_engine("postgresql+psycopg://u:p@localhost:1/db")
        try:
            session = create_session_factory(engine)()
            assert session.get_bind().url.database == "db"
            session.close()
        finally:
            engine.dispose()
