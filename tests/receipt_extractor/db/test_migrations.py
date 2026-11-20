import io
import re
from pathlib import Path

import pytest

from alembic import command
from alembic.config import Config
from receipt_extractor.models.receipt import Category

ROOT = Path(__file__).parents[3]


@pytest.fixture(scope="module")
def upgrade_sql() -> str:
    """The SQL of `alembic upgrade head --sql` (offline mode, no database)."""
    mp = pytest.MonkeyPatch()
    mp.setenv("DATABASE_URL", "postgresql+psycopg://user:pw@localhost:1/none")
    try:
        buffer = io.StringIO()
        config = Config(str(ROOT / "alembic.ini"), output_buffer=buffer)
        command.upgrade(config, "head", sql=True)
        return buffer.getvalue()
    finally:
        mp.undo()


def _create_table(sql: str, name: str) -> str:
    match = re.search(rf"CREATE TABLE {name} \((.*?)\n\);", sql, re.DOTALL)
    assert match, f"no CREATE TABLE {name} in the migration SQL"
    return match.group(1)


class TestUpgradeSql:
    def test_creates_the_three_tables(self, upgrade_sql):
        for name in ("categories", "receipts", "receipt_items"):
            _create_table(upgrade_sql, name)

    def test_money_columns_are_numeric_10_2(self, upgrade_sql):
        receipts = _create_table(upgrade_sql, "receipts")
        items = _create_table(upgrade_sql, "receipt_items")
        assert re.search(r"\btotal NUMERIC\(10, 2\)", receipts)
        assert re.search(r"\bprice NUMERIC\(10, 2\) NOT NULL", items)

    def test_image_sha256_is_unique(self, upgrade_sql):
        receipts = _create_table(upgrade_sql, "receipts")
        assert re.search(r"UNIQUE \(image_sha256\)", receipts)

    def test_purchase_time_is_stored_as_date_and_time(self, upgrade_sql):
        receipts = _create_table(upgrade_sql, "receipts")
        assert re.search(r"\bpurchased_on DATE\b", receipts)
        assert re.search(r"\bpurchased_time TIME WITHOUT TIME ZONE\b", receipts)

    def test_source_is_limited(self, upgrade_sql):
        receipts = _create_table(upgrade_sql, "receipts")
        assert "source IN ('upload', 'email')" in receipts

    def test_categories_are_seeded_from_the_category_set(self, upgrade_sql):
        inserts = re.findall(
            r"INSERT INTO categories \(name\) VALUES \('([^']+)'\)", upgrade_sql
        )
        assert sorted(inserts) == sorted(c.value for c in Category)
        assert len(inserts) == 6
