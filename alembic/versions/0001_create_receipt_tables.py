"""Create receipts, receipt_items and categories; seed the categories.

Revision ID: 0001
Revises:
Create Date: 2026-11-20
"""

import sqlalchemy as sa

from alembic import op

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None

# Frozen copy of the Category set at the time of this migration.
SEED_CATEGORIES = ["Süßigkeiten", "Obst", "Gemüse", "Fleisch", "Brot", "Anderes"]


def upgrade() -> None:
    categories = op.create_table(
        "categories",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("name", sa.String(64), nullable=False),
        sa.Column("parent_id", sa.Integer(), sa.ForeignKey("categories.id")),
        sa.UniqueConstraint("name"),
    )
    op.create_table(
        "receipts",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("purchased_on", sa.Date()),
        sa.Column("purchased_time", sa.Time()),
        sa.Column("store", sa.Text()),
        sa.Column("total", sa.Numeric(10, 2)),
        sa.Column("image_sha256", sa.String(64), nullable=False),
        sa.Column("raw_text", sa.Text(), nullable=False),
        sa.Column("raw_model_output", sa.Text(), nullable=False),
        sa.Column("source", sa.String(16), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.UniqueConstraint("image_sha256"),
        sa.CheckConstraint("source IN ('upload', 'email')", name="ck_receipts_source"),
    )
    op.create_table(
        "receipt_items",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column(
            "receipt_id",
            sa.Integer(),
            sa.ForeignKey("receipts.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("position", sa.Integer(), nullable=False),
        sa.Column("product", sa.Text(), nullable=False),
        sa.Column("quantity", sa.Integer(), nullable=False),
        sa.Column("price", sa.Numeric(10, 2), nullable=False),
        sa.Column(
            "category_id",
            sa.Integer(),
            sa.ForeignKey("categories.id"),
            nullable=False,
        ),
        sa.UniqueConstraint("receipt_id", "position"),
    )
    op.bulk_insert(categories, [{"name": name} for name in SEED_CATEGORIES])


def downgrade() -> None:
    op.drop_table("receipt_items")
    op.drop_table("receipts")
    op.drop_table("categories")
