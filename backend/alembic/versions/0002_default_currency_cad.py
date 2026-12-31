"""Change default currency to CAD and add users.default_currency.

Revision ID: 0002_default_currency_cad
Revises: 0001_initial
Create Date: 2026-12-31
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0002_default_currency_cad"
down_revision: str | None = "0001_initial"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "users",
        sa.Column("default_currency", sa.String(length=3), nullable=False, server_default="CAD"),
    )
    # shortcut: SQLite skips altering garments/wishlist_items server_default to avoid
    # batch table-copy conflicts with PRAGMA foreign_keys=ON + saved_outfit_items RESTRICT FK;
    # ORM defaults and services write currency explicitly. Upgrade if raw SQL inserts are added.
    if op.get_bind().dialect.name == "postgresql":
        op.alter_column(
            "garments",
            "currency",
            existing_type=sa.String(length=3),
            existing_nullable=True,
            server_default="CAD",
        )
        op.alter_column(
            "wishlist_items",
            "currency",
            existing_type=sa.String(length=3),
            existing_nullable=True,
            server_default="CAD",
        )


def downgrade() -> None:
    if op.get_bind().dialect.name == "postgresql":
        op.alter_column(
            "wishlist_items",
            "currency",
            existing_type=sa.String(length=3),
            existing_nullable=True,
            server_default="USD",
        )
        op.alter_column(
            "garments",
            "currency",
            existing_type=sa.String(length=3),
            existing_nullable=True,
            server_default="USD",
        )
    op.drop_column("users", "default_currency")
