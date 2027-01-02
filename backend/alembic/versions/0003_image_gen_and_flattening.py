"""Add user_image_gen_configs and garment flattening metadata.

Revision ID: 0003_image_gen_and_flattening
Revises: 0002_default_currency_cad
Create Date: 2027-01-01
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0003_image_gen_and_flattening"
down_revision: str | None = "0002_default_currency_cad"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

JSON_VARIANT = sa.JSON().with_variant(postgresql.JSONB(), "postgresql")


def upgrade() -> None:
    op.create_table(
        "user_image_gen_configs",
        sa.Column(
            "user_id",
            sa.Uuid(as_uuid=True),
            sa.ForeignKey("users.id", ondelete="CASCADE"),
            primary_key=True,
        ),
        sa.Column("is_enabled", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("base_url", sa.String(length=512), nullable=False),
        sa.Column("api_key_encrypted", sa.LargeBinary(), nullable=False),
        sa.Column("model_name", sa.String(length=128), nullable=False),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
    )
    op.add_column(
        "staged_scans",
        sa.Column("image_flattened", sa.Boolean(), nullable=False, server_default=sa.false()),
    )
    op.add_column(
        "garments",
        sa.Column("image_flattened", sa.Boolean(), nullable=False, server_default=sa.false()),
    )
    op.add_column(
        "garments",
        sa.Column("crop_box_json", JSON_VARIANT, nullable=True),
    )


def downgrade() -> None:
    op.drop_column("garments", "crop_box_json")
    op.drop_column("garments", "image_flattened")
    op.drop_column("staged_scans", "image_flattened")
    op.drop_table("user_image_gen_configs")
