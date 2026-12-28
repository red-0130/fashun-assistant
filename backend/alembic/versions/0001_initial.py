"""Initial schema (SPEC 4.1).

Revision ID: 0001_initial
Revises:
Create Date: 2026-12-27
"""
from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

from app.core.vector import Embedding

revision: str = "0001_initial"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

JSON_VARIANT = sa.JSON().with_variant(postgresql.JSONB(), "postgresql")


def upgrade() -> None:
    is_pg = op.get_bind().dialect.name == "postgresql"
    if is_pg:
        op.execute("CREATE EXTENSION IF NOT EXISTS vector")

    op.create_table(
        "users",
        sa.Column("id", sa.Uuid(as_uuid=True), primary_key=True),
        sa.Column("email", sa.String(length=320), nullable=False),
        sa.Column("password_hash", sa.String(length=255), nullable=True),
        sa.Column("display_name", sa.String(length=120), nullable=False),
        sa.Column("default_lat", sa.Float(), nullable=True),
        sa.Column("default_lon", sa.Float(), nullable=True),
        sa.Column("default_timezone", sa.String(length=64), nullable=True, server_default="UTC"),
        sa.Column("ai_features_enabled", sa.Boolean(), nullable=False, server_default=sa.true()),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.UniqueConstraint("email", name="uq_users_email"),
    )

    op.create_table(
        "oauth_accounts",
        sa.Column("id", sa.Uuid(as_uuid=True), primary_key=True),
        sa.Column("user_id", sa.Uuid(as_uuid=True), sa.ForeignKey("users.id", ondelete="CASCADE"), nullable=False),
        sa.Column("provider", sa.String(length=50), nullable=False),
        sa.Column("provider_subject", sa.String(length=255), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.UniqueConstraint("provider", "provider_subject", name="uq_oauth_provider_subject"),
    )

    op.create_table(
        "user_llm_configs",
        sa.Column("user_id", sa.Uuid(as_uuid=True), sa.ForeignKey("users.id", ondelete="CASCADE"), primary_key=True),
        sa.Column("is_enabled", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("base_url", sa.String(length=512), nullable=False),
        sa.Column("api_key_encrypted", sa.LargeBinary(), nullable=False),
        sa.Column("model_name", sa.String(length=128), nullable=False),
        sa.Column("vision_enabled", sa.Boolean(), nullable=False, server_default=sa.true()),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
    )

    op.create_table(
        "garments",
        sa.Column("id", sa.Uuid(as_uuid=True), primary_key=True),
        sa.Column("user_id", sa.Uuid(as_uuid=True), sa.ForeignKey("users.id", ondelete="CASCADE"), nullable=False),
        sa.Column("name", sa.String(length=160), nullable=False),
        sa.Column("brand", sa.String(length=120), nullable=True),
        sa.Column("slot", sa.String(length=32), nullable=False),
        sa.Column("category", sa.String(length=64), nullable=False),
        sa.Column("colors_json", JSON_VARIANT, nullable=False),
        sa.Column("primary_l", sa.Float(), nullable=False),
        sa.Column("primary_c", sa.Float(), nullable=False),
        sa.Column("primary_h", sa.Float(), nullable=False),
        sa.Column("primary_is_neutral", sa.Boolean(), nullable=False),
        sa.Column("pattern", sa.String(length=32), nullable=False, server_default="solid"),
        sa.Column("formality", sa.SmallInteger(), nullable=False),
        sa.Column("warmth_weight", sa.SmallInteger(), nullable=False),
        sa.Column("weather_traits_json", JSON_VARIANT, nullable=False, server_default=sa.text("'[]'")),
        sa.Column(
            "seasons_json",
            JSON_VARIANT,
            nullable=False,
            server_default=sa.text("""'["spring","summer","autumn","winter"]'"""),
        ),
        sa.Column("is_available", sa.Boolean(), nullable=False, server_default=sa.true()),
        sa.Column("status", sa.String(length=24), nullable=False, server_default="active"),
        sa.Column("original_image_key", sa.String(length=512), nullable=False),
        sa.Column("cutout_image_key", sa.String(length=512), nullable=False),
        sa.Column("thumb_image_key", sa.String(length=512), nullable=False),
        sa.Column("source_url", sa.String(length=1024), nullable=True),
        sa.Column("scan_confidence", sa.Float(), nullable=False, server_default=sa.text("1.0")),
        sa.Column("embedding", Embedding(), nullable=False),
        sa.Column("purchase_price_cents", sa.Integer(), nullable=True),
        sa.Column("currency", sa.String(length=3), nullable=True, server_default="USD"),
        sa.Column("acquired_at", sa.Date(), nullable=True),
        sa.Column("wear_count", sa.Integer(), nullable=False, server_default=sa.text("0")),
        sa.Column("last_worn_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.CheckConstraint("formality BETWEEN 1 AND 5", name="ck_garments_formality"),
        sa.CheckConstraint("warmth_weight BETWEEN 1 AND 5", name="ck_garments_warmth_weight"),
    )
    op.create_index("idx_garments_user_slot_avail", "garments", ["user_id", "slot", "is_available", "status"])
    if is_pg:
        op.execute(
            "CREATE INDEX idx_garments_embedding_hnsw ON garments USING hnsw (embedding vector_cosine_ops)"
        )

    op.create_table(
        "staged_scans",
        sa.Column("id", sa.Uuid(as_uuid=True), primary_key=True),
        sa.Column("user_id", sa.Uuid(as_uuid=True), sa.ForeignKey("users.id", ondelete="CASCADE"), nullable=False),
        sa.Column("mode", sa.String(length=24), nullable=False),
        sa.Column("source_type", sa.String(length=24), nullable=False),
        sa.Column("source_url", sa.String(length=1024), nullable=True),
        sa.Column("crop_box_json", JSON_VARIANT, nullable=True),
        sa.Column("original_image_key", sa.String(length=512), nullable=False),
        sa.Column("cutout_image_key", sa.String(length=512), nullable=False),
        sa.Column("thumb_image_key", sa.String(length=512), nullable=False),
        sa.Column("extracted_attributes_json", JSON_VARIANT, nullable=False),
        sa.Column("scan_confidence", sa.Float(), nullable=False),
        sa.Column("llm_refined", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("embedding", Embedding(), nullable=False),
        sa.Column("buy_not_verdict_json", JSON_VARIANT, nullable=True),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
    )

    op.create_table(
        "wishlist_items",
        sa.Column("id", sa.Uuid(as_uuid=True), primary_key=True),
        sa.Column("user_id", sa.Uuid(as_uuid=True), sa.ForeignKey("users.id", ondelete="CASCADE"), nullable=False),
        sa.Column("name", sa.String(length=160), nullable=False),
        sa.Column("slot", sa.String(length=32), nullable=False),
        sa.Column("category", sa.String(length=64), nullable=False),
        sa.Column("colors_json", JSON_VARIANT, nullable=False),
        sa.Column("attributes_json", JSON_VARIANT, nullable=False),
        sa.Column("cutout_image_key", sa.String(length=512), nullable=False),
        sa.Column("thumb_image_key", sa.String(length=512), nullable=False),
        sa.Column("source_url", sa.String(length=1024), nullable=True),
        sa.Column("price_cents", sa.Integer(), nullable=True),
        sa.Column("currency", sa.String(length=3), nullable=True, server_default="USD"),
        sa.Column("verdict_snapshot_json", JSON_VARIANT, nullable=False),
        sa.Column("notes", sa.Text(), nullable=True),
        sa.Column("embedding", Embedding(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
    )

    op.create_table(
        "saved_outfits",
        sa.Column("id", sa.Uuid(as_uuid=True), primary_key=True),
        sa.Column("user_id", sa.Uuid(as_uuid=True), sa.ForeignKey("users.id", ondelete="CASCADE"), nullable=False),
        sa.Column("name", sa.String(length=160), nullable=True),
        sa.Column("conditions_snapshot_json", JSON_VARIANT, nullable=False),
        sa.Column("total_score", sa.Float(), nullable=False),
        sa.Column("score_breakdown_json", JSON_VARIANT, nullable=False),
        sa.Column("stylist_note", sa.Text(), nullable=True),
        sa.Column("is_favorite", sa.Boolean(), nullable=False, server_default=sa.true()),
        sa.Column("wear_count", sa.Integer(), nullable=False, server_default=sa.text("0")),
        sa.Column("last_worn_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
    )

    op.create_table(
        "saved_outfit_items",
        sa.Column("outfit_id", sa.Uuid(as_uuid=True), sa.ForeignKey("saved_outfits.id", ondelete="CASCADE"), primary_key=True),
        sa.Column("garment_id", sa.Uuid(as_uuid=True), sa.ForeignKey("garments.id", ondelete="RESTRICT"), primary_key=True),
        sa.Column("slot", sa.String(length=32), nullable=False),
        sa.Column("layer_order", sa.SmallInteger(), nullable=False),
    )

    op.create_table(
        "llm_usage_events",
        sa.Column("id", sa.Uuid(as_uuid=True), primary_key=True),
        sa.Column("scope_key", sa.String(length=64), nullable=False),
        sa.Column("user_id", sa.Uuid(as_uuid=True), sa.ForeignKey("users.id", ondelete="SET NULL"), nullable=True),
        sa.Column("pt_date", sa.Date(), nullable=False),
        sa.Column("tokens_reserved", sa.Integer(), nullable=False),
        sa.Column("tokens_actual", sa.Integer(), nullable=True),
        sa.Column("status", sa.String(length=24), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
    )
    op.create_index("idx_llm_usage_scope_created", "llm_usage_events", ["scope_key", "created_at"])
    op.create_index("idx_llm_usage_scope_ptdate", "llm_usage_events", ["scope_key", "pt_date"])
    op.create_index("idx_llm_usage_user_ptdate", "llm_usage_events", ["scope_key", "user_id", "pt_date"])

    op.create_table(
        "llm_circuit_state",
        sa.Column("scope_key", sa.String(length=64), primary_key=True),
        sa.Column("cooldown_until", sa.DateTime(timezone=True), nullable=True),
        sa.Column("consecutive_429s", sa.Integer(), nullable=False, server_default=sa.text("0")),
        sa.Column("last_error", sa.Text(), nullable=True),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
    )


def downgrade() -> None:
    op.drop_table("llm_circuit_state")
    op.drop_index("idx_llm_usage_user_ptdate", table_name="llm_usage_events")
    op.drop_index("idx_llm_usage_scope_ptdate", table_name="llm_usage_events")
    op.drop_index("idx_llm_usage_scope_created", table_name="llm_usage_events")
    op.drop_table("llm_usage_events")
    op.drop_table("saved_outfit_items")
    op.drop_table("saved_outfits")
    op.drop_table("wishlist_items")
    op.drop_table("staged_scans")
    if op.get_bind().dialect.name == "postgresql":
        op.execute("DROP INDEX IF EXISTS idx_garments_embedding_hnsw")
    op.drop_index("idx_garments_user_slot_avail", table_name="garments")
    op.drop_table("garments")
    op.drop_table("user_llm_configs")
    op.drop_table("oauth_accounts")
    op.drop_table("users")
