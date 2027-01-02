import uuid
from datetime import date, datetime
from typing import Any

from sqlalchemy import (
    JSON,
    Boolean,
    CheckConstraint,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    LargeBinary,
    SmallInteger,
    String,
    Text,
    UniqueConstraint,
    Uuid,
    false,
    func,
    text,
    true,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from app.core.vector import Embedding

JSON_VARIANT = JSON().with_variant(JSONB(), "postgresql")
DEFAULT_CURRENCY = "CAD"


def normalize_currency_code(value: str) -> str:
    code = value.strip().upper()
    if len(code) != 3 or not code.isascii() or not code.isalpha():
        raise ValueError("currency must be a 3-letter ISO-4217 code")
    return code


class Base(DeclarativeBase):
    pass


class User(Base):
    __tablename__ = "users"

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    email: Mapped[str] = mapped_column(String(320), unique=True, nullable=False)
    password_hash: Mapped[str | None] = mapped_column(String(255), nullable=True)
    display_name: Mapped[str] = mapped_column(String(120), nullable=False)
    default_lat: Mapped[float | None] = mapped_column(Float, nullable=True)
    default_lon: Mapped[float | None] = mapped_column(Float, nullable=True)
    default_timezone: Mapped[str | None] = mapped_column(
        String(64), nullable=True, default="UTC", server_default="UTC"
    )
    default_currency: Mapped[str] = mapped_column(
        String(3), nullable=False, default=DEFAULT_CURRENCY, server_default=DEFAULT_CURRENCY
    )
    ai_features_enabled: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=True, server_default=true()
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now(), onupdate=func.now()
    )


class OAuthAccount(Base):
    __tablename__ = "oauth_accounts"
    __table_args__ = (
        UniqueConstraint("provider", "provider_subject", name="uq_oauth_provider_subject"),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    user_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="CASCADE"), nullable=False
    )
    provider: Mapped[str] = mapped_column(String(50), nullable=False)
    provider_subject: Mapped[str] = mapped_column(String(255), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


class UserLLMConfig(Base):
    __tablename__ = "user_llm_configs"

    user_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="CASCADE"), primary_key=True
    )
    is_enabled: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default=false()
    )
    base_url: Mapped[str] = mapped_column(String(512), nullable=False)
    api_key_encrypted: Mapped[bytes] = mapped_column(LargeBinary, nullable=False)
    model_name: Mapped[str] = mapped_column(String(128), nullable=False)
    vision_enabled: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=True, server_default=true()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now(), onupdate=func.now()
    )


class UserImageGenConfig(Base):
    __tablename__ = "user_image_gen_configs"

    user_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="CASCADE"), primary_key=True
    )
    is_enabled: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default=false()
    )
    base_url: Mapped[str] = mapped_column(String(512), nullable=False)
    api_key_encrypted: Mapped[bytes] = mapped_column(LargeBinary, nullable=False)
    model_name: Mapped[str] = mapped_column(String(128), nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now(), onupdate=func.now()
    )


class Garment(Base):
    __tablename__ = "garments"
    __table_args__ = (
        CheckConstraint("formality BETWEEN 1 AND 5", name="ck_garments_formality"),
        CheckConstraint("warmth_weight BETWEEN 1 AND 5", name="ck_garments_warmth_weight"),
        Index("idx_garments_user_slot_avail", "user_id", "slot", "is_available", "status"),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    user_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="CASCADE"), nullable=False
    )
    name: Mapped[str] = mapped_column(String(160), nullable=False)
    brand: Mapped[str | None] = mapped_column(String(120), nullable=True)
    slot: Mapped[str] = mapped_column(String(32), nullable=False)
    category: Mapped[str] = mapped_column(String(64), nullable=False)
    colors_json: Mapped[list[dict[str, Any]]] = mapped_column(JSON_VARIANT, nullable=False)
    primary_l: Mapped[float] = mapped_column(Float, nullable=False)
    primary_c: Mapped[float] = mapped_column(Float, nullable=False)
    primary_h: Mapped[float] = mapped_column(Float, nullable=False)
    primary_is_neutral: Mapped[bool] = mapped_column(Boolean, nullable=False)
    pattern: Mapped[str] = mapped_column(
        String(32), nullable=False, default="solid", server_default="solid"
    )
    formality: Mapped[int] = mapped_column(SmallInteger, nullable=False)
    warmth_weight: Mapped[int] = mapped_column(SmallInteger, nullable=False)
    weather_traits_json: Mapped[list[str]] = mapped_column(
        JSON_VARIANT, nullable=False, default=list, server_default=text("'[]'")
    )
    seasons_json: Mapped[list[str]] = mapped_column(
        JSON_VARIANT,
        nullable=False,
        default=lambda: ["spring", "summer", "autumn", "winter"],
        server_default=text("""'["spring","summer","autumn","winter"]'"""),
    )
    is_available: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=True, server_default=true()
    )
    status: Mapped[str] = mapped_column(
        String(24), nullable=False, default="active", server_default="active"
    )
    crop_box_json: Mapped[dict[str, Any] | None] = mapped_column(JSON_VARIANT, nullable=True)
    original_image_key: Mapped[str] = mapped_column(String(512), nullable=False)
    cutout_image_key: Mapped[str] = mapped_column(String(512), nullable=False)
    thumb_image_key: Mapped[str] = mapped_column(String(512), nullable=False)
    image_flattened: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default=false()
    )
    source_url: Mapped[str | None] = mapped_column(String(1024), nullable=True)
    scan_confidence: Mapped[float] = mapped_column(
        Float, nullable=False, default=1.0, server_default=text("1.0")
    )
    embedding: Mapped[Any] = mapped_column(Embedding(), nullable=False)

    # Reserved hooks for future Wear Calendar & Cost-Per-Wear module
    purchase_price_cents: Mapped[int | None] = mapped_column(Integer, nullable=True)
    currency: Mapped[str | None] = mapped_column(
        String(3), nullable=True, default=DEFAULT_CURRENCY, server_default=DEFAULT_CURRENCY
    )
    acquired_at: Mapped[date | None] = mapped_column(Date, nullable=True)
    wear_count: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default=text("0")
    )
    last_worn_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now(), onupdate=func.now()
    )


class StagedScan(Base):
    __tablename__ = "staged_scans"

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    user_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="CASCADE"), nullable=False
    )
    mode: Mapped[str] = mapped_column(String(24), nullable=False)
    source_type: Mapped[str] = mapped_column(String(24), nullable=False)
    source_url: Mapped[str | None] = mapped_column(String(1024), nullable=True)
    crop_box_json: Mapped[dict[str, Any] | None] = mapped_column(JSON_VARIANT, nullable=True)
    original_image_key: Mapped[str] = mapped_column(String(512), nullable=False)
    cutout_image_key: Mapped[str] = mapped_column(String(512), nullable=False)
    thumb_image_key: Mapped[str] = mapped_column(String(512), nullable=False)
    image_flattened: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default=false()
    )
    extracted_attributes_json: Mapped[dict[str, Any]] = mapped_column(JSON_VARIANT, nullable=False)
    scan_confidence: Mapped[float] = mapped_column(Float, nullable=False)
    llm_refined: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default=false()
    )
    embedding: Mapped[Any] = mapped_column(Embedding(), nullable=False)
    buy_not_verdict_json: Mapped[dict[str, Any] | None] = mapped_column(JSON_VARIANT, nullable=True)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


class WishlistItem(Base):
    __tablename__ = "wishlist_items"

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    user_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="CASCADE"), nullable=False
    )
    name: Mapped[str] = mapped_column(String(160), nullable=False)
    slot: Mapped[str] = mapped_column(String(32), nullable=False)
    category: Mapped[str] = mapped_column(String(64), nullable=False)
    colors_json: Mapped[list[dict[str, Any]]] = mapped_column(JSON_VARIANT, nullable=False)
    attributes_json: Mapped[dict[str, Any]] = mapped_column(JSON_VARIANT, nullable=False)
    cutout_image_key: Mapped[str] = mapped_column(String(512), nullable=False)
    thumb_image_key: Mapped[str] = mapped_column(String(512), nullable=False)
    source_url: Mapped[str | None] = mapped_column(String(1024), nullable=True)
    price_cents: Mapped[int | None] = mapped_column(Integer, nullable=True)
    currency: Mapped[str | None] = mapped_column(
        String(3), nullable=True, default=DEFAULT_CURRENCY, server_default=DEFAULT_CURRENCY
    )
    verdict_snapshot_json: Mapped[dict[str, Any]] = mapped_column(JSON_VARIANT, nullable=False)
    notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    embedding: Mapped[Any] = mapped_column(Embedding(), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


class SavedOutfit(Base):
    __tablename__ = "saved_outfits"

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    user_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="CASCADE"), nullable=False
    )
    name: Mapped[str | None] = mapped_column(String(160), nullable=True)
    conditions_snapshot_json: Mapped[dict[str, Any]] = mapped_column(JSON_VARIANT, nullable=False)
    total_score: Mapped[float] = mapped_column(Float, nullable=False)
    score_breakdown_json: Mapped[dict[str, Any]] = mapped_column(JSON_VARIANT, nullable=False)
    stylist_note: Mapped[str | None] = mapped_column(Text, nullable=True)
    is_favorite: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=True, server_default=true()
    )

    # Reserved hooks for future Wear Calendar module
    wear_count: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default=text("0")
    )
    last_worn_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


class SavedOutfitItem(Base):
    __tablename__ = "saved_outfit_items"

    outfit_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("saved_outfits.id", ondelete="CASCADE"), primary_key=True
    )
    garment_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("garments.id", ondelete="RESTRICT"), primary_key=True
    )
    slot: Mapped[str] = mapped_column(String(32), nullable=False)
    layer_order: Mapped[int] = mapped_column(SmallInteger, nullable=False)


class LLMUsageEvent(Base):
    __tablename__ = "llm_usage_events"
    __table_args__ = (
        Index("idx_llm_usage_scope_created", "scope_key", "created_at"),
        Index("idx_llm_usage_scope_ptdate", "scope_key", "pt_date"),
        Index("idx_llm_usage_user_ptdate", "scope_key", "user_id", "pt_date"),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    scope_key: Mapped[str] = mapped_column(String(64), nullable=False)
    user_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="SET NULL"), nullable=True
    )
    pt_date: Mapped[date] = mapped_column(Date, nullable=False)
    tokens_reserved: Mapped[int] = mapped_column(Integer, nullable=False)
    tokens_actual: Mapped[int | None] = mapped_column(Integer, nullable=True)
    status: Mapped[str] = mapped_column(String(24), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


class LLMCircuitState(Base):
    __tablename__ = "llm_circuit_state"

    scope_key: Mapped[str] = mapped_column(String(64), primary_key=True)
    cooldown_until: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    consecutive_429s: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default=text("0")
    )
    last_error: Mapped[str | None] = mapped_column(Text, nullable=True)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now(), onupdate=func.now()
    )
