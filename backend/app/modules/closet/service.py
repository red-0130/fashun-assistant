from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import or_, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.garment import (
    BodySlot,
    GarmentConflictError,
    GarmentNotFoundError,
    GarmentPatchIn,
    GarmentStatus,
    SeasonLiteral,
    delete_blobs_best_effort,
    get_owned_or_raise,
    normalize_colors,
    validate_slot_category,
)
from app.core.storage import StorageBackend
from app.db.models import Garment, User
from app.image_gen import ImageGenService
from app.llm import LLMService
from app.vision import VisionRuntime


async def list_garments(
    session: AsyncSession,
    user_id: uuid.UUID,
    *,
    slot: BodySlot | None = None,
    category: str | None = None,
    is_available: bool | None = None,
    status: GarmentStatus = "active",
    q: str | None = None,
    season: SeasonLiteral | None = None,
) -> list[Garment]:
    stmt = select(Garment).where(
        Garment.user_id == user_id,
        Garment.status == status,
    )
    if slot is not None:
        stmt = stmt.where(Garment.slot == slot)
    if category is not None:
        stmt = stmt.where(Garment.category == category)
    if is_available is not None:
        stmt = stmt.where(Garment.is_available == is_available)
    if q is not None and q.strip():
        like = f"%{q.strip()}%"
        stmt = stmt.where(
            or_(
                Garment.name.ilike(like),
                Garment.brand.ilike(like),
                Garment.category.ilike(like),
            )
        )
    stmt = stmt.order_by(Garment.created_at.desc())

    rows = list((await session.scalars(stmt)).all())
    # shortcut: Python season filter, move to SQL JSONB @> if closet > 2k items
    if season is not None:
        rows = [row for row in rows if season in (row.seasons_json or [])]
    return rows


async def get_garment(
    session: AsyncSession,
    garment_id: uuid.UUID,
    user_id: uuid.UUID,
) -> Garment:
    return await get_owned_or_raise(session, Garment, garment_id, user_id)


async def patch_garment(
    session: AsyncSession,
    garment_id: uuid.UUID,
    user_id: uuid.UUID,
    payload: GarmentPatchIn,
) -> Garment:
    garment = await get_owned_or_raise(session, Garment, garment_id, user_id)
    fields = payload.model_fields_set

    if "slot" in fields or "category" in fields:
        final_slot = payload.slot if ("slot" in fields and payload.slot is not None) else garment.slot
        final_category = (
            payload.category
            if ("category" in fields and payload.category is not None)
            else garment.category
        )
        validate_slot_category(final_slot, final_category)
        garment.slot = final_slot
        garment.category = final_category

    if "name" in fields and payload.name is not None:
        garment.name = payload.name.strip()
    if "brand" in fields:
        garment.brand = payload.brand.strip() if payload.brand is not None else None
    if "colors" in fields and payload.colors is not None:
        colors = normalize_colors(payload.colors)
        garment.colors_json = colors
        primary = colors[0]
        garment.primary_l = primary["l"]
        garment.primary_c = primary["c"]
        garment.primary_h = primary["h"]
        garment.primary_is_neutral = primary["is_neutral"]
    if "pattern" in fields and payload.pattern is not None:
        garment.pattern = payload.pattern
    if "formality" in fields and payload.formality is not None:
        garment.formality = payload.formality
    if "warmth_weight" in fields and payload.warmth_weight is not None:
        garment.warmth_weight = payload.warmth_weight
    if "weather_traits" in fields and payload.weather_traits is not None:
        garment.weather_traits_json = list(payload.weather_traits)
    if "seasons" in fields and payload.seasons is not None:
        garment.seasons_json = list(payload.seasons)
    if "purchase_price_cents" in fields:
        garment.purchase_price_cents = payload.purchase_price_cents
    if "is_available" in fields and payload.is_available is not None:
        garment.is_available = payload.is_available
    if "status" in fields and payload.status is not None:
        garment.status = payload.status

    await session.commit()
    await session.refresh(garment)
    return garment


async def refine_garment_ai(
    session: AsyncSession,
    storage: StorageBackend,
    llm: LLMService,
    user: User,
    garment_id: uuid.UUID,
) -> tuple[str, dict[str, Any]]:
    garment = await get_owned_or_raise(session, Garment, garment_id, user.id)
    try:
        cutout_webp = await storage.get(garment.cutout_image_key)
    except (FileNotFoundError, ValueError) as exc:
        raise GarmentNotFoundError("Garment cutout image not found") from exc

    current_attrs: dict[str, Any] = {
        "name": garment.name,
        "colors": list(garment.colors_json or []),
        "slot": garment.slot,
        "category": garment.category,
        "pattern": garment.pattern,
        "formality": garment.formality,
        "warmth_weight": garment.warmth_weight,
        "weather_traits": list(garment.weather_traits_json or []),
        "seasons": list(garment.seasons_json or []),
    }
    updated_attrs, ai_status = await llm.refine_scan_with_ai(
        session, user, cutout_webp, current_attrs
    )
    return ai_status, (updated_attrs if updated_attrs is not None else current_attrs)


async def flatten_garment(
    session: AsyncSession,
    storage: StorageBackend,
    vision: VisionRuntime,
    image_gen: ImageGenService,
    user: User,
    garment_id: uuid.UUID,
) -> Garment:
    garment = await get_owned_or_raise(session, Garment, garment_id, user.id)
    try:
        orig_bytes = await storage.get(garment.original_image_key)
    except (FileNotFoundError, ValueError) as exc:
        raise GarmentNotFoundError("Original garment image not found") from exc

    target_colors = list(garment.colors_json or [])
    generated_bytes = await image_gen.flatten_garment(
        session,
        user,
        orig_bytes,
        crop_box=garment.crop_box_json,
        category=garment.category,
        name=garment.name,
        colors=target_colors or None,
    )
    draft = await vision.segment_flattened(generated_bytes, target_colors=target_colors or None)
    await storage.put(garment.cutout_image_key, draft.cutout_webp, content_type="image/webp")
    await storage.put(garment.thumb_image_key, draft.thumb_webp, content_type="image/webp")
    garment.embedding = draft.embedding
    garment.image_flattened = True
    garment.updated_at = datetime.now(UTC)
    await session.commit()
    await session.refresh(garment)
    return garment


async def restore_garment_original(
    session: AsyncSession,
    storage: StorageBackend,
    vision: VisionRuntime,
    user: User,
    garment_id: uuid.UUID,
) -> Garment:
    garment = await get_owned_or_raise(session, Garment, garment_id, user.id)
    try:
        orig_bytes = await storage.get(garment.original_image_key)
    except (FileNotFoundError, ValueError) as exc:
        raise GarmentNotFoundError("Original garment image not found") from exc

    draft = await vision.recrop_original(orig_bytes, crop_box=garment.crop_box_json)
    await storage.put(garment.cutout_image_key, draft.cutout_webp, content_type="image/webp")
    await storage.put(garment.thumb_image_key, draft.thumb_webp, content_type="image/webp")
    garment.embedding = draft.embedding
    garment.image_flattened = False
    garment.updated_at = datetime.now(UTC)
    await session.commit()
    await session.refresh(garment)
    return garment


async def delete_garment(
    session: AsyncSession,
    storage: StorageBackend,
    garment_id: uuid.UUID,
    user_id: uuid.UUID,
    *,
    hard: bool = False,
) -> None:
    garment = await get_owned_or_raise(session, Garment, garment_id, user_id)
    if not hard:
        garment.status = "archived"
        await session.commit()
        return

    image_keys = (garment.original_image_key, garment.cutout_image_key, garment.thumb_image_key)
    await session.delete(garment)
    try:
        await session.commit()
    except IntegrityError as exc:
        await session.rollback()
        raise GarmentConflictError("Garment is referenced by a saved outfit") from exc

    await delete_blobs_best_effort(storage, image_keys)


async def read_user_blob(
    storage: StorageBackend,
    user_id: uuid.UUID,
    key: str,
) -> bytes:
    if key.split("/", 1)[0] != str(user_id):
        raise GarmentNotFoundError("Not found")
    try:
        return await storage.get(key)
    except (FileNotFoundError, ValueError) as exc:
        raise GarmentNotFoundError("Not found") from exc
