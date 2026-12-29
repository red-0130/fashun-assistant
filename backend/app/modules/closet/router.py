import hashlib
import uuid
from datetime import datetime
from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel, Field
from sqlalchemy import or_, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.storage import StorageBackend
from app.db.models import Garment, User
from app.db.session import get_owned, get_session
from app.llm.client import LLMService
from app.llm.tasks import refine_scan_with_ai
from app.modules.auth.deps import get_current_user, get_llm_service, get_storage
from app.vision.color_oklch import hex_to_oklch_color
from app.vision.fashion_clip import (
    SLOT_CATEGORIES,
    BodySlot,
    PatternLiteral,
    SeasonLiteral,
    WeatherTraitLiteral,
)

router = APIRouter(tags=["closet"])

GarmentStatus = Literal["active", "archived"]


class ColorSwatchIn(BaseModel):
    hex: str = Field(pattern=r"^#[0-9a-fA-F]{6}$")
    ratio: float = Field(gt=0.0, le=1.0)
    l: float | None = None
    c: float | None = None
    h: float | None = None
    family: str | None = None
    is_neutral: bool | None = None


def normalize_colors(colors: list[ColorSwatchIn]) -> list[dict[str, Any]]:
    total = sum(swatch.ratio for swatch in colors)
    if total <= 0:
        raise HTTPException(status_code=422, detail="Color ratios must sum to a positive value")
    return [hex_to_oklch_color(swatch.hex, swatch.ratio / total) for swatch in colors]


def validate_slot_category(slot: str, category: str) -> None:
    if category not in SLOT_CATEGORIES.get(slot, ()):
        raise HTTPException(
            status_code=422,
            detail=f"Category '{category}' is not valid for slot '{slot}'",
        )


class GarmentOut(BaseModel):
    id: uuid.UUID
    user_id: uuid.UUID
    name: str
    brand: str | None = None
    slot: str
    category: str
    colors_json: list[dict[str, Any]]
    primary_l: float
    primary_c: float
    primary_h: float
    primary_is_neutral: bool
    pattern: str
    formality: int
    warmth_weight: int
    weather_traits_json: list[str]
    seasons_json: list[str]
    purchase_price_cents: int | None = None
    is_available: bool
    status: str
    original_image_key: str
    cutout_image_key: str
    thumb_image_key: str
    source_url: str | None = None
    scan_confidence: float
    created_at: datetime
    updated_at: datetime

    model_config = {"from_attributes": True}


class GarmentPatchIn(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=160)
    brand: str | None = Field(default=None, max_length=120)
    slot: BodySlot | None = None
    category: str | None = None
    colors: list[ColorSwatchIn] | None = Field(default=None, min_length=1, max_length=3)
    pattern: PatternLiteral | None = None
    formality: int | None = Field(default=None, ge=1, le=5)
    warmth_weight: int | None = Field(default=None, ge=1, le=5)
    weather_traits: list[WeatherTraitLiteral] | None = None
    seasons: list[SeasonLiteral] | None = None
    purchase_price_cents: int | None = Field(default=None, ge=0)
    is_available: bool | None = None
    status: GarmentStatus | None = None


@router.get("/garments", response_model=list[GarmentOut])
async def list_garments(
    slot: BodySlot | None = None,
    category: str | None = None,
    is_available: bool | None = None,
    status: GarmentStatus = "active",
    q: str | None = None,
    season: SeasonLiteral | None = None,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
) -> list[GarmentOut]:
    stmt = select(Garment).where(
        Garment.user_id == current_user.id,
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
    return [GarmentOut.model_validate(row) for row in rows]


@router.get("/garments/{garment_id}", response_model=GarmentOut)
async def get_garment(
    garment_id: uuid.UUID,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
) -> GarmentOut:
    garment = await get_owned(session, Garment, garment_id, current_user.id)
    return GarmentOut.model_validate(garment)


@router.patch("/garments/{garment_id}", response_model=GarmentOut)
async def patch_garment(
    garment_id: uuid.UUID,
    payload: GarmentPatchIn,
    request: Request,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
) -> GarmentOut:
    garment = await get_owned(session, Garment, garment_id, current_user.id)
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
    events = getattr(request.app.state, "events", None)
    if events is not None:
        await events.emit("garment.updated", user_id=current_user.id, garment_id=garment.id)
    return GarmentOut.model_validate(garment)


class GarmentRefineOut(BaseModel):
    ai_status: str
    attributes: dict[str, Any]


@router.post("/garments/{garment_id}/refine-ai", response_model=GarmentRefineOut)
async def refine_garment_ai(
    garment_id: uuid.UUID,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
    storage: StorageBackend = Depends(get_storage),
    llm: LLMService = Depends(get_llm_service),
) -> GarmentRefineOut:
    garment = await get_owned(session, Garment, garment_id, current_user.id)
    try:
        cutout_webp = await storage.get(garment.cutout_image_key)
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=404, detail="Garment cutout image not found") from exc

    current_attrs: dict[str, Any] = {
        "slot": garment.slot,
        "category": garment.category,
        "pattern": garment.pattern,
        "formality": garment.formality,
        "warmth_weight": garment.warmth_weight,
        "weather_traits": list(garment.weather_traits_json or []),
        "seasons": list(garment.seasons_json or []),
    }
    updated_attrs, ai_status = await refine_scan_with_ai(
        llm, session, current_user, cutout_webp, current_attrs
    )
    return GarmentRefineOut(
        ai_status=ai_status,
        attributes=updated_attrs if updated_attrs is not None else current_attrs,
    )


@router.delete("/garments/{garment_id}", status_code=204)
async def delete_garment(
    garment_id: uuid.UUID,
    request: Request,
    hard: bool = False,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
    storage: StorageBackend = Depends(get_storage),
) -> Response:
    garment = await get_owned(session, Garment, garment_id, current_user.id)
    if not hard:
        garment.status = "archived"
        await session.commit()
        events = getattr(request.app.state, "events", None)
        if events is not None:
            await events.emit("garment.archived", user_id=current_user.id, garment_id=garment.id)
        return Response(status_code=204)

    image_keys = (garment.original_image_key, garment.cutout_image_key, garment.thumb_image_key)
    await session.delete(garment)
    try:
        await session.commit()
    except IntegrityError as exc:
        await session.rollback()
        raise HTTPException(
            status_code=409,
            detail="Garment is referenced by a saved outfit",
        ) from exc

    for key in image_keys:
        await storage.delete(key)
    return Response(status_code=204)


@router.get("/blobs/{key:path}")
async def get_blob(
    key: str,
    request: Request,
    current_user: User = Depends(get_current_user),
    storage: StorageBackend = Depends(get_storage),
) -> Response:
    if key.split("/", 1)[0] != str(current_user.id):
        raise HTTPException(status_code=404, detail="Not found")
    try:
        data = await storage.get(key)
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=404, detail="Not found") from exc

    etag = f'"{hashlib.sha256(data).hexdigest()[:16]}"'
    headers = {"ETag": etag, "Cache-Control": "private, no-cache"}
    if_none_match = request.headers.get("If-None-Match")
    if if_none_match is not None and (
        if_none_match.strip() == "*"
        or any(tag.strip() == etag for tag in if_none_match.split(","))
    ):
        return Response(status_code=304, headers=headers)
    return Response(content=data, media_type="image/webp", headers=headers)
