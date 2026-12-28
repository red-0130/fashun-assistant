import uuid
from datetime import datetime
from typing import Any

from fastapi import APIRouter, Body, Depends, HTTPException, Request, Response
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.storage import StorageBackend
from app.db.models import Garment, StagedScan, User, WishlistItem
from app.db.session import get_owned, get_session
from app.llm.client import LLMService
from app.llm.tasks import generate_buy_not_stylist_note
from app.modules.auth.deps import get_current_user, get_llm_service, get_storage
from app.modules.buy_or_not.engine import (
    build_candidate_from_scan,
    default_candidate_name,
    evaluate_buy_or_not,
    merge_scan_attributes,
)
from app.modules.closet.router import (
    ColorSwatchIn,
    GarmentOut,
    normalize_colors,
    validate_slot_category,
)
from app.modules.scanner.router import _get_active_scan
from app.vision.fashion_clip import (
    BodySlot,
    PatternLiteral,
    SeasonLiteral,
    WeatherTraitLiteral,
    default_seasons_for_warmth,
)

router = APIRouter(tags=["buy_or_not"])


class AttributeOverridesIn(BaseModel):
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


class BuyOrNotEvaluateIn(BaseModel):
    attribute_overrides: AttributeOverridesIn | None = None
    include_ai_note: bool = True


class BuyOrNotVerdictOut(BaseModel):
    verdict: str
    verdict_reason: str
    buy_score: float
    unlocked_count: int
    sample_outfits: list[dict[str, Any]]
    duplicates: list[dict[str, Any]]
    redundancy_score: float
    gap_bonus: float
    gap_bonus_reason: str | None = None
    is_bootstrapping: bool
    pairwise_compatibility: list[dict[str, Any]]
    score_breakdown: dict[str, Any]
    stylist_note: str | None = None
    ai_status: str = "disabled"


class WishlistCreateIn(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=160)
    price_cents: int | None = Field(default=None, ge=0)
    currency: str = Field(default="USD", min_length=3, max_length=3)
    source_url: str | None = Field(default=None, max_length=1024)
    notes: str | None = None
    attribute_overrides: AttributeOverridesIn | None = None


class WishlistItemOut(BaseModel):
    id: uuid.UUID
    user_id: uuid.UUID
    name: str
    slot: str
    category: str
    colors_json: list[dict[str, Any]]
    attributes_json: dict[str, Any]
    cutout_image_key: str
    thumb_image_key: str
    source_url: str | None = None
    price_cents: int | None = None
    currency: str | None = "USD"
    verdict_snapshot_json: dict[str, Any]
    notes: str | None = None
    created_at: datetime

    model_config = {"from_attributes": True}


class PromoteScanIn(BaseModel):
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


def _overrides_to_dict(overrides: AttributeOverridesIn | None) -> dict[str, Any] | None:
    if overrides is None:
        return None
    data = overrides.model_dump(exclude_unset=True)
    if "colors" in data and overrides.colors is not None:
        data["colors"] = normalize_colors(overrides.colors)
    return data


def _user_context(user: User) -> dict[str, Any]:
    return {
        "user_id": user.id,
        "default_lat": user.default_lat,
        "default_lon": user.default_lon,
        "default_timezone": user.default_timezone,
    }


async def _load_active_closet(session: AsyncSession, user_id: uuid.UUID) -> list[Garment]:
    return list(
        (
            await session.scalars(
                select(Garment).where(Garment.user_id == user_id, Garment.status == "active")
            )
        ).all()
    )


async def _run_evaluation(
    request: Request,
    session: AsyncSession,
    user: User,
    scan: StagedScan,
    overrides_dict: dict[str, Any] | None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    merged = merge_scan_attributes(scan.extracted_attributes_json, overrides_dict)
    validate_slot_category(merged["slot"], merged["category"])
    candidate, merged_attrs = build_candidate_from_scan(scan, overrides_dict)
    closet = await _load_active_closet(session, user.id)
    verdict = await evaluate_buy_or_not(
        candidate,
        closet,
        request.app.state.registry,
        user_context=_user_context(user),
    )
    return verdict, merged_attrs


@router.post("/buy-or-not/{scan_id}/evaluate", response_model=BuyOrNotVerdictOut)
async def evaluate_scan(
    scan_id: uuid.UUID,
    request: Request,
    payload: BuyOrNotEvaluateIn | None = Body(default=None),
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
    llm: LLMService = Depends(get_llm_service),
) -> BuyOrNotVerdictOut:
    scan = await _get_active_scan(session, scan_id, current_user.id)
    overrides_dict = _overrides_to_dict(payload.attribute_overrides if payload else None)
    verdict, merged_attrs = await _run_evaluation(
        request, session, current_user, scan, overrides_dict
    )

    include_ai_note = True if payload is None else payload.include_ai_note
    if include_ai_note:
        stylist_note, ai_status = await generate_buy_not_stylist_note(
            llm, session, current_user, merged_attrs, verdict
        )
        verdict["stylist_note"] = stylist_note
        verdict["ai_status"] = ai_status

    if overrides_dict:
        scan.extracted_attributes_json = merged_attrs
    scan.buy_not_verdict_json = verdict
    await session.commit()
    return BuyOrNotVerdictOut.model_validate(verdict)


@router.post(
    "/buy-or-not/{scan_id}/wishlist",
    response_model=WishlistItemOut,
    status_code=201,
)
async def save_to_wishlist(
    scan_id: uuid.UUID,
    request: Request,
    payload: WishlistCreateIn | None = Body(default=None),
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
    storage: StorageBackend = Depends(get_storage),
) -> WishlistItemOut:
    scan = await _get_active_scan(session, scan_id, current_user.id)
    overrides_dict = _overrides_to_dict(payload.attribute_overrides if payload else None)

    if scan.buy_not_verdict_json is None or overrides_dict:
        verdict, merged_attrs = await _run_evaluation(
            request, session, current_user, scan, overrides_dict
        )
        scan.buy_not_verdict_json = verdict
        if overrides_dict:
            scan.extracted_attributes_json = merged_attrs
    else:
        verdict = dict(scan.buy_not_verdict_json)
        merged_attrs = merge_scan_attributes(scan.extracted_attributes_json)

    wishlist_id = uuid.uuid4()
    dst_cutout = f"{current_user.id}/wishlist/{wishlist_id}/cutout.webp"
    dst_thumb = f"{current_user.id}/wishlist/{wishlist_id}/thumb.webp"
    try:
        cutout_bytes = await storage.get(scan.cutout_image_key)
        thumb_bytes = await storage.get(scan.thumb_image_key)
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=404, detail="Scan images not found") from exc

    await storage.put(dst_cutout, cutout_bytes, content_type="image/webp")
    await storage.put(dst_thumb, thumb_bytes, content_type="image/webp")

    colors = merged_attrs["colors"]
    item_name = (
        payload.name.strip()
        if payload and payload.name
        else str(merged_attrs.get("name") or default_candidate_name(merged_attrs["category"], colors))
    )
    price_cents = payload.price_cents if payload and payload.price_cents is not None else merged_attrs.get("purchase_price_cents")
    currency = (payload.currency.upper() if payload and payload.currency else "USD")
    source_url = (payload.source_url.strip() if payload and payload.source_url else scan.source_url)
    notes = payload.notes if payload else None

    attributes_snapshot = {
        "pattern": merged_attrs["pattern"],
        "formality": merged_attrs["formality"],
        "warmth_weight": merged_attrs["warmth_weight"],
        "weather_traits": merged_attrs["weather_traits"],
        "seasons": merged_attrs["seasons"],
    }
    item = WishlistItem(
        id=wishlist_id,
        user_id=current_user.id,
        name=item_name,
        slot=merged_attrs["slot"],
        category=merged_attrs["category"],
        colors_json=colors,
        attributes_json=attributes_snapshot,
        cutout_image_key=dst_cutout,
        thumb_image_key=dst_thumb,
        source_url=source_url,
        price_cents=price_cents,
        currency=currency,
        verdict_snapshot_json=verdict,
        notes=notes,
        embedding=scan.embedding,
    )
    session.add(item)
    await session.commit()
    await session.refresh(item)
    return WishlistItemOut.model_validate(item)


@router.post("/buy-or-not/{scan_id}/promote", response_model=GarmentOut, status_code=201)
async def promote_to_closet(
    scan_id: uuid.UUID,
    request: Request,
    payload: PromoteScanIn | None = Body(default=None),
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
) -> GarmentOut:
    scan = await _get_active_scan(session, scan_id, current_user.id)
    overrides: dict[str, Any] = {}
    if payload is not None:
        overrides = payload.model_dump(exclude_unset=True)
        if "colors" in overrides and payload.colors is not None:
            overrides["colors"] = normalize_colors(payload.colors)

    merged = merge_scan_attributes(scan.extracted_attributes_json, overrides or None)
    validate_slot_category(merged["slot"], merged["category"])
    colors = merged["colors"]
    primary = colors[0]
    name = str(
        overrides.get("name").strip()
        if isinstance(overrides.get("name"), str) and overrides["name"].strip()
        else merged.get("name") or default_candidate_name(merged["category"], colors)
    )
    raw_brand = overrides["brand"] if "brand" in overrides else merged.get("brand")
    brand = raw_brand.strip() if isinstance(raw_brand, str) else None
    seasons = (
        list(overrides["seasons"])
        if "seasons" in overrides and overrides["seasons"] is not None
        else default_seasons_for_warmth(int(merged["warmth_weight"]))
    )

    garment = Garment(
        id=uuid.uuid4(),
        user_id=current_user.id,
        name=name,
        brand=brand,
        slot=merged["slot"],
        category=merged["category"],
        colors_json=colors,
        primary_l=float(primary["l"]),
        primary_c=float(primary["c"]),
        primary_h=float(primary["h"]),
        primary_is_neutral=bool(primary["is_neutral"]),
        pattern=merged["pattern"],
        formality=int(merged["formality"]),
        warmth_weight=int(merged["warmth_weight"]),
        weather_traits_json=list(merged["weather_traits"]),
        seasons_json=seasons,
        purchase_price_cents=(
            overrides["purchase_price_cents"]
            if "purchase_price_cents" in overrides
            else merged.get("purchase_price_cents")
        ),
        original_image_key=scan.original_image_key,
        cutout_image_key=scan.cutout_image_key,
        thumb_image_key=scan.thumb_image_key,
        source_url=scan.source_url,
        scan_confidence=scan.scan_confidence,
        embedding=scan.embedding,
    )
    session.add(garment)
    await session.delete(scan)
    await session.commit()
    await session.refresh(garment)

    events = getattr(request.app.state, "events", None)
    if events is not None:
        await events.emit("garment.created", user_id=current_user.id, garment_id=garment.id)
    return GarmentOut.model_validate(garment)


@router.get("/wishlist", response_model=list[WishlistItemOut])
async def list_wishlist(
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
) -> list[WishlistItemOut]:
    rows = list(
        (
            await session.scalars(
                select(WishlistItem)
                .where(WishlistItem.user_id == current_user.id)
                .order_by(WishlistItem.created_at.desc())
            )
        ).all()
    )
    return [WishlistItemOut.model_validate(row) for row in rows]


@router.delete("/wishlist/{wishlist_id}", status_code=204)
async def delete_wishlist_item(
    wishlist_id: uuid.UUID,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
    storage: StorageBackend = Depends(get_storage),
) -> Response:
    item = await get_owned(session, WishlistItem, wishlist_id, current_user.id)
    blob_keys = (item.cutout_image_key, item.thumb_image_key)
    await session.delete(item)
    await session.commit()
    for key in blob_keys:
        try:
            await storage.delete(key)
        except Exception:
            pass
    return Response(status_code=204)
