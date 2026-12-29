import uuid
from datetime import datetime
from typing import Any

from fastapi import APIRouter, Body, Depends, Request, Response
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.garment import (
    GarmentAttributesPatch,
    GarmentOut,
    default_candidate_name,
    delete_blobs_best_effort,
    merge_scan_attributes,
    normalize_colors,
    validate_slot_category,
)
from app.core.storage import StorageBackend
from app.db.models import StagedScan, User, WishlistItem
from app.db.session import get_owned, get_session
from app.llm.client import LLMService
from app.llm.tasks import generate_buy_not_stylist_note
from app.modules.auth.deps import get_current_user, get_llm_service, get_storage
from app.modules.buy_or_not.engine import (
    build_candidate_from_scan,
    evaluate_buy_or_not,
)
from app.modules.closet import service as closet_service
from app.modules.scanner import service as scanner_service

router = APIRouter(tags=["buy_or_not"])


class BuyOrNotEvaluateIn(BaseModel):
    attribute_overrides: GarmentAttributesPatch | None = None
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
    attribute_overrides: GarmentAttributesPatch | None = None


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


def _overrides_to_dict(overrides: GarmentAttributesPatch | None) -> dict[str, Any] | None:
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
    closet = await closet_service.list_garments(session, user.id, status="active")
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
    scan = await scanner_service.get_active_scan(session, scan_id, current_user.id)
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

    await scanner_service.save_scan_evaluation(
        session,
        scan,
        verdict=verdict,
        merged_attrs=merged_attrs if overrides_dict else None,
    )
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
    scan = await scanner_service.get_active_scan(session, scan_id, current_user.id)
    overrides_dict = _overrides_to_dict(payload.attribute_overrides if payload else None)

    if scan.buy_not_verdict_json is None or overrides_dict:
        verdict, merged_attrs = await _run_evaluation(
            request, session, current_user, scan, overrides_dict
        )
        await scanner_service.save_scan_evaluation(
            session,
            scan,
            verdict=verdict,
            merged_attrs=merged_attrs if overrides_dict else None,
        )
    else:
        verdict = dict(scan.buy_not_verdict_json)
        merged_attrs = merge_scan_attributes(scan.extracted_attributes_json)

    wishlist_id = uuid.uuid4()
    dst_cutout = f"{current_user.id}/wishlist/{wishlist_id}/cutout.webp"
    dst_thumb = f"{current_user.id}/wishlist/{wishlist_id}/thumb.webp"
    await scanner_service.copy_scan_blobs(storage, scan, dst_cutout, dst_thumb)

    colors = merged_attrs["colors"]
    item_name = (
        payload.name.strip()
        if payload and payload.name
        else str(merged_attrs.get("name") or default_candidate_name(merged_attrs["category"], colors))
    )
    price_cents = (
        payload.price_cents
        if payload and payload.price_cents is not None
        else merged_attrs.get("purchase_price_cents")
    )
    currency = payload.currency.upper() if payload and payload.currency else "USD"
    source_url = payload.source_url.strip() if payload and payload.source_url else scan.source_url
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
    payload: GarmentAttributesPatch | None = Body(default=None),
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
) -> GarmentOut:
    garment = await scanner_service.promote_staged_scan(
        session,
        scan_id,
        current_user.id,
        overrides=payload,
        events=getattr(request.app.state, "events", None),
    )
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
    await delete_blobs_best_effort(storage, blob_keys)
    return Response(status_code=204)
