from __future__ import annotations

import asyncio
import uuid
from datetime import datetime, timedelta, timezone
from io import BytesIO
from typing import Any, Literal

from PIL import Image
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import Settings
from app.core.events import DomainEventBus
from app.core.garment import (
    GarmentAttributesIn,
    GarmentAttributesPatch,
    GarmentNotFoundError,
    GarmentValidationError,
    default_candidate_name,
    delete_blobs_best_effort,
    get_owned_or_raise,
    merge_scan_attributes,
    validate_slot_category,
)
from app.core.storage import StorageBackend
from app.db.models import Garment, StagedScan, User
from app.llm.client import LLMService
from app.llm.tasks import refine_scan_with_ai
from app.vision.ingest import fetch_image_from_url, sanitize_image
from app.vision.pipeline import run_scan_pipeline

ScanMode = Literal["closet_draft", "buy_or_not"]
SourceType = Literal["camera", "upload", "url"]
SCAN_TTL = timedelta(hours=24)
AUTO_REFINE_THRESHOLD = 0.62


def _as_utc(dt: datetime) -> datetime:
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


def _load_image_bytes(raw: bytes) -> Image.Image:
    with Image.open(BytesIO(raw)) as img:
        img.load()
        return img.copy()


async def _maybe_auto_refine(
    llm: LLMService,
    session: AsyncSession,
    user: User,
    cutout_webp: bytes,
    attrs: dict[str, Any],
    scan_confidence: float,
) -> tuple[dict[str, Any], str, bool]:
    if scan_confidence >= AUTO_REFINE_THRESHOLD:
        return attrs, "disabled", False
    updated_attrs, ai_status = await refine_scan_with_ai(
        llm, session, user, cutout_webp, attrs
    )
    if updated_attrs:
        attrs = {**attrs, **updated_attrs}
    return attrs, ai_status, ai_status == "enhanced"


async def get_active_scan(
    session: AsyncSession,
    scan_id: uuid.UUID,
    user_id: uuid.UUID,
    *,
    now: datetime | None = None,
) -> StagedScan:
    scan = await get_owned_or_raise(session, StagedScan, scan_id, user_id)
    cutoff = _as_utc(now) if now is not None else datetime.now(timezone.utc)
    if _as_utc(scan.expires_at) <= cutoff:
        raise GarmentNotFoundError("Not found")
    return scan


async def create_staged_scan(
    session: AsyncSession,
    storage: StorageBackend,
    settings: Settings,
    llm: LLMService,
    user: User,
    *,
    raw_bytes: bytes | None = None,
    source_url: str | None = None,
    mode: ScanMode = "closet_draft",
    source_type: SourceType | None = None,
    crop_box: dict[str, float] | None = None,
) -> tuple[StagedScan, str]:
    clean_url = source_url.strip() if source_url and source_url.strip() else None
    has_bytes = raw_bytes is not None
    if has_bytes == (clean_url is not None):
        raise GarmentValidationError("Provide exactly one of 'file' or 'source_url'")

    candidate_urls: list[str] = []
    if raw_bytes is not None:
        resolved_source_type: SourceType = source_type or "upload"
    else:
        assert clean_url is not None
        raw_bytes, candidate_urls = await fetch_image_from_url(clean_url)
        resolved_source_type = source_type or "url"

    original_img, original_webp = await asyncio.to_thread(sanitize_image, raw_bytes)
    draft = await run_scan_pipeline(
        original_img,
        crop_box,
        models_dir=settings.models_dir,
        vision_backend=settings.vision_backend,
        vision_threads=settings.vision_threads,
    )

    scan_id = uuid.uuid4()
    prefix = f"{user.id}/{scan_id}"
    orig_key = f"{prefix}/orig.webp"
    cutout_key = f"{prefix}/cutout.webp"
    thumb_key = f"{prefix}/thumb.webp"

    await storage.put(orig_key, original_webp, content_type="image/webp")
    await storage.put(cutout_key, draft.cutout_webp, content_type="image/webp")
    await storage.put(thumb_key, draft.thumb_webp, content_type="image/webp")

    attrs = dict(draft.extracted_attributes)
    if clean_url is not None and candidate_urls:
        attrs["candidate_image_urls"] = candidate_urls

    attrs, ai_status, llm_refined = await _maybe_auto_refine(
        llm, session, user, draft.cutout_webp, attrs, draft.scan_confidence
    )

    scan = StagedScan(
        id=scan_id,
        user_id=user.id,
        mode=mode,
        source_type=resolved_source_type,
        source_url=clean_url,
        crop_box_json=crop_box,
        original_image_key=orig_key,
        cutout_image_key=cutout_key,
        thumb_image_key=thumb_key,
        extracted_attributes_json=attrs,
        scan_confidence=draft.scan_confidence,
        llm_refined=llm_refined,
        embedding=draft.embedding,
        expires_at=datetime.now(timezone.utc) + SCAN_TTL,
    )
    session.add(scan)
    await session.commit()
    await session.refresh(scan)
    return scan, ai_status


async def recrop_staged_scan(
    session: AsyncSession,
    storage: StorageBackend,
    settings: Settings,
    llm: LLMService,
    user: User,
    scan_id: uuid.UUID,
    *,
    crop_box: dict[str, float] | None,
) -> tuple[StagedScan, str]:
    scan = await get_active_scan(session, scan_id, user.id)
    try:
        orig_bytes = await storage.get(scan.original_image_key)
    except (FileNotFoundError, ValueError) as exc:
        raise GarmentNotFoundError("Original scan image not found") from exc

    original_img = await asyncio.to_thread(_load_image_bytes, orig_bytes)
    draft = await run_scan_pipeline(
        original_img,
        crop_box,
        models_dir=settings.models_dir,
        vision_backend=settings.vision_backend,
        vision_threads=settings.vision_threads,
    )

    await storage.put(scan.cutout_image_key, draft.cutout_webp, content_type="image/webp")
    await storage.put(scan.thumb_image_key, draft.thumb_webp, content_type="image/webp")

    attrs = dict(draft.extracted_attributes)
    prev_candidates = (scan.extracted_attributes_json or {}).get("candidate_image_urls")
    if prev_candidates:
        attrs["candidate_image_urls"] = prev_candidates

    attrs, ai_status, llm_refined = await _maybe_auto_refine(
        llm, session, user, draft.cutout_webp, attrs, draft.scan_confidence
    )

    scan.crop_box_json = crop_box
    scan.extracted_attributes_json = attrs
    scan.scan_confidence = draft.scan_confidence
    scan.llm_refined = llm_refined
    scan.embedding = draft.embedding

    await session.commit()
    await session.refresh(scan)
    return scan, ai_status


async def refine_staged_scan_ai(
    session: AsyncSession,
    storage: StorageBackend,
    llm: LLMService,
    user: User,
    scan_id: uuid.UUID,
) -> tuple[StagedScan, str]:
    scan = await get_active_scan(session, scan_id, user.id)
    try:
        cutout_webp = await storage.get(scan.cutout_image_key)
    except (FileNotFoundError, ValueError) as exc:
        raise GarmentNotFoundError("Scan cutout image not found") from exc

    updated_attrs, ai_status = await refine_scan_with_ai(
        llm, session, user, cutout_webp, dict(scan.extracted_attributes_json or {})
    )
    if updated_attrs:
        scan.extracted_attributes_json = {
            **(scan.extracted_attributes_json or {}),
            **updated_attrs,
        }
        scan.llm_refined = True
        await session.commit()
        await session.refresh(scan)
    return scan, ai_status


async def save_scan_evaluation(
    session: AsyncSession,
    scan: StagedScan,
    *,
    verdict: dict[str, Any],
    merged_attrs: dict[str, Any] | None = None,
) -> None:
    if merged_attrs is not None:
        scan.extracted_attributes_json = merged_attrs
    scan.buy_not_verdict_json = verdict
    await session.commit()


async def copy_scan_blobs(
    storage: StorageBackend,
    scan: StagedScan,
    dst_cutout: str,
    dst_thumb: str,
) -> None:
    try:
        cutout_bytes = await storage.get(scan.cutout_image_key)
        thumb_bytes = await storage.get(scan.thumb_image_key)
    except (FileNotFoundError, ValueError) as exc:
        raise GarmentNotFoundError("Scan images not found") from exc

    await storage.put(dst_cutout, cutout_bytes, content_type="image/webp")
    await storage.put(dst_thumb, thumb_bytes, content_type="image/webp")


async def discard_staged_scan(
    session: AsyncSession,
    storage: StorageBackend,
    scan_id: uuid.UUID,
    user_id: uuid.UUID,
) -> None:
    scan = await get_owned_or_raise(session, StagedScan, scan_id, user_id)
    blob_keys = (scan.original_image_key, scan.cutout_image_key, scan.thumb_image_key)
    await session.delete(scan)
    await session.commit()
    await delete_blobs_best_effort(storage, blob_keys)


async def purge_expired_staged_scans(
    session: AsyncSession,
    storage: StorageBackend,
    *,
    now: datetime | None = None,
) -> int:
    """Delete expired StagedScan rows and best-effort remove their blobs."""
    cutoff = _as_utc(now) if now is not None else datetime.now(timezone.utc)
    rows = list(
        (await session.scalars(select(StagedScan).where(StagedScan.expires_at <= cutoff))).all()
    )
    if not rows:
        return 0
    blob_keys: list[str] = []
    for scan in rows:
        blob_keys.extend((scan.original_image_key, scan.cutout_image_key, scan.thumb_image_key))
        await session.delete(scan)
    await session.commit()
    await delete_blobs_best_effort(storage, blob_keys)
    return len(rows)


async def promote_staged_scan(
    session: AsyncSession,
    scan_id: uuid.UUID,
    user_id: uuid.UUID,
    *,
    commit: GarmentAttributesIn | None = None,
    overrides: GarmentAttributesPatch | None = None,
    events: DomainEventBus | None = None,
) -> Garment:
    """Transactionally promote an active StagedScan to a Garment."""
    scan = await get_active_scan(session, scan_id, user_id)

    override_dict: dict[str, Any] = {}
    if commit is not None:
        override_dict = {
            "name": commit.name,
            "brand": commit.brand,
            "slot": commit.slot,
            "category": commit.category,
            "colors": commit.colors,
            "pattern": commit.pattern,
            "formality": commit.formality,
            "warmth_weight": commit.warmth_weight,
            "weather_traits": commit.weather_traits,
            "purchase_price_cents": commit.purchase_price_cents,
        }
        if commit.seasons is not None:
            override_dict["seasons"] = commit.seasons
    elif overrides is not None:
        for field in overrides.model_fields_set:
            override_dict[field] = getattr(overrides, field)

    merged = merge_scan_attributes(scan.extracted_attributes_json, override_dict or None)
    validate_slot_category(merged["slot"], merged["category"])

    colors = merged["colors"]
    primary = colors[0]
    raw_name = override_dict.get("name")
    name = (
        raw_name.strip()
        if isinstance(raw_name, str) and raw_name.strip()
        else str(merged.get("name") or default_candidate_name(merged["category"], colors))
    )
    raw_brand = merged.get("brand")
    brand = raw_brand.strip() if isinstance(raw_brand, str) else None

    garment = Garment(
        id=uuid.uuid4(),
        user_id=user_id,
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
        seasons_json=list(merged["seasons"]),
        purchase_price_cents=merged.get("purchase_price_cents"),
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
    if events is not None:
        await events.emit("garment.created", user_id=user_id, garment_id=garment.id)
    return garment
