import asyncio
import json
import uuid
from datetime import datetime, timedelta, timezone
from io import BytesIO
from typing import Any, Literal

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.responses import JSONResponse
from PIL import Image
from pydantic import BaseModel, Field, ValidationError
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import Settings
from app.core.storage import StorageBackend
from app.db.models import Garment, StagedScan, User
from app.db.session import get_owned, get_session
from app.llm.client import LLMService
from app.llm.tasks import refine_scan_with_ai
from app.modules.auth.deps import get_current_user, get_llm_service, get_settings, get_storage
from app.modules.closet.router import (
    ColorSwatchIn,
    GarmentOut,
    normalize_colors,
    validate_slot_category,
)
from app.vision.fashion_clip import (
    BodySlot,
    PatternLiteral,
    SeasonLiteral,
    WeatherTraitLiteral,
    default_seasons_for_warmth,
)
from app.vision.ingest import (
    MAX_UPLOAD_BYTES,
    IngestError,
    fetch_image_from_url,
    sanitize_image,
)
from app.vision.pipeline import run_scan_pipeline

router = APIRouter(tags=["scanner"])

ScanMode = Literal["closet_draft", "buy_or_not"]
SourceType = Literal["camera", "upload", "url"]
_SCAN_TTL = timedelta(hours=24)


class CropBox(BaseModel):
    x: float = Field(ge=0.0, lt=1.0)
    y: float = Field(ge=0.0, lt=1.0)
    w: float = Field(ge=0.05, le=1.0)
    h: float = Field(ge=0.05, le=1.0)


class CropPatchIn(BaseModel):
    crop_box: CropBox | None = None


class ScanCommitIn(BaseModel):
    name: str = Field(min_length=1, max_length=160)
    brand: str | None = Field(default=None, max_length=120)
    slot: BodySlot
    category: str
    colors: list[ColorSwatchIn] = Field(min_length=1, max_length=3)
    pattern: PatternLiteral = "solid"
    formality: int = Field(ge=1, le=5)
    warmth_weight: int = Field(ge=1, le=5)
    weather_traits: list[WeatherTraitLiteral] = Field(default_factory=list)
    seasons: list[SeasonLiteral] | None = None
    purchase_price_cents: int | None = Field(default=None, ge=0)


class StagedScanOut(BaseModel):
    id: uuid.UUID
    user_id: uuid.UUID
    mode: str
    source_type: str
    source_url: str | None = None
    crop_box_json: dict[str, Any] | None = None
    original_image_key: str
    cutout_image_key: str
    thumb_image_key: str
    extracted_attributes_json: dict[str, Any]
    scan_confidence: float
    llm_refined: bool
    buy_not_verdict_json: dict[str, Any] | None = None
    expires_at: datetime
    created_at: datetime
    ai_status: str = "disabled"

    model_config = {"from_attributes": True}


def _as_utc(dt: datetime) -> datetime:
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


def _ingest_error_response(exc: IngestError) -> JSONResponse:
    return JSONResponse(status_code=422, content={"detail": exc.detail, "code": exc.code})


def _to_scan_out(scan: StagedScan, ai_status: str = "disabled") -> StagedScanOut:
    return StagedScanOut.model_validate(scan).model_copy(update={"ai_status": ai_status})


async def _get_active_scan(
    session: AsyncSession,
    scan_id: uuid.UUID,
    user_id: uuid.UUID,
) -> StagedScan:
    scan = await get_owned(session, StagedScan, scan_id, user_id)
    if _as_utc(scan.expires_at) <= datetime.now(timezone.utc):
        raise HTTPException(status_code=404, detail="Not found")
    return scan


def _load_image_bytes(raw: bytes) -> Image.Image:
    with Image.open(BytesIO(raw)) as img:
        img.load()
        return img.copy()


@router.post("/scans", response_model=StagedScanOut, status_code=201)
async def create_scan(
    file: UploadFile | None = File(default=None),
    source_url: str | None = Form(default=None),
    mode: ScanMode = Form(default="closet_draft"),
    source_type: SourceType | None = Form(default=None),
    crop_box: str | None = Form(default=None),
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
    storage: StorageBackend = Depends(get_storage),
    settings: Settings = Depends(get_settings),
    llm: LLMService = Depends(get_llm_service),
) -> StagedScanOut | JSONResponse:
    clean_url = source_url.strip() if source_url and source_url.strip() else None
    has_file = file is not None
    if has_file == (clean_url is not None):
        raise HTTPException(
            status_code=422,
            detail="Provide exactly one of 'file' or 'source_url'",
        )

    crop_dict: dict[str, float] | None = None
    if crop_box is not None and crop_box.strip():
        try:
            parsed = CropBox.model_validate(json.loads(crop_box))
        except (ValueError, ValidationError) as exc:
            raise HTTPException(status_code=422, detail="Invalid crop_box JSON") from exc
        crop_dict = parsed.model_dump()

    candidate_urls: list[str] = []
    try:
        if file is not None:
            raw_bytes = await file.read(MAX_UPLOAD_BYTES + 1)
            resolved_source_type: SourceType = source_type or "upload"
        else:
            assert clean_url is not None
            raw_bytes, candidate_urls = await fetch_image_from_url(clean_url)
            resolved_source_type = source_type or "url"

        original_img, original_webp = await asyncio.to_thread(sanitize_image, raw_bytes)
        draft = await run_scan_pipeline(
            original_img,
            crop_dict,
            models_dir=settings.models_dir,
            vision_backend=settings.vision_backend,
            vision_threads=settings.vision_threads,
        )
    except IngestError as exc:
        return _ingest_error_response(exc)

    scan_id = uuid.uuid4()
    prefix = f"{current_user.id}/{scan_id}"
    orig_key = f"{prefix}/orig.webp"
    cutout_key = f"{prefix}/cutout.webp"
    thumb_key = f"{prefix}/thumb.webp"

    await storage.put(orig_key, original_webp, content_type="image/webp")
    await storage.put(cutout_key, draft.cutout_webp, content_type="image/webp")
    await storage.put(thumb_key, draft.thumb_webp, content_type="image/webp")

    attrs = dict(draft.extracted_attributes)
    if clean_url is not None and candidate_urls:
        attrs["candidate_image_urls"] = candidate_urls

    ai_status = "disabled"
    llm_refined = False
    if draft.scan_confidence < 0.62:
        updated_attrs, ai_status = await refine_scan_with_ai(
            llm, session, current_user, draft.cutout_webp, attrs
        )
        if updated_attrs:
            attrs = {**attrs, **updated_attrs}
        if ai_status == "enhanced":
            llm_refined = True

    scan = StagedScan(
        id=scan_id,
        user_id=current_user.id,
        mode=mode,
        source_type=resolved_source_type,
        source_url=clean_url,
        crop_box_json=crop_dict,
        original_image_key=orig_key,
        cutout_image_key=cutout_key,
        thumb_image_key=thumb_key,
        extracted_attributes_json=attrs,
        scan_confidence=draft.scan_confidence,
        llm_refined=llm_refined,
        embedding=draft.embedding,
        expires_at=datetime.now(timezone.utc) + _SCAN_TTL,
    )
    session.add(scan)
    await session.commit()
    await session.refresh(scan)
    return _to_scan_out(scan, ai_status=ai_status)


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
    for key in blob_keys:
        try:
            await storage.delete(key)
        except Exception:
            pass
    return len(rows)


@router.get("/scans/{scan_id}", response_model=StagedScanOut)
async def get_scan(
    scan_id: uuid.UUID,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
) -> StagedScanOut:
    scan = await _get_active_scan(session, scan_id, current_user.id)
    return _to_scan_out(scan, ai_status="disabled")


@router.delete("/scans/{scan_id}", status_code=204)
async def discard_scan(
    scan_id: uuid.UUID,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
    storage: StorageBackend = Depends(get_storage),
) -> Response:
    scan = await get_owned(session, StagedScan, scan_id, current_user.id)
    blob_keys = (scan.original_image_key, scan.cutout_image_key, scan.thumb_image_key)
    await session.delete(scan)
    await session.commit()
    for key in blob_keys:
        try:
            await storage.delete(key)
        except Exception:
            pass
    return Response(status_code=204)


@router.patch("/scans/{scan_id}/crop", response_model=StagedScanOut)
async def patch_scan_crop(
    scan_id: uuid.UUID,
    payload: CropPatchIn,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
    storage: StorageBackend = Depends(get_storage),
    settings: Settings = Depends(get_settings),
    llm: LLMService = Depends(get_llm_service),
) -> StagedScanOut | JSONResponse:
    scan = await _get_active_scan(session, scan_id, current_user.id)
    crop_dict = payload.crop_box.model_dump() if payload.crop_box is not None else None

    try:
        orig_bytes = await storage.get(scan.original_image_key)
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=404, detail="Original scan image not found") from exc

    original_img = await asyncio.to_thread(_load_image_bytes, orig_bytes)
    try:
        draft = await run_scan_pipeline(
            original_img,
            crop_dict,
            models_dir=settings.models_dir,
            vision_backend=settings.vision_backend,
            vision_threads=settings.vision_threads,
        )
    except IngestError as exc:
        return _ingest_error_response(exc)

    await storage.put(scan.cutout_image_key, draft.cutout_webp, content_type="image/webp")
    await storage.put(scan.thumb_image_key, draft.thumb_webp, content_type="image/webp")

    attrs = dict(draft.extracted_attributes)
    prev_candidates = (scan.extracted_attributes_json or {}).get("candidate_image_urls")
    if prev_candidates:
        attrs["candidate_image_urls"] = prev_candidates

    ai_status = "disabled"
    llm_refined = False
    if draft.scan_confidence < 0.62:
        updated_attrs, ai_status = await refine_scan_with_ai(
            llm, session, current_user, draft.cutout_webp, attrs
        )
        if updated_attrs:
            attrs = {**attrs, **updated_attrs}
        if ai_status == "enhanced":
            llm_refined = True

    scan.crop_box_json = crop_dict
    scan.extracted_attributes_json = attrs
    scan.scan_confidence = draft.scan_confidence
    scan.llm_refined = llm_refined
    scan.embedding = draft.embedding

    await session.commit()
    await session.refresh(scan)
    return _to_scan_out(scan, ai_status=ai_status)


@router.post("/scans/{scan_id}/refine-ai", response_model=StagedScanOut)
async def refine_scan_ai(
    scan_id: uuid.UUID,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
    storage: StorageBackend = Depends(get_storage),
    llm: LLMService = Depends(get_llm_service),
) -> StagedScanOut:
    scan = await _get_active_scan(session, scan_id, current_user.id)
    try:
        cutout_webp = await storage.get(scan.cutout_image_key)
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=404, detail="Scan cutout image not found") from exc

    updated_attrs, ai_status = await refine_scan_with_ai(
        llm, session, current_user, cutout_webp, dict(scan.extracted_attributes_json or {})
    )
    if updated_attrs:
        scan.extracted_attributes_json = {
            **(scan.extracted_attributes_json or {}),
            **updated_attrs,
        }
        scan.llm_refined = True
        await session.commit()
        await session.refresh(scan)
    return _to_scan_out(scan, ai_status=ai_status)


@router.post("/scans/{scan_id}/commit", response_model=GarmentOut, status_code=201)
async def commit_scan(
    scan_id: uuid.UUID,
    payload: ScanCommitIn,
    request: Request,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
) -> GarmentOut:
    scan = await _get_active_scan(session, scan_id, current_user.id)
    validate_slot_category(payload.slot, payload.category)

    colors = normalize_colors(payload.colors)
    primary = colors[0]
    seasons = (
        list(payload.seasons)
        if payload.seasons is not None
        else default_seasons_for_warmth(payload.warmth_weight)
    )

    garment = Garment(
        id=uuid.uuid4(),
        user_id=current_user.id,
        name=payload.name.strip(),
        brand=payload.brand.strip() if payload.brand is not None else None,
        slot=payload.slot,
        category=payload.category,
        colors_json=colors,
        primary_l=primary["l"],
        primary_c=primary["c"],
        primary_h=primary["h"],
        primary_is_neutral=primary["is_neutral"],
        pattern=payload.pattern,
        formality=payload.formality,
        warmth_weight=payload.warmth_weight,
        weather_traits_json=list(payload.weather_traits),
        seasons_json=seasons,
        purchase_price_cents=payload.purchase_price_cents,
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
