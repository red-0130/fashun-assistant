import json
import uuid
from datetime import datetime
from typing import Any

from fastapi import APIRouter, Depends, File, Form, HTTPException, Response, UploadFile
from pydantic import BaseModel, Field, ValidationError
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.garment import GarmentAttributesIn, GarmentOut
from app.core.storage import StorageBackend
from app.db.models import StagedScan, User
from app.db.session import get_session
from app.image_gen import ImageGenService
from app.llm import LLMService
from app.modules.auth.deps import (
    get_current_user,
    get_image_gen_service,
    get_llm_service,
    get_storage,
    get_vision_runtime,
)
from app.modules.scanner.service import (
    ScanMode,
    SourceType,
    create_staged_scan,
    discard_staged_scan,
    flatten_staged_scan,
    get_active_scan,
    promote_staged_scan,
    recrop_staged_scan,
    refine_staged_scan_ai,
    restore_staged_scan_original,
)
from app.vision import MAX_UPLOAD_BYTES, VisionRuntime

router = APIRouter(tags=["scanner"])


class CropBox(BaseModel):
    x: float = Field(ge=0.0, lt=1.0)
    y: float = Field(ge=0.0, lt=1.0)
    w: float = Field(ge=0.05, le=1.0)
    h: float = Field(ge=0.05, le=1.0)


class CropPatchIn(BaseModel):
    crop_box: CropBox | None = None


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
    image_flattened: bool = False
    extracted_attributes_json: dict[str, Any]
    scan_confidence: float
    llm_refined: bool
    buy_not_verdict_json: dict[str, Any] | None = None
    expires_at: datetime
    created_at: datetime
    ai_status: str = "disabled"

    model_config = {"from_attributes": True}


def _to_scan_out(scan: StagedScan, ai_status: str = "disabled") -> StagedScanOut:
    return StagedScanOut.model_validate(scan).model_copy(update={"ai_status": ai_status})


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
    vision: VisionRuntime = Depends(get_vision_runtime),
    llm: LLMService = Depends(get_llm_service),
) -> StagedScanOut:
    crop_dict: dict[str, float] | None = None
    if crop_box is not None and crop_box.strip():
        try:
            parsed = CropBox.model_validate(json.loads(crop_box))
        except (ValueError, ValidationError) as exc:
            raise HTTPException(status_code=422, detail="Invalid crop_box JSON") from exc
        crop_dict = parsed.model_dump()

    raw_bytes = await file.read(MAX_UPLOAD_BYTES + 1) if file is not None else None
    scan, ai_status = await create_staged_scan(
        session,
        storage,
        vision,
        llm,
        current_user,
        raw_bytes=raw_bytes,
        source_url=source_url,
        mode=mode,
        source_type=source_type,
        crop_box=crop_dict,
    )
    return _to_scan_out(scan, ai_status=ai_status)


@router.get("/scans/{scan_id}", response_model=StagedScanOut)
async def get_scan(
    scan_id: uuid.UUID,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
) -> StagedScanOut:
    scan = await get_active_scan(session, scan_id, current_user.id)
    return _to_scan_out(scan, ai_status="disabled")


@router.delete("/scans/{scan_id}", status_code=204)
async def discard_scan(
    scan_id: uuid.UUID,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
    storage: StorageBackend = Depends(get_storage),
) -> Response:
    await discard_staged_scan(session, storage, scan_id, current_user.id)
    return Response(status_code=204)


@router.patch("/scans/{scan_id}/crop", response_model=StagedScanOut)
async def patch_scan_crop(
    scan_id: uuid.UUID,
    payload: CropPatchIn,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
    storage: StorageBackend = Depends(get_storage),
    vision: VisionRuntime = Depends(get_vision_runtime),
    llm: LLMService = Depends(get_llm_service),
) -> StagedScanOut:
    crop_dict = payload.crop_box.model_dump() if payload.crop_box is not None else None
    scan, ai_status = await recrop_staged_scan(
        session, storage, vision, llm, current_user, scan_id, crop_box=crop_dict
    )
    return _to_scan_out(scan, ai_status=ai_status)


@router.post("/scans/{scan_id}/refine-ai", response_model=StagedScanOut)
async def refine_scan_ai(
    scan_id: uuid.UUID,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
    storage: StorageBackend = Depends(get_storage),
    llm: LLMService = Depends(get_llm_service),
) -> StagedScanOut:
    scan, ai_status = await refine_staged_scan_ai(session, storage, llm, current_user, scan_id)
    return _to_scan_out(scan, ai_status=ai_status)


@router.post("/scans/{scan_id}/flatten", response_model=StagedScanOut)
async def flatten_scan(
    scan_id: uuid.UUID,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
    storage: StorageBackend = Depends(get_storage),
    vision: VisionRuntime = Depends(get_vision_runtime),
    image_gen: ImageGenService = Depends(get_image_gen_service),
) -> StagedScanOut:
    scan = await flatten_staged_scan(session, storage, vision, image_gen, current_user, scan_id)
    return _to_scan_out(scan, ai_status="enhanced")


@router.post("/scans/{scan_id}/restore-original", response_model=StagedScanOut)
async def restore_scan_original(
    scan_id: uuid.UUID,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
    storage: StorageBackend = Depends(get_storage),
    vision: VisionRuntime = Depends(get_vision_runtime),
) -> StagedScanOut:
    scan = await restore_staged_scan_original(session, storage, vision, current_user, scan_id)
    return _to_scan_out(scan, ai_status="disabled")


@router.post("/scans/{scan_id}/commit", response_model=GarmentOut, status_code=201)
async def commit_scan(
    scan_id: uuid.UUID,
    payload: GarmentAttributesIn,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
) -> GarmentOut:
    garment = await promote_staged_scan(
        session,
        scan_id,
        current_user.id,
        commit=payload,
        currency=current_user.default_currency,
    )
    return GarmentOut.model_validate(garment)
