import hashlib
import uuid
from typing import Any

from fastapi import APIRouter, Depends, Request, Response
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.garment import (
    BodySlot,
    GarmentOut,
    GarmentPatchIn,
    GarmentStatus,
    SeasonLiteral,
)
from app.core.storage import StorageBackend
from app.db.models import User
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
from app.modules.closet import service as closet_service
from app.vision import VisionRuntime

router = APIRouter(tags=["closet"])


class GarmentRefineOut(BaseModel):
    ai_status: str
    attributes: dict[str, Any]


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
    rows = await closet_service.list_garments(
        session,
        current_user.id,
        slot=slot,
        category=category,
        is_available=is_available,
        status=status,
        q=q,
        season=season,
    )
    return [GarmentOut.model_validate(row) for row in rows]


@router.get("/garments/{garment_id}", response_model=GarmentOut)
async def get_garment(
    garment_id: uuid.UUID,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
) -> GarmentOut:
    garment = await closet_service.get_garment(session, garment_id, current_user.id)
    return GarmentOut.model_validate(garment)


@router.patch("/garments/{garment_id}", response_model=GarmentOut)
async def patch_garment(
    garment_id: uuid.UUID,
    payload: GarmentPatchIn,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
) -> GarmentOut:
    garment = await closet_service.patch_garment(
        session,
        garment_id,
        current_user.id,
        payload,
    )
    return GarmentOut.model_validate(garment)


@router.post("/garments/{garment_id}/refine-ai", response_model=GarmentRefineOut)
async def refine_garment_ai(
    garment_id: uuid.UUID,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
    storage: StorageBackend = Depends(get_storage),
    llm: LLMService = Depends(get_llm_service),
) -> GarmentRefineOut:
    ai_status, attributes = await closet_service.refine_garment_ai(
        session, storage, llm, current_user, garment_id
    )
    return GarmentRefineOut(ai_status=ai_status, attributes=attributes)


@router.post("/garments/{garment_id}/flatten", response_model=GarmentOut)
async def flatten_garment(
    garment_id: uuid.UUID,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
    storage: StorageBackend = Depends(get_storage),
    vision: VisionRuntime = Depends(get_vision_runtime),
    image_gen: ImageGenService = Depends(get_image_gen_service),
) -> GarmentOut:
    garment = await closet_service.flatten_garment(
        session, storage, vision, image_gen, current_user, garment_id
    )
    return GarmentOut.model_validate(garment)


@router.post("/garments/{garment_id}/restore-original", response_model=GarmentOut)
async def restore_garment_original(
    garment_id: uuid.UUID,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
    storage: StorageBackend = Depends(get_storage),
    vision: VisionRuntime = Depends(get_vision_runtime),
) -> GarmentOut:
    garment = await closet_service.restore_garment_original(
        session, storage, vision, current_user, garment_id
    )
    return GarmentOut.model_validate(garment)


@router.delete("/garments/{garment_id}", status_code=204)
async def delete_garment(
    garment_id: uuid.UUID,
    hard: bool = False,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
    storage: StorageBackend = Depends(get_storage),
) -> Response:
    await closet_service.delete_garment(
        session,
        storage,
        garment_id,
        current_user.id,
        hard=hard,
    )
    return Response(status_code=204)


@router.get("/blobs/{key:path}")
async def get_blob(
    key: str,
    request: Request,
    current_user: User = Depends(get_current_user),
    storage: StorageBackend = Depends(get_storage),
) -> Response:
    data = await closet_service.read_user_blob(storage, current_user.id, key)
    etag = f'"{hashlib.sha256(data).hexdigest()[:16]}"'
    headers = {"ETag": etag, "Cache-Control": "private, no-cache"}
    if_none_match = request.headers.get("If-None-Match")
    if if_none_match is not None and (
        if_none_match.strip() == "*"
        or any(tag.strip() == etag for tag in if_none_match.split(","))
    ):
        return Response(status_code=304, headers=headers)
    return Response(content=data, media_type="image/webp", headers=headers)
