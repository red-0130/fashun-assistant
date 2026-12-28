import uuid
from datetime import datetime
from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Response
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.storage import StorageBackend
from app.db.models import Garment, User
from app.db.session import get_owned, get_session
from app.modules.auth.deps import get_current_user, get_storage

router = APIRouter(tags=["closet"])

# shortcut: garment creation & full search/season filters land in M2 with scan->commit
BodySlot = Literal[
    "headwear",
    "base_top",
    "mid_layer",
    "outerwear",
    "bottom",
    "one_piece",
    "footwear",
    "accessory",
]
GarmentStatus = Literal["active", "archived"]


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
    is_available: bool | None = None
    status: GarmentStatus | None = None


@router.get("/garments", response_model=list[GarmentOut])
async def list_garments(
    slot: BodySlot | None = None,
    category: str | None = None,
    is_available: bool | None = None,
    status: GarmentStatus = "active",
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
    stmt = stmt.order_by(Garment.created_at.desc())

    rows = (await session.scalars(stmt)).all()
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
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
) -> GarmentOut:
    garment = await get_owned(session, Garment, garment_id, current_user.id)
    fields = payload.model_fields_set
    if "name" in fields and payload.name is not None:
        garment.name = payload.name.strip()
    if "brand" in fields:
        garment.brand = payload.brand.strip() if payload.brand is not None else None
    if "is_available" in fields and payload.is_available is not None:
        garment.is_available = payload.is_available
    if "status" in fields and payload.status is not None:
        garment.status = payload.status

    await session.commit()
    await session.refresh(garment)
    return GarmentOut.model_validate(garment)


@router.delete("/garments/{garment_id}", status_code=204)
async def delete_garment(
    garment_id: uuid.UUID,
    hard: bool = False,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
    storage: StorageBackend = Depends(get_storage),
) -> Response:
    garment = await get_owned(session, Garment, garment_id, current_user.id)
    if not hard:
        garment.status = "archived"
        await session.commit()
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
