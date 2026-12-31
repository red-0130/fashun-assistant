import uuid
from datetime import datetime
from typing import Any

from fastapi import APIRouter, Body, Depends, Response
from pydantic import BaseModel, Field, field_validator
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.garment import GarmentAttributesPatch, GarmentOut
from app.core.storage import StorageBackend
from app.db.models import DEFAULT_CURRENCY, User, normalize_currency_code
from app.db.session import get_session
from app.llm import LLMService
from app.modules.auth.deps import (
    get_current_user,
    get_llm_service,
    get_registry,
    get_storage,
)
from app.modules.buy_or_not import service as buy_or_not_service
from app.modules.buy_or_not.service import BuyOrNotVerdict
from app.modules.scanner import service as scanner_service
from app.plugins.registry import PluginRegistry

router = APIRouter(tags=["buy_or_not"])


class BuyOrNotEvaluateIn(BaseModel):
    attribute_overrides: GarmentAttributesPatch | None = None
    include_ai_note: bool = True


class WishlistCreateIn(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=160)
    price_cents: int | None = Field(default=None, ge=0)
    currency: str | None = Field(default=None, min_length=3, max_length=3)
    source_url: str | None = Field(default=None, max_length=1024)
    notes: str | None = None
    attribute_overrides: GarmentAttributesPatch | None = None

    @field_validator("currency")
    @classmethod
    def _validate_currency(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return normalize_currency_code(value)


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
    currency: str | None = DEFAULT_CURRENCY
    verdict_snapshot_json: BuyOrNotVerdict
    notes: str | None = None
    created_at: datetime

    model_config = {"from_attributes": True}


@router.post("/buy-or-not/{scan_id}/evaluate", response_model=BuyOrNotVerdict)
async def evaluate_scan(
    scan_id: uuid.UUID,
    payload: BuyOrNotEvaluateIn | None = Body(default=None),
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
    registry: PluginRegistry = Depends(get_registry),
    llm: LLMService = Depends(get_llm_service),
) -> BuyOrNotVerdict:
    return await buy_or_not_service.evaluate_scan(
        session,
        registry,
        llm,
        current_user,
        scan_id,
        overrides=payload.attribute_overrides if payload else None,
        include_ai_note=True if payload is None else payload.include_ai_note,
    )


@router.post(
    "/buy-or-not/{scan_id}/wishlist",
    response_model=WishlistItemOut,
    status_code=201,
)
async def save_to_wishlist(
    scan_id: uuid.UUID,
    payload: WishlistCreateIn | None = Body(default=None),
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
    storage: StorageBackend = Depends(get_storage),
    registry: PluginRegistry = Depends(get_registry),
) -> WishlistItemOut:
    item = await buy_or_not_service.save_to_wishlist(
        session,
        storage,
        registry,
        current_user,
        scan_id,
        name=payload.name if payload else None,
        price_cents=payload.price_cents if payload else None,
        currency=payload.currency if payload else None,
        source_url=payload.source_url if payload else None,
        notes=payload.notes if payload else None,
        overrides=payload.attribute_overrides if payload else None,
    )
    return WishlistItemOut.model_validate(item)


@router.post("/buy-or-not/{scan_id}/promote", response_model=GarmentOut, status_code=201)
async def promote_to_closet(
    scan_id: uuid.UUID,
    payload: GarmentAttributesPatch | None = Body(default=None),
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
) -> GarmentOut:
    garment = await scanner_service.promote_staged_scan(
        session,
        scan_id,
        current_user.id,
        overrides=payload,
        currency=current_user.default_currency,
    )
    return GarmentOut.model_validate(garment)


@router.get("/wishlist", response_model=list[WishlistItemOut])
async def list_wishlist(
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
) -> list[WishlistItemOut]:
    rows = await buy_or_not_service.list_wishlist(session, current_user.id)
    return [WishlistItemOut.model_validate(row) for row in rows]


@router.delete("/wishlist/{wishlist_id}", status_code=204)
async def delete_wishlist_item(
    wishlist_id: uuid.UUID,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
    storage: StorageBackend = Depends(get_storage),
) -> Response:
    await buy_or_not_service.delete_wishlist_item(
        session, storage, wishlist_id, current_user.id
    )
    return Response(status_code=204)
