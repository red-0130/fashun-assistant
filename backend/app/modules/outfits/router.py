import uuid
from datetime import datetime
from typing import Any

from fastapi import APIRouter, Depends, Query, Request, Response
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.garment import BodySlot, GarmentOut
from app.db.models import User
from app.db.session import get_session
from app.llm import LLMService
from app.modules.auth.deps import get_current_user, get_llm_service
from app.modules.outfits import service as outfits_service
from app.modules.outfits.solver import EmptySlotGap

router = APIRouter(tags=["outfits"])


class GenerateOutfitsIn(BaseModel):
    anchor_garment_ids: list[uuid.UUID] = Field(default_factory=list)
    conditions: dict[str, Any] = Field(default_factory=dict)
    limit: int = Field(default=10, ge=1, le=50)
    include_ai_note: bool = False


class GeneratedOutfitOut(BaseModel):
    items_by_slot: dict[str, GarmentOut]
    total_score: float
    score_breakdown: dict[str, dict[str, Any]]
    is_complete: bool
    template: str


class GenerateOutfitsOut(BaseModel):
    outfits: list[GeneratedOutfitOut]
    closet_gaps: list[EmptySlotGap]
    resolved_weather: dict[str, Any] | None = None
    stylist_note: str | None = None
    ai_status: str = "disabled"


class ParsePromptIn(BaseModel):
    prompt: str = Field(min_length=1, max_length=1000)


class ParsePromptOut(BaseModel):
    conditions: dict[str, Any]
    ai_status: str


class RerollSlotIn(BaseModel):
    current_items_by_slot: dict[str, uuid.UUID]
    target_slot: BodySlot
    conditions: dict[str, Any] = Field(default_factory=dict)
    limit: int = Field(default=5, ge=1, le=20)


class RerollSlotOut(BaseModel):
    target_slot: str
    alternatives: list[GeneratedOutfitOut]


class SaveOutfitIn(BaseModel):
    name: str | None = Field(default=None, max_length=160)
    garment_ids_by_slot: dict[str, uuid.UUID | list[uuid.UUID]]
    conditions_snapshot: dict[str, Any] = Field(default_factory=dict)
    total_score: float = Field(ge=0.0, le=100.0)
    score_breakdown: dict[str, Any] = Field(default_factory=dict)
    stylist_note: str | None = None
    is_favorite: bool = True


class SavedOutfitPatchIn(BaseModel):
    name: str | None = Field(default=None, max_length=160)
    is_favorite: bool | None = None


class SavedOutfitItemOut(BaseModel):
    garment_id: uuid.UUID
    slot: str
    layer_order: int
    garment: GarmentOut


class SavedOutfitOut(BaseModel):
    id: uuid.UUID
    user_id: uuid.UUID
    name: str | None = None
    conditions_snapshot_json: dict[str, Any]
    total_score: float
    score_breakdown_json: dict[str, Any]
    stylist_note: str | None = None
    is_favorite: bool
    items: list[SavedOutfitItemOut]
    created_at: datetime


class PaginatedOutfitsOut(BaseModel):
    items: list[SavedOutfitOut]
    total: int
    limit: int
    offset: int


def _to_generated_outfit_out(outfit: Any) -> GeneratedOutfitOut:
    return GeneratedOutfitOut(
        items_by_slot={
            slot: GarmentOut.model_validate(g) for slot, g in outfit.items_by_slot.items()
        },
        total_score=outfit.total_score,
        score_breakdown=outfit.score_breakdown,
        is_complete=outfit.is_complete,
        template=outfit.template,
    )


def _to_saved_outfit_out(hydrated: outfits_service.HydratedOutfit) -> SavedOutfitOut:
    outfit = hydrated.outfit
    return SavedOutfitOut(
        id=outfit.id,
        user_id=outfit.user_id,
        name=outfit.name,
        conditions_snapshot_json=outfit.conditions_snapshot_json,
        total_score=outfit.total_score,
        score_breakdown_json=outfit.score_breakdown_json,
        stylist_note=outfit.stylist_note,
        is_favorite=outfit.is_favorite,
        items=[
            SavedOutfitItemOut(
                garment_id=link.garment_id,
                slot=link.slot,
                layer_order=link.layer_order,
                garment=GarmentOut.model_validate(garment),
            )
            for link, garment in hydrated.items
        ],
        created_at=outfit.created_at,
    )


@router.get("/conditions")
async def list_conditions(request: Request) -> list[dict[str, Any]]:
    registry = request.app.state.registry
    return [schema.model_dump() for schema in registry.condition_schemas()]


@router.post("/conditions/parse-prompt", response_model=ParsePromptOut)
async def parse_conditions_prompt_endpoint(
    payload: ParsePromptIn,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
    llm: LLMService = Depends(get_llm_service),
) -> ParsePromptOut:
    conditions, ai_status = await llm.parse_conditions_prompt(
        session, current_user, payload.prompt
    )
    return ParsePromptOut(conditions=conditions, ai_status=ai_status)


@router.post("/outfits/generate", response_model=GenerateOutfitsOut)
async def generate_outfits(
    payload: GenerateOutfitsIn,
    request: Request,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
    llm: LLMService = Depends(get_llm_service),
) -> GenerateOutfitsOut:
    outcome = await outfits_service.generate_outfits(
        session,
        request.app.state.registry,
        llm,
        current_user,
        anchor_garment_ids=payload.anchor_garment_ids,
        conditions=payload.conditions,
        limit=payload.limit,
        include_ai_note=payload.include_ai_note,
    )
    return GenerateOutfitsOut(
        outfits=[_to_generated_outfit_out(o) for o in outcome.result.outfits],
        closet_gaps=outcome.result.closet_gaps,
        resolved_weather=outcome.result.resolved_weather,
        stylist_note=outcome.stylist_note,
        ai_status=outcome.ai_status,
    )


@router.post("/outfits/reroll-slot", response_model=RerollSlotOut)
async def reroll_slot(
    payload: RerollSlotIn,
    request: Request,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
) -> RerollSlotOut:
    alternatives = await outfits_service.reroll_slot(
        session,
        request.app.state.registry,
        current_user,
        current_items_by_slot=payload.current_items_by_slot,
        target_slot=payload.target_slot,
        conditions=payload.conditions,
        limit=payload.limit,
    )
    return RerollSlotOut(
        target_slot=payload.target_slot,
        alternatives=[_to_generated_outfit_out(o) for o in alternatives],
    )


@router.post("/outfits", response_model=SavedOutfitOut, status_code=201)
async def save_outfit(
    payload: SaveOutfitIn,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
) -> SavedOutfitOut:
    hydrated = await outfits_service.save_outfit(
        session,
        current_user.id,
        name=payload.name,
        garment_ids_by_slot=payload.garment_ids_by_slot,
        conditions_snapshot=payload.conditions_snapshot,
        total_score=payload.total_score,
        score_breakdown=payload.score_breakdown,
        stylist_note=payload.stylist_note,
        is_favorite=payload.is_favorite,
    )
    return _to_saved_outfit_out(hydrated)


@router.get("/outfits", response_model=PaginatedOutfitsOut)
async def list_outfits(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
) -> PaginatedOutfitsOut:
    hydrated_rows, total = await outfits_service.list_outfits(
        session, current_user.id, limit=limit, offset=offset
    )
    return PaginatedOutfitsOut(
        items=[_to_saved_outfit_out(row) for row in hydrated_rows],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get("/outfits/{outfit_id}", response_model=SavedOutfitOut)
async def get_outfit(
    outfit_id: uuid.UUID,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
) -> SavedOutfitOut:
    hydrated = await outfits_service.get_outfit(session, outfit_id, current_user.id)
    return _to_saved_outfit_out(hydrated)


@router.patch("/outfits/{outfit_id}", response_model=SavedOutfitOut)
async def patch_outfit(
    outfit_id: uuid.UUID,
    payload: SavedOutfitPatchIn,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
) -> SavedOutfitOut:
    hydrated = await outfits_service.patch_outfit(
        session,
        outfit_id,
        current_user.id,
        fields_set=payload.model_fields_set,
        name=payload.name,
        is_favorite=payload.is_favorite,
    )
    return _to_saved_outfit_out(hydrated)


@router.delete("/outfits/{outfit_id}", status_code=204)
async def delete_outfit(
    outfit_id: uuid.UUID,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
) -> Response:
    await outfits_service.delete_outfit(session, outfit_id, current_user.id)
    return Response(status_code=204)
