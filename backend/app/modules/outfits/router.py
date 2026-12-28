import uuid
from datetime import datetime
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from pydantic import BaseModel, Field
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import Garment, SavedOutfit, SavedOutfitItem, User
from app.db.session import get_owned, get_session
from app.llm.client import LLMService
from app.llm.tasks import generate_outfit_stylist_note, parse_conditions_prompt
from app.modules.auth.deps import get_current_user, get_llm_service
from app.modules.closet.router import GarmentOut
from app.modules.outfits.solver import (
    LAYER_ORDER,
    EmptySlotGap,
    OutfitSolver,
    SolverValidationError,
)
from app.vision.fashion_clip import BodySlot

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


def _user_context(user: User) -> dict[str, Any]:
    return {
        "user_id": user.id,
        "default_lat": user.default_lat,
        "default_lon": user.default_lon,
        "default_timezone": user.default_timezone,
    }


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


async def _hydrate_outfit(session: AsyncSession, outfit: SavedOutfit) -> SavedOutfitOut:
    rows = (
        await session.execute(
            select(SavedOutfitItem, Garment)
            .join(Garment, SavedOutfitItem.garment_id == Garment.id)
            .where(SavedOutfitItem.outfit_id == outfit.id)
            .order_by(SavedOutfitItem.layer_order.asc())
        )
    ).all()
    items = [
        SavedOutfitItemOut(
            garment_id=link.garment_id,
            slot=link.slot,
            layer_order=link.layer_order,
            garment=GarmentOut.model_validate(garment),
        )
        for link, garment in rows
    ]
    return SavedOutfitOut(
        id=outfit.id,
        user_id=outfit.user_id,
        name=outfit.name,
        conditions_snapshot_json=outfit.conditions_snapshot_json,
        total_score=outfit.total_score,
        score_breakdown_json=outfit.score_breakdown_json,
        stylist_note=outfit.stylist_note,
        is_favorite=outfit.is_favorite,
        items=items,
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
    conditions, ai_status = await parse_conditions_prompt(
        llm, session, current_user, payload.prompt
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
    anchors: list[Garment] = []
    for gid in payload.anchor_garment_ids:
        anchors.append(await get_owned(session, Garment, gid, current_user.id))

    closet_rows = list(
        (await session.scalars(select(Garment).where(Garment.user_id == current_user.id))).all()
    )

    solver = OutfitSolver(request.app.state.registry)
    try:
        result = await solver.solve(
            closet_rows,
            anchor_garments=anchors,
            conditions=payload.conditions,
            user_context=_user_context(current_user),
            limit=payload.limit,
        )
    except SolverValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    events = getattr(request.app.state, "events", None)
    if events is not None:
        await events.emit(
            "outfit.generated",
            user_id=current_user.id,
            count=len(result.outfits),
            anchor_garment_ids=[str(g.id) for g in anchors],
        )

    out_outfits = [_to_generated_outfit_out(o) for o in result.outfits]
    stylist_note: str | None = None
    ai_status = "disabled"
    if payload.include_ai_note and out_outfits:
        stylist_note, ai_status = await generate_outfit_stylist_note(
            llm,
            session,
            current_user,
            out_outfits[0].model_dump(mode="json"),
            payload.conditions,
        )

    return GenerateOutfitsOut(
        outfits=out_outfits,
        closet_gaps=result.closet_gaps,
        resolved_weather=result.resolved_weather,
        stylist_note=stylist_note,
        ai_status=ai_status,
    )


@router.post("/outfits/reroll-slot", response_model=RerollSlotOut)
async def reroll_slot(
    payload: RerollSlotIn,
    request: Request,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
) -> RerollSlotOut:
    current_items: dict[str, Garment] = {}
    for slot, gid in payload.current_items_by_slot.items():
        current_items[slot] = await get_owned(session, Garment, gid, current_user.id)

    closet_rows = list(
        (await session.scalars(select(Garment).where(Garment.user_id == current_user.id))).all()
    )

    solver = OutfitSolver(request.app.state.registry)
    try:
        alternatives = await solver.reroll_slot(
            closet_rows,
            current_items_by_slot=current_items,
            target_slot=payload.target_slot,
            conditions=payload.conditions,
            user_context=_user_context(current_user),
            limit=payload.limit,
        )
    except SolverValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    return RerollSlotOut(
        target_slot=payload.target_slot,
        alternatives=[_to_generated_outfit_out(o) for o in alternatives],
    )


@router.post("/outfits", response_model=SavedOutfitOut, status_code=201)
async def save_outfit(
    payload: SaveOutfitIn,
    request: Request,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
) -> SavedOutfitOut:
    links_to_create: list[tuple[str, uuid.UUID]] = []
    seen_gids: set[uuid.UUID] = set()

    for slot, raw_val in payload.garment_ids_by_slot.items():
        if isinstance(raw_val, list):
            if slot == "accessory":
                if len(raw_val) > 2:
                    raise HTTPException(status_code=422, detail="At most 2 accessories allowed")
                gids = raw_val
            else:
                raise HTTPException(
                    status_code=422,
                    detail=f"Slot '{slot}' accepts a single garment ID",
                )
        else:
            gids = [raw_val]

        for gid in gids:
            if gid in seen_gids:
                raise HTTPException(status_code=422, detail="Duplicate garment ID in outfit")
            await get_owned(session, Garment, gid, current_user.id)
            seen_gids.add(gid)
            links_to_create.append((slot, gid))

    if not links_to_create:
        raise HTTPException(status_code=422, detail="Outfit must include at least one garment")

    outfit = SavedOutfit(
        id=uuid.uuid4(),
        user_id=current_user.id,
        name=payload.name.strip() if payload.name else None,
        conditions_snapshot_json=payload.conditions_snapshot,
        total_score=payload.total_score,
        score_breakdown_json=payload.score_breakdown,
        stylist_note=payload.stylist_note,
        is_favorite=payload.is_favorite,
    )
    session.add(outfit)
    await session.flush()

    for slot, gid in links_to_create:
        session.add(
            SavedOutfitItem(
                outfit_id=outfit.id,
                garment_id=gid,
                slot=slot,
                layer_order=LAYER_ORDER.get(slot, 99),
            )
        )

    await session.commit()
    await session.refresh(outfit)

    events = getattr(request.app.state, "events", None)
    if events is not None:
        await events.emit("outfit.saved", user_id=current_user.id, outfit_id=outfit.id)

    return await _hydrate_outfit(session, outfit)


@router.get("/outfits", response_model=PaginatedOutfitsOut)
async def list_outfits(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
) -> PaginatedOutfitsOut:
    total = int(
        await session.scalar(
            select(func.count(SavedOutfit.id)).where(SavedOutfit.user_id == current_user.id)
        )
        or 0
    )
    rows = list(
        (
            await session.scalars(
                select(SavedOutfit)
                .where(SavedOutfit.user_id == current_user.id)
                .order_by(SavedOutfit.created_at.desc())
                .limit(limit)
                .offset(offset)
            )
        ).all()
    )
    items = [await _hydrate_outfit(session, row) for row in rows]
    return PaginatedOutfitsOut(items=items, total=total, limit=limit, offset=offset)


@router.get("/outfits/{outfit_id}", response_model=SavedOutfitOut)
async def get_outfit(
    outfit_id: uuid.UUID,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
) -> SavedOutfitOut:
    outfit = await get_owned(session, SavedOutfit, outfit_id, current_user.id)
    return await _hydrate_outfit(session, outfit)


@router.patch("/outfits/{outfit_id}", response_model=SavedOutfitOut)
async def patch_outfit(
    outfit_id: uuid.UUID,
    payload: SavedOutfitPatchIn,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
) -> SavedOutfitOut:
    outfit = await get_owned(session, SavedOutfit, outfit_id, current_user.id)
    fields = payload.model_fields_set
    if "name" in fields:
        outfit.name = payload.name.strip() if payload.name is not None else None
    if "is_favorite" in fields and payload.is_favorite is not None:
        outfit.is_favorite = payload.is_favorite
    await session.commit()
    await session.refresh(outfit)
    return await _hydrate_outfit(session, outfit)


@router.delete("/outfits/{outfit_id}", status_code=204)
async def delete_outfit(
    outfit_id: uuid.UUID,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
) -> Response:
    outfit = await get_owned(session, SavedOutfit, outfit_id, current_user.id)
    await session.delete(outfit)
    await session.commit()
    return Response(status_code=204)
