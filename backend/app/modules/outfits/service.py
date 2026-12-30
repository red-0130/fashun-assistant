from __future__ import annotations

import uuid
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.garment import GarmentNotFoundError, GarmentOut, get_owned_or_raise
from app.db.models import Garment, SavedOutfit, SavedOutfitItem, User
from app.llm import LLMService
from app.modules.outfits.solver import (
    LAYER_ORDER,
    OutfitSolver,
    SolvedOutfit,
    SolverResult,
    SolverValidationError,
)


@dataclass(frozen=True)
class HydratedOutfit:
    outfit: SavedOutfit
    items: list[tuple[SavedOutfitItem, Garment]]


@dataclass(frozen=True)
class GenerationOutcome:
    result: SolverResult
    stylist_note: str | None = None
    ai_status: str = "disabled"


def _user_context(user: User) -> dict[str, Any]:
    return {
        "user_id": user.id,
        "default_lat": user.default_lat,
        "default_lon": user.default_lon,
        "default_timezone": user.default_timezone,
    }


async def _load_user_closet(session: AsyncSession, user_id: uuid.UUID) -> list[Garment]:
    return list(
        (await session.scalars(select(Garment).where(Garment.user_id == user_id))).all()
    )


def _resolve_lookbook_links(
    garment_ids_by_slot: Mapping[str, uuid.UUID | list[uuid.UUID]],
) -> list[tuple[str, uuid.UUID]]:
    links: list[tuple[str, uuid.UUID]] = []
    seen_gids: set[uuid.UUID] = set()

    for slot, raw_val in garment_ids_by_slot.items():
        if isinstance(raw_val, list):
            if slot == "accessory":
                if len(raw_val) > 2:
                    raise SolverValidationError("At most 2 accessories allowed")
                gids = raw_val
            else:
                raise SolverValidationError(f"Slot '{slot}' accepts a single garment ID")
        else:
            gids = [raw_val]

        for gid in gids:
            if gid in seen_gids:
                raise SolverValidationError("Duplicate garment ID in outfit")
            seen_gids.add(gid)
            links.append((slot, gid))

    if not links:
        raise SolverValidationError("Outfit must include at least one garment")
    return links


async def _hydrate_outfits(
    session: AsyncSession,
    outfits: Sequence[SavedOutfit],
) -> list[HydratedOutfit]:
    if not outfits:
        return []
    outfit_ids = [o.id for o in outfits]
    rows = (
        await session.execute(
            select(SavedOutfitItem, Garment)
            .join(Garment, SavedOutfitItem.garment_id == Garment.id)
            .where(SavedOutfitItem.outfit_id.in_(outfit_ids))
            .order_by(SavedOutfitItem.layer_order.asc())
        )
    ).all()
    by_outfit: dict[uuid.UUID, list[tuple[SavedOutfitItem, Garment]]] = defaultdict(list)
    for link, garment in rows:
        by_outfit[link.outfit_id].append((link, garment))
    return [HydratedOutfit(outfit=o, items=by_outfit[o.id]) for o in outfits]


def _serialize_outfit_for_llm(outfit: SolvedOutfit) -> dict[str, Any]:
    return {
        "items_by_slot": {
            slot: GarmentOut.model_validate(g).model_dump(mode="json")
            for slot, g in outfit.items_by_slot.items()
        },
        "total_score": outfit.total_score,
        "score_breakdown": outfit.score_breakdown,
        "is_complete": outfit.is_complete,
        "template": outfit.template,
    }


async def generate_outfits(
    session: AsyncSession,
    registry: Any,
    llm: LLMService,
    user: User,
    *,
    anchor_garment_ids: Sequence[uuid.UUID] = (),
    conditions: dict[str, Any] | None = None,
    limit: int = 10,
    include_ai_note: bool = False,
) -> GenerationOutcome:
    closet_rows = await _load_user_closet(session, user.id)
    by_id = {g.id: g for g in closet_rows}
    anchors: list[Garment] = []
    for gid in anchor_garment_ids:
        garment = by_id.get(gid)
        if garment is None:
            raise GarmentNotFoundError("Not found")
        anchors.append(garment)

    solver = OutfitSolver(registry)
    result = await solver.solve(
        closet_rows,
        anchor_garments=anchors,
        conditions=conditions,
        user_context=_user_context(user),
        limit=limit,
    )

    stylist_note: str | None = None
    ai_status = "disabled"
    if include_ai_note and result.outfits:
        stylist_note, ai_status = await llm.generate_outfit_stylist_note(
            session,
            user,
            _serialize_outfit_for_llm(result.outfits[0]),
            conditions or {},
        )
    return GenerationOutcome(result=result, stylist_note=stylist_note, ai_status=ai_status)


async def reroll_slot(
    session: AsyncSession,
    registry: Any,
    user: User,
    *,
    current_items_by_slot: Mapping[str, uuid.UUID],
    target_slot: str,
    conditions: dict[str, Any] | None = None,
    limit: int = 5,
) -> list[SolvedOutfit]:
    closet_rows = await _load_user_closet(session, user.id)
    by_id = {g.id: g for g in closet_rows}
    current_items: dict[str, Garment] = {}
    for slot, gid in current_items_by_slot.items():
        garment = by_id.get(gid)
        if garment is None:
            raise GarmentNotFoundError("Not found")
        current_items[slot] = garment

    solver = OutfitSolver(registry)
    return await solver.reroll_slot(
        closet_rows,
        current_items_by_slot=current_items,
        target_slot=target_slot,
        conditions=conditions,
        user_context=_user_context(user),
        limit=limit,
    )


async def save_outfit(
    session: AsyncSession,
    user_id: uuid.UUID,
    *,
    name: str | None = None,
    garment_ids_by_slot: Mapping[str, uuid.UUID | list[uuid.UUID]],
    conditions_snapshot: dict[str, Any] | None = None,
    total_score: float,
    score_breakdown: dict[str, Any] | None = None,
    stylist_note: str | None = None,
    is_favorite: bool = True,
) -> HydratedOutfit:
    links = _resolve_lookbook_links(garment_ids_by_slot)
    gids = [gid for _slot, gid in links]
    owned_rows = list(
        (
            await session.scalars(
                select(Garment).where(Garment.user_id == user_id, Garment.id.in_(gids))
            )
        ).all()
    )
    owned_by_id = {g.id: g for g in owned_rows}
    if len(owned_by_id) != len(gids):
        raise GarmentNotFoundError("Not found")

    outfit = SavedOutfit(
        id=uuid.uuid4(),
        user_id=user_id,
        name=name.strip() if name else None,
        conditions_snapshot_json=conditions_snapshot if conditions_snapshot is not None else {},
        total_score=total_score,
        score_breakdown_json=score_breakdown if score_breakdown is not None else {},
        stylist_note=stylist_note,
        is_favorite=is_favorite,
    )
    session.add(outfit)
    await session.flush()

    item_rows = [
        SavedOutfitItem(
            outfit_id=outfit.id,
            garment_id=gid,
            slot=slot,
            layer_order=LAYER_ORDER.get(slot, 99),
        )
        for slot, gid in links
    ]
    session.add_all(item_rows)

    await session.commit()
    await session.refresh(outfit)

    hydrated_items = sorted(
        ((link, owned_by_id[link.garment_id]) for link in item_rows),
        key=lambda pair: pair[0].layer_order,
    )
    return HydratedOutfit(outfit=outfit, items=hydrated_items)


async def list_outfits(
    session: AsyncSession,
    user_id: uuid.UUID,
    *,
    limit: int = 20,
    offset: int = 0,
) -> tuple[list[HydratedOutfit], int]:
    total = int(
        await session.scalar(
            select(func.count(SavedOutfit.id)).where(SavedOutfit.user_id == user_id)
        )
        or 0
    )
    rows = list(
        (
            await session.scalars(
                select(SavedOutfit)
                .where(SavedOutfit.user_id == user_id)
                .order_by(SavedOutfit.created_at.desc())
                .limit(limit)
                .offset(offset)
            )
        ).all()
    )
    return await _hydrate_outfits(session, rows), total


async def get_outfit(
    session: AsyncSession,
    outfit_id: uuid.UUID,
    user_id: uuid.UUID,
) -> HydratedOutfit:
    outfit = await get_owned_or_raise(session, SavedOutfit, outfit_id, user_id)
    return (await _hydrate_outfits(session, [outfit]))[0]


async def patch_outfit(
    session: AsyncSession,
    outfit_id: uuid.UUID,
    user_id: uuid.UUID,
    *,
    fields_set: set[str],
    name: str | None = None,
    is_favorite: bool | None = None,
) -> HydratedOutfit:
    outfit = await get_owned_or_raise(session, SavedOutfit, outfit_id, user_id)
    if "name" in fields_set:
        outfit.name = name.strip() if name is not None else None
    if "is_favorite" in fields_set and is_favorite is not None:
        outfit.is_favorite = is_favorite
    await session.commit()
    await session.refresh(outfit)
    return (await _hydrate_outfits(session, [outfit]))[0]


async def delete_outfit(
    session: AsyncSession,
    outfit_id: uuid.UUID,
    user_id: uuid.UUID,
) -> None:
    outfit = await get_owned_or_raise(session, SavedOutfit, outfit_id, user_id)
    await session.delete(outfit)
    await session.commit()
