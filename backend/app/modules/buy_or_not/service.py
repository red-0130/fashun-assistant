"""Buy/Not compatibility evaluation, lazy verdict caching, and wishlist lifecycle."""

from __future__ import annotations

import math
import uuid
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.garment import (
    GarmentAttributesPatch,
    default_candidate_name,
    delete_blobs_best_effort,
    get_owned_or_raise,
    merge_scan_attributes,
    normalize_colors,
    validate_slot_category,
)
from app.core.storage import StorageBackend
from app.core.vector import cosine_similarity
from app.db.models import DEFAULT_CURRENCY, User, WishlistItem
from app.llm import LLMService
from app.modules.closet import service as closet_service
from app.modules.outfits.solver import OutfitSolver
from app.modules.scanner import service as scanner_service
from app.plugins.protocols import RuleScore
from app.plugins.registry import PluginRegistry
from app.vision.color_oklch import oklab_delta_e

UNLOCK_MIN_SCORE = 72.0
UNLOCK_CAP = 20
DUPLICATE_THRESHOLD = 0.85
BOOTSTRAP_MIN_COMPLEMENTARY = 3
SAMPLE_OUTFITS_LIMIT = 5
_PAIRWISE_RULE_IDS = ("color", "formality", "vibe")
_EVAL_ATTR_KEYS = (
    "slot",
    "category",
    "colors",
    "pattern",
    "formality",
    "warmth_weight",
    "weather_traits",
    "seasons",
)

VerdictLabel = Literal["STRONG_BUY", "CONDITIONAL_BUY", "SKIP"]


@dataclass(frozen=True, slots=True)
class CandidateGarment:
    id: uuid.UUID
    name: str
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
    thumb_image_key: str
    embedding: Any
    is_available: bool = True
    status: str = "active"


class SampleOutfitItem(BaseModel):
    id: str
    name: str
    slot: str
    category: str
    thumb_image_key: str
    is_candidate: bool


class SampleOutfit(BaseModel):
    temp_c: float
    event: str
    total_score: float
    template: str
    items_by_slot: dict[str, SampleOutfitItem]
    score_breakdown: dict[str, RuleScore]


class BuyOrNotDuplicate(BaseModel):
    garment_id: str
    name: str
    slot: str
    category: str
    thumb_image_key: str
    similarity: float
    delta_e: float
    cosine_similarity: float


class PairwiseCompatibilityItem(BaseModel):
    garment_id: str
    name: str
    slot: str
    category: str
    thumb_image_key: str
    score: float


class BuyOrNotScoreBreakdown(BaseModel):
    unlock_score: float
    top_quality: float
    gap_bonus: float
    duplicate_penalty: float
    redundancy_score: float


class BuyOrNotVerdict(BaseModel):
    verdict: VerdictLabel
    verdict_reason: str
    buy_score: float
    unlocked_count: int
    sample_outfits: list[SampleOutfit]
    duplicates: list[BuyOrNotDuplicate]
    redundancy_score: float
    gap_bonus: float
    gap_bonus_reason: str | None = None
    is_bootstrapping: bool
    pairwise_compatibility: list[PairwiseCompatibilityItem]
    score_breakdown: BuyOrNotScoreBreakdown
    stylist_note: str | None = None
    ai_status: str = "disabled"


def _formality_tier(formality: int) -> str:
    if formality <= 2:
        return "casual"
    if formality == 3:
        return "smart"
    return "formal"


def _warmth_tier(warmth_weight: int) -> str:
    if warmth_weight <= 2:
        return "light"
    if warmth_weight == 3:
        return "mid"
    return "heavy"


def _event_for_formality(formality: int) -> str:
    if formality <= 2:
        return "casual"
    if formality == 3:
        return "smart_casual"
    if formality == 4:
        return "date_night"
    return "formal"


def _weather_bands_for_candidate(slot: str, warmth_weight: int) -> tuple[float, float, float]:
    if (slot in ("mid_layer", "outerwear") and warmth_weight >= 3) or warmth_weight >= 4:
        return (16.0, 10.0, 4.0)
    if warmth_weight == 1:
        return (28.0, 22.0, 16.0)
    return (22.0, 16.0, 10.0)


def _redundancy_penalty(max_sim: float) -> float:
    if max_sim < 0.80:
        return 0.0
    if max_sim <= 0.95:
        return 220.0 * (max_sim - 0.80)
    return 35.0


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


def build_candidate_from_scan(
    scan: Any,
    overrides: dict[str, Any] | None = None,
) -> tuple[CandidateGarment, dict[str, Any]]:
    attrs = merge_scan_attributes(getattr(scan, "extracted_attributes_json", None), overrides)
    validate_slot_category(attrs["slot"], attrs["category"])
    colors = attrs["colors"]
    primary = colors[0]
    name = str(attrs.get("name") or default_candidate_name(attrs["category"], colors))
    candidate = CandidateGarment(
        id=scan.id,
        name=name,
        slot=attrs["slot"],
        category=attrs["category"],
        colors_json=colors,
        primary_l=float(primary["l"]),
        primary_c=float(primary["c"]),
        primary_h=float(primary["h"]),
        primary_is_neutral=bool(primary["is_neutral"]),
        pattern=attrs["pattern"],
        formality=int(attrs["formality"]),
        warmth_weight=int(attrs["warmth_weight"]),
        weather_traits_json=list(attrs["weather_traits"]),
        thumb_image_key=scan.thumb_image_key,
        embedding=scan.embedding,
    )
    return candidate, attrs


def _is_complementary(candidate_slot: str, item_slot: str) -> bool:
    if item_slot == candidate_slot:
        return False
    if candidate_slot == "one_piece" and item_slot in ("base_top", "bottom"):
        return False
    if candidate_slot in ("base_top", "bottom") and item_slot == "one_piece":
        return False
    return True


def _compute_duplicates(
    candidate: CandidateGarment, active_closet: list[Any]
) -> tuple[float, list[BuyOrNotDuplicate]]:
    max_sim = 0.0
    duplicates: list[BuyOrNotDuplicate] = []
    for g in active_closet:
        if str(g.slot) != str(candidate.slot):
            continue
        cos_val = max(0.0, cosine_similarity(candidate.embedding, g.embedding))
        delta_e = oklab_delta_e(
            candidate.primary_l,
            candidate.primary_c,
            candidate.primary_h,
            g.primary_l,
            g.primary_c,
            g.primary_h,
        )
        same_cat = 1.0 if str(g.category) == str(candidate.category) else 0.0
        sim = 0.50 * cos_val + 0.35 * math.exp(-delta_e / 0.075) + 0.15 * same_cat
        if sim > max_sim:
            max_sim = sim
        if sim >= DUPLICATE_THRESHOLD:
            duplicates.append(
                BuyOrNotDuplicate(
                    garment_id=str(g.id),
                    name=g.name,
                    slot=g.slot,
                    category=g.category,
                    thumb_image_key=g.thumb_image_key,
                    similarity=round(sim, 4),
                    delta_e=round(delta_e, 4),
                    cosine_similarity=round(cos_val, 4),
                )
            )
    duplicates.sort(key=lambda d: d.similarity, reverse=True)
    return round(max_sim, 4), duplicates


async def evaluate_buy_or_not(
    candidate: CandidateGarment,
    closet: list[Any],
    registry: PluginRegistry,
    *,
    user_context: dict[str, Any] | None = None,
) -> BuyOrNotVerdict:
    """Evaluate a candidate garment against a user's active closet (SPEC §8.2)."""
    active_closet = [g for g in closet if getattr(g, "status", "active") == "active"]

    # 1. Duplicate / redundancy check (same slot)
    redundancy_score, duplicates = _compute_duplicates(candidate, active_closet)
    p_dup = _redundancy_penalty(redundancy_score)

    # 2. Complementary items & outfit unlocks
    complementary = [
        g for g in active_closet if _is_complementary(str(candidate.slot), str(g.slot))
    ]
    is_bootstrapping = len(complementary) < BOOTSTRAP_MIN_COMPLEMENTARY
    pairwise_compatibility: list[PairwiseCompatibilityItem] = []
    unlocked_by_sig: dict[frozenset[uuid.UUID], tuple[Any, float]] = {}
    solver = OutfitSolver(registry)

    if is_bootstrapping:
        for g in complementary:
            pw_score, _ = solver.score_items(
                {str(candidate.slot): candidate, str(g.slot): g},
                rule_ids=_PAIRWISE_RULE_IDS,
                empty_default=75.0,
            )
            pairwise_compatibility.append(
                PairwiseCompatibilityItem(
                    garment_id=str(g.id),
                    name=g.name,
                    slot=g.slot,
                    category=g.category,
                    thumb_image_key=g.thumb_image_key,
                    score=pw_score,
                )
            )
        pairwise_compatibility.sort(key=lambda x: x.score, reverse=True)
        if pairwise_compatibility:
            s_unlock = sum(x.score for x in pairwise_compatibility) / len(
                pairwise_compatibility
            )
        else:
            s_unlock = 75.0
        q_top = round(s_unlock, 2)
        unlocked_count = 0
        sample_outfits: list[SampleOutfit] = []
    else:
        solver_closet = [candidate, *active_closet]
        event = _event_for_formality(int(candidate.formality))
        temps = _weather_bands_for_candidate(str(candidate.slot), int(candidate.warmth_weight))
        for temp_c in temps:
            conditions = {
                "availability": {"only_clean": False},
                "weather": {
                    "mode": "preset",
                    "temp_c": temp_c,
                    "precip": "none",
                    "windy": False,
                },
                "event_type": {"event": event},
            }
            result = await solver.solve(
                solver_closet,
                anchor_garments=[candidate],
                conditions=conditions,
                user_context=user_context or {},
                limit=UNLOCK_CAP,
            )
            for outfit in result.outfits:
                if not outfit.is_complete or outfit.total_score < UNLOCK_MIN_SCORE:
                    continue
                sig = frozenset(g.id for g in outfit.items_by_slot.values())
                existing = unlocked_by_sig.get(sig)
                if existing is None or outfit.total_score > existing[0].total_score:
                    unlocked_by_sig[sig] = (outfit, temp_c)

        ranked_unlocks = sorted(
            unlocked_by_sig.values(),
            key=lambda pair: pair[0].total_score,
            reverse=True,
        )[:UNLOCK_CAP]
        unlocked_count = len(ranked_unlocks)
        if unlocked_count > 0:
            top5 = ranked_unlocks[:5]
            q_top = sum(pair[0].total_score for pair in top5) / len(top5)
            s_unlock = min(100.0, 18.0 * math.sqrt(unlocked_count) * (q_top / 80.0))
        else:
            q_top = 0.0
            s_unlock = 0.0

        sample_outfits = [
            SampleOutfit(
                temp_c=temp_c,
                event=event,
                total_score=outfit.total_score,
                template=outfit.template,
                items_by_slot={
                    slot: SampleOutfitItem(
                        id=str(g.id),
                        name=g.name,
                        slot=g.slot,
                        category=g.category,
                        thumb_image_key=g.thumb_image_key,
                        is_candidate=g.id == candidate.id,
                    )
                    for slot, g in outfit.items_by_slot.items()
                },
                score_breakdown={
                    rule_id: RuleScore.model_validate(entry)
                    for rule_id, entry in outfit.score_breakdown.items()
                },
            )
            for outfit, temp_c in ranked_unlocks[:SAMPLE_OUTFITS_LIMIT]
        ]

    # 3. Closet gap bonus B_gap
    f_tier = _formality_tier(int(candidate.formality))
    w_tier = _warmth_tier(int(candidate.warmth_weight))
    cell_count = sum(
        1
        for g in active_closet
        if str(g.slot) == str(candidate.slot)
        and _formality_tier(int(g.formality)) == f_tier
        and _warmth_tier(int(g.warmth_weight)) == w_tier
    )
    if unlocked_count >= 1 or is_bootstrapping:
        if cell_count == 0:
            b_gap = 18.0
            gap_reason = f"Fills empty ({candidate.slot}, {f_tier}, {w_tier}) gap"
        elif cell_count == 1:
            b_gap = 8.0
            gap_reason = f"Adds depth to thin ({candidate.slot}, {f_tier}, {w_tier}) cell"
        else:
            b_gap = 0.0
            gap_reason = None
    else:
        b_gap = 0.0
        gap_reason = None

    # 4. Composite BuyScore & verdict classification
    raw_score = 0.85 * s_unlock + b_gap - p_dup
    buy_score = round(max(0.0, min(100.0, raw_score)), 2)

    verdict: VerdictLabel
    if buy_score >= 70.0 and unlocked_count >= 3 and redundancy_score < 0.86:
        verdict = "STRONG_BUY"
        verdict_reason = (
            f"Unlocks {unlocked_count} complete outfits with low overlap"
            + (f" and {gap_reason.lower()}" if gap_reason else "")
        )
    elif buy_score < 45.0:
        verdict = "SKIP"
        if redundancy_score >= 0.88:
            verdict_reason = "Redundant duplicate"
        elif is_bootstrapping:
            verdict_reason = "Closet too small for full outfit count"
        elif unlocked_count <= 1:
            verdict_reason = "Low versatility with current closet"
        else:
            verdict_reason = "Insufficient value added to current closet"
    else:
        verdict = "CONDITIONAL_BUY"
        if is_bootstrapping:
            verdict_reason = "Closet too small for full outfit count"
        elif unlocked_count >= 3 and redundancy_score >= 0.86:
            verdict_reason = "Matches well, but overlaps with items you own"
        elif redundancy_score >= 0.86:
            verdict_reason = "Overlaps with similar items you already own"
        else:
            verdict_reason = "Moderate versatility with your current closet"

    return BuyOrNotVerdict(
        verdict=verdict,
        verdict_reason=verdict_reason,
        buy_score=buy_score,
        unlocked_count=unlocked_count,
        sample_outfits=sample_outfits,
        duplicates=duplicates,
        redundancy_score=redundancy_score,
        gap_bonus=b_gap,
        gap_bonus_reason=gap_reason,
        is_bootstrapping=is_bootstrapping,
        pairwise_compatibility=pairwise_compatibility,
        score_breakdown=BuyOrNotScoreBreakdown(
            unlock_score=round(s_unlock, 2),
            top_quality=round(q_top, 2),
            gap_bonus=round(b_gap, 2),
            duplicate_penalty=round(p_dup, 2),
            redundancy_score=redundancy_score,
        ),
    )


async def evaluate_scan(
    session: AsyncSession,
    registry: PluginRegistry,
    llm: LLMService,
    user: User,
    scan_id: uuid.UUID,
    *,
    overrides: GarmentAttributesPatch | None = None,
    include_ai_note: bool = True,
) -> BuyOrNotVerdict:
    scan = await scanner_service.get_active_scan(session, scan_id, user.id)
    overrides_dict = _overrides_to_dict(overrides)
    candidate, merged_attrs = build_candidate_from_scan(scan, overrides_dict)
    closet = await closet_service.list_garments(session, user.id, status="active")
    verdict = await evaluate_buy_or_not(
        candidate,
        closet,
        registry,
        user_context=_user_context(user),
    )

    if include_ai_note:
        stylist_note, ai_status = await llm.generate_buy_not_stylist_note(
            session, user, merged_attrs, verdict.model_dump(mode="json")
        )
        verdict = verdict.model_copy(
            update={"stylist_note": stylist_note, "ai_status": ai_status}
        )

    await scanner_service.save_scan_evaluation(
        session,
        scan,
        verdict=verdict.model_dump(mode="json"),
        merged_attrs=merged_attrs if overrides_dict else None,
    )
    return verdict


async def save_to_wishlist(
    session: AsyncSession,
    storage: StorageBackend,
    registry: PluginRegistry,
    user: User,
    scan_id: uuid.UUID,
    *,
    name: str | None = None,
    price_cents: int | None = None,
    currency: str | None = None,
    source_url: str | None = None,
    notes: str | None = None,
    overrides: GarmentAttributesPatch | None = None,
) -> WishlistItem:
    scan = await scanner_service.get_active_scan(session, scan_id, user.id)
    overrides_dict = _overrides_to_dict(overrides)

    if scan.buy_not_verdict_json is not None and not overrides_dict:
        merged_attrs = merge_scan_attributes(scan.extracted_attributes_json)
        validate_slot_category(merged_attrs["slot"], merged_attrs["category"])
        verdict = BuyOrNotVerdict.model_validate(scan.buy_not_verdict_json)
    else:
        current_attrs = (
            merge_scan_attributes(scan.extracted_attributes_json)
            if scan.buy_not_verdict_json is not None
            else None
        )
        candidate, merged_attrs = build_candidate_from_scan(scan, overrides_dict)
        if current_attrs is not None and all(
            merged_attrs[k] == current_attrs[k] for k in _EVAL_ATTR_KEYS
        ):
            verdict = BuyOrNotVerdict.model_validate(scan.buy_not_verdict_json)
        else:
            closet = await closet_service.list_garments(session, user.id, status="active")
            verdict = await evaluate_buy_or_not(
                candidate,
                closet,
                registry,
                user_context=_user_context(user),
            )
            await scanner_service.save_scan_evaluation(
                session,
                scan,
                verdict=verdict.model_dump(mode="json"),
                merged_attrs=merged_attrs if overrides_dict else None,
            )

    wishlist_id = uuid.uuid4()
    dst_cutout = f"{user.id}/wishlist/{wishlist_id}/cutout.webp"
    dst_thumb = f"{user.id}/wishlist/{wishlist_id}/thumb.webp"
    await scanner_service.copy_scan_blobs(storage, scan, dst_cutout, dst_thumb)

    colors = merged_attrs["colors"]
    item_name = (
        name.strip()
        if name
        else str(merged_attrs.get("name") or default_candidate_name(merged_attrs["category"], colors))
    )
    resolved_price = (
        price_cents if price_cents is not None else merged_attrs.get("purchase_price_cents")
    )
    resolved_currency = (currency or user.default_currency or DEFAULT_CURRENCY).upper()
    resolved_source_url = source_url.strip() if source_url else scan.source_url

    attributes_snapshot = {
        "pattern": merged_attrs["pattern"],
        "formality": merged_attrs["formality"],
        "warmth_weight": merged_attrs["warmth_weight"],
        "weather_traits": merged_attrs["weather_traits"],
        "seasons": merged_attrs["seasons"],
    }
    item = WishlistItem(
        id=wishlist_id,
        user_id=user.id,
        name=item_name,
        slot=merged_attrs["slot"],
        category=merged_attrs["category"],
        colors_json=colors,
        attributes_json=attributes_snapshot,
        cutout_image_key=dst_cutout,
        thumb_image_key=dst_thumb,
        source_url=resolved_source_url,
        price_cents=resolved_price,
        currency=resolved_currency,
        verdict_snapshot_json=verdict.model_dump(mode="json"),
        notes=notes,
        embedding=scan.embedding,
    )
    session.add(item)
    await session.commit()
    await session.refresh(item)
    return item


async def list_wishlist(
    session: AsyncSession,
    user_id: uuid.UUID,
) -> list[WishlistItem]:
    return list(
        (
            await session.scalars(
                select(WishlistItem)
                .where(WishlistItem.user_id == user_id)
                .order_by(WishlistItem.created_at.desc())
            )
        ).all()
    )


async def delete_wishlist_item(
    session: AsyncSession,
    storage: StorageBackend,
    wishlist_id: uuid.UUID,
    user_id: uuid.UUID,
) -> None:
    item = await get_owned_or_raise(session, WishlistItem, wishlist_id, user_id)
    blob_keys = (item.cutout_image_key, item.thumb_image_key)
    await session.delete(item)
    await session.commit()
    await delete_blobs_best_effort(storage, blob_keys)
