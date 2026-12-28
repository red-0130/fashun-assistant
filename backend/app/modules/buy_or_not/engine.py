"""Deterministic, non-LLM 'Buy/Not' compatibility engine (SPEC §8.2)."""

from __future__ import annotations

import math
import uuid
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Any

from app.core.vector import cosine_similarity
from app.modules.outfits.solver import OutfitSolver
from app.vision.color_oklch import hex_to_oklch_color
from app.vision.fashion_clip import default_seasons_for_warmth

UNLOCK_MIN_SCORE = 72.0
UNLOCK_CAP = 20
DUPLICATE_THRESHOLD = 0.85
BOOTSTRAP_MIN_COMPLEMENTARY = 3
SAMPLE_OUTFITS_LIMIT = 5
_PAIRWISE_RULE_IDS = ("color", "formality", "vibe")


def oklab_delta_e(
    l1: float, c1: float, h1: float, l2: float, c2: float, h2: float
) -> float:
    r1 = math.radians(float(h1))
    r2 = math.radians(float(h2))
    dl = float(l1) - float(l2)
    da = float(c1) * math.cos(r1) - float(c2) * math.cos(r2)
    db = float(c1) * math.sin(r1) - float(c2) * math.sin(r2)
    return math.sqrt(dl * dl + da * da + db * db)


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


def _normalize_color_dicts(raw_colors: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    if not raw_colors:
        return [hex_to_oklch_color("#808080", 1.0)]
    total = sum(float(c.get("ratio", 1.0)) for c in raw_colors)
    if total <= 0:
        total = 1.0
    out: list[dict[str, Any]] = []
    for c in raw_colors[:3]:
        ratio = float(c.get("ratio", 1.0)) / total
        if all(k in c and c[k] is not None for k in ("l", "c", "h", "hex", "family", "is_neutral")):
            item = dict(c)
            item["ratio"] = round(ratio, 4)
            out.append(item)
        else:
            out.append(hex_to_oklch_color(str(c.get("hex", "#808080")), ratio))
    return out


def default_candidate_name(category: str, colors: list[dict[str, Any]]) -> str:
    family = str(colors[0].get("family", "")).replace("_", " ").strip() if colors else ""
    cat = category.replace("_", " ").strip()
    return f"{family} {cat}".strip().title() or "Scanned Item"


def merge_scan_attributes(
    extracted: dict[str, Any] | None,
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    merged = dict(extracted or {})
    if overrides:
        for key, value in overrides.items():
            if value is not None:
                merged[key] = value
    slot = str(merged.get("slot") or "base_top")
    category = str(merged.get("category") or "t_shirt")
    colors = _normalize_color_dicts(merged.get("colors"))
    pattern = str(merged.get("pattern") or "solid")
    formality = int(merged.get("formality") if merged.get("formality") is not None else 3)
    warmth_weight = int(
        merged.get("warmth_weight") if merged.get("warmth_weight") is not None else 2
    )
    weather_traits = list(merged.get("weather_traits") or [])
    seasons = (
        list(merged["seasons"])
        if merged.get("seasons") is not None
        else default_seasons_for_warmth(warmth_weight)
    )
    merged.update(
        {
            "slot": slot,
            "category": category,
            "colors": colors,
            "pattern": pattern,
            "formality": max(1, min(5, formality)),
            "warmth_weight": max(1, min(5, warmth_weight)),
            "weather_traits": weather_traits,
            "seasons": seasons,
        }
    )
    return merged


def build_candidate_from_scan(
    scan: Any,
    overrides: dict[str, Any] | None = None,
) -> tuple[SimpleNamespace, dict[str, Any]]:
    attrs = merge_scan_attributes(getattr(scan, "extracted_attributes_json", None), overrides)
    colors = attrs["colors"]
    primary = colors[0]
    now = datetime.now(timezone.utc)
    name = str(attrs.get("name") or default_candidate_name(attrs["category"], colors))
    candidate = SimpleNamespace(
        id=scan.id,
        user_id=scan.user_id,
        name=name,
        brand=attrs.get("brand"),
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
        seasons_json=list(attrs["seasons"]),
        purchase_price_cents=attrs.get("purchase_price_cents"),
        is_available=True,
        status="active",
        original_image_key=scan.original_image_key,
        cutout_image_key=scan.cutout_image_key,
        thumb_image_key=scan.thumb_image_key,
        source_url=scan.source_url,
        scan_confidence=float(scan.scan_confidence),
        embedding=scan.embedding,
        created_at=getattr(scan, "created_at", now) or now,
        updated_at=now,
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


def _pairwise_score(candidate: Any, other: Any, registry: Any) -> float:
    items = {str(candidate.slot): candidate, str(other.slot): other}
    w_sum = 0.0
    weighted = 0.0
    for rule in registry.scoring_rules:
        if rule.rule_id not in _PAIRWISE_RULE_IDS:
            continue
        rs = rule.evaluate(items, {})
        score = float(rs["score"] if isinstance(rs, dict) else rs.score)
        weight = float(rs["weight"] if isinstance(rs, dict) else rs.weight)
        w_sum += weight
        weighted += weight * score
    return round(weighted / w_sum, 2) if w_sum > 0 else 75.0


def _compute_duplicates(
    candidate: Any, active_closet: list[Any]
) -> tuple[float, list[dict[str, Any]]]:
    max_sim = 0.0
    duplicates: list[dict[str, Any]] = []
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
                {
                    "garment_id": str(g.id),
                    "name": g.name,
                    "slot": g.slot,
                    "category": g.category,
                    "thumb_image_key": g.thumb_image_key,
                    "similarity": round(sim, 4),
                    "delta_e": round(delta_e, 4),
                    "cosine_similarity": round(cos_val, 4),
                }
            )
    duplicates.sort(key=lambda d: d["similarity"], reverse=True)
    return round(max_sim, 4), duplicates


async def evaluate_buy_or_not(
    candidate: Any,
    closet: list[Any],
    registry: Any,
    *,
    user_context: dict[str, Any] | None = None,
) -> dict[str, Any]:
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
    pairwise_compatibility: list[dict[str, Any]] = []
    unlocked_by_sig: dict[frozenset[uuid.UUID], tuple[Any, float]] = {}

    if is_bootstrapping:
        for g in complementary:
            pw_score = _pairwise_score(candidate, g, registry)
            pairwise_compatibility.append(
                {
                    "garment_id": str(g.id),
                    "name": g.name,
                    "slot": g.slot,
                    "category": g.category,
                    "thumb_image_key": g.thumb_image_key,
                    "score": pw_score,
                }
            )
        pairwise_compatibility.sort(key=lambda x: x["score"], reverse=True)
        if pairwise_compatibility:
            s_unlock = sum(x["score"] for x in pairwise_compatibility) / len(
                pairwise_compatibility
            )
        else:
            s_unlock = 75.0
        q_top = round(s_unlock, 2)
        unlocked_count = 0
        sample_outfits: list[dict[str, Any]] = []
    else:
        solver = OutfitSolver(registry)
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

        sample_outfits = []
        for outfit, temp_c in ranked_unlocks[:SAMPLE_OUTFITS_LIMIT]:
            sample_outfits.append(
                {
                    "temp_c": temp_c,
                    "event": event,
                    "total_score": outfit.total_score,
                    "template": outfit.template,
                    "items_by_slot": {
                        slot: {
                            "id": str(g.id),
                            "name": g.name,
                            "slot": g.slot,
                            "category": g.category,
                            "thumb_image_key": g.thumb_image_key,
                            "is_candidate": g.id == candidate.id,
                        }
                        for slot, g in outfit.items_by_slot.items()
                    },
                    "score_breakdown": outfit.score_breakdown,
                }
            )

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

    return {
        "verdict": verdict,
        "verdict_reason": verdict_reason,
        "buy_score": buy_score,
        "unlocked_count": unlocked_count,
        "sample_outfits": sample_outfits,
        "duplicates": duplicates,
        "redundancy_score": redundancy_score,
        "gap_bonus": b_gap,
        "gap_bonus_reason": gap_reason,
        "is_bootstrapping": is_bootstrapping,
        "pairwise_compatibility": pairwise_compatibility,
        "score_breakdown": {
            "unlock_score": round(s_unlock, 2),
            "top_quality": round(q_top, 2),
            "gap_bonus": round(b_gap, 2),
            "duplicate_penalty": round(p_dup, 2),
            "redundancy_score": redundancy_score,
        },
        "stylist_note": None,
        "ai_status": "disabled",
    }
