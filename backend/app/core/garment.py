from __future__ import annotations

import uuid
from collections.abc import Iterable, Mapping, Sequence
from datetime import datetime
from typing import Any, Literal, TypeVar

from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.storage import StorageBackend
from app.db.models import DEFAULT_CURRENCY
from app.vision.color_oklch import hex_to_oklch_color

T = TypeVar("T")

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
PatternLiteral = Literal[
    "solid",
    "heathered_textured",
    "striped",
    "plaid_check",
    "graphic_logo",
    "floral_print",
    "animal_abstract",
]
WeatherTraitLiteral = Literal[
    "water_resistant",
    "windproof",
    "breathable",
    "delicate_suede",
    "open_toe",
    "uv_protective",
]
SeasonLiteral = Literal["spring", "summer", "autumn", "winter"]
GarmentStatus = Literal["active", "archived"]

SLOT_CATEGORIES: dict[str, tuple[str, ...]] = {
    "headwear": ("cap", "beanie", "bucket_hat", "sun_hat", "beret", "visor"),
    "base_top": (
        "t_shirt",
        "tank_top",
        "polo",
        "dress_shirt",
        "blouse",
        "henley",
        "long_sleeve_tee",
        "bodysuit",
    ),
    "mid_layer": (
        "crewneck_sweater",
        "cardigan",
        "hoodie",
        "sweatshirt",
        "knit_vest",
        "quarter_zip",
        "fleece",
        "overshirt",
    ),
    "outerwear": (
        "blazer",
        "denim_jacket",
        "leather_jacket",
        "bomber",
        "trench_coat",
        "rain_shell",
        "wool_coat",
        "puffer_parka",
    ),
    "bottom": (
        "jeans",
        "chinos",
        "tailored_trousers",
        "cargo_pants",
        "sweatpants",
        "shorts",
        "mini_skirt",
        "midi_maxi_skirt",
    ),
    "one_piece": (
        "casual_dress",
        "cocktail_formal_dress",
        "sweater_dress",
        "jumpsuit",
        "romper",
    ),
    "footwear": (
        "low_top_sneakers",
        "athletic_runners",
        "chelsea_boots",
        "combat_winter_boots",
        "loafers",
        "oxford_derby",
        "heels",
        "sandals",
    ),
    "accessory": (
        "scarf",
        "belt",
        "tote_crossbody_bag",
        "backpack",
        "sunglasses",
        "necktie",
    ),
}

CATEGORY_TO_SLOT: dict[str, str] = {
    cat: slot for slot, cats in SLOT_CATEGORIES.items() for cat in cats
}

PATTERNS: tuple[str, ...] = (
    "solid",
    "heathered_textured",
    "striped",
    "plaid_check",
    "graphic_logo",
    "floral_print",
    "animal_abstract",
)

WEATHER_TRAITS: tuple[str, ...] = (
    "water_resistant",
    "windproof",
    "breathable",
    "delicate_suede",
    "open_toe",
    "uv_protective",
)

SEASONS: tuple[str, ...] = ("spring", "summer", "autumn", "winter")

_OKLCH_REQUIRED_KEYS = ("l", "c", "h", "hex", "family", "is_neutral")
_NULLABLE_ATTRIBUTE_FIELDS = frozenset({"brand", "purchase_price_cents"})


class GarmentValidationError(ValueError):
    """Invalid garment or staged-scan input (maps to HTTP 422)."""


class GarmentNotFoundError(LookupError):
    """Missing, unowned, or expired garment/scan/blob (maps to HTTP 404)."""


class GarmentConflictError(RuntimeError):
    """Garment mutation blocked by persisted references (maps to HTTP 409)."""


def default_seasons_for_warmth(warmth_weight: int) -> list[str]:
    if warmth_weight <= 2:
        return ["spring", "summer"]
    if warmth_weight == 3:
        return ["spring", "summer", "autumn", "winter"]
    return ["autumn", "winter"]


class ColorSwatchIn(BaseModel):
    hex: str = Field(pattern=r"^#[0-9a-fA-F]{6}$")
    ratio: float = Field(gt=0.0, le=1.0)
    l: float | None = None
    c: float | None = None
    h: float | None = None
    family: str | None = None
    is_neutral: bool | None = None


class GarmentAttributesPatch(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=160)
    brand: str | None = Field(default=None, max_length=120)
    slot: BodySlot | None = None
    category: str | None = None
    colors: list[ColorSwatchIn] | None = Field(default=None, min_length=1, max_length=3)
    pattern: PatternLiteral | None = None
    formality: int | None = Field(default=None, ge=1, le=5)
    warmth_weight: int | None = Field(default=None, ge=1, le=5)
    weather_traits: list[WeatherTraitLiteral] | None = None
    seasons: list[SeasonLiteral] | None = None
    purchase_price_cents: int | None = Field(default=None, ge=0)


class GarmentPatchIn(GarmentAttributesPatch):
    is_available: bool | None = None
    status: GarmentStatus | None = None


class GarmentAttributesIn(BaseModel):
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
    purchase_price_cents: int | None = None
    currency: str | None = DEFAULT_CURRENCY
    is_available: bool
    status: str
    original_image_key: str
    cutout_image_key: str
    thumb_image_key: str
    source_url: str | None = None
    scan_confidence: float
    image_flattened: bool = False
    created_at: datetime
    updated_at: datetime

    model_config = {"from_attributes": True}


def validate_slot_category(slot: str, category: str) -> None:
    if category not in SLOT_CATEGORIES.get(slot, ()):
        raise GarmentValidationError(
            f"Category '{category}' is not valid for slot '{slot}'"
        )


def normalize_colors(
    colors: Sequence[ColorSwatchIn | Mapping[str, Any]] | None,
    *,
    allow_empty_fallback: bool = False,
) -> list[dict[str, Any]]:
    if not colors:
        if allow_empty_fallback:
            return [hex_to_oklch_color("#808080", 1.0)]
        raise GarmentValidationError("At least one color swatch is required")

    items = list(colors[:3])
    ratios = [
        float(c.ratio if isinstance(c, ColorSwatchIn) else c.get("ratio", 1.0))
        for c in items
    ]
    total = sum(ratios)
    if total <= 0:
        if allow_empty_fallback:
            total = 1.0
        else:
            raise GarmentValidationError("Color ratios must sum to a positive value")

    out: list[dict[str, Any]] = []
    for c, ratio in zip(items, ratios, strict=True):
        norm_ratio = ratio / total
        if isinstance(c, ColorSwatchIn):
            try:
                out.append(hex_to_oklch_color(c.hex, norm_ratio))
            except ValueError as exc:
                raise GarmentValidationError(str(exc)) from exc
        elif all(k in c and c[k] is not None for k in _OKLCH_REQUIRED_KEYS):
            item = dict(c)
            item["ratio"] = round(norm_ratio, 4)
            out.append(item)
        else:
            try:
                out.append(hex_to_oklch_color(str(c.get("hex", "#808080")), norm_ratio))
            except ValueError as exc:
                raise GarmentValidationError(str(exc)) from exc
    return out


def default_candidate_name(category: str, colors: list[dict[str, Any]]) -> str:
    family = str(colors[0].get("family", "")).replace("_", " ").strip() if colors else ""
    cat = category.replace("_", " ").strip()
    return f"{family} {cat}".strip().title() or "Scanned Item"


def merge_scan_attributes(
    extracted: dict[str, Any] | None,
    overrides: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    base = dict(extracted or {})
    merged = dict(base)
    if overrides:
        for key, value in overrides.items():
            if value is not None or key in _NULLABLE_ATTRIBUTE_FIELDS:
                merged[key] = value

    slot = str(merged.get("slot") or "base_top")
    category = str(merged.get("category") or "t_shirt")
    colors = normalize_colors(merged.get("colors"), allow_empty_fallback=True)
    pattern = str(merged.get("pattern") or "solid")
    formality = max(
        1, min(5, int(merged.get("formality") if merged.get("formality") is not None else 3))
    )
    warmth_weight = max(
        1,
        min(
            5,
            int(merged.get("warmth_weight") if merged.get("warmth_weight") is not None else 2),
        ),
    )
    weather_traits = list(merged.get("weather_traits") or [])

    # Preserve extracted/AI-refined seasons unless caller supplies seasons or changes warmth_weight.
    has_explicit_seasons = bool(overrides and overrides.get("seasons") is not None)
    base_warmth = base.get("warmth_weight")
    warmth_changed = (
        overrides is not None
        and overrides.get("warmth_weight") is not None
        and (base_warmth is None or int(overrides["warmth_weight"]) != int(base_warmth))
    )
    if has_explicit_seasons:
        seasons = list(overrides["seasons"])  # type: ignore[index]
    elif warmth_changed or base.get("seasons") is None:
        seasons = default_seasons_for_warmth(warmth_weight)
    else:
        seasons = list(base["seasons"])

    merged.update(
        {
            "slot": slot,
            "category": category,
            "colors": colors,
            "pattern": pattern,
            "formality": formality,
            "warmth_weight": warmth_weight,
            "weather_traits": weather_traits,
            "seasons": seasons,
        }
    )
    return merged


async def get_owned_or_raise(
    session: AsyncSession,
    model: type[T],
    obj_id: uuid.UUID,
    user_id: uuid.UUID,
) -> T:
    stmt = select(model).where(model.id == obj_id, model.user_id == user_id)  # type: ignore[attr-defined]
    obj = await session.scalar(stmt)
    if obj is None:
        raise GarmentNotFoundError("Not found")
    return obj


async def delete_blobs_best_effort(storage: StorageBackend, keys: Iterable[str]) -> None:
    for key in keys:
        try:
            await storage.delete(key)
        except Exception:
            pass
