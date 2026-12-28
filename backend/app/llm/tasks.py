from __future__ import annotations

import asyncio
import base64
import io
import json
import re
from typing import Any

from PIL import Image
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import User
from app.llm.client import LLMService
from app.vision.fashion_clip import (
    CATEGORY_TO_SLOT,
    PATTERNS,
    SEASONS,
    WEATHER_TRAITS,
)

_EVENTS = (
    "casual",
    "work_office",
    "smart_casual",
    "formal",
    "date_night",
    "athletic_outdoors",
    "lounge",
)
_MOODS = (
    "minimalist",
    "bold",
    "cozy",
    "streetwear",
    "classic",
    "dark_academia",
    "coastal_relaxed",
)
_HARMONY_MODES = (
    "auto",
    "neutral_anchor",
    "monochrome",
    "analogous",
    "complementary",
    "high_contrast",
)

_TEMP_RE = re.compile(r"(-?\d+(?:\.\d+)?)\s*°?\s*(c|f)\b", re.IGNORECASE)
_FENCE_RE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.DOTALL | re.IGNORECASE)


def _strip_markdown_fences(text: str) -> str:
    stripped = text.strip()
    match = _FENCE_RE.match(stripped)
    if match:
        return match.group(1).strip()
    return stripped


def _parse_json_object(raw: str | None) -> dict[str, Any] | None:
    if not raw:
        return None
    cleaned = _strip_markdown_fences(raw)
    try:
        parsed = json.loads(cleaned)
    except ValueError:
        return None
    return parsed if isinstance(parsed, dict) else None


def parse_prompt_deterministic(prompt: str) -> dict[str, dict[str, Any]]:
    text = prompt.lower()
    result: dict[str, dict[str, Any]] = {}

    weather: dict[str, Any] = {}
    temp_match = _TEMP_RE.search(text)
    if temp_match:
        val = float(temp_match.group(1))
        unit = temp_match.group(2).lower()
        temp_c = (val - 32.0) * 5.0 / 9.0 if unit == "f" else val
        weather["mode"] = "preset"
        weather["temp_c"] = round(temp_c, 1)
    elif any(w in text for w in ("freezing", "snowy", "snow", "icy")):
        weather["mode"] = "preset"
        weather["temp_c"] = 2.0
    elif any(w in text for w in ("cold", "chilly", "winter")):
        weather["mode"] = "preset"
        weather["temp_c"] = 8.0
    elif any(w in text for w in ("cool", "crisp", "breezy", "autumn", "fall")):
        weather["mode"] = "preset"
        weather["temp_c"] = 14.0
    elif any(w in text for w in ("hot", "heatwave", "scorching", "summer")):
        weather["mode"] = "preset"
        weather["temp_c"] = 30.0
    elif any(w in text for w in ("warm", "sunny", "mild")):
        weather["mode"] = "preset"
        weather["temp_c"] = 23.0

    if any(w in text for w in ("snow", "snowy", "blizzard", "sleet")):
        weather["precip"] = "snow"
    elif any(w in text for w in ("rain", "rainy", "drizzle", "shower", "wet", "storm")):
        weather["precip"] = "rain"

    if any(w in text for w in ("wind", "windy", "gusty", "breezy")):
        weather["windy"] = True

    if weather:
        result["weather"] = weather

    event_keywords: tuple[tuple[str, tuple[str, ...]], ...] = (
        ("formal", ("black tie", "gala", "wedding", "formal", "tuxedo")),
        ("date_night", ("date night", "date", "dinner", "romantic", "cocktail")),
        ("work_office", ("office", "work", "meeting", "interview", "corporate", "business")),
        ("smart_casual", ("smart casual", "brunch", "elevated casual", "polished")),
        ("athletic_outdoors", ("gym", "workout", "run", "running", "hike", "hiking", "athletic", "sport")),
        ("lounge", ("lounge", "home", "cozy in", "staying in", "pajama", "relaxed home")),
        ("casual", ("casual", "everyday", "errands", "weekend")),
    )
    for event_id, keywords in event_keywords:
        if any(k in text for k in keywords):
            result["event_type"] = {"event": event_id}
            break

    mood_keywords: tuple[tuple[str, tuple[str, ...]], ...] = (
        ("dark_academia", ("dark academia", "academia", "tweed", "moody")),
        ("coastal_relaxed", ("coastal", "beach", "linen", "seaside")),
        ("streetwear", ("streetwear", "street", "urban", "oversized")),
        ("minimalist", ("minimalist", "minimal", "clean", "sleek")),
        ("bold", ("bold", "vibrant", "colorful", "statement")),
        ("cozy", ("cozy", "soft", "snug", "knit")),
        ("classic", ("classic", "timeless", "heritage", "preppy")),
    )
    for mood_id, keywords in mood_keywords:
        if any(k in text for k in keywords):
            result["mood"] = {"mood": mood_id}
            break

    harmony_keywords: tuple[tuple[str, tuple[str, ...]], ...] = (
        ("monochrome", ("monochrome", "all black", "all-black", "tonal")),
        ("complementary", ("complementary", "contrast color", "pop of color")),
        ("analogous", ("analogous", "earthy", "similar tones")),
        ("high_contrast", ("high contrast", "black and white")),
        ("neutral_anchor", ("neutral", "neutrals")),
    )
    for mode_id, keywords in harmony_keywords:
        if any(k in text for k in keywords):
            result["color_harmony"] = {"mode": mode_id}
            break

    if any(w in text for w in ("include laundry", "even dirty", "unavailable", "all items")):
        result["availability"] = {"only_clean": False}
    elif any(w in text for w in ("only clean", "clean clothes", "available only")):
        result["availability"] = {"only_clean": True}

    return result


def _validate_conditions_payload(data: dict[str, Any]) -> dict[str, dict[str, Any]]:
    validated: dict[str, dict[str, Any]] = {}

    weather = data.get("weather")
    if isinstance(weather, dict):
        w: dict[str, Any] = {}
        mode = weather.get("mode")
        if mode in ("preset", "live"):
            w["mode"] = mode
        if isinstance(weather.get("temp_c"), (int, float)) and not isinstance(weather.get("temp_c"), bool):
            w["temp_c"] = float(weather["temp_c"])
        if weather.get("precip") in ("none", "rain", "snow"):
            w["precip"] = weather["precip"]
        if isinstance(weather.get("windy"), bool):
            w["windy"] = weather["windy"]
        if w:
            validated["weather"] = w

    event_type = data.get("event_type")
    if isinstance(event_type, dict) and event_type.get("event") in _EVENTS:
        validated["event_type"] = {"event": event_type["event"]}

    mood = data.get("mood")
    if isinstance(mood, dict) and mood.get("mood") in _MOODS:
        validated["mood"] = {"mood": mood["mood"]}

    color_harmony = data.get("color_harmony")
    if isinstance(color_harmony, dict) and color_harmony.get("mode") in _HARMONY_MODES:
        validated["color_harmony"] = {"mode": color_harmony["mode"]}

    availability = data.get("availability")
    if isinstance(availability, dict) and isinstance(availability.get("only_clean"), bool):
        validated["availability"] = {"only_clean": availability["only_clean"]}

    return validated


async def parse_conditions_prompt(
    llm: LLMService,
    session: AsyncSession,
    user: User,
    prompt: str,
) -> tuple[dict[str, dict[str, Any]], str]:
    fallback = parse_prompt_deterministic(prompt)
    system_prompt = (
        "Extract outfit conditions from the user request and return ONLY a JSON object. "
        "Allowed keys:\n"
        '- "weather": {"mode": "preset"|"live", "temp_c": number, "precip": "none"|"rain"|"snow", "windy": boolean}\n'
        f'- "event_type": {{"event": one of {list(_EVENTS)}}}\n'
        f'- "mood": {{"mood": one of {list(_MOODS)}}}\n'
        f'- "color_harmony": {{"mode": one of {list(_HARMONY_MODES)}}}\n'
        '- "availability": {"only_clean": boolean}\n'
        "Omit keys not implied by the prompt."
    )
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": prompt},
    ]
    raw, status = await llm.chat_completion(
        session,
        user,
        messages,
        max_completion_tokens=250,
    )
    if status != "enhanced" or not raw:
        return fallback, status

    parsed = _parse_json_object(raw)
    if parsed is None:
        return fallback, "degraded"

    validated = _validate_conditions_payload(parsed)
    if not validated:
        return fallback, "degraded"
    return validated, "enhanced"


async def generate_outfit_stylist_note(
    llm: LLMService,
    session: AsyncSession,
    user: User,
    outfit_dict: dict[str, Any],
    conditions: dict[str, Any],
) -> tuple[str | None, str]:
    system_prompt = (
        "You are a concise, practical personal stylist. "
        "Write a 1-2 sentence explanation of why this outfit works for the given conditions."
    )
    user_payload = json.dumps({"outfit": outfit_dict, "conditions": conditions}, default=str)
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_payload},
    ]
    return await llm.chat_completion(
        session,
        user,
        messages,
        max_completion_tokens=160,
    )


async def generate_buy_not_stylist_note(
    llm: LLMService,
    session: AsyncSession,
    user: User,
    candidate_attrs: dict[str, Any],
    verdict: dict[str, Any],
) -> tuple[str | None, str]:
    system_prompt = (
        "You are a concise, practical wardrobe advisor. "
        "Write a 1-2 sentence buy-or-skip rationale grounded in the candidate garment and verdict."
    )
    user_payload = json.dumps(
        {"candidate": candidate_attrs, "verdict": verdict}, default=str
    )
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_payload},
    ]
    return await llm.chat_completion(
        session,
        user,
        messages,
        max_completion_tokens=160,
    )


def _resize_cutout_to_512_rgba_webp(cutout_webp: bytes) -> bytes:
    with Image.open(io.BytesIO(cutout_webp)) as img:
        rgba = img.convert("RGBA")
        w, h = rgba.size
        longest = max(w, h)
        if longest > 512:
            scale = 512.0 / float(longest)
            new_size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
            rgba = rgba.resize(new_size, Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        rgba.save(buf, format="WEBP", quality=85)
        return buf.getvalue()


def _validate_refined_attrs(
    data: dict[str, Any], current_attrs: dict[str, Any]
) -> dict[str, Any]:
    refined = dict(current_attrs)

    category = data.get("category")
    if isinstance(category, str) and category in CATEGORY_TO_SLOT:
        refined["category"] = category
        refined["slot"] = CATEGORY_TO_SLOT[category]
    elif isinstance(refined.get("category"), str) and refined["category"] in CATEGORY_TO_SLOT:
        refined["slot"] = CATEGORY_TO_SLOT[refined["category"]]

    pattern = data.get("pattern")
    if isinstance(pattern, str) and pattern in PATTERNS:
        refined["pattern"] = pattern

    for bound_key in ("formality", "warmth_weight"):
        val = data.get(bound_key)
        if isinstance(val, int) and not isinstance(val, bool) and 1 <= val <= 5:
            refined[bound_key] = val

    weather_traits = data.get("weather_traits")
    if isinstance(weather_traits, list):
        valid_traits = [t for t in weather_traits if isinstance(t, str) and t in WEATHER_TRAITS]
        refined["weather_traits"] = valid_traits

    seasons = data.get("seasons")
    if isinstance(seasons, list):
        valid_seasons = [s for s in seasons if isinstance(s, str) and s in SEASONS]
        if valid_seasons:
            refined["seasons"] = valid_seasons

    return refined


async def refine_scan_with_ai(
    llm: LLMService,
    session: AsyncSession,
    user: User,
    cutout_webp: bytes,
    current_attrs: dict[str, Any],
) -> tuple[dict[str, Any] | None, str]:
    resized_webp = await asyncio.to_thread(_resize_cutout_to_512_rgba_webp, cutout_webp)
    b64 = base64.b64encode(resized_webp).decode("ascii")
    data_uri = f"data:image/webp;base64,{b64}"

    system_prompt = (
        "Inspect this garment cutout image and refine its attributes. "
        "Return ONLY a JSON object with any subset of these keys:\n"
        f'- "category": one of {sorted(CATEGORY_TO_SLOT.keys())}\n'
        f'- "pattern": one of {list(PATTERNS)}\n'
        '- "formality": integer 1..5\n'
        '- "warmth_weight": integer 1..5\n'
        f'- "weather_traits": list of values from {list(WEATHER_TRAITS)}\n'
        f'- "seasons": list of values from {list(SEASONS)}'
    )
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": f"Current attributes: {json.dumps(current_attrs, default=str)}",
                },
                {
                    "type": "image_url",
                    "image_url": {"url": data_uri},
                },
            ],
        },
    ]
    raw, status = await llm.chat_completion(
        session,
        user,
        messages,
        max_completion_tokens=250,
        has_512px_cutout=True,
    )
    if status != "enhanced" or not raw:
        return None, status

    parsed = _parse_json_object(raw)
    if parsed is None:
        return None, "degraded"

    return _validate_refined_attrs(parsed, current_attrs), "enhanced"
