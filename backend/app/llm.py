from __future__ import annotations

import asyncio
import base64
import io
import json
import math
import random
import re
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from typing import Any
from zoneinfo import ZoneInfo

import httpx
from PIL import Image
from sqlalchemy import func, select, text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.config import Settings
from app.core.garment import CATEGORY_TO_SLOT, PATTERNS, SEASONS, WEATHER_TRAITS, normalize_colors
from app.core.security import decrypt_secret
from app.db.models import LLMCircuitState, LLMUsageEvent, User, UserLLMConfig
from app.plugins.registry import PluginRegistry
from app.vision.segmentation import encode_webp

_PT_TZ = ZoneInfo("America/Los_Angeles")
_COUNTED_STATUSES = ("reserved", "completed", "failed_429")
_TEMP_RE = re.compile(r"(-?\d+(?:\.\d+)?)\s*°?\s*(c|f)\b", re.IGNORECASE)
_FENCE_RE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.DOTALL | re.IGNORECASE)
_HEX_COLOR_RE = re.compile(r"^#[0-9a-fA-F]{6}$")


def _ensure_utc(dt: datetime | None) -> datetime | None:
    if dt is None:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def _pt_date(now_utc: datetime) -> date:
    return now_utc.astimezone(_PT_TZ).date()


def _next_pt_midnight_utc(now_utc: datetime) -> datetime:
    now_pt = now_utc.astimezone(_PT_TZ)
    next_day = now_pt.date() + timedelta(days=1)
    midnight_pt = datetime.combine(next_day, time.min, tzinfo=_PT_TZ)
    return midnight_pt.astimezone(UTC)


def _estimate_tokens(
    prompt_text: str,
    *,
    has_512px_cutout: bool = False,
    max_completion_tokens: int = 400,
) -> int:
    text_tokens = math.ceil(len(prompt_text) / 3.5) if prompt_text else 0
    image_tokens = 260 if has_512px_cutout else 0
    return text_tokens + image_tokens + max(0, max_completion_tokens)


def _messages_prompt_text(messages: list[dict[str, Any]]) -> str:
    parts: list[str] = []
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, str):
            parts.append(content)
        elif isinstance(content, list):
            for item in content:
                if isinstance(item, dict) and item.get("type") == "text":
                    text_val = item.get("text")
                    if isinstance(text_val, str):
                        parts.append(text_val)
    return "\n".join(parts)


def _strip_markdown_fences(raw: str) -> str:
    stripped = raw.strip()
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


def _encode_cutout_512_webp(cutout_webp: bytes) -> bytes:
    with Image.open(io.BytesIO(cutout_webp)) as img:
        return encode_webp(img, 512, quality=85)


def parse_prompt_deterministic(prompt: str) -> dict[str, dict[str, Any]]:
    prompt_lower = prompt.lower()
    result: dict[str, dict[str, Any]] = {}

    weather: dict[str, Any] = {}
    temp_match = _TEMP_RE.search(prompt_lower)
    if temp_match:
        val = float(temp_match.group(1))
        unit = temp_match.group(2).lower()
        temp_c = (val - 32.0) * 5.0 / 9.0 if unit == "f" else val
        weather["mode"] = "preset"
        weather["temp_c"] = round(temp_c, 1)
    elif any(w in prompt_lower for w in ("freezing", "snowy", "snow", "icy")):
        weather["mode"] = "preset"
        weather["temp_c"] = 2.0
    elif any(w in prompt_lower for w in ("cold", "chilly", "winter")):
        weather["mode"] = "preset"
        weather["temp_c"] = 8.0
    elif any(w in prompt_lower for w in ("cool", "crisp", "breezy", "autumn", "fall")):
        weather["mode"] = "preset"
        weather["temp_c"] = 14.0
    elif any(w in prompt_lower for w in ("hot", "heatwave", "scorching", "summer")):
        weather["mode"] = "preset"
        weather["temp_c"] = 30.0
    elif any(w in prompt_lower for w in ("warm", "sunny", "mild")):
        weather["mode"] = "preset"
        weather["temp_c"] = 23.0

    if any(w in prompt_lower for w in ("snow", "snowy", "blizzard", "sleet")):
        weather["precip"] = "snow"
    elif any(w in prompt_lower for w in ("rain", "rainy", "drizzle", "shower", "wet", "storm")):
        weather["precip"] = "rain"

    if any(w in prompt_lower for w in ("wind", "windy", "gusty", "breezy")):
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
        if any(k in prompt_lower for k in keywords):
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
        if any(k in prompt_lower for k in keywords):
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
        if any(k in prompt_lower for k in keywords):
            result["color_harmony"] = {"mode": mode_id}
            break

    if any(w in prompt_lower for w in ("include laundry", "even dirty", "unavailable", "all items")):
        result["availability"] = {"only_clean": False}
    elif any(w in prompt_lower for w in ("only clean", "clean clothes", "available only")):
        result["availability"] = {"only_clean": True}

    return result


def _validate_conditions_payload(
    data: dict[str, Any],
    enums: dict[tuple[str, str], tuple[str, ...]],
) -> dict[str, dict[str, Any]]:
    validated: dict[str, dict[str, Any]] = {}

    weather = data.get("weather")
    if isinstance(weather, dict):
        w: dict[str, Any] = {}
        mode = weather.get("mode")
        if mode in enums.get(("weather", "mode"), ()):
            w["mode"] = mode
        if isinstance(weather.get("temp_c"), (int, float)) and not isinstance(weather.get("temp_c"), bool):
            w["temp_c"] = float(weather["temp_c"])
        if weather.get("precip") in enums.get(("weather", "precip"), ()):
            w["precip"] = weather["precip"]
        if isinstance(weather.get("windy"), bool):
            w["windy"] = weather["windy"]
        if w:
            validated["weather"] = w

    event_type = data.get("event_type")
    if isinstance(event_type, dict) and event_type.get("event") in enums.get(("event_type", "event"), ()):
        validated["event_type"] = {"event": event_type["event"]}

    mood = data.get("mood")
    if isinstance(mood, dict) and mood.get("mood") in enums.get(("mood", "mood"), ()):
        validated["mood"] = {"mood": mood["mood"]}

    color_harmony = data.get("color_harmony")
    if isinstance(color_harmony, dict) and color_harmony.get("mode") in enums.get(("color_harmony", "mode"), ()):
        validated["color_harmony"] = {"mode": color_harmony["mode"]}

    availability = data.get("availability")
    if isinstance(availability, dict) and isinstance(availability.get("only_clean"), bool):
        validated["availability"] = {"only_clean": availability["only_clean"]}

    return validated


def _validate_refined_attrs(
    data: dict[str, Any], current_attrs: dict[str, Any]
) -> dict[str, Any]:
    refined = dict(current_attrs)

    name = data.get("name")
    if isinstance(name, str):
        cleaned_name = " ".join(name.split())[:160]
        if cleaned_name:
            refined["name"] = cleaned_name

    raw_colors = data.get("colors")
    if isinstance(raw_colors, list):
        valid_swatches: list[dict[str, Any]] = []
        for item in raw_colors:
            if not isinstance(item, dict):
                continue
            hex_val = item.get("hex")
            ratio_val = item.get("ratio")
            if (
                isinstance(hex_val, str)
                and _HEX_COLOR_RE.match(hex_val.strip())
                and isinstance(ratio_val, (int, float))
                and not isinstance(ratio_val, bool)
                and math.isfinite(ratio_val)
                and ratio_val > 0
            ):
                valid_swatches.append({"hex": hex_val.strip(), "ratio": float(ratio_val)})
                if len(valid_swatches) == 3:
                    break
        if valid_swatches:
            refined["colors"] = normalize_colors(valid_swatches)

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


@dataclass(slots=True)
class _AccessState:
    ai_features_enabled: bool
    byok_cfg: UserLLMConfig | None
    byok_configured: bool
    server_key_configured: bool
    provider_active: bool
    vision_configured: bool
    server_scope_key: str


@dataclass(slots=True)
class _ResolvedCredential:
    base_url: str
    api_key: str
    model: str
    use_server_quota: bool
    scope_key: str


class _ThrottleGate:
    def __init__(
        self,
        settings: Settings,
        session_maker: async_sessionmaker[AsyncSession],
        *,
        now_fn: Callable[[], datetime] | None = None,
        jitter_fn: Callable[[], float] | None = None,
    ) -> None:
        self._settings = settings
        self._session_maker = session_maker
        self._now_fn = now_fn or (lambda: datetime.now(UTC))
        self._jitter_fn = jitter_fn or (lambda: random.uniform(0.85, 1.15))
        self._locks: dict[str, asyncio.Lock] = {}

    def _scope_lock(self, scope_key: str) -> asyncio.Lock:
        lock = self._locks.get(scope_key)
        if lock is None:
            lock = asyncio.Lock()
            self._locks[scope_key] = lock
        return lock

    async def _maybe_pg_advisory_lock(self, session: AsyncSession, scope_key: str) -> None:
        bind = session.get_bind()
        if bind is not None and bind.dialect.name == "postgresql":
            await session.execute(
                text("SELECT pg_advisory_xact_lock(hashtext(:scope))"),
                {"scope": scope_key},
            )

    def _now_utc(self) -> datetime:
        now = self._now_fn()
        return _ensure_utc(now) or datetime.now(UTC)

    async def reserve(
        self,
        scope_key: str,
        user_id: uuid.UUID | None,
        tokens_reserved: int,
    ) -> uuid.UUID | None:
        async with self._scope_lock(scope_key):
            async with self._session_maker() as session:
                await self._maybe_pg_advisory_lock(session, scope_key)
                now_utc = self._now_utc()
                pt_day = _pt_date(now_utc)
                window_start = now_utc - timedelta(seconds=60)

                circuit = await session.get(LLMCircuitState, scope_key)
                if circuit is not None:
                    cooldown_until = _ensure_utc(circuit.cooldown_until)
                    if cooldown_until is not None and cooldown_until > now_utc:
                        return None

                rpm_used, tpm_used = (
                    await session.execute(
                        select(
                            func.count(LLMUsageEvent.id),
                            func.coalesce(func.sum(LLMUsageEvent.tokens_reserved), 0),
                        ).where(
                            LLMUsageEvent.scope_key == scope_key,
                            LLMUsageEvent.status.in_(_COUNTED_STATUSES),
                            LLMUsageEvent.created_at >= window_start,
                        )
                    )
                ).one()
                if rpm_used >= self._settings.throttle_rpm_limit:
                    return None
                if (tpm_used + tokens_reserved) > self._settings.throttle_tpm_limit:
                    return None

                global_rpd_used = await session.scalar(
                    select(func.count(LLMUsageEvent.id)).where(
                        LLMUsageEvent.scope_key == scope_key,
                        LLMUsageEvent.status.in_(_COUNTED_STATUSES),
                        LLMUsageEvent.pt_date == pt_day,
                    )
                ) or 0
                if global_rpd_used >= self._settings.throttle_rpd_limit:
                    return None

                if user_id is not None:
                    user_rpd_used = await session.scalar(
                        select(func.count(LLMUsageEvent.id)).where(
                            LLMUsageEvent.scope_key == scope_key,
                            LLMUsageEvent.user_id == user_id,
                            LLMUsageEvent.status.in_(_COUNTED_STATUSES),
                            LLMUsageEvent.pt_date == pt_day,
                        )
                    ) or 0
                    if user_rpd_used >= self._settings.throttle_user_rpd_limit:
                        return None

                event = LLMUsageEvent(
                    id=uuid.uuid4(),
                    scope_key=scope_key,
                    user_id=user_id,
                    pt_date=pt_day,
                    tokens_reserved=tokens_reserved,
                    tokens_actual=None,
                    status="reserved",
                    created_at=now_utc,
                )
                session.add(event)
                await session.commit()
                return event.id

    async def reconcile_success(
        self,
        event_id: uuid.UUID,
        scope_key: str,
        tokens_actual: int | None,
    ) -> None:
        async with self._scope_lock(scope_key):
            async with self._session_maker() as session:
                await self._maybe_pg_advisory_lock(session, scope_key)
                event = await session.get(LLMUsageEvent, event_id)
                if event is not None:
                    event.status = "completed"
                    if tokens_actual is not None:
                        event.tokens_actual = tokens_actual
                circuit = await session.get(LLMCircuitState, scope_key)
                if circuit is not None:
                    circuit.consecutive_429s = 0
                    circuit.cooldown_until = None
                    circuit.last_error = None
                await session.commit()

    async def reconcile_429(
        self,
        event_id: uuid.UUID,
        scope_key: str,
        error_text: str | None = None,
    ) -> None:
        async with self._scope_lock(scope_key):
            async with self._session_maker() as session:
                await self._maybe_pg_advisory_lock(session, scope_key)
                now_utc = self._now_utc()
                event = await session.get(LLMUsageEvent, event_id)
                if event is not None:
                    event.status = "failed_429"
                circuit = await session.get(LLMCircuitState, scope_key)
                if circuit is None:
                    circuit = LLMCircuitState(
                        scope_key=scope_key,
                        consecutive_429s=0,
                        cooldown_until=None,
                    )
                    session.add(circuit)
                n = (circuit.consecutive_429s or 0) + 1
                circuit.consecutive_429s = n
                base_sec = float(self._settings.throttle_circuit_base_sec)
                delay_sec = min(900.0, base_sec * (2 ** (n - 1))) * float(self._jitter_fn())
                circuit.cooldown_until = now_utc + timedelta(seconds=delay_sec)
                circuit.last_error = (error_text or "HTTP 429")[:1000]
                await session.commit()

    async def reconcile_error(self, event_id: uuid.UUID) -> None:
        async with self._session_maker() as session:
            event = await session.get(LLMUsageEvent, event_id)
            if event is not None:
                event.status = "failed_other"
            await session.commit()

    async def usage_snapshot(
        self,
        session: AsyncSession,
        scope_key: str,
        user_id: uuid.UUID,
    ) -> tuple[int, int, int, bool, datetime]:
        now_utc = self._now_utc()
        pt_day = _pt_date(now_utc)
        window_start = now_utc - timedelta(seconds=60)

        circuit = await session.get(LLMCircuitState, scope_key)
        cooldown_until = _ensure_utc(circuit.cooldown_until) if circuit is not None else None
        circuit_open = bool(cooldown_until is not None and cooldown_until > now_utc)

        rpm_used = await session.scalar(
            select(func.count(LLMUsageEvent.id)).where(
                LLMUsageEvent.scope_key == scope_key,
                LLMUsageEvent.status.in_(_COUNTED_STATUSES),
                LLMUsageEvent.created_at >= window_start,
            )
        ) or 0
        global_rpd_used = await session.scalar(
            select(func.count(LLMUsageEvent.id)).where(
                LLMUsageEvent.scope_key == scope_key,
                LLMUsageEvent.status.in_(_COUNTED_STATUSES),
                LLMUsageEvent.pt_date == pt_day,
            )
        ) or 0
        user_rpd_used = await session.scalar(
            select(func.count(LLMUsageEvent.id)).where(
                LLMUsageEvent.scope_key == scope_key,
                LLMUsageEvent.user_id == user_id,
                LLMUsageEvent.status.in_(_COUNTED_STATUSES),
                LLMUsageEvent.pt_date == pt_day,
            )
        ) or 0
        return rpm_used, global_rpd_used, user_rpd_used, circuit_open, now_utc


class LLMService:
    def __init__(
        self,
        settings: Settings,
        session_maker: async_sessionmaker[AsyncSession],
        registry: PluginRegistry,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        now_fn: Callable[[], datetime] | None = None,
        jitter_fn: Callable[[], float] | None = None,
    ) -> None:
        self._settings = settings
        self._session_maker = session_maker
        self._registry = registry
        self._transport = transport
        self._gate = _ThrottleGate(
            settings,
            session_maker,
            now_fn=now_fn,
            jitter_fn=jitter_fn,
        )

    async def _resolve_access(self, session: AsyncSession, user: User) -> _AccessState:
        cfg = await session.get(UserLLMConfig, user.id)
        active_byok = cfg if cfg is not None and cfg.is_enabled else None
        byok_configured = active_byok is not None and bool(active_byok.base_url.strip())
        server_key_configured = bool(
            self._settings.api_key.strip() and self._settings.llm_base_url.strip()
        )
        provider_active = byok_configured or server_key_configured
        ai_features_enabled = bool(user.ai_features_enabled)
        vision_configured = ai_features_enabled and (
            bool(active_byok.vision_enabled) and byok_configured
            if active_byok is not None
            else server_key_configured
        )
        server_scope_key = f"server:{self._settings.llm_model}"[:64]
        return _AccessState(
            ai_features_enabled=ai_features_enabled,
            byok_cfg=active_byok,
            byok_configured=byok_configured,
            server_key_configured=server_key_configured,
            provider_active=provider_active,
            vision_configured=vision_configured,
            server_scope_key=server_scope_key,
        )

    async def _resolve_credential(
        self,
        session: AsyncSession,
        user: User,
        *,
        has_image: bool,
    ) -> tuple[_ResolvedCredential | None, str | None]:
        access = await self._resolve_access(session, user)
        if not access.ai_features_enabled:
            return None, "disabled"

        if access.byok_cfg is not None:
            if has_image and not access.vision_configured:
                # Never fall back to the server key when user disabled BYOK vision.
                return None, "disabled"
            try:
                api_key = decrypt_secret(
                    access.byok_cfg.api_key_encrypted,
                    self._settings.secret_key,
                    user.id,
                )
            except ValueError:
                return None, "degraded"
            byok_url = access.byok_cfg.base_url.strip()
            if not api_key.strip() or not byok_url:
                return None, "disabled"
            return (
                _ResolvedCredential(
                    base_url=byok_url,
                    api_key=api_key,
                    model=access.byok_cfg.model_name,
                    use_server_quota=False,
                    scope_key=f"byok:{user.id}"[:64],
                ),
                None,
            )

        server_key = self._settings.api_key.strip()
        server_url = self._settings.llm_base_url.strip()
        if not server_key or not server_url:
            return None, "disabled"

        return (
            _ResolvedCredential(
                base_url=server_url,
                api_key=server_key,
                model=self._settings.llm_model,
                use_server_quota=self._settings.throttle_mode != "off",
                scope_key=access.server_scope_key,
            ),
            None,
        )

    def _condition_enums(self) -> dict[tuple[str, str], tuple[str, ...]]:
        enums: dict[tuple[str, str], tuple[str, ...]] = {}
        for schema in self._registry.condition_schemas():
            props = schema.json_schema.get("properties")
            if not isinstance(props, dict):
                continue
            for prop_name, prop_spec in props.items():
                if isinstance(prop_spec, dict) and isinstance(prop_spec.get("enum"), list):
                    enums[(schema.condition_id, prop_name)] = tuple(
                        str(v) for v in prop_spec["enum"]
                    )
        return enums

    async def _chat_completion(
        self,
        session: AsyncSession,
        user: User,
        messages: list[dict[str, Any]],
        *,
        max_completion_tokens: int = 400,
        has_512px_cutout: bool = False,
    ) -> tuple[str | None, str]:
        cred, status = await self._resolve_credential(
            session, user, has_image=has_512px_cutout
        )
        if cred is None:
            return None, status or "disabled"

        event_id: uuid.UUID | None = None
        if cred.use_server_quota:
            tokens_reserved = _estimate_tokens(
                _messages_prompt_text(messages),
                has_512px_cutout=has_512px_cutout,
                max_completion_tokens=max_completion_tokens,
            )
            event_id = await self._gate.reserve(cred.scope_key, user.id, tokens_reserved)
            if event_id is None:
                return None, "throttled"

        url = f"{cred.base_url.rstrip('/')}/chat/completions"
        headers = {
            "Authorization": f"Bearer {cred.api_key}",
            "Content-Type": "application/json",
        }
        payload: dict[str, Any] = {
            "model": cred.model,
            "messages": messages,
            "max_tokens": max_completion_tokens,
        }

        try:
            async with httpx.AsyncClient(
                timeout=self._settings.llm_timeout_sec,
                transport=self._transport,
            ) as client:
                resp = await client.post(url, headers=headers, json=payload)
        except httpx.HTTPError:
            if event_id is not None:
                await self._gate.reconcile_error(event_id)
            return None, "degraded"

        if resp.status_code == 429:
            if event_id is not None:
                await self._gate.reconcile_429(event_id, cred.scope_key, resp.text)
            return None, "throttled"

        if resp.status_code < 200 or resp.status_code >= 300:
            if event_id is not None:
                await self._gate.reconcile_error(event_id)
            return None, "degraded"

        try:
            data = resp.json()
            choices = data.get("choices") or []
            message = choices[0].get("message") if choices else None
            content = message.get("content") if isinstance(message, dict) else None
            usage = data.get("usage") if isinstance(data, dict) else None
            tokens_actual = (
                int(usage["total_tokens"])
                if isinstance(usage, dict) and usage.get("total_tokens") is not None
                else None
            )
        except (ValueError, KeyError, IndexError, TypeError):
            if event_id is not None:
                await self._gate.reconcile_error(event_id)
            return None, "degraded"

        if not isinstance(content, str) or not content.strip():
            if event_id is not None:
                await self._gate.reconcile_error(event_id)
            return None, "degraded"

        if event_id is not None:
            await self._gate.reconcile_success(event_id, cred.scope_key, tokens_actual)

        return content.strip(), "enhanced"

    async def get_status(self, session: AsyncSession, user: User) -> dict[str, Any]:
        access = await self._resolve_access(session, user)
        rpm_used, global_rpd_used, user_rpd_used, circuit_open, now_utc = (
            await self._gate.usage_snapshot(session, access.server_scope_key, user.id)
        )
        return {
            "mode": self._settings.throttle_mode,
            "provider_active": access.provider_active,
            "rpm_remaining": max(0, self._settings.throttle_rpm_limit - rpm_used),
            "rpd_user_remaining": max(0, self._settings.throttle_user_rpd_limit - user_rpd_used),
            "rpd_global_remaining": max(0, self._settings.throttle_rpd_limit - global_rpd_used),
            "pt_resets_at": _next_pt_midnight_utc(now_utc).isoformat(),
            "circuit_open": circuit_open,
            "byok_configured": access.byok_configured,
            "ai_features_enabled": access.ai_features_enabled,
            "vision_configured": access.vision_configured,
        }

    async def parse_conditions_prompt(
        self,
        session: AsyncSession,
        user: User,
        prompt: str,
    ) -> tuple[dict[str, dict[str, Any]], str]:
        fallback = parse_prompt_deterministic(prompt)
        enums = self._condition_enums()
        weather_modes = list(enums.get(("weather", "mode"), ()))
        weather_precip = list(enums.get(("weather", "precip"), ()))
        events = list(enums.get(("event_type", "event"), ()))
        moods = list(enums.get(("mood", "mood"), ()))
        harmony_modes = list(enums.get(("color_harmony", "mode"), ()))

        system_prompt = (
            "Extract outfit conditions from the user request and return ONLY a JSON object. "
            "Allowed keys:\n"
            f'- "weather": {{"mode": one of {weather_modes}, "temp_c": number, "precip": one of {weather_precip}, "windy": boolean}}\n'
            f'- "event_type": {{"event": one of {events}}}\n'
            f'- "mood": {{"mood": one of {moods}}}\n'
            f'- "color_harmony": {{"mode": one of {harmony_modes}}}\n'
            '- "availability": {"only_clean": boolean}\n'
            "Omit keys not implied by the prompt."
        )
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ]
        raw, status = await self._chat_completion(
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

        validated = _validate_conditions_payload(parsed, enums)
        if not validated:
            return fallback, "degraded"
        return validated, "enhanced"

    async def generate_outfit_stylist_note(
        self,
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
        return await self._chat_completion(
            session,
            user,
            messages,
            max_completion_tokens=160,
        )

    async def generate_buy_not_stylist_note(
        self,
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
        return await self._chat_completion(
            session,
            user,
            messages,
            max_completion_tokens=160,
        )

    async def refine_scan_with_ai(
        self,
        session: AsyncSession,
        user: User,
        cutout_webp: bytes,
        current_attrs: dict[str, Any],
    ) -> tuple[dict[str, Any] | None, str]:
        cred, status = await self._resolve_credential(session, user, has_image=True)
        if cred is None:
            return None, status or "disabled"

        resized_webp = await asyncio.to_thread(_encode_cutout_512_webp, cutout_webp)
        b64 = base64.b64encode(resized_webp).decode("ascii")
        data_uri = f"data:image/webp;base64,{b64}"

        system_prompt = (
            "Inspect this garment cutout image and refine its attributes. "
            "Return ONLY a JSON object with any subset of these keys:\n"
            '- "name": short 2-5 word visual garment description (e.g. "Navy Oversized Wool Coat"), no invented brand\n'
            '- "colors": list of 1 to 3 {"hex": "#RRGGBB", "ratio": positive float} swatches ordered dominant-first, true garment colors corrected for lighting\n'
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
        raw, status = await self._chat_completion(
            session,
            user,
            messages,
            max_completion_tokens=350,
            has_512px_cutout=True,
        )
        if status != "enhanced" or not raw:
            return None, status

        parsed = _parse_json_object(raw)
        if parsed is None:
            return None, "degraded"

        return _validate_refined_attrs(parsed, current_attrs), "enhanced"


__all__ = [
    "LLMService",
    "parse_prompt_deterministic",
]
