from __future__ import annotations

import asyncio
import math
import random
import uuid
from collections.abc import Callable
from datetime import UTC, date, datetime, time, timedelta
from typing import Any
from zoneinfo import ZoneInfo

from sqlalchemy import func, select, text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.config import Settings
from app.db.models import LLMCircuitState, LLMUsageEvent, User, UserLLMConfig

_PT_TZ = ZoneInfo("America/Los_Angeles")
_COUNTED_STATUSES = ("reserved", "completed", "failed_429")


def _ensure_utc(dt: datetime | None) -> datetime | None:
    if dt is None:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def _pt_date(now_utc: datetime) -> date:
    return now_utc.astimezone(_PT_TZ).date()


def next_pt_midnight_utc(now_utc: datetime) -> datetime:
    now_pt = now_utc.astimezone(_PT_TZ)
    next_day = now_pt.date() + timedelta(days=1)
    midnight_pt = datetime.combine(next_day, time.min, tzinfo=_PT_TZ)
    return midnight_pt.astimezone(UTC)


def estimate_tokens(
    prompt_text: str,
    *,
    has_512px_cutout: bool = False,
    max_completion_tokens: int = 400,
) -> int:
    text_tokens = math.ceil(len(prompt_text) / 3.5) if prompt_text else 0
    image_tokens = 260 if has_512px_cutout else 0
    return text_tokens + image_tokens + max(0, max_completion_tokens)


class ThrottleGate:
    def __init__(
        self,
        settings: Settings,
        session_maker: async_sessionmaker[AsyncSession],
        *,
        now_fn: Callable[[], datetime] | None = None,
        jitter_fn: Callable[[], float] | None = None,
    ) -> None:
        self.settings = settings
        self.session_maker = session_maker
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
            async with self.session_maker() as session:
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
                if rpm_used >= self.settings.throttle_rpm_limit:
                    return None
                if (tpm_used + tokens_reserved) > self.settings.throttle_tpm_limit:
                    return None

                global_rpd_used = await session.scalar(
                    select(func.count(LLMUsageEvent.id)).where(
                        LLMUsageEvent.scope_key == scope_key,
                        LLMUsageEvent.status.in_(_COUNTED_STATUSES),
                        LLMUsageEvent.pt_date == pt_day,
                    )
                ) or 0
                if global_rpd_used >= self.settings.throttle_rpd_limit:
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
                    if user_rpd_used >= self.settings.throttle_user_rpd_limit:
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
            async with self.session_maker() as session:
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
            async with self.session_maker() as session:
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
                base_sec = float(self.settings.throttle_circuit_base_sec)
                delay_sec = min(900.0, base_sec * (2 ** (n - 1))) * float(self._jitter_fn())
                circuit.cooldown_until = now_utc + timedelta(seconds=delay_sec)
                circuit.last_error = (error_text or "HTTP 429")[:1000]
                await session.commit()

    async def reconcile_error(self, event_id: uuid.UUID) -> None:
        async with self.session_maker() as session:
            event = await session.get(LLMUsageEvent, event_id)
            if event is not None:
                event.status = "failed_other"
            await session.commit()

    async def get_status(self, session: AsyncSession, user: User) -> dict[str, Any]:
        now_utc = self._now_utc()
        pt_day = _pt_date(now_utc)
        window_start = now_utc - timedelta(seconds=60)
        scope_key = f"server:{self.settings.llm_model}"[:64]

        cfg = await session.get(UserLLMConfig, user.id)
        byok_configured = bool(cfg is not None and cfg.is_enabled)
        server_key_configured = bool(self.settings.api_key.strip())
        provider_active = byok_configured or server_key_configured
        ai_features_enabled = bool(user.ai_features_enabled)
        vision_configured = ai_features_enabled and (
            bool(cfg.vision_enabled) if byok_configured else server_key_configured
        )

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
                LLMUsageEvent.user_id == user.id,
                LLMUsageEvent.status.in_(_COUNTED_STATUSES),
                LLMUsageEvent.pt_date == pt_day,
            )
        ) or 0

        return {
            "mode": self.settings.throttle_mode,
            "provider_active": provider_active,
            "rpm_remaining": max(0, self.settings.throttle_rpm_limit - rpm_used),
            "rpd_user_remaining": max(0, self.settings.throttle_user_rpd_limit - user_rpd_used),
            "rpd_global_remaining": max(0, self.settings.throttle_rpd_limit - global_rpd_used),
            "pt_resets_at": next_pt_midnight_utc(now_utc).isoformat(),
            "circuit_open": circuit_open,
            "byok_configured": byok_configured,
            "ai_features_enabled": ai_features_enabled,
            "vision_configured": vision_configured,
        }
