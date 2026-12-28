from __future__ import annotations

import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from typing import Any

import httpx
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.config import Settings
from app.core.security import decrypt_secret
from app.db.models import User, UserLLMConfig
from app.llm.throttle import ThrottleGate, estimate_tokens


@dataclass(slots=True)
class _ResolvedCredential:
    base_url: str
    api_key: str
    model: str
    use_server_quota: bool
    scope_key: str


def _messages_prompt_text(messages: list[dict[str, Any]]) -> str:
    parts: list[str] = []
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, str):
            parts.append(content)
        elif isinstance(content, list):
            for item in content:
                if isinstance(item, dict) and item.get("type") == "text":
                    text = item.get("text")
                    if isinstance(text, str):
                        parts.append(text)
    return "\n".join(parts)


class LLMService:
    def __init__(
        self,
        settings: Settings,
        session_maker: async_sessionmaker[AsyncSession],
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        now_fn: Callable[[], datetime] | None = None,
        jitter_fn: Callable[[], float] | None = None,
    ) -> None:
        self.settings = settings
        self.session_maker = session_maker
        self.transport = transport
        self.gate = ThrottleGate(
            settings,
            session_maker,
            now_fn=now_fn,
            jitter_fn=jitter_fn,
        )

    async def _resolve_credential(
        self,
        session: AsyncSession,
        user: User,
        *,
        has_image: bool,
    ) -> tuple[_ResolvedCredential | None, str | None]:
        if not user.ai_features_enabled:
            return None, "disabled"

        cfg = await session.get(UserLLMConfig, user.id)
        if cfg is not None and cfg.is_enabled:
            if has_image and not cfg.vision_enabled:
                # Never fall back to the server key when user disabled BYOK vision.
                return None, "disabled"
            try:
                api_key = decrypt_secret(
                    cfg.api_key_encrypted,
                    self.settings.secret_key,
                    user.id,
                )
            except ValueError:
                return None, "degraded"
            return (
                _ResolvedCredential(
                    base_url=cfg.base_url,
                    api_key=api_key,
                    model=cfg.model_name,
                    use_server_quota=False,
                    scope_key=f"byok:{user.id}"[:64],
                ),
                None,
            )

        server_key = self.settings.api_key.strip()
        if not server_key:
            return None, "disabled"

        scope_key = f"server:{self.settings.llm_model}"[:64]
        return (
            _ResolvedCredential(
                base_url=self.settings.llm_base_url,
                api_key=server_key,
                model=self.settings.llm_model,
                use_server_quota=self.settings.throttle_mode != "off",
                scope_key=scope_key,
            ),
            None,
        )

    async def chat_completion(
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
            tokens_reserved = estimate_tokens(
                _messages_prompt_text(messages),
                has_512px_cutout=has_512px_cutout,
                max_completion_tokens=max_completion_tokens,
            )
            event_id = await self.gate.reserve(cred.scope_key, user.id, tokens_reserved)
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
                timeout=self.settings.llm_timeout_sec,
                transport=self.transport,
            ) as client:
                resp = await client.post(url, headers=headers, json=payload)
        except httpx.HTTPError:
            if event_id is not None:
                await self.gate.reconcile_error(event_id)
            return None, "degraded"

        if resp.status_code == 429:
            if event_id is not None:
                await self.gate.reconcile_429(event_id, cred.scope_key, resp.text)
            return None, "throttled"

        if resp.status_code < 200 or resp.status_code >= 300:
            if event_id is not None:
                await self.gate.reconcile_error(event_id)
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
                await self.gate.reconcile_error(event_id)
            return None, "degraded"

        if not isinstance(content, str) or not content.strip():
            if event_id is not None:
                await self.gate.reconcile_error(event_id)
            return None, "degraded"

        if event_id is not None:
            await self.gate.reconcile_success(event_id, cred.scope_key, tokens_actual)

        return content.strip(), "enhanced"
