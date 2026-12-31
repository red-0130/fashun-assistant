"""Deterministic tests for Milestone 5 LLM throttling, circuit breaker, privacy, BYOK, and tasks."""

from __future__ import annotations

import base64
import io
import json
import os
import uuid
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import httpx
import pytest
from PIL import Image
from sqlalchemy import select

from app.config import Settings
from app.core.security import encrypt_secret
from app.db.models import LLMCircuitState, LLMUsageEvent, User, UserLLMConfig
from app.llm import LLMService, parse_prompt_deterministic
from app.main import create_app
from app.plugins.protocols import ConditionUISchema, SlotSchedulePolicy
from app.plugins.registry import PluginRegistry
from tests.conftest import TEST_SECRET_KEY, register_user

PT_TZ = ZoneInfo("America/Los_Angeles")


class FakeClock:
    """Injectable UTC clock for deterministic throttle and PT-midnight tests."""

    def __init__(self, start: datetime) -> None:
        self.now = start.astimezone(UTC)

    def __call__(self) -> datetime:
        return self.now

    def advance(self, **kwargs: float) -> datetime:
        self.now = self.now + timedelta(**kwargs)
        return self.now


def _ok_completion(content: str, *, prompt_tokens: int = 100, completion_tokens: int = 50) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "choices": [{"message": {"content": content}}],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
        },
    )


def _make_webp_bytes(width: int = 1024, height: int = 768, color: tuple[int, int, int, int] = (20, 40, 80, 255)) -> bytes:
    img = Image.new("RGBA", (width, height), color)
    img.putpixel((0, 0), (0, 0, 0, 0))
    buf = io.BytesIO()
    img.save(buf, format="WEBP")
    return buf.getvalue()


def _make_settings(db_url: str, tmp_path: Path, **overrides: Any) -> Settings:
    params: dict[str, Any] = {
        "_env_file": None,
        "secret_key": TEST_SECRET_KEY,
        "database_url": db_url,
        "storage_backend": "local",
        "storage_dir": str(tmp_path / "blobs"),
        "models_dir": str(tmp_path / "models"),
        "vision_backend": "fixture",
        "cookie_secure": False,
        "api_key": "server-test-key",
        "llm_base_url": "https://mock-llm.local/v1",
        "llm_model": "gemini-2.5-flash",
        "throttle_mode": "free_tier",
        "throttle_rpm_limit": 8,
        "throttle_tpm_limit": 150_000,
        "throttle_rpd_limit": 200,
        "throttle_user_rpd_limit": 20,
        "throttle_circuit_base_sec": 60,
    }
    params.update(overrides)
    return Settings(**params)


async def _make_app_and_client(
    db_url: str,
    tmp_path: Path,
    handler: Callable[[httpx.Request], httpx.Response],
    *,
    clock: FakeClock | None = None,
    jitter_fn: Callable[[], float] = lambda: 1.0,
    **setting_overrides: Any,
):
    cfg = _make_settings(db_url, tmp_path, **setting_overrides)
    transport = httpx.MockTransport(handler)
    app = create_app(
        settings=cfg,
        llm_transport=transport,
        llm_now_fn=clock or FakeClock(datetime(2026, 6, 1, 18, 0, 0, tzinfo=UTC)),
        llm_jitter_fn=jitter_fn,
    )
    llm = app.state.llm
    client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver")
    return app, client, llm


async def _get_user(app, email: str) -> User:
    async with app.state.session_maker() as session:
        res = await session.execute(select(User).where(User.email == email))
        return res.scalar_one()


@pytest.mark.anyio
async def test_rpm_sliding_window(db_url: str, tmp_path: Path) -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return _ok_completion(json.dumps({"mood": {"mood": "minimalist"}}))

    clock = FakeClock(datetime(2026, 6, 1, 18, 0, 0, tzinfo=UTC))
    app, client, _ = await _make_app_and_client(db_url, tmp_path, handler, clock=clock)
    try:
        async with client:
            await register_user(client, "rpm@example.com")
            csrf = {"X-CSRF-Token": client.cookies["csrf_token"]}
            for i in range(8):
                resp = await client.post(
                    "/api/v1/conditions/parse-prompt",
                    json={"prompt": "rainy gallery opening on Friday, moody minimalist vibe"},
                    headers=csrf,
                )
                assert resp.status_code == 200, resp.text
                assert resp.json()["ai_status"] == "enhanced", f"req {i + 1} failed"
            assert calls == 8

            # 9th request within 60s must be throttled without calling upstream.
            resp9 = await client.post(
                "/api/v1/conditions/parse-prompt",
                json={"prompt": "rainy gallery opening on Friday, moody minimalist vibe"},
                headers=csrf,
            )
            assert resp9.status_code == 200, resp9.text
            assert resp9.json()["ai_status"] == "throttled"
            assert calls == 8

            # Advancing clock +61s re-allows upstream.
            clock.advance(seconds=61)
            resp10 = await client.post(
                "/api/v1/conditions/parse-prompt",
                json={"prompt": "rainy gallery opening on Friday, moody minimalist vibe"},
                headers=csrf,
            )
            assert resp10.status_code == 200, resp10.text
            assert resp10.json()["ai_status"] == "enhanced"
            assert calls == 9
    finally:
        await app.state.engine.dispose()


@pytest.mark.anyio
async def test_per_user_rpd_and_tpm_fair_share(db_url: str, tmp_path: Path) -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return _ok_completion(json.dumps({"event_type": {"event": "gallery"}}))

    clock = FakeClock(datetime(2026, 6, 1, 18, 0, 0, tzinfo=UTC))
    app, client, llm = await _make_app_and_client(
        db_url,
        tmp_path,
        handler,
        clock=clock,
        throttle_rpm_limit=100,
        throttle_user_rpd_limit=20,
        throttle_rpd_limit=200,
        throttle_tpm_limit=150_000,
    )
    try:
        async with client:
            await register_user(client, "usera@example.com")
            user_a = await _get_user(app, "usera@example.com")

            # User A exhausts all 20 daily requests.
            for _ in range(20):
                async with app.state.session_maker() as session:
                    _, status = await llm.generate_outfit_stylist_note(
                        session,
                        user_a,
                        {"name": "Look"},
                        {"event_type": {"event": "casual"}},
                    )
                    assert status == "enhanced"
            assert calls == 20

            # 21st request for User A is throttled without hitting upstream.
            async with app.state.session_maker() as session:
                _, status_a21 = await llm.generate_outfit_stylist_note(
                    session,
                    user_a,
                    {"name": "Look"},
                    {"event_type": {"event": "casual"}},
                )
                assert status_a21 == "throttled"
            assert calls == 20

            # User B still works under global 200 RPD.
            await register_user(client, "userb@example.com")
            user_b = await _get_user(app, "userb@example.com")
            async with app.state.session_maker() as session:
                _, status_b = await llm.generate_outfit_stylist_note(
                    session,
                    user_b,
                    {"name": "Look"},
                    {"event_type": {"event": "casual"}},
                )
                assert status_b == "enhanced"
            assert calls == 21

            # Seed a large recent usage event exceeding 150k TPM -> throttles next call.
            async with app.state.session_maker() as session:
                session.add(
                    LLMUsageEvent(
                        scope_key="server:gemini-2.5-flash",
                        user_id=user_b.id,
                        pt_date=clock().astimezone(PT_TZ).date(),
                        status="completed",
                        tokens_reserved=150_000,
                        tokens_actual=150_000,
                        created_at=clock(),
                    )
                )
                await session.commit()

            async with app.state.session_maker() as session:
                _, status_tpm = await llm.generate_outfit_stylist_note(
                    session,
                    user_b,
                    {"name": "Look"},
                    {"event_type": {"event": "casual"}},
                )
                assert status_tpm == "throttled"
            assert calls == 21
    finally:
        await app.state.engine.dispose()


@pytest.mark.anyio
@pytest.mark.parametrize(
    "pt_before_midnight",
    [
        datetime(2026, 1, 15, 23, 59, 59, tzinfo=PT_TZ),  # PST (UTC-8)
        datetime(2026, 7, 15, 23, 59, 59, tzinfo=PT_TZ),  # PDT (UTC-7)
    ],
)
async def test_midnight_pt_reset_pst_and_pdt(
    db_url: str,
    tmp_path: Path,
    pt_before_midnight: datetime,
) -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return _ok_completion("ok")

    clock = FakeClock(pt_before_midnight)
    app, client, llm = await _make_app_and_client(
        db_url,
        tmp_path,
        handler,
        clock=clock,
        throttle_rpd_limit=200,
        throttle_user_rpd_limit=20,
    )
    try:
        async with client:
            await register_user(client, "pt@example.com")
            user = await _get_user(app, "pt@example.com")

            # Seed 200 completed events on the current PT day (spread across synthetic users).
            async with app.state.session_maker() as session:
                earlier_same_pt_day = clock() - timedelta(minutes=10)
                for _ in range(200):
                    session.add(
                        LLMUsageEvent(
                            scope_key="server:gemini-2.5-flash",
                            user_id=None,
                            pt_date=earlier_same_pt_day.astimezone(PT_TZ).date(),
                            status="completed",
                            tokens_reserved=50,
                            tokens_actual=50,
                            created_at=earlier_same_pt_day,
                        )
                    )
                await session.commit()

            # #201 at 23:59:59 PT is throttled.
            async with app.state.session_maker() as session:
                _, status_before = await llm.generate_outfit_stylist_note(
                    session, user, {"name": "Look"}, {}
                )
                assert status_before == "throttled"
                llm_status_before = await llm.get_status(session, user)
                assert llm_status_before["rpd_global_remaining"] == 0
            assert calls == 0

            # Advance 2s -> 00:00:01 PT resets rpd_global_remaining to 200.
            clock.advance(seconds=2)
            async with app.state.session_maker() as session:
                llm_status_after = await llm.get_status(session, user)
                assert llm_status_after["rpd_global_remaining"] == 200
                _, status_after = await llm.generate_outfit_stylist_note(
                    session, user, {"name": "Look"}, {}
                )
                assert status_after == "enhanced"
            assert calls == 1
    finally:
        await app.state.engine.dispose()


@pytest.mark.anyio
async def test_429_circuit_breaker_and_degradation(db_url: str, tmp_path: Path) -> None:
    calls = 0
    mode = "429"

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if mode == "429":
            return httpx.Response(429, json={"error": "rate_limit_exceeded"})
        if mode == "timeout":
            raise httpx.ReadTimeout("upstream timed out", request=request)
        if mode == "500":
            return httpx.Response(500, text="internal server error")
        return _ok_completion("{not valid json")

    clock = FakeClock(datetime(2026, 6, 1, 18, 0, 0, tzinfo=UTC))
    app, client, _ = await _make_app_and_client(
        db_url,
        tmp_path,
        handler,
        clock=clock,
        jitter_fn=lambda: 1.0,
        throttle_circuit_base_sec=60,
    )
    try:
        async with client:
            await register_user(client, "cb@example.com")
            csrf = {"X-CSRF-Token": client.cookies["csrf_token"]}

            # First 429 trips circuit breaker and returns HTTP 200 deterministic payload.
            resp1 = await client.post(
                "/api/v1/conditions/parse-prompt",
                json={"prompt": "rainy gallery opening on Friday, moody minimalist vibe"},
                headers=csrf,
            )
            assert resp1.status_code == 200, resp1.text
            assert resp1.json()["ai_status"] == "throttled"
            assert calls == 1

            # GET /api/v1/settings/llm-status reports circuit_open=True.
            status_resp = await client.get("/api/v1/settings/llm-status")
            assert status_resp.status_code == 200, status_resp.text
            assert status_resp.json()["circuit_open"] is True

            # Subsequent request during cooldown does NOT call upstream.
            resp2 = await client.post(
                "/api/v1/conditions/parse-prompt",
                json={"prompt": "rainy gallery opening on Friday, moody minimalist vibe"},
                headers=csrf,
            )
            assert resp2.status_code == 200, resp2.text
            assert resp2.json()["ai_status"] == "throttled"
            assert calls == 1

            # Advance past 60s cooldown and test timeout / 500 / malformed JSON -> degraded.
            clock.advance(seconds=61)
            for next_mode in ("timeout", "500", "malformed"):
                mode = next_mode
                resp = await client.post(
                    "/api/v1/conditions/parse-prompt",
                    json={"prompt": "rainy gallery opening on Friday, moody minimalist vibe"},
                    headers=csrf,
                )
                assert resp.status_code == 200, resp.text
                assert resp.json()["ai_status"] == "degraded", f"mode={next_mode}"
    finally:
        await app.state.engine.dispose()


@pytest.mark.anyio
async def test_privacy_cutout_only_and_byok_and_scoped_tasks(db_url: str, tmp_path: Path) -> None:
    captured_requests: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_requests.append({"headers": dict(request.headers), "body": body})
        content_str = json.dumps(body)
        if "image_url" in content_str:
            return _ok_completion(
                json.dumps(
                    {
                        "category": "crewneck_sweater",
                        "pattern": "solid",
                        "formality": 3,
                        "warmth_weight": 4,
                        "weather_traits": ["breathable"],
                        "seasons": ["autumn", "winter"],
                    }
                )
            )
        return _ok_completion(
            json.dumps(
                {
                    "weather": {"precip": "rain"},
                    "event_type": {"event": "smart_casual"},
                    "mood": {"mood": "minimalist"},
                }
            )
        )

    clock = FakeClock(datetime(2026, 6, 1, 18, 0, 0, tzinfo=UTC))
    app, client, llm = await _make_app_and_client(db_url, tmp_path, handler, clock=clock)
    try:
        async with client:
            await register_user(client, "priv@example.com")
            user = await _get_user(app, "priv@example.com")

            # 1) refine_scan_with_ai resizes cutout to <=512px RGBA WebP.
            big_cutout = _make_webp_bytes(1024, 768)
            async with app.state.session_maker() as session:
                updated, ai_status = await llm.refine_scan_with_ai(session, user, big_cutout, {"category": "tshirt"})
                assert ai_status == "enhanced"
                assert updated is not None
                assert updated["slot"] == "mid_layer"  # derived from CATEGORY_TO_SLOT["crewneck_sweater"]

            img_req = captured_requests[-1]["body"]
            data_url = next(
                part["image_url"]["url"]
                for msg in img_req["messages"]
                if isinstance(msg.get("content"), list)
                for part in msg["content"]
                if part.get("type") == "image_url"
            )
            assert data_url.startswith("data:image/webp;base64,")
            raw_b64 = data_url.split(",", 1)[1]
            decoded = Image.open(io.BytesIO(base64.b64decode(raw_b64)))
            assert decoded.mode == "RGBA"
            assert max(decoded.size) <= 512

            # 2) User.ai_features_enabled = False returns ai_status="disabled".
            async with app.state.session_maker() as session:
                db_user = await session.get(User, user.id)
                assert db_user is not None
                db_user.ai_features_enabled = False
                await session.commit()
                _, status_off = await llm.generate_outfit_stylist_note(
                    session, db_user, {"name": "Look"}, {}
                )
                assert status_off == "disabled"
                db_user.ai_features_enabled = True
                await session.commit()

            # 3) BYOK bypasses server circuit breaker / quota bucket.
            async with app.state.session_maker() as session:
                session.add(
                    LLMCircuitState(
                        scope_key="server:gemini-2.5-flash",
                        consecutive_429s=3,
                        cooldown_until=clock() + timedelta(minutes=10),
                        last_error="429",
                    )
                )
                session.add(
                    UserLLMConfig(
                        user_id=user.id,
                        base_url="https://byok.local/v1",
                        model_name="custom-model",
                        api_key_encrypted=encrypt_secret("byok-secret-key", TEST_SECRET_KEY, user.id),
                        vision_enabled=False,
                        is_enabled=True,
                    )
                )
                await session.commit()

            calls_before_vision_off = len(captured_requests)
            async with app.state.session_maker() as session:
                db_user = await session.get(User, user.id)
                assert db_user is not None
                # BYOK vision_enabled=False returns disabled without falling back to server key.
                _, status_no_vis = await llm.refine_scan_with_ai(session, db_user, big_cutout, {})
                assert status_no_vis == "disabled"
                assert len(captured_requests) == calls_before_vision_off

                # Text-only BYOK bypasses the open server circuit breaker.
                conditions, status_byok = await llm.parse_conditions_prompt(
                    session, db_user, "rainy gallery opening on Friday, moody minimalist vibe"
                )
                assert status_byok == "enhanced"
                assert "mood" in conditions
                assert captured_requests[-1]["headers"].get("authorization") == "Bearer byok-secret-key"

            # 4) Deterministic lexer handles the gallery prompt without any LLM call.
            det = parse_prompt_deterministic("rainy gallery opening on Friday, moody minimalist vibe")
            assert isinstance(det, dict)
            assert any(k in det for k in ("weather", "event_type", "mood"))
    finally:
        await app.state.engine.dispose()


@pytest.mark.anyio
async def test_llm_status_vision_configured_flags(db_url: str, tmp_path: Path) -> None:
    # 1) No server key and no BYOK -> vision_configured=False
    cfg_none = _make_settings(db_url, tmp_path, api_key="")
    app_none = create_app(settings=cfg_none)
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app_none),
            base_url="http://testserver",
        ) as client:
            await register_user(client, "no-ai@example.com")
            resp = await client.get("/api/v1/settings/llm-status")
            assert resp.status_code == 200, resp.text
            body = resp.json()
            assert body["provider_active"] is False
            assert body["ai_features_enabled"] is True
            assert body["vision_configured"] is False
    finally:
        await app_none.state.engine.dispose()

    # 2) Server key present: reflects ai_features_enabled and BYOK vision_enabled
    cfg_srv = _make_settings(db_url, tmp_path, api_key="server-test-key")
    app_srv = create_app(settings=cfg_srv)
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app_srv),
            base_url="http://testserver",
        ) as client:
            await register_user(client, "srv-ai@example.com")
            csrf = {"X-CSRF-Token": client.cookies["csrf_token"]}

            resp = await client.get("/api/v1/settings/llm-status")
            assert resp.status_code == 200, resp.text
            assert resp.json()["vision_configured"] is True
            assert resp.json()["ai_features_enabled"] is True

            # Disabling AI features hides vision refinement
            patch_off = await client.patch(
                "/api/v1/auth/me", json={"ai_features_enabled": False}, headers=csrf
            )
            assert patch_off.status_code == 200, patch_off.text
            resp_off = await client.get("/api/v1/settings/llm-status")
            assert resp_off.json()["ai_features_enabled"] is False
            assert resp_off.json()["vision_configured"] is False

            # Re-enable AI features, then enable BYOK with vision_enabled=False
            await client.patch("/api/v1/auth/me", json={"ai_features_enabled": True}, headers=csrf)
            put_byok_no_vis = await client.put(
                "/api/v1/settings/byok",
                json={
                    "is_enabled": True,
                    "base_url": "https://byok.example/v1",
                    "api_key": "sk-byok-test",
                    "model_name": "text-only",
                    "vision_enabled": False,
                },
                headers=csrf,
            )
            assert put_byok_no_vis.status_code == 200, put_byok_no_vis.text
            resp_no_vis = await client.get("/api/v1/settings/llm-status")
            assert resp_no_vis.json()["byok_configured"] is True
            assert resp_no_vis.json()["vision_configured"] is False

            # Enable BYOK vision_enabled=True -> vision_configured=True
            put_byok_vis = await client.put(
                "/api/v1/settings/byok",
                json={
                    "is_enabled": True,
                    "base_url": "https://byok.example/v1",
                    "model_name": "vision-model",
                    "vision_enabled": True,
                },
                headers=csrf,
            )
            assert put_byok_vis.status_code == 200, put_byok_vis.text
            resp_vis = await client.get("/api/v1/settings/llm-status")
            assert resp_vis.json()["vision_configured"] is True
    finally:
        await app_srv.state.engine.dispose()


@pytest.mark.anyio
async def test_garment_refine_ai_previews_without_mutating_db(
    db_url: str, tmp_path: Path
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return _ok_completion(
            json.dumps(
                {
                    "category": "crewneck_sweater",
                    "pattern": "striped",
                    "formality": 3,
                    "warmth_weight": 4,
                    "weather_traits": ["breathable"],
                    "seasons": ["autumn", "winter"],
                }
            )
        )

    app, client, _ = await _make_app_and_client(db_url, tmp_path, handler)
    try:
        async with client:
            await register_user(client, "grefine@example.com")
            csrf = {"X-CSRF-Token": client.cookies["csrf_token"]}
            img = Image.new("RGB", (200, 200), (255, 255, 255))
            img.paste((30, 45, 70), (50, 40, 150, 160))
            buf = io.BytesIO()
            img.save(buf, format="JPEG")

            scan_resp = await client.post(
                "/api/v1/scans",
                files={"file": ("item.jpg", buf.getvalue(), "image/jpeg")},
                headers=csrf,
            )
            assert scan_resp.status_code == 201, scan_resp.text
            scan_id = scan_resp.json()["id"]
            commit_resp = await client.post(
                f"/api/v1/scans/{scan_id}/commit",
                json={
                    "name": "Saved Tee",
                    "slot": "base_top",
                    "category": "t_shirt",
                    "colors": [{"hex": "#1e2d46", "ratio": 1.0}],
                    "pattern": "solid",
                    "formality": 2,
                    "warmth_weight": 1,
                    "weather_traits": [],
                },
                headers=csrf,
            )
            assert commit_resp.status_code == 201, commit_resp.text
            gid = commit_resp.json()["id"]

            refine_resp = await client.post(f"/api/v1/garments/{gid}/refine-ai", headers=csrf)
            assert refine_resp.status_code == 200, refine_resp.text
            body = refine_resp.json()
            assert body["ai_status"] == "enhanced"
            assert body["attributes"]["slot"] == "mid_layer"
            assert body["attributes"]["category"] == "crewneck_sweater"
            assert body["attributes"]["pattern"] == "striped"
            assert body["attributes"]["formality"] == 3
            assert body["attributes"]["warmth_weight"] == 4
            assert body["attributes"]["weather_traits"] == ["breathable"]
            assert body["attributes"]["seasons"] == ["autumn", "winter"]

            # Stored garment must remain unchanged until user explicitly PATCHes
            stored = await client.get(f"/api/v1/garments/{gid}")
            assert stored.status_code == 200
            assert stored.json()["slot"] == "base_top"
            assert stored.json()["category"] == "t_shirt"
            assert stored.json()["pattern"] == "solid"
            assert stored.json()["formality"] == 2
            assert stored.json()["warmth_weight"] == 1
    finally:
        await app.state.engine.dispose()


@pytest.mark.anyio
async def test_parse_conditions_prompt_uses_registry_enums(db_url: str, tmp_path: Path) -> None:
    class _CustomEventPlugin:
        condition_id = "event_type"
        priority = 10

        def ui_schema(self) -> ConditionUISchema:
            return ConditionUISchema(
                condition_id=self.condition_id,
                title="Event",
                icon="calendar",
                json_schema={
                    "type": "object",
                    "properties": {
                        "event": {
                            "type": "string",
                            "enum": ["runway_custom"],
                            "default": "runway_custom",
                        }
                    },
                },
                default_value={"event": "runway_custom"},
            )

        async def resolve_context(self, raw_params: dict[str, Any], user_context: dict[str, Any]) -> dict[str, Any]:
            return raw_params

        def adjust_slot_policy(self, resolved_ctx: dict[str, Any], policy: SlotSchedulePolicy) -> SlotSchedulePolicy:
            return policy

        def allows_garment(self, garment: Any, resolved_ctx: dict[str, Any]) -> tuple[bool, str | None]:
            return True, None

        def scoring_directives(self, resolved_ctx: dict[str, Any]) -> dict[str, Any]:
            return {}

    reply_event = "runway_custom"

    def handler(request: httpx.Request) -> httpx.Response:
        return _ok_completion(json.dumps({"event_type": {"event": reply_event}}))

    cfg = _make_settings(db_url, tmp_path)
    app = create_app(settings=cfg)
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            await register_user(client, "enums@example.com")
            user = await _get_user(app, "enums@example.com")

            registry = PluginRegistry()
            registry.register_condition(_CustomEventPlugin())
            llm = LLMService(
                cfg,
                app.state.session_maker,
                registry,
                transport=httpx.MockTransport(handler),
            )
            assert not hasattr(llm, "gate")
            assert not hasattr(llm, "chat_completion")

            async with app.state.session_maker() as session:
                parsed, status = await llm.parse_conditions_prompt(session, user, "going to a runway")
                assert status == "enhanced"
                assert parsed == {"event_type": {"event": "runway_custom"}}

                reply_event = "not_in_registry"
                _, bad_status = await llm.parse_conditions_prompt(session, user, "going to a runway")
                assert bad_status == "degraded"
    finally:
        await app.state.engine.dispose()


@pytest.mark.anyio
async def test_refine_name_colors_and_endpoint_gating(db_url: str, tmp_path: Path) -> None:
    from app.modules.closet.service import refine_garment_ai
    from app.modules.scanner.service import _maybe_auto_refine

    calls = 0
    captured_user_texts: list[str] = []
    next_payload: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        body = json.loads(request.content.decode("utf-8"))
        for msg in body.get("messages", []):
            if msg.get("role") == "user" and isinstance(msg.get("content"), list):
                for part in msg["content"]:
                    if part.get("type") == "text":
                        captured_user_texts.append(part["text"])
        return _ok_completion(json.dumps(next_payload))

    cutout = _make_webp_bytes(256, 256)
    base_colors = [{"hex": "#1e2d46", "ratio": 1.0}]
    base_attrs: dict[str, Any] = {
        "name": "Original Tee",
        "colors": base_colors,
        "slot": "base_top",
        "category": "t_shirt",
    }

    # 1 & 2 & 5) Valid name/colors normalization, invalid fallback, and refine_garment_ai passthrough.
    app, client, llm = await _make_app_and_client(db_url, tmp_path, handler)
    try:
        async with client:
            await register_user(client, "refine-nc@example.com")
            csrf = {"X-CSRF-Token": client.cookies["csrf_token"]}
            user = await _get_user(app, "refine-nc@example.com")

            # 1) Whitespace-collapsed name clamped to 160 chars; >3 colors truncated to 3 and normalized.
            raw_name = "  Navy   " + ("Merino " * 30)
            expected_name = " ".join(raw_name.split())[:160]
            next_payload = {
                "name": raw_name,
                "colors": [
                    {"hex": "#1e3a5f", "ratio": 2.0},
                    {"hex": "#d9d9d9", "ratio": 1.0},
                    {"hex": "#8b4513", "ratio": 1.0},
                    {"hex": "#000000", "ratio": 5.0},
                ],
            }
            async with app.state.session_maker() as session:
                updated, status = await llm.refine_scan_with_ai(session, user, cutout, base_attrs)
            assert status == "enhanced"
            assert updated is not None
            assert updated["name"] == expected_name
            assert len(updated["name"]) == 160
            assert len(updated["colors"]) == 3
            assert sum(c["ratio"] for c in updated["colors"]) == pytest.approx(1.0, abs=1e-2)
            for swatch in updated["colors"]:
                assert {"l", "c", "h", "family", "is_neutral"}.issubset(swatch.keys())

            # 2) Blank name and invalid/empty colors preserve current_attrs.
            for bad_colors in ([], [{"hex": "not-a-hex", "ratio": 1.0}, {"hex": "#112233", "ratio": 0}]):
                next_payload = {"name": "   \t  ", "colors": bad_colors}
                async with app.state.session_maker() as session:
                    updated, status = await llm.refine_scan_with_ai(session, user, cutout, base_attrs)
                assert status == "enhanced"
                assert updated is not None
                assert updated["name"] == "Original Tee"
                assert updated["colors"] == base_colors

            # 5) refine_garment_ai passes garment name & colors in current_attrs and returns refined values.
            img = Image.new("RGB", (200, 200), (255, 255, 255))
            img.paste((30, 45, 70), (50, 40, 150, 160))
            buf = io.BytesIO()
            img.save(buf, format="JPEG")
            scan_resp = await client.post(
                "/api/v1/scans",
                files={"file": ("item.jpg", buf.getvalue(), "image/jpeg")},
                headers=csrf,
            )
            assert scan_resp.status_code == 201, scan_resp.text
            scan_id = scan_resp.json()["id"]
            commit_resp = await client.post(
                f"/api/v1/scans/{scan_id}/commit",
                json={
                    "name": "Saved Navy Tee",
                    "slot": "base_top",
                    "category": "t_shirt",
                    "colors": base_colors,
                    "pattern": "solid",
                    "formality": 2,
                    "warmth_weight": 1,
                    "weather_traits": [],
                },
                headers=csrf,
            )
            assert commit_resp.status_code == 201, commit_resp.text
            gid = uuid.UUID(commit_resp.json()["id"])

            next_payload = {
                "name": "Refined Navy Crew",
                "colors": [{"hex": "#223355", "ratio": 1.0}],
            }
            captured_user_texts.clear()
            async with app.state.session_maker() as session:
                g_status, g_attrs = await refine_garment_ai(
                    session, app.state.storage, llm, user, gid
                )
            assert g_status == "enhanced"
            assert g_attrs["name"] == "Refined Navy Crew"
            assert len(g_attrs["colors"]) == 1
            assert g_attrs["colors"][0]["hex"].lower() == "#223355"
            assert captured_user_texts
            prefix = "Current attributes: "
            sent_attrs = json.loads(captured_user_texts[-1].removeprefix(prefix))
            assert sent_attrs["name"] == "Saved Navy Tee"
            assert sent_attrs["colors"][0]["hex"].lower() == "#1e2d46"

            # 3b) BYOK config with blank base_url returns disabled with 0 HTTP calls.
            async with app.state.session_maker() as session:
                session.add(
                    UserLLMConfig(
                        user_id=user.id,
                        base_url="",
                        model_name="custom-model",
                        api_key_encrypted=encrypt_secret("byok-key", TEST_SECRET_KEY, user.id),
                        vision_enabled=True,
                        is_enabled=True,
                    )
                )
                await session.commit()
                calls_before = calls
                db_user = await session.get(User, user.id)
                assert db_user is not None
                updated, status = await llm.refine_scan_with_ai(session, db_user, cutout, base_attrs)
            assert status == "disabled"
            assert updated is None
            assert calls == calls_before

            # 4c) _maybe_auto_refine refines name + colors when both api_key and llm_base_url are set.
            async with app.state.session_maker() as session:
                cfg_row = await session.get(UserLLMConfig, user.id)
                if cfg_row is not None:
                    await session.delete(cfg_row)
                    await session.commit()
                db_user = await session.get(User, user.id)
                assert db_user is not None
                next_payload = {
                    "name": "Auto Refined Knit",
                    "colors": [{"hex": "#334455", "ratio": 1.0}],
                }
                auto_attrs, auto_status, auto_refined = await _maybe_auto_refine(
                    llm, session, db_user, cutout, base_attrs, scan_confidence=0.3
                )
            assert auto_status == "enhanced"
            assert auto_refined is True
            assert auto_attrs["name"] == "Auto Refined Knit"
            assert auto_attrs["colors"][0]["hex"].lower() == "#334455"
    finally:
        await app.state.engine.dispose()

    # 3a & 4a/4b) Server settings with blank llm_base_url or blank api_key gate with 0 HTTP calls.
    for label, overrides in (
        ("blank_url", {"llm_base_url": ""}),
        ("blank_key", {"api_key": ""}),
    ):
        sub_calls = 0

        def sub_handler(request: httpx.Request) -> httpx.Response:
            nonlocal sub_calls
            sub_calls += 1
            return _ok_completion("{}")

        app_off, client_off, llm_off = await _make_app_and_client(
            db_url, tmp_path / label, sub_handler, **overrides
        )
        try:
            async with client_off:
                await register_user(client_off, f"{label}@example.com")
                u = await _get_user(app_off, f"{label}@example.com")
                async with app_off.state.session_maker() as session:
                    if label == "blank_url":
                        upd, st = await llm_off.refine_scan_with_ai(session, u, cutout, base_attrs)
                        assert st == "disabled"
                        assert upd is None
                    auto_attrs, auto_st, auto_ref = await _maybe_auto_refine(
                        llm_off, session, u, cutout, base_attrs, scan_confidence=0.3
                    )
                assert auto_st == "disabled"
                assert auto_ref is False
                assert auto_attrs == base_attrs
                assert sub_calls == 0
        finally:
            await app_off.state.engine.dispose()


@pytest.mark.skipif(not os.getenv("API_KEY"), reason="API_KEY not set")
@pytest.mark.anyio
async def test_live_gemini_smoke(db_url: str, tmp_path: Path) -> None:
    cfg = _make_settings(
        db_url,
        tmp_path,
        api_key=os.environ["API_KEY"],
        llm_base_url=os.getenv("LLM_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai/"),
        llm_model=os.getenv("LLM_MODEL", "gemini-2.5-flash"),
    )
    app = create_app(settings=cfg)
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            await register_user(client, "smoke@example.com")
            resp = await client.post(
                "/api/v1/conditions/parse-prompt",
                json={"prompt": "rainy gallery opening on Friday, moody minimalist vibe"},
            )
            assert resp.status_code == 200, resp.text
            assert resp.json()["ai_status"] in {"enhanced", "throttled", "degraded"}
    finally:
        await app.state.engine.dispose()
