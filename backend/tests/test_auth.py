import uuid
from datetime import UTC, datetime, timedelta

import httpx
import jwt
import pytest
from fastapi import FastAPI
from pydantic import ValidationError
from sqlalchemy import select

from app.config import Settings
from app.db.models import User
from tests.conftest import TEST_SECRET_KEY, register_user


def test_secret_key_required(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SECRET_KEY", raising=False)
    with pytest.raises(ValidationError):
        Settings(_env_file=None)  # type: ignore[call-arg]


def test_cookie_secure_defaults_false(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SECRET_KEY", TEST_SECRET_KEY)
    cfg = Settings(_env_file=None)  # type: ignore[call-arg]
    assert cfg.cookie_secure is False


@pytest.mark.anyio
async def test_register_login_me_logout(
    client: httpx.AsyncClient,
    app_instance: FastAPI,
) -> None:
    data = await register_user(client, "Alice@Example.com", display_name="Alice")
    assert data["user"]["email"] == "alice@example.com"
    assert data["user"]["default_currency"] == "CAD"
    token = data["access_token"]
    assert "access_token" in client.cookies
    assert "csrf_token" in client.cookies

    # DB stores Argon2id hash, never plaintext password
    async with app_instance.state.session_maker() as session:
        user = await session.scalar(select(User).where(User.email == "alice@example.com"))
        assert user is not None
        assert user.password_hash is not None
        assert user.password_hash.startswith("$argon2id$")

    # Duplicate email (case-insensitive) -> 409
    dup = await client.post(
        "/api/v1/auth/register",
        json={"email": "ALICE@example.com", "password": "another-password", "display_name": "Dup"},
    )
    assert dup.status_code == 409

    # /me via cookie and via Bearer
    me_cookie = await client.get("/api/v1/auth/me")
    assert me_cookie.status_code == 200
    assert me_cookie.json()["email"] == "alice@example.com"

    me_bearer = await client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {token}"})
    assert me_bearer.status_code == 200

    # Bad password & unknown email -> same 401
    bad_pw = await client.post(
        "/api/v1/auth/login",
        json={"email": "alice@example.com", "password": "wrong-password"},
    )
    unknown = await client.post(
        "/api/v1/auth/login",
        json={"email": "nobody@example.com", "password": "wrong-password"},
    )
    assert bad_pw.status_code == 401
    assert unknown.status_code == 401
    assert bad_pw.json()["detail"] == unknown.json()["detail"]

    # Valid login rotates cookies
    ok_login = await client.post(
        "/api/v1/auth/login",
        json={"email": "alice@example.com", "password": "correct-horse-battery"},
    )
    assert ok_login.status_code == 200

    # Cookie mutation without CSRF -> 403
    no_csrf = await client.post("/api/v1/auth/logout")
    assert no_csrf.status_code == 403

    # Cookie mutation with matching CSRF -> 204 and clears cookies
    csrf = client.cookies["csrf_token"]
    ok_logout = await client.post("/api/v1/auth/logout", headers={"X-CSRF-Token": csrf})
    assert ok_logout.status_code == 204
    assert "access_token" not in client.cookies


@pytest.mark.anyio
async def test_bearer_exempt_from_csrf_and_rejects_bad_tokens(client: httpx.AsyncClient) -> None:
    data = await register_user(client, "bob@example.com")
    token = data["access_token"]
    client.cookies.clear()

    # Bearer mutation without CSRF header succeeds
    put_resp = await client.put(
        "/api/v1/settings/byok",
        headers={"Authorization": f"Bearer {token}"},
        json={
            "is_enabled": True,
            "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
            "api_key": "sk-test-secret-1234",
            "model_name": "gemini-2.5-flash",
            "vision_enabled": True,
        },
    )
    assert put_resp.status_code == 200

    # Tampered token -> 401
    tampered = await client.get(
        "/api/v1/auth/me",
        headers={"Authorization": f"Bearer {token}tampered"},
    )
    assert tampered.status_code == 401

    # Expired token -> 401
    expired = jwt.encode(
        {
            "sub": str(uuid.uuid4()),
            "exp": datetime.now(UTC) - timedelta(minutes=5),
        },
        TEST_SECRET_KEY,
        algorithm="HS256",
    )
    exp_resp = await client.get(
        "/api/v1/auth/me",
        headers={"Authorization": f"Bearer {expired}"},
    )
    assert exp_resp.status_code == 401


@pytest.mark.anyio
async def test_patch_me_preferences(client: httpx.AsyncClient) -> None:
    await register_user(client, "carol@example.com", display_name="Carol")
    csrf = client.cookies["csrf_token"]

    # Cookie mutation without CSRF -> 403
    no_csrf = await client.patch(
        "/api/v1/auth/me",
        json={"default_lat": 37.7749, "default_lon": -122.4194},
    )
    assert no_csrf.status_code == 403

    # Update coordinates, default_currency, and ai_features_enabled with CSRF header
    resp = await client.patch(
        "/api/v1/auth/me",
        headers={"X-CSRF-Token": csrf},
        json={
            "default_lat": 37.7749,
            "default_lon": -122.4194,
            "default_currency": "eur",
            "ai_features_enabled": False,
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["display_name"] == "Carol"
    assert body["default_lat"] == pytest.approx(37.7749)
    assert body["default_lon"] == pytest.approx(-122.4194)
    assert body["default_currency"] == "EUR"
    assert body["ai_features_enabled"] is False

    # Invalid / null default_currency -> 422
    for bad_currency in ("US", "123", None):
        bad_cur = await client.patch(
            "/api/v1/auth/me",
            headers={"X-CSRF-Token": csrf},
            json={"default_currency": bad_currency},
        )
        assert bad_cur.status_code == 422

    # Whitespace-only display_name -> 422
    bad_name = await client.patch(
        "/api/v1/auth/me",
        headers={"X-CSRF-Token": csrf},
        json={"display_name": "   "},
    )
    assert bad_name.status_code == 422

    # Partial update preserves untouched fields
    rename = await client.patch(
        "/api/v1/auth/me",
        headers={"X-CSRF-Token": csrf},
        json={"display_name": "Caroline"},
    )
    assert rename.status_code == 200
    renamed = rename.json()
    assert renamed["display_name"] == "Caroline"
    assert renamed["default_lat"] == pytest.approx(37.7749)
    assert renamed["default_lon"] == pytest.approx(-122.4194)
    assert renamed["default_currency"] == "EUR"
    assert renamed["ai_features_enabled"] is False
