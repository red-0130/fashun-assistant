import uuid

import httpx
import pytest
from cryptography.exceptions import InvalidTag
from fastapi import FastAPI

from app.core.security import decrypt_secret, encrypt_secret
from app.db.models import UserLLMConfig
from tests.conftest import TEST_SECRET_KEY, register_user


def test_byok_aes_gcm_round_trip_and_aad() -> None:
    uid_a = uuid.uuid4()
    uid_b = uuid.uuid4()
    secret = "AIzaSy-super-secret-value"

    blob1 = encrypt_secret(secret, TEST_SECRET_KEY, uid_a)
    blob2 = encrypt_secret(secret, TEST_SECRET_KEY, uid_a)

    assert blob1 != blob2  # random nonce per encryption
    assert secret.encode("utf-8") not in blob1
    assert decrypt_secret(blob1, TEST_SECRET_KEY, uid_a) == secret

    # Wrong owner AAD fails
    with pytest.raises(InvalidTag):
        decrypt_secret(blob1, TEST_SECRET_KEY, uid_b)

    # Wrong server SECRET_KEY fails
    with pytest.raises(InvalidTag):
        decrypt_secret(blob1, "different-secret-key-32-bytes!!!!", uid_a)


@pytest.mark.anyio
async def test_byok_api_round_trip_masks_key(
    client: httpx.AsyncClient,
    app_instance: FastAPI,
) -> None:
    auth = await register_user(client, "byok@example.com")
    headers = {"Authorization": f"Bearer {auth['access_token']}"}
    uid = uuid.UUID(auth["user"]["id"])
    raw_key = "sk-gemini-never-echo-me"

    # Initial save without api_key -> 422
    missing = await client.put(
        "/api/v1/settings/byok",
        headers=headers,
        json={
            "is_enabled": True,
            "base_url": "https://api.example.com/v1",
            "model_name": "gpt-4o-mini",
        },
    )
    assert missing.status_code == 422

    # Save with api_key -> masked response, encrypted in DB
    saved = await client.put(
        "/api/v1/settings/byok",
        headers=headers,
        json={
            "is_enabled": True,
            "base_url": "https://api.example.com/v1",
            "api_key": raw_key,
            "model_name": "gpt-4o-mini",
            "vision_enabled": False,
        },
    )
    assert saved.status_code == 200
    assert raw_key not in saved.text
    assert saved.json()["has_api_key"] is True

    async with app_instance.state.session_maker() as session:
        row = await session.get(UserLLMConfig, uid)
        assert row is not None
        assert raw_key.encode("utf-8") not in row.api_key_encrypted
        assert decrypt_secret(row.api_key_encrypted, TEST_SECRET_KEY, uid) == raw_key

    # Update model without api_key preserves existing encrypted key
    updated = await client.put(
        "/api/v1/settings/byok",
        headers=headers,
        json={
            "is_enabled": False,
            "base_url": "https://api.example.com/v1",
            "model_name": "gemini-2.5-flash",
            "vision_enabled": True,
        },
    )
    assert updated.status_code == 200
    assert updated.json()["model_name"] == "gemini-2.5-flash"

    async with app_instance.state.session_maker() as session:
        row = await session.get(UserLLMConfig, uid)
        assert row is not None
        assert decrypt_secret(row.api_key_encrypted, TEST_SECRET_KEY, uid) == raw_key

    # GET returns masked config; DELETE removes it
    fetched = await client.get("/api/v1/settings/byok", headers=headers)
    assert fetched.status_code == 200
    assert raw_key not in fetched.text

    deleted = await client.delete("/api/v1/settings/byok", headers=headers)
    assert deleted.status_code == 204
    assert (await client.get("/api/v1/settings/byok", headers=headers)).status_code == 404
