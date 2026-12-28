import uuid

import httpx
import pytest
from fastapi import FastAPI

from tests.conftest import register_user, seed_garment


@pytest.mark.anyio
async def test_multi_user_closet_and_settings_isolation(
    client: httpx.AsyncClient,
    app_instance: FastAPI,
) -> None:
    user_a = await register_user(client, "user-a@example.com", display_name="User A")
    user_b = await register_user(client, "user-b@example.com", display_name="User B")
    headers_a = {"Authorization": f"Bearer {user_a['access_token']}"}
    headers_b = {"Authorization": f"Bearer {user_b['access_token']}"}
    uid_a = uuid.UUID(user_a["user"]["id"])

    async with app_instance.state.session_maker() as session:
        garment = await seed_garment(session, uid_a, name="Alice Trench Coat", slot="outerwear")

    storage = app_instance.state.storage
    await storage.put(garment.original_image_key, b"orig")
    await storage.put(garment.cutout_image_key, b"cut")
    await storage.put(garment.thumb_image_key, b"thumb")

    # User B cannot list, read, modify, or delete User A's garment
    assert (await client.get("/api/v1/garments", headers=headers_b)).json() == []
    assert (await client.get(f"/api/v1/garments/{garment.id}", headers=headers_b)).status_code == 404
    assert (
        await client.patch(
            f"/api/v1/garments/{garment.id}",
            headers=headers_b,
            json={"is_available": False},
        )
    ).status_code == 404
    assert (
        await client.delete(
            f"/api/v1/garments/{garment.id}?hard=true",
            headers=headers_b,
        )
    ).status_code == 404

    # User A still sees and modifies their own garment
    a_list = await client.get("/api/v1/garments", headers=headers_a)
    assert a_list.status_code == 200
    assert [g["id"] for g in a_list.json()] == [str(garment.id)]

    patched = await client.patch(
        f"/api/v1/garments/{garment.id}",
        headers=headers_a,
        json={"is_available": False},
    )
    assert patched.status_code == 200
    assert patched.json()["is_available"] is False

    # User A's BYOK settings invisible and untouchable by User B
    assert (
        await client.put(
            "/api/v1/settings/byok",
            headers=headers_a,
            json={
                "is_enabled": True,
                "base_url": "https://a.example.com/v1",
                "api_key": "sk-user-a-key",
                "model_name": "model-a",
            },
        )
    ).status_code == 200

    assert (await client.get("/api/v1/settings/byok", headers=headers_b)).status_code == 404
    assert (
        await client.put(
            "/api/v1/settings/byok",
            headers=headers_b,
            json={
                "is_enabled": True,
                "base_url": "https://b.example.com/v1",
                "api_key": "sk-user-b-key",
                "model_name": "model-b",
            },
        )
    ).status_code == 200

    a_byok = await client.get("/api/v1/settings/byok", headers=headers_a)
    assert a_byok.status_code == 200
    assert a_byok.json()["model_name"] == "model-a"
    assert a_byok.json()["base_url"] == "https://a.example.com/v1"
