import uuid

import httpx
import numpy as np
import pytest
from fastapi import FastAPI
from sqlalchemy import select

from app.core.vector import EMBEDDING_DIM
from app.db.models import Garment, SavedOutfit, SavedOutfitItem, User
from tests.conftest import register_user, seed_garment


@pytest.mark.anyio
async def test_embedding_round_trip_and_shape_validation(
    client: httpx.AsyncClient,
    app_instance: FastAPI,
) -> None:
    user = await register_user(client, "vec@example.com")
    uid = uuid.UUID(user["user"]["id"])
    expected = np.linspace(-1.0, 1.0, EMBEDDING_DIM, dtype=np.float32)

    async with app_instance.state.session_maker() as session:
        garment = await seed_garment(session, uid, embedding=expected)
        fetched = await session.get(Garment, garment.id)
        assert fetched is not None
        assert fetched.embedding.shape == (EMBEDDING_DIM,)
        assert np.allclose(fetched.embedding, expected, atol=1e-6)

    with pytest.raises(Exception, match="Expected \\(512,\\) embedding"):
        async with app_instance.state.session_maker() as session:
            await seed_garment(session, uid, embedding=np.zeros(128, dtype=np.float32))


@pytest.mark.anyio
async def test_fk_restrict_on_saved_outfit_and_cascade_on_user_delete(
    client: httpx.AsyncClient,
    app_instance: FastAPI,
) -> None:
    user = await register_user(client, "fk@example.com")
    headers = {"Authorization": f"Bearer {user['access_token']}"}
    uid = uuid.UUID(user["user"]["id"])

    async with app_instance.state.session_maker() as session:
        garment = await seed_garment(session, uid)
        outfit = SavedOutfit(
            user_id=uid,
            name="Weekend",
            conditions_snapshot_json={"mood": "classic"},
            total_score=88.5,
            score_breakdown_json={"color": 90},
        )
        session.add(outfit)
        await session.flush()
        session.add(
            SavedOutfitItem(
                outfit_id=outfit.id,
                garment_id=garment.id,
                slot=garment.slot,
                layer_order=2,
            )
        )
        await session.commit()

    storage = app_instance.state.storage
    await storage.put(garment.original_image_key, b"orig")
    await storage.put(garment.cutout_image_key, b"cut")
    await storage.put(garment.thumb_image_key, b"thumb")

    # Hard delete blocked by SavedOutfitItem ON DELETE RESTRICT -> 409; blobs preserved
    blocked = await client.delete(f"/api/v1/garments/{garment.id}?hard=true", headers=headers)
    assert blocked.status_code == 409
    assert await storage.get(garment.original_image_key) == b"orig"

    # Soft delete archives cleanly
    archived = await client.delete(f"/api/v1/garments/{garment.id}?hard=false", headers=headers)
    assert archived.status_code == 204
    active_list = await client.get("/api/v1/garments", headers=headers)
    assert active_list.json() == []
    archived_list = await client.get("/api/v1/garments?status=archived", headers=headers)
    assert [g["id"] for g in archived_list.json()] == [str(garment.id)]

    # Deleting user cascades to garments (after outfit items cleared via outfit cascade)
    async with app_instance.state.session_maker() as session:
        db_user = await session.get(User, uid)
        assert db_user is not None
        await session.delete(db_user)
        await session.commit()
        remaining = (await session.scalars(select(Garment).where(Garment.user_id == uid))).all()
        assert remaining == []
