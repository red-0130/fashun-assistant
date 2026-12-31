from __future__ import annotations

import time
import uuid
from datetime import datetime, timedelta, timezone
from io import BytesIO

import httpx
import numpy as np
import pytest
from fastapi import FastAPI
from PIL import Image, ImageDraw
from sqlalchemy import update
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.vector import EMBEDDING_DIM
from app.db.models import Garment, StagedScan
from app.modules.buy_or_not.service import build_candidate_from_scan, evaluate_buy_or_not
from app.modules.scanner.service import purge_expired_staged_scans
from app.vision.color_oklch import hex_to_oklch_color
from tests.conftest import register_user

pytestmark = pytest.mark.anyio


def _unit_vec(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.normal(size=EMBEDDING_DIM).astype(np.float32)
    return v / float(np.linalg.norm(v))


def _make_jpeg(fg: tuple[int, int, int] = (31, 46, 70)) -> bytes:
    img = Image.new("RGB", (320, 320), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.rectangle((80, 60, 240, 260), fill=fg)
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def _auth(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


async def _add_garment(
    session: AsyncSession,
    user_id: uuid.UUID,
    *,
    name: str,
    slot: str,
    category: str,
    hex_color: str = "#1f2e46",
    formality: int = 3,
    warmth_weight: int = 2,
    pattern: str = "solid",
    is_available: bool = True,
    status: str = "active",
    embedding: np.ndarray | None = None,
) -> Garment:
    color = hex_to_oklch_color(hex_color, 1.0)
    gid = uuid.uuid4()
    g = Garment(
        id=gid,
        user_id=user_id,
        name=name,
        brand="Test",
        slot=slot,
        category=category,
        colors_json=[color],
        primary_l=color["l"],
        primary_c=color["c"],
        primary_h=color["h"],
        primary_is_neutral=color["is_neutral"],
        pattern=pattern,
        formality=formality,
        warmth_weight=warmth_weight,
        weather_traits_json=["breathable"] if warmth_weight <= 2 else [],
        seasons_json=["spring", "summer", "autumn", "winter"],
        is_available=is_available,
        status=status,
        original_image_key=f"{user_id}/{gid}/orig.webp",
        cutout_image_key=f"{user_id}/{gid}/cutout.webp",
        thumb_image_key=f"{user_id}/{gid}/thumb.webp",
        embedding=embedding if embedding is not None else _unit_vec(hash(name) % 10_000),
    )
    session.add(g)
    await session.commit()
    await session.refresh(g)
    return g


async def _add_staged_scan(
    session: AsyncSession,
    app_instance: FastAPI,
    user_id: uuid.UUID,
    *,
    slot: str,
    category: str,
    hex_color: str = "#1f2e46",
    formality: int = 3,
    warmth_weight: int = 3,
    embedding: np.ndarray | None = None,
    expires_delta: timedelta = timedelta(hours=24),
) -> StagedScan:
    scan_id = uuid.uuid4()
    color = hex_to_oklch_color(hex_color, 1.0)
    orig_k = f"{user_id}/{scan_id}/orig.webp"
    cut_k = f"{user_id}/{scan_id}/cutout.webp"
    thumb_k = f"{user_id}/{scan_id}/thumb.webp"
    storage = app_instance.state.storage
    await storage.put(orig_k, b"orig-webp", content_type="image/webp")
    await storage.put(cut_k, b"cutout-webp", content_type="image/webp")
    await storage.put(thumb_k, b"thumb-webp", content_type="image/webp")

    scan = StagedScan(
        id=scan_id,
        user_id=user_id,
        mode="buy_or_not",
        source_type="upload",
        original_image_key=orig_k,
        cutout_image_key=cut_k,
        thumb_image_key=thumb_k,
        extracted_attributes_json={
            "slot": slot,
            "category": category,
            "colors": [color],
            "pattern": "solid",
            "formality": formality,
            "warmth_weight": warmth_weight,
            "weather_traits": [],
            "seasons": ["spring", "autumn", "winter"],
        },
        scan_confidence=0.9,
        llm_refined=False,
        embedding=embedding if embedding is not None else _unit_vec(999),
        expires_at=datetime.now(timezone.utc) + expires_delta,
    )
    session.add(scan)
    await session.commit()
    await session.refresh(scan)
    return scan


async def test_duplicate_navy_sweater_triggers_warning_and_not_strong_buy(
    client: httpx.AsyncClient,
    app_instance: FastAPI,
) -> None:
    user = await register_user(client, "dup@example.com")
    uid = uuid.UUID(user["user"]["id"])
    headers = _auth(user["access_token"])

    shared_vec = _unit_vec(101)
    async with app_instance.state.session_maker() as session:
        # Existing identical navy sweater + complementary pieces
        await _add_garment(
            session,
            uid,
            name="Owned Navy Sweater",
            slot="mid_layer",
            category="crewneck_sweater",
            hex_color="#1f2e46",
            formality=3,
            warmth_weight=4,
            embedding=shared_vec,
        )
        await _add_garment(
            session, uid, name="White Tee", slot="base_top", category="t_shirt",
            hex_color="#f5f5f5", formality=2, warmth_weight=2, embedding=shared_vec,
        )
        await _add_garment(
            session, uid, name="Navy Chinos", slot="bottom", category="chinos",
            hex_color="#2a3545", formality=3, warmth_weight=2, embedding=shared_vec,
        )
        await _add_garment(
            session, uid, name="Loafers", slot="footwear", category="loafers",
            hex_color="#3b2f2f", formality=3, warmth_weight=2, embedding=shared_vec,
        )
        # Candidate is near-identical navy crewneck sweater
        scan = await _add_staged_scan(
            session,
            app_instance,
            uid,
            slot="mid_layer",
            category="crewneck_sweater",
            hex_color="#1f2e46",
            formality=3,
            warmth_weight=4,
            embedding=shared_vec,
        )

    resp = await client.post(f"/api/v1/buy-or-not/{scan.id}/evaluate", headers=headers)
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["verdict"] in ("SKIP", "CONDITIONAL_BUY")
    assert body["redundancy_score"] >= 0.99
    assert len(body["duplicates"]) == 1
    assert body["duplicates"][0]["name"] == "Owned Navy Sweater"
    assert body["score_breakdown"]["duplicate_penalty"] == 35.0
    assert body["ai_status"] == "disabled"
    assert body["stylist_note"] is None


async def test_versatile_neutral_blazer_fills_gap_and_returns_strong_buy(
    client: httpx.AsyncClient,
    app_instance: FastAPI,
) -> None:
    user = await register_user(client, "blazer@example.com")
    uid = uuid.UUID(user["user"]["id"])
    headers = _auth(user["access_token"])

    base_vec = _unit_vec(202)
    async with app_instance.state.session_maker() as session:
        # Smart/formal closet with zero formal outerwear
        for i, (cat, hx, f) in enumerate(
            [
                ("dress_shirt", "#f4f4f4", 4),
                ("dress_shirt", "#e8eef5", 4),
                ("dress_shirt", "#f8f6f0", 4),
            ]
        ):
            await _add_garment(
                session, uid, name=f"Shirt {i}", slot="base_top", category=cat,
                hex_color=hx, formality=f, warmth_weight=2, embedding=base_vec,
            )
        for i, (cat, hx, f) in enumerate(
            [
                ("tailored_trousers", "#22252a", 4),
                ("chinos", "#b8aa96", 3),
            ]
        ):
            await _add_garment(
                session, uid, name=f"Bottom {i}", slot="bottom", category=cat,
                hex_color=hx, formality=f, warmth_weight=2, embedding=base_vec,
            )
        await _add_garment(
            session, uid, name="Oxfords", slot="footwear", category="oxford_derby",
            hex_color="#1c1c1c", formality=5, warmth_weight=2, embedding=base_vec,
        )
        await _add_garment(
            session, uid, name="Leather Loafers", slot="footwear", category="loafers",
            hex_color="#4a3728", formality=3, warmth_weight=2, embedding=base_vec,
        )
        scan = await _add_staged_scan(
            session,
            app_instance,
            uid,
            slot="outerwear",
            category="blazer",
            hex_color="#1f2e46",
            formality=4,
            warmth_weight=3,
            embedding=base_vec,
        )

    resp = await client.post(f"/api/v1/buy-or-not/{scan.id}/evaluate", headers=headers)
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["gap_bonus"] == 18.0
    assert body["unlocked_count"] >= 3
    assert len(body["sample_outfits"]) >= 1
    assert body["verdict"] == "STRONG_BUY"
    assert body["buy_score"] >= 70.0
    assert body["is_bootstrapping"] is False
    # Verify candidate flagged inside sample outfits
    assert any(
        item["is_candidate"]
        for outfit in body["sample_outfits"]
        for item in outfit["items_by_slot"].values()
    )


async def test_bootstrapping_closet_uses_pairwise_and_caps_verdict(
    client: httpx.AsyncClient,
    app_instance: FastAPI,
) -> None:
    user = await register_user(client, "boot@example.com")
    uid = uuid.UUID(user["user"]["id"])
    headers = _auth(user["access_token"])

    vec = _unit_vec(303)
    async with app_instance.state.session_maker() as session:
        await _add_garment(
            session, uid, name="Black Trousers", slot="bottom", category="tailored_trousers",
            hex_color="#1a1a1a", formality=4, warmth_weight=2, embedding=vec,
        )
        scan = await _add_staged_scan(
            session,
            app_instance,
            uid,
            slot="outerwear",
            category="blazer",
            hex_color="#2a2d34",
            formality=4,
            warmth_weight=3,
            embedding=vec,
        )

    resp = await client.post(f"/api/v1/buy-or-not/{scan.id}/evaluate", headers=headers)
    assert resp.status_code == 200
    body = resp.json()
    assert body["is_bootstrapping"] is True
    assert body["unlocked_count"] == 0
    assert len(body["pairwise_compatibility"]) == 1
    assert body["verdict"] == "CONDITIONAL_BUY"
    assert "Closet too small for full outfit count" in body["verdict_reason"]


async def test_ephemeral_isolation_wishlist_copy_promote_discard_and_gc(
    client: httpx.AsyncClient,
    app_instance: FastAPI,
) -> None:
    user_a = await register_user(client, "alice_m4@example.com")
    user_b = await register_user(client, "bob_m4@example.com")
    ha = _auth(user_a["access_token"])
    hb = _auth(user_b["access_token"])
    uid_a = uuid.UUID(user_a["user"]["id"])
    storage = app_instance.state.storage

    # Upload buy_or_not scan via API
    upload = await client.post(
        "/api/v1/scans",
        files={"file": ("jacket.jpg", _make_jpeg(), "image/jpeg")},
        data={"mode": "buy_or_not", "source_type": "upload"},
        headers=ha,
    )
    assert upload.status_code == 201, upload.text
    scan_data = upload.json()
    scan_id = scan_data["id"]

    # Staged scan MUST NOT appear in closet or outfit generation
    assert (await client.get("/api/v1/garments", headers=ha)).json() == []
    gen = await client.post("/api/v1/outfits/generate", headers=ha, json={})
    assert gen.status_code == 200
    assert gen.json()["outfits"] == []

    # Cross-tenant isolation on all Buy/Not routes
    assert (await client.post(f"/api/v1/buy-or-not/{scan_id}/evaluate", headers=hb)).status_code == 404
    assert (await client.post(f"/api/v1/buy-or-not/{scan_id}/wishlist", headers=hb)).status_code == 404
    assert (await client.post(f"/api/v1/buy-or-not/{scan_id}/promote", headers=hb)).status_code == 404
    assert (await client.delete(f"/api/v1/scans/{scan_id}", headers=hb)).status_code == 404

    # Save to wishlist (evaluates lazily if not yet evaluated)
    wish_resp = await client.post(
        f"/api/v1/buy-or-not/{scan_id}/wishlist",
        headers=ha,
        json={"name": "Wishlisted Jacket", "price_cents": 15900, "notes": "Check sale"},
    )
    assert wish_resp.status_code == 201, wish_resp.text
    wish = wish_resp.json()
    assert wish["name"] == "Wishlisted Jacket"
    assert wish["price_cents"] == 15900
    assert wish["currency"] == "CAD"
    assert wish["verdict_snapshot_json"]["verdict"] in ("STRONG_BUY", "CONDITIONAL_BUY", "SKIP")
    assert wish["cutout_image_key"] != scan_data["cutout_image_key"]

    # User B cannot see or delete User A's wishlist item
    assert (await client.get("/api/v1/wishlist", headers=hb)).json() == []
    assert (await client.delete(f"/api/v1/wishlist/{wish['id']}", headers=hb)).status_code == 404

    # User A sees wishlist item
    w_list = await client.get("/api/v1/wishlist", headers=ha)
    assert [w["id"] for w in w_list.json()] == [wish["id"]]

    # Force expiry and run GC -> staged scan & its blobs removed, wishlist blobs survive!
    async with app_instance.state.session_maker() as session:
        await session.execute(
            update(StagedScan)
            .where(StagedScan.id == uuid.UUID(scan_id))
            .values(expires_at=datetime.now(timezone.utc) - timedelta(minutes=5))
        )
        await session.commit()
        purged = await purge_expired_staged_scans(session, storage)
        assert purged == 1

    with pytest.raises(FileNotFoundError):
        await storage.get(scan_data["original_image_key"])
    assert await storage.get(wish["cutout_image_key"])
    assert await storage.get(wish["thumb_image_key"])

    # Delete wishlist item removes its blobs
    assert (await client.delete(f"/api/v1/wishlist/{wish['id']}", headers=ha)).status_code == 204
    with pytest.raises(FileNotFoundError):
        await storage.get(wish["cutout_image_key"])

    # Create another scan, promote to closet, verify scan removed
    async with app_instance.state.session_maker() as session:
        scan2 = await _add_staged_scan(
            session, app_instance, uid_a, slot="outerwear", category="blazer", formality=4, warmth_weight=3
        )
        discard_scan = await _add_staged_scan(
            session, app_instance, uid_a, slot="footwear", category="loafers", formality=3, warmth_weight=2
        )

    promoted = await client.post(
        f"/api/v1/buy-or-not/{scan2.id}/promote",
        headers=ha,
        json={"name": "Bought Blazer", "purchase_price_cents": 22000},
    )
    assert promoted.status_code == 201, promoted.text
    assert promoted.json()["name"] == "Bought Blazer"
    assert promoted.json()["purchase_price_cents"] == 22000
    assert promoted.json()["currency"] == "CAD"
    assert promoted.json()["seasons_json"] == ["spring", "autumn", "winter"]
    assert (await client.get(f"/api/v1/scans/{scan2.id}", headers=ha)).status_code == 404
    assert len((await client.get("/api/v1/garments", headers=ha)).json()) == 1

    # Changing user default_currency applies only to newly created items
    pref_resp = await client.patch(
        "/api/v1/auth/me", headers=ha, json={"default_currency": "GBP"}
    )
    assert pref_resp.status_code == 200
    assert pref_resp.json()["default_currency"] == "GBP"
    async with app_instance.state.session_maker() as session:
        gbp_scan = await _add_staged_scan(
            session, app_instance, uid_a, slot="base_top", category="t_shirt", formality=2, warmth_weight=1
        )
    gbp_wish = await client.post(
        f"/api/v1/buy-or-not/{gbp_scan.id}/wishlist",
        headers=ha,
        json={"name": "GBP Tee", "price_cents": 4500},
    )
    assert gbp_wish.status_code == 201, gbp_wish.text
    assert gbp_wish.json()["currency"] == "GBP"
    eur_wish = await client.post(
        f"/api/v1/buy-or-not/{gbp_scan.id}/wishlist",
        headers=ha,
        json={"name": "EUR Tee", "price_cents": 4000, "currency": "eur"},
    )
    assert eur_wish.status_code == 201, eur_wish.text
    assert eur_wish.json()["currency"] == "EUR"
    gbp_promoted = await client.post(
        f"/api/v1/buy-or-not/{gbp_scan.id}/promote",
        headers=ha,
        json={"name": "GBP Tee Owned"},
    )
    assert gbp_promoted.status_code == 201, gbp_promoted.text
    assert gbp_promoted.json()["currency"] == "GBP"
    garments_by_name = {
        g["name"]: g for g in (await client.get("/api/v1/garments", headers=ha)).json()
    }
    assert garments_by_name["Bought Blazer"]["currency"] == "CAD"
    assert garments_by_name["GBP Tee Owned"]["currency"] == "GBP"

    # Explicit discard removes scan + blobs
    assert (await client.delete(f"/api/v1/scans/{discard_scan.id}", headers=ha)).status_code == 204
    with pytest.raises(FileNotFoundError):
        await storage.get(discard_scan.original_image_key)


async def test_buy_or_not_performance_under_180ms_on_300_items(
    app_instance: FastAPI,
) -> None:
    rng = np.random.default_rng(7)
    slot_specs = [
        ("base_top", "t_shirt", 70),
        ("bottom", "jeans", 60),
        ("footwear", "low_top_sneakers", 50),
        ("mid_layer", "crewneck_sweater", 45),
        ("outerwear", "wool_coat", 40),
        ("headwear", "beanie", 15),
        ("accessory", "scarf", 20),
    ]
    uid = uuid.uuid4()
    closet: list[Garment] = []
    for slot, cat, count in slot_specs:
        for i in range(count):
            vec = rng.normal(size=EMBEDDING_DIM).astype(np.float32)
            vec /= float(np.linalg.norm(vec))
            color = hex_to_oklch_color("#1f2e46" if i % 2 == 0 else "#d8d4cc", 1.0)
            gid = uuid.uuid4()
            closet.append(
                Garment(
                    id=gid,
                    user_id=uid,
                    name=f"{cat}-{i}",
                    slot=slot,
                    category=cat,
                    colors_json=[color],
                    primary_l=color["l"],
                    primary_c=color["c"],
                    primary_h=color["h"],
                    primary_is_neutral=color["is_neutral"],
                    pattern="solid",
                    formality=int(rng.integers(1, 6)),
                    warmth_weight=int(rng.integers(1, 6)),
                    weather_traits_json=[],
                    seasons_json=["spring", "summer", "autumn", "winter"],
                    is_available=True,
                    status="active",
                    original_image_key=f"{uid}/{gid}/orig.webp",
                    cutout_image_key=f"{uid}/{gid}/cutout.webp",
                    thumb_image_key=f"{uid}/{gid}/thumb.webp",
                    embedding=vec,
                )
            )
    assert len(closet) == 300

    cand_vec = rng.normal(size=EMBEDDING_DIM).astype(np.float32)
    cand_vec /= float(np.linalg.norm(cand_vec))
    dummy_scan = StagedScan(
        id=uuid.uuid4(),
        user_id=uid,
        mode="buy_or_not",
        source_type="upload",
        original_image_key="o",
        cutout_image_key="c",
        thumb_image_key="t",
        extracted_attributes_json={
            "slot": "outerwear",
            "category": "blazer",
            "colors": [hex_to_oklch_color("#1f2e46", 1.0)],
            "pattern": "solid",
            "formality": 4,
            "warmth_weight": 3,
            "weather_traits": [],
        },
        scan_confidence=0.9,
        llm_refined=False,
        embedding=cand_vec,
        expires_at=datetime.now(timezone.utc) + timedelta(hours=24),
    )
    candidate, _ = build_candidate_from_scan(dummy_scan)

    t0 = time.perf_counter()
    verdict = await evaluate_buy_or_not(candidate, closet, app_instance.state.registry)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert verdict.verdict in ("STRONG_BUY", "CONDITIONAL_BUY", "SKIP")
    assert elapsed_ms < 180.0, f"Buy/Not evaluation took {elapsed_ms:.2f}ms (budget: <180ms)"


async def test_wishlist_lazy_cache_reuse_invalidation_and_422_validation(
    client: httpx.AsyncClient,
    app_instance: FastAPI,
) -> None:
    user = await register_user(client, "cache@example.com")
    uid = uuid.UUID(user["user"]["id"])
    headers = _auth(user["access_token"])

    base_vec = _unit_vec(505)
    async with app_instance.state.session_maker() as session:
        await _add_garment(
            session, uid, name="Shirt A", slot="base_top", category="dress_shirt",
            hex_color="#f4f4f4", formality=4, warmth_weight=2, embedding=base_vec,
        )
        await _add_garment(
            session, uid, name="Trousers A", slot="bottom", category="tailored_trousers",
            hex_color="#22252a", formality=4, warmth_weight=2, embedding=base_vec,
        )
        await _add_garment(
            session, uid, name="Oxfords A", slot="footwear", category="oxford_derby",
            hex_color="#1c1c1c", formality=5, warmth_weight=2, embedding=base_vec,
        )
        scan = await _add_staged_scan(
            session, app_instance, uid, slot="outerwear", category="blazer",
            hex_color="#1f2e46", formality=4, warmth_weight=3, embedding=base_vec,
        )
        scan_id = scan.id

    # Invalid (slot, category) override -> 422 on evaluate and wishlist
    bad_override = {"attribute_overrides": {"slot": "outerwear", "category": "jeans"}}
    assert (
        await client.post(
            f"/api/v1/buy-or-not/{scan_id}/evaluate", headers=headers, json=bad_override
        )
    ).status_code == 422
    assert (
        await client.post(
            f"/api/v1/buy-or-not/{scan_id}/wishlist", headers=headers, json=bad_override
        )
    ).status_code == 422

    # Evaluate and check typed breakdown + RuleScore structure
    eval_resp = await client.post(
        f"/api/v1/buy-or-not/{scan_id}/evaluate",
        headers=headers,
        json={"include_ai_note": False},
    )
    assert eval_resp.status_code == 200, eval_resp.text
    verdict = eval_resp.json()
    assert set(verdict["score_breakdown"].keys()) == {
        "unlock_score",
        "top_quality",
        "gap_bonus",
        "duplicate_penalty",
        "redundancy_score",
    }
    assert len(verdict["sample_outfits"]) >= 1
    for outfit in verdict["sample_outfits"]:
        for rule_id, entry in outfit["score_breakdown"].items():
            assert entry["rule_id"] == rule_id
            assert isinstance(entry["score"], (int, float))
            assert isinstance(entry["weight"], (int, float))
            assert isinstance(entry["reasons"], list)

    # Seed cached stylist_note & ai_status to prove unchanged overrides reuse cached verdict
    async with app_instance.state.session_maker() as session:
        stored = await session.get(StagedScan, scan_id)
        assert stored is not None and stored.buy_not_verdict_json is not None
        stored.buy_not_verdict_json = {
            **stored.buy_not_verdict_json,
            "stylist_note": "Cached note stays intact",
            "ai_status": "enhanced",
        }
        await session.commit()

    unchanged_resp = await client.post(
        f"/api/v1/buy-or-not/{scan_id}/wishlist",
        headers=headers,
        json={
            "name": "Same Attrs Blazer",
            "attribute_overrides": {
                "name": "Same Attrs Blazer",
                "slot": "outerwear",
                "category": "blazer",
                "formality": 4,
                "warmth_weight": 3,
                "pattern": "solid",
                "weather_traits": [],
                "seasons": ["spring", "autumn", "winter"],
                "colors": [hex_to_oklch_color("#1f2e46", 1.0)],
            },
        },
    )
    assert unchanged_resp.status_code == 201, unchanged_resp.text
    snap = unchanged_resp.json()["verdict_snapshot_json"]
    assert snap["stylist_note"] == "Cached note stays intact"
    assert snap["ai_status"] == "enhanced"

    # Changing an evaluation attribute invalidates cache and recomputes verdict
    changed_resp = await client.post(
        f"/api/v1/buy-or-not/{scan_id}/wishlist",
        headers=headers,
        json={
            "name": "Re-evaluated Blazer",
            "attribute_overrides": {"formality": 1},
        },
    )
    assert changed_resp.status_code == 201, changed_resp.text
    snap2 = changed_resp.json()["verdict_snapshot_json"]
    assert snap2["stylist_note"] is None
    assert snap2["ai_status"] == "disabled"
