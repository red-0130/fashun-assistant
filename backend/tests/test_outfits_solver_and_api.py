from __future__ import annotations

import time
import uuid
from types import SimpleNamespace

import httpx
import numpy as np
import pytest
from fastapi import FastAPI
from contextlib import contextmanager

from sqlalchemy import event
from sqlalchemy.ext.asyncio import async_sessionmaker

from app.config import Settings
from app.core.garment import GarmentNotFoundError
from app.core.vector import EMBEDDING_DIM
from app.db.models import User
from app.modules.outfits import service as outfits_service
from app.modules.outfits.solver import (
    CORE_SLOTS,
    LAYER_ORDER,
    OutfitSolver,
    SolverValidationError,
)
from app.plugins.registry import build_default_registry
from app.plugins.scoring.vibe_rule import VibeAffinityRule
from tests.conftest import TEST_SECRET_KEY, register_user, seed_garment


def _make_garment(
    *,
    slot: str,
    category: str,
    formality: int = 3,
    warmth_weight: int = 2,
    is_available: bool = True,
    status: str = "active",
    pattern: str = "solid",
    primary_l: float = 0.5,
    primary_c: float = 0.03,
    primary_h: float = 250.0,
    primary_is_neutral: bool = True,
    weather_traits: list[str] | None = None,
    embedding: np.ndarray | None = None,
    name: str | None = None,
) -> SimpleNamespace:
    vec = embedding if embedding is not None else np.zeros(EMBEDDING_DIM, dtype=np.float32)
    return SimpleNamespace(
        id=uuid.uuid4(),
        name=name or f"{category}-{uuid.uuid4().hex[:4]}",
        slot=slot,
        category=category,
        formality=formality,
        warmth_weight=warmth_weight,
        is_available=is_available,
        status=status,
        pattern=pattern,
        primary_l=primary_l,
        primary_c=primary_c,
        primary_h=primary_h,
        primary_is_neutral=primary_is_neutral,
        colors_json=[
            {
                "l": primary_l,
                "c": primary_c,
                "h": primary_h,
                "hex": "#808080",
                "family": "gray",
                "is_neutral": primary_is_neutral,
                "ratio": 1.0,
            }
        ],
        weather_traits_json=list(weather_traits or []),
        seasons_json=["spring", "summer", "autumn", "winter"],
        embedding=vec,
    )


def _real_registry():
    return build_default_registry(
        Settings(
            _env_file=None,  # type: ignore[call-arg]
            secret_key=TEST_SECRET_KEY,
            vision_backend="fixture",
            models_dir="/nonexistent",
        )
    )


def _auth_header(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


@pytest.mark.anyio
async def test_solver_multi_anchor_and_in_laundry_override() -> None:
    dirty_top = _make_garment(slot="base_top", category="t_shirt", is_available=False, name="Dirty Tee")
    clean_top = _make_garment(slot="base_top", category="polo", is_available=True)
    bottom = _make_garment(slot="bottom", category="jeans", is_available=True)
    shoe = _make_garment(slot="footwear", category="low_top_sneakers", is_available=True)

    solver = OutfitSolver(_real_registry())
    result = await solver.solve(
        [dirty_top, clean_top, bottom, shoe],
        anchor_garments=[dirty_top, bottom],
        conditions={"availability": {"only_clean": True}},
        limit=5,
    )
    assert len(result.outfits) >= 1
    for outfit in result.outfits:
        assert outfit.items_by_slot["base_top"].id == dirty_top.id
        assert outfit.items_by_slot["bottom"].id == bottom.id
        assert outfit.is_complete is True


@pytest.mark.anyio
async def test_solver_conflicting_anchors_raise() -> None:
    dress = _make_garment(slot="one_piece", category="casual_dress")
    bottom = _make_garment(slot="bottom", category="jeans")
    top1 = _make_garment(slot="base_top", category="t_shirt")
    top2 = _make_garment(slot="base_top", category="polo")
    solver = OutfitSolver(_real_registry())

    with pytest.raises(SolverValidationError):
        await solver.solve([dress, bottom], anchor_garments=[dress, bottom])
    with pytest.raises(SolverValidationError):
        await solver.solve([top1, top2], anchor_garments=[top1, top2])


@pytest.mark.anyio
async def test_solver_layering_invariants() -> None:
    top = _make_garment(slot="base_top", category="t_shirt", warmth_weight=2)
    bottom = _make_garment(slot="bottom", category="jeans", warmth_weight=2)
    dress = _make_garment(slot="one_piece", category="casual_dress", warmth_weight=2)
    hoodie = _make_garment(slot="mid_layer", category="hoodie", warmth_weight=4)
    blazer = _make_garment(slot="outerwear", category="blazer", warmth_weight=3)
    coat = _make_garment(slot="outerwear", category="wool_coat", warmth_weight=5)
    shoe = _make_garment(slot="footwear", category="chelsea_boots", warmth_weight=3)

    solver = OutfitSolver(_real_registry())
    result = await solver.solve(
        [top, bottom, dress, hoodie, blazer, coat, shoe],
        conditions={"weather": {"mode": "preset", "temp_c": 6.0, "precip": "none"}},
        limit=10,
    )
    assert result.outfits
    for outfit in result.outfits:
        items = outfit.items_by_slot
        if "one_piece" in items:
            assert "base_top" not in items and "bottom" not in items
        if "outerwear" in items and "mid_layer" in items:
            outer, mid = items["outerwear"], items["mid_layer"]
            assert not (outer.category == "blazer" and mid.category == "hoodie")
            assert outer.warmth_weight >= mid.warmth_weight - 1


@pytest.mark.anyio
async def test_solver_closet_gap_returns_partial_outfit() -> None:
    top = _make_garment(slot="base_top", category="long_sleeve_tee", warmth_weight=2)
    bottom = _make_garment(slot="bottom", category="jeans", warmth_weight=2)
    shoe = _make_garment(slot="footwear", category="chelsea_boots", warmth_weight=3)

    solver = OutfitSolver(_real_registry())
    # Cold rain requires outerwear, but none exists in closet
    result = await solver.solve(
        [top, bottom, shoe],
        conditions={"weather": {"mode": "preset", "temp_c": 5.0, "precip": "rain"}},
    )
    assert result.outfits
    assert any(gap.slot == "outerwear" for gap in result.closet_gaps)
    assert all(not o.is_complete for o in result.outfits)


@pytest.mark.anyio
async def test_solver_mmr_diversity_and_reroll() -> None:
    tops = [_make_garment(slot="base_top", category="t_shirt", warmth_weight=2) for _ in range(4)]
    bottoms = [_make_garment(slot="bottom", category="chinos", warmth_weight=2) for _ in range(4)]
    shoes = [_make_garment(slot="footwear", category="loafers", warmth_weight=2) for _ in range(3)]
    solver = OutfitSolver(_real_registry())

    result = await solver.solve(tops + bottoms + shoes, limit=4)
    assert len(result.outfits) == 4
    first_core = {result.outfits[0].items_by_slot[s].id for s in CORE_SLOTS if s in result.outfits[0].items_by_slot}
    second_core = {result.outfits[1].items_by_slot[s].id for s in CORE_SLOTS if s in result.outfits[1].items_by_slot}
    assert first_core != second_core

    base_outfit = result.outfits[0].items_by_slot
    alts = await solver.reroll_slot(
        tops + bottoms + shoes,
        current_items_by_slot=base_outfit,
        target_slot="footwear",
        limit=5,
    )
    assert len(alts) == 2
    for alt in alts:
        assert alt.items_by_slot["footwear"].id != base_outfit["footwear"].id
        assert alt.items_by_slot["base_top"].id == base_outfit["base_top"].id
        assert alt.items_by_slot["bottom"].id == base_outfit["bottom"].id


@pytest.mark.anyio
async def test_solver_performance_under_80ms_on_300_items() -> None:
    rng = np.random.default_rng(42)
    slot_specs = [
        ("base_top", "t_shirt", 70),
        ("bottom", "jeans", 60),
        ("footwear", "low_top_sneakers", 50),
        ("mid_layer", "crewneck_sweater", 45),
        ("outerwear", "wool_coat", 40),
        ("headwear", "beanie", 15),
        ("accessory", "scarf", 20),
    ]
    closet: list[SimpleNamespace] = []
    for slot, cat, count in slot_specs:
        for _ in range(count):
            vec = rng.normal(size=EMBEDDING_DIM).astype(np.float32)
            vec /= float(np.linalg.norm(vec))
            closet.append(
                _make_garment(
                    slot=slot,
                    category=cat,
                    formality=int(rng.integers(1, 6)),
                    warmth_weight=int(rng.integers(1, 6)),
                    embedding=vec,
                )
            )
    assert len(closet) == 300

    solver = OutfitSolver(_real_registry())
    conditions = {
        "availability": {"only_clean": True},
        "weather": {"mode": "preset", "temp_c": 10.0, "precip": "rain", "windy": True},
        "event_type": {"event": "smart_casual"},
        "mood": {"mood": "minimalist"},
        "color_harmony": {"mode": "neutral_anchor"},
    }
    t0 = time.perf_counter()
    result = await solver.solve(closet, conditions=conditions, limit=10)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert len(result.outfits) == 10
    assert elapsed_ms < 80.0, f"Solver took {elapsed_ms:.2f}ms (budget: <80ms)"


def test_solver_stage1_stage2_vibe_parity_with_dual_context_vectors() -> None:
    rng = np.random.default_rng(7)

    def _unit_vec() -> np.ndarray:
        v = rng.normal(size=EMBEDDING_DIM).astype(np.float32)
        return v / float(np.linalg.norm(v))

    top = _make_garment(slot="base_top", category="t_shirt", embedding=_unit_vec())
    bottom = _make_garment(slot="bottom", category="jeans", embedding=_unit_vec())
    shoe = _make_garment(slot="footwear", category="low_top_sneakers", embedding=_unit_vec())
    items = [top, bottom, shoe]
    items_by_slot = {"base_top": top, "bottom": bottom, "footwear": shoe}

    directives = {
        "mood_clip_vector": _unit_vec(),
        "context_clip_vector": _unit_vec(),
    }

    solver = OutfitSolver(_real_registry())
    prepared_rules, w_sum = solver._prepare_rules(items, directives)
    fast_score = solver._fast_score(items_by_slot, directives, prepared_rules, w_sum)
    full_score, breakdown = solver.score_items(
        items_by_slot, directives, prepared_rules=prepared_rules
    )

    assert round(fast_score, 2) == pytest.approx(full_score, abs=1e-6)
    expected_vibe = VibeAffinityRule().evaluate(items_by_slot, directives).score
    assert breakdown["vibe"]["score"] == pytest.approx(expected_vibe, abs=1e-4)


@pytest.mark.anyio
async def test_api_conditions_generate_lookbook_crud_isolation_and_409(
    client: httpx.AsyncClient,
    app_instance: FastAPI,
) -> None:
    # GET /conditions
    cond_resp = await client.get("/api/v1/conditions")
    assert cond_resp.status_code == 200
    cond_ids = {c["condition_id"] for c in cond_resp.json()}
    assert {"availability", "weather", "event_type", "mood", "color_harmony"}.issubset(cond_ids)

    user_a = await register_user(client, "alice_m3@example.com")
    user_b = await register_user(client, "bob_m3@example.com")
    ha = _auth_header(user_a["access_token"])
    hb = _auth_header(user_b["access_token"])
    uid_a = uuid.UUID(user_a["user"]["id"])
    uid_b = uuid.UUID(user_b["user"]["id"])

    sm: async_sessionmaker = app_instance.state.session_maker
    async with sm() as session:
        top_a = await seed_garment(session, uid_a, name="Top A", slot="base_top", category="t_shirt")
        bot_a = await seed_garment(session, uid_a, name="Bot A", slot="bottom", category="jeans")
        shoe_a = await seed_garment(session, uid_a, name="Shoe A", slot="footwear", category="low_top_sneakers")
        shoe_a2 = await seed_garment(session, uid_a, name="Shoe A2", slot="footwear", category="loafers")
        acc1_a = await seed_garment(session, uid_a, name="Scarf A", slot="accessory", category="scarf")
        acc2_a = await seed_garment(session, uid_a, name="Belt A", slot="accessory", category="belt")
        acc3_a = await seed_garment(session, uid_a, name="Bag A", slot="accessory", category="tote_crossbody_bag")
        dress_a = await seed_garment(session, uid_a, name="Dress A", slot="one_piece", category="casual_dress")
        top_b = await seed_garment(session, uid_b, name="Top B", slot="base_top", category="t_shirt")

    # Conflicting anchors -> 422
    conflict = await client.post(
        "/api/v1/outfits/generate",
        headers=ha,
        json={"anchor_garment_ids": [str(dress_a.id), str(bot_a.id)]},
    )
    assert conflict.status_code == 422

    # Cross-tenant anchor -> 404
    cross_gen = await client.post(
        "/api/v1/outfits/generate",
        headers=ha,
        json={"anchor_garment_ids": [str(top_b.id)]},
    )
    assert cross_gen.status_code == 404

    # Generate with include_ai_note -> stylist_note=null, ai_status="disabled"
    gen = await client.post(
        "/api/v1/outfits/generate",
        headers=ha,
        json={"include_ai_note": True, "conditions": {"weather": {"mode": "preset", "temp_c": 22.0}}},
    )
    assert gen.status_code == 200
    gen_body = gen.json()
    assert gen_body["stylist_note"] is None
    assert gen_body["ai_status"] == "disabled"
    assert len(gen_body["outfits"]) >= 1

    # Reroll slot
    reroll = await client.post(
        "/api/v1/outfits/reroll-slot",
        headers=ha,
        json={
            "current_items_by_slot": {
                "base_top": str(top_a.id),
                "bottom": str(bot_a.id),
                "footwear": str(shoe_a.id),
            },
            "target_slot": "footwear",
        },
    )
    assert reroll.status_code == 200
    assert any(a["items_by_slot"]["footwear"]["id"] == str(shoe_a2.id) for a in reroll.json()["alternatives"])

    # Save with >2 accessories -> 422
    bad_acc = await client.post(
        "/api/v1/outfits",
        headers=ha,
        json={
            "name": "Too Many",
            "garment_ids_by_slot": {
                "base_top": str(top_a.id),
                "accessory": [str(acc1_a.id), str(acc2_a.id), str(acc3_a.id)],
            },
            "total_score": 80.0,
        },
    )
    assert bad_acc.status_code == 422

    # Save outfit with 2 accessories (valid)
    save_resp = await client.post(
        "/api/v1/outfits",
        headers=ha,
        json={
            "name": "Weekend Look",
            "garment_ids_by_slot": {
                "base_top": str(top_a.id),
                "bottom": str(bot_a.id),
                "footwear": str(shoe_a.id),
                "accessory": [str(acc1_a.id), str(acc2_a.id)],
            },
            "total_score": 88.5,
            "score_breakdown": {"color": {"rule_id": "color", "score": 92.0, "weight": 0.3, "reasons": []}},
        },
    )
    assert save_resp.status_code == 201
    outfit_id = save_resp.json()["id"]
    assert len(save_resp.json()["items"]) == 5

    # Paginated list
    listed = await client.get("/api/v1/outfits?limit=10&offset=0", headers=ha)
    assert listed.status_code == 200
    assert listed.json()["total"] == 1
    assert listed.json()["limit"] == 10
    assert listed.json()["offset"] == 0

    # Cross-tenant isolation on read/patch/delete
    assert (await client.get(f"/api/v1/outfits/{outfit_id}", headers=hb)).status_code == 404
    assert (
        await client.patch(f"/api/v1/outfits/{outfit_id}", headers=hb, json={"name": "Stolen"})
    ).status_code == 404
    assert (await client.delete(f"/api/v1/outfits/{outfit_id}", headers=hb)).status_code == 404

    # Hard-deleting garment referenced by saved outfit -> 409
    hard_del = await client.delete(f"/api/v1/garments/{top_a.id}?hard=true", headers=ha)
    assert hard_del.status_code == 409

    # PATCH outfit
    patched = await client.patch(
        f"/api/v1/outfits/{outfit_id}",
        headers=ha,
        json={"name": "Updated Look", "is_favorite": False},
    )
    assert patched.status_code == 200
    assert patched.json()["name"] == "Updated Look"
    assert patched.json()["is_favorite"] is False

    # GET single outfit
    fetched = await client.get(f"/api/v1/outfits/{outfit_id}", headers=ha)
    assert fetched.status_code == 200
    assert fetched.json()["name"] == "Updated Look"

    # DELETE outfit
    assert (await client.delete(f"/api/v1/outfits/{outfit_id}", headers=ha)).status_code == 204
    assert (await client.get(f"/api/v1/outfits/{outfit_id}", headers=ha)).status_code == 404


@contextmanager
def _count_selects(engine):
    selects: list[str] = []

    def _before_exec(_conn, _cursor, statement, _params, _ctx, _executemany):
        if statement.lstrip().upper().startswith("SELECT"):
            selects.append(statement)

    event.listen(engine.sync_engine, "before_cursor_execute", _before_exec)
    try:
        yield selects
    finally:
        event.remove(engine.sync_engine, "before_cursor_execute", _before_exec)


@pytest.mark.anyio
async def test_coordinator_single_closet_fetch_and_reroll_404(
    client: httpx.AsyncClient,
    app_instance: FastAPI,
) -> None:
    user_a = await register_user(client, "alice_coord@example.com")
    user_b = await register_user(client, "bob_coord@example.com")
    ha = _auth_header(user_a["access_token"])
    uid_a = uuid.UUID(user_a["user"]["id"])
    uid_b = uuid.UUID(user_b["user"]["id"])

    sm: async_sessionmaker = app_instance.state.session_maker
    async with sm() as session:
        top = await seed_garment(session, uid_a, name="Top", slot="base_top", category="t_shirt")
        bot = await seed_garment(session, uid_a, name="Bot", slot="bottom", category="jeans")
        shoe = await seed_garment(session, uid_a, name="Shoe", slot="footwear", category="loafers")
        await seed_garment(session, uid_a, name="Shoe2", slot="footwear", category="chelsea_boots")
        other_top = await seed_garment(session, uid_b, name="Other", slot="base_top", category="t_shirt")
        user_obj = await session.get(User, uid_a)
        assert user_obj is not None

        with _count_selects(app_instance.state.engine) as selects:
            outcome = await outfits_service.generate_outfits(
                session,
                app_instance.state.registry,
                app_instance.state.llm,
                user_obj,
                anchor_garment_ids=[top.id, bot.id],
                limit=5,
            )
        assert len(selects) == 1
        assert outcome.result.outfits

        with _count_selects(app_instance.state.engine) as selects:
            alts = await outfits_service.reroll_slot(
                session,
                app_instance.state.registry,
                user_obj,
                current_items_by_slot={
                    "base_top": top.id,
                    "bottom": bot.id,
                    "footwear": shoe.id,
                },
                target_slot="footwear",
                limit=5,
            )
        assert len(selects) == 1
        assert len(alts) == 1

        with pytest.raises(GarmentNotFoundError):
            await outfits_service.reroll_slot(
                session,
                app_instance.state.registry,
                user_obj,
                current_items_by_slot={"base_top": other_top.id},
                target_slot="footwear",
            )

    resp = await client.post(
        "/api/v1/outfits/reroll-slot",
        headers=ha,
        json={"current_items_by_slot": {"base_top": str(other_top.id)}, "target_slot": "footwear"},
    )
    assert resp.status_code == 404


@pytest.mark.anyio
async def test_coordinator_list_outfits_batch_hydration_no_n_plus_1(
    client: httpx.AsyncClient,
    app_instance: FastAPI,
) -> None:
    user_a = await register_user(client, "alice_batch@example.com")
    uid_a = uuid.UUID(user_a["user"]["id"])
    sm: async_sessionmaker = app_instance.state.session_maker

    async with sm() as session:
        shoe = await seed_garment(session, uid_a, name="Shoe", slot="footwear", category="loafers")
        top = await seed_garment(session, uid_a, name="Top", slot="base_top", category="t_shirt")
        bot = await seed_garment(session, uid_a, name="Bot", slot="bottom", category="jeans")
        acc = await seed_garment(session, uid_a, name="Belt", slot="accessory", category="belt")

        for idx in range(5):
            await outfits_service.save_outfit(
                session,
                uid_a,
                name=f"Look {idx}",
                garment_ids_by_slot={
                    "accessory": acc.id,
                    "footwear": shoe.id,
                    "bottom": bot.id,
                    "base_top": top.id,
                },
                total_score=80.0 + idx,
            )

        with _count_selects(app_instance.state.engine) as selects:
            rows, total = await outfits_service.list_outfits(session, uid_a, limit=20, offset=0)
        assert total == 5
        assert len(rows) == 5
        assert len(selects) == 3
        expected_orders = [
            LAYER_ORDER["base_top"],
            LAYER_ORDER["bottom"],
            LAYER_ORDER["footwear"],
            LAYER_ORDER["accessory"],
        ]
        for row in rows:
            assert [link.layer_order for link, _g in row.items] == expected_orders

        with _count_selects(app_instance.state.engine) as selects:
            empty_rows, empty_total = await outfits_service.list_outfits(
                session, uid_a, limit=20, offset=100
            )
        assert empty_total == 5
        assert empty_rows == []
        assert len(selects) == 2


@pytest.mark.anyio
async def test_coordinator_save_outfit_invariants_and_single_select(
    client: httpx.AsyncClient,
    app_instance: FastAPI,
) -> None:
    user_a = await register_user(client, "alice_save@example.com")
    user_b = await register_user(client, "bob_save@example.com")
    ha = _auth_header(user_a["access_token"])
    uid_a = uuid.UUID(user_a["user"]["id"])
    uid_b = uuid.UUID(user_b["user"]["id"])
    sm: async_sessionmaker = app_instance.state.session_maker

    async with sm() as session:
        top = await seed_garment(session, uid_a, name="Top", slot="base_top", category="t_shirt")
        bot = await seed_garment(session, uid_a, name="Bot", slot="bottom", category="jeans")
        shoe = await seed_garment(session, uid_a, name="Shoe", slot="footwear", category="loafers")
        acc1 = await seed_garment(session, uid_a, name="Belt", slot="accessory", category="belt")
        other_top = await seed_garment(session, uid_b, name="Other", slot="base_top", category="t_shirt")

        with _count_selects(app_instance.state.engine) as selects:
            saved = await outfits_service.save_outfit(
                session,
                uid_a,
                name="  Layered  ",
                garment_ids_by_slot={
                    "accessory": [acc1.id],
                    "footwear": shoe.id,
                    "bottom": bot.id,
                    "base_top": top.id,
                },
                total_score=91.0,
            )
        # 1 batch garment ownership IN query + 1 refresh(outfit); no post-commit hydrate join.
        assert len(selects) == 2
        assert all("saved_outfit_items" not in sql.lower() for sql in selects)
        assert saved.outfit.name == "Layered"
        assert [link.slot for link, _g in saved.items] == [
            "base_top",
            "bottom",
            "footwear",
            "accessory",
        ]

    # Non-accessory list -> 422
    resp_list = await client.post(
        "/api/v1/outfits",
        headers=ha,
        json={"garment_ids_by_slot": {"base_top": [str(top.id)]}, "total_score": 80.0},
    )
    assert resp_list.status_code == 422

    # Duplicate garment across slots -> 422
    resp_dup_slot = await client.post(
        "/api/v1/outfits",
        headers=ha,
        json={
            "garment_ids_by_slot": {"base_top": str(top.id), "bottom": str(top.id)},
            "total_score": 80.0,
        },
    )
    assert resp_dup_slot.status_code == 422

    # Duplicate garment inside accessory list -> 422
    resp_dup_acc = await client.post(
        "/api/v1/outfits",
        headers=ha,
        json={
            "garment_ids_by_slot": {"accessory": [str(acc1.id), str(acc1.id)]},
            "total_score": 80.0,
        },
    )
    assert resp_dup_acc.status_code == 422

    # Empty garment map and empty accessory list -> 422
    assert (
        await client.post(
            "/api/v1/outfits",
            headers=ha,
            json={"garment_ids_by_slot": {}, "total_score": 80.0},
        )
    ).status_code == 422
    assert (
        await client.post(
            "/api/v1/outfits",
            headers=ha,
            json={"garment_ids_by_slot": {"accessory": []}, "total_score": 80.0},
        )
    ).status_code == 422

    # Unowned / unknown garment ID -> 404
    assert (
        await client.post(
            "/api/v1/outfits",
            headers=ha,
            json={"garment_ids_by_slot": {"base_top": str(other_top.id)}, "total_score": 80.0},
        )
    ).status_code == 404
    assert (
        await client.post(
            "/api/v1/outfits",
            headers=ha,
            json={"garment_ids_by_slot": {"base_top": str(uuid.uuid4())}, "total_score": 80.0},
        )
    ).status_code == 404
