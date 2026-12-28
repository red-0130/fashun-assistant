from __future__ import annotations

import math
import time
import uuid
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import httpx
import numpy as np
import pytest
from fastapi import FastAPI
from sqlalchemy.ext.asyncio import async_sessionmaker

from app.core.vector import EMBEDDING_DIM
from app.modules.outfits.solver import (
    CORE_SLOTS,
    OutfitSolver,
    SolverValidationError,
)
from tests.conftest import register_user, seed_garment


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


@dataclass
class _StubSchema:
    condition_id: str
    default_value: dict[str, Any] = field(default_factory=dict)


class _StubAvailability:
    condition_id = "availability"
    priority = 10

    def ui_schema(self) -> _StubSchema:
        return _StubSchema(self.condition_id, {"only_clean": True})

    async def resolve_context(self, raw_params: dict[str, Any], _user_ctx: dict[str, Any]) -> dict[str, Any]:
        return {"only_clean": bool(raw_params.get("only_clean", True))}

    def adjust_slot_policy(self, _ctx: dict[str, Any], policy: Any) -> Any:
        return policy

    def allows_garment(self, g: Any, ctx: dict[str, Any]) -> tuple[bool, str | None]:
        if g.status != "active":
            return False, "archived"
        if ctx["only_clean"] and not g.is_available:
            return False, "in_laundry"
        return True, None

    def scoring_directives(self, _ctx: dict[str, Any]) -> dict[str, Any]:
        return {}


class _StubWeather:
    condition_id = "weather"
    priority = 20

    def ui_schema(self) -> _StubSchema:
        return _StubSchema(
            self.condition_id,
            {"mode": "preset", "temp_c": 20.0, "precip": "none", "windy": False},
        )

    async def resolve_context(self, raw_params: dict[str, Any], _user_ctx: dict[str, Any]) -> dict[str, Any]:
        return {
            "temp_c": float(raw_params.get("temp_c", 20.0)),
            "precip": raw_params.get("precip", "none"),
            "windy": bool(raw_params.get("windy", False)),
        }

    def adjust_slot_policy(self, ctx: dict[str, Any], policy: Any) -> Any:
        temp_c = ctx["temp_c"]
        precip = ctx["precip"]
        policy.warmth_tolerance = 1.5
        if temp_c >= 27:
            policy.target_torso_warmth = 1.5
            policy.forbidden_slots.update({"mid_layer", "outerwear"})
        elif temp_c >= 20:
            policy.target_torso_warmth = 2.2
            if precip in ("rain", "snow") and temp_c < 22:
                policy.required_slots.add("outerwear")
        elif temp_c >= 14:
            policy.target_torso_warmth = 4.2
            policy.optional_slots.update({"mid_layer", "outerwear"})
            if precip != "none" or ctx["windy"]:
                policy.required_slots.add("outerwear")
        elif temp_c >= 7:
            policy.target_torso_warmth = 6.5
            policy.required_slots.add("outerwear")
            policy.optional_slots.update({"mid_layer", "headwear", "accessory"})
        else:
            policy.target_torso_warmth = 8.5
            policy.required_slots.add("outerwear")
            policy.optional_slots.update({"mid_layer", "headwear", "accessory"})
        return policy

    def allows_garment(self, g: Any, ctx: dict[str, Any]) -> tuple[bool, str | None]:
        traits = set(g.weather_traits_json or ())
        if ctx["precip"] in ("rain", "snow") and ({"delicate_suede", "open_toe"} & traits):
            return False, "precip"
        if ctx["temp_c"] < 14 and "open_toe" in traits:
            return False, "cold"
        return True, None

    def scoring_directives(self, ctx: dict[str, Any]) -> dict[str, Any]:
        return {
            "temp_c": ctx["temp_c"],
            "precip": ctx["precip"],
            "prefer_water_resistant": ctx["precip"] in ("rain", "snow"),
            "prefer_breathable": ctx["temp_c"] >= 26,
        }


class _StubEvent:
    condition_id = "event_type"
    priority = 30

    def ui_schema(self) -> _StubSchema:
        return _StubSchema(self.condition_id, {"event": "casual"})

    async def resolve_context(self, raw_params: dict[str, Any], _user_ctx: dict[str, Any]) -> dict[str, Any]:
        return {"event": raw_params.get("event", "casual")}

    def adjust_slot_policy(self, _ctx: dict[str, Any], policy: Any) -> Any:
        return policy

    def allows_garment(self, _g: Any, _ctx: dict[str, Any]) -> tuple[bool, str | None]:
        return True, None

    def scoring_directives(self, _ctx: dict[str, Any]) -> dict[str, Any]:
        return {"target_formality": 3.0}


class _StubMood:
    condition_id = "mood"
    priority = 40

    def ui_schema(self) -> _StubSchema:
        return _StubSchema(self.condition_id, {"mood": "minimalist"})

    async def resolve_context(self, raw_params: dict[str, Any], _user_ctx: dict[str, Any]) -> dict[str, Any]:
        return {"mood": raw_params.get("mood", "minimalist")}

    def adjust_slot_policy(self, _ctx: dict[str, Any], policy: Any) -> Any:
        return policy

    def allows_garment(self, _g: Any, _ctx: dict[str, Any]) -> tuple[bool, str | None]:
        return True, None

    def scoring_directives(self, ctx: dict[str, Any]) -> dict[str, Any]:
        vec = np.ones(EMBEDDING_DIM, dtype=np.float32)
        vec /= float(np.linalg.norm(vec))
        return {"mood": ctx["mood"], "mood_clip_vector": vec}


class _StubHarmony:
    condition_id = "color_harmony"
    priority = 50

    def ui_schema(self) -> _StubSchema:
        return _StubSchema(self.condition_id, {"mode": "auto"})

    async def resolve_context(self, raw_params: dict[str, Any], _user_ctx: dict[str, Any]) -> dict[str, Any]:
        return {"mode": raw_params.get("mode", "auto")}

    def adjust_slot_policy(self, _ctx: dict[str, Any], policy: Any) -> Any:
        return policy

    def allows_garment(self, _g: Any, _ctx: dict[str, Any]) -> tuple[bool, str | None]:
        return True, None

    def scoring_directives(self, ctx: dict[str, Any]) -> dict[str, Any]:
        return {"harmony_mode": ctx["mode"]}


class _StubColorRule:
    rule_id = "color"
    default_weight = 0.30

    def score_fast(self, items: dict[str, Any], _directives: dict[str, Any]) -> float:
        neutrals = sum(1 for g in items.values() if g.primary_is_neutral)
        return 92.0 if neutrals >= len(items) - 1 else 78.0

    def evaluate(self, items: dict[str, Any], directives: dict[str, Any]) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "score": self.score_fast(items, directives),
            "weight": self.default_weight,
            "reasons": ["stub color"],
        }


class _StubThermalRule:
    rule_id = "thermal"
    default_weight = 0.25

    def score_fast(self, items: dict[str, Any], directives: dict[str, Any]) -> float:
        target = float(directives.get("target_torso_warmth", 2.2))
        tol = float(directives.get("warmth_tolerance", 1.5))
        w = sum(g.warmth_weight for s, g in items.items() if s in ("base_top", "one_piece", "mid_layer", "outerwear"))
        return 100.0 * math.exp(-((w - target) ** 2) / (2.0 * tol * tol))

    def evaluate(self, items: dict[str, Any], directives: dict[str, Any]) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "score": self.score_fast(items, directives),
            "weight": self.default_weight,
            "reasons": ["stub thermal"],
        }


class _StubFormalityRule:
    rule_id = "formality"
    default_weight = 0.20

    def score_fast(self, items: dict[str, Any], directives: dict[str, Any]) -> float:
        vals = [g.formality for g in items.values()]
        if not vals:
            return 100.0
        target = float(directives.get("target_formality", 3.0))
        mean = sum(vals) / len(vals)
        delta = max(vals) - min(vals)
        return max(0.0, 100.0 - 18.0 * max(0.0, abs(mean - target) - 0.5) - max(0.0, (delta - 1.0) * 25.0))

    def evaluate(self, items: dict[str, Any], directives: dict[str, Any]) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "score": self.score_fast(items, directives),
            "weight": self.default_weight,
            "reasons": ["stub formality"],
        }


class _StubVibeRule:
    rule_id = "vibe"
    default_weight = 0.25

    def evaluate(self, _items: dict[str, Any], _directives: dict[str, Any]) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "score": 72.5,
            "weight": self.default_weight,
            "reasons": ["stub vibe"],
        }


def _stub_registry() -> SimpleNamespace:
    return SimpleNamespace(
        conditions=[_StubAvailability(), _StubWeather(), _StubEvent(), _StubMood(), _StubHarmony()],
        scoring_rules=[_StubColorRule(), _StubThermalRule(), _StubFormalityRule(), _StubVibeRule()],
    )


def _auth_header(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


@pytest.mark.anyio
async def test_solver_multi_anchor_and_in_laundry_override() -> None:
    dirty_top = _make_garment(slot="base_top", category="t_shirt", is_available=False, name="Dirty Tee")
    clean_top = _make_garment(slot="base_top", category="polo", is_available=True)
    bottom = _make_garment(slot="bottom", category="jeans", is_available=True)
    shoe = _make_garment(slot="footwear", category="low_top_sneakers", is_available=True)

    solver = OutfitSolver(_stub_registry())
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
    solver = OutfitSolver(_stub_registry())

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

    solver = OutfitSolver(_stub_registry())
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

    solver = OutfitSolver(_stub_registry())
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
    solver = OutfitSolver(_stub_registry())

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

    solver = OutfitSolver(_stub_registry())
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
