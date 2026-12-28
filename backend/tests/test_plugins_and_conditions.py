from __future__ import annotations

import asyncio
from types import SimpleNamespace

import httpx
import numpy as np
import pytest

from app.core.events import DomainEventBus
from app.plugins.conditions import (
    AvailabilityCondition,
    ColorHarmonyCondition,
    EventTypeCondition,
    MoodCondition,
    WeatherCondition,
)
from app.plugins.protocols import SlotSchedulePolicy
from app.plugins.registry import PluginRegistry
from app.vision.fashion_clip import encode_text_context


def _garment(**overrides):
    defaults = {
        "slot": "base_top",
        "category": "t_shirt",
        "formality": 2,
        "warmth_weight": 2,
        "weather_traits_json": [],
        "is_available": True,
        "status": "active",
    }
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


def test_event_bus_sync_and_async():
    bus = DomainEventBus()
    seen: list[tuple[str, int]] = []

    def sync_handler(value: int) -> None:
        seen.append(("sync", value))

    async def async_handler(value: int) -> None:
        seen.append(("async", value))

    bus.subscribe("garment.created", sync_handler)
    bus.subscribe("garment.created", async_handler)
    asyncio.run(bus.emit("garment.created", value=7))

    assert seen == [("sync", 7), ("async", 7)]


def test_registry_duplicate_guard_and_priority_order():
    reg = PluginRegistry()
    reg.register_condition(ColorHarmonyCondition())
    reg.register_condition(AvailabilityCondition())
    reg.register_condition(EventTypeCondition(vision_backend="fixture"))

    assert [c.condition_id for c in reg.conditions] == [
        "availability",
        "event_type",
        "color_harmony",
    ]
    assert [s.condition_id for s in reg.condition_schemas()] == [
        "availability",
        "event_type",
        "color_harmony",
    ]

    with pytest.raises(ValueError, match="Duplicate condition"):
        reg.register_condition(AvailabilityCondition())


def test_encode_text_context_fixture_unit_vector_and_cached():
    v1 = encode_text_context("minimalist", models_dir="/nonexistent", vision_backend="fixture")
    v2 = encode_text_context("minimalist", models_dir="/nonexistent", vision_backend="fixture")
    v3 = encode_text_context("bold", models_dir="/nonexistent", vision_backend="fixture")

    assert v1.shape == (512,)
    assert v1.dtype == np.float32
    assert np.isclose(float(np.linalg.norm(v1)), 1.0, atol=1e-5)
    assert v1 is v2
    assert not np.allclose(v1, v3)


def test_availability_condition():
    cond = AvailabilityCondition()
    clean = _garment(is_available=True, status="active")
    dirty = _garment(is_available=False, status="active")
    archived = _garment(is_available=True, status="archived")

    ctx_clean = asyncio.run(cond.resolve_context({"only_clean": True}, {}))
    assert cond.allows_garment(clean, ctx_clean) == (True, None)
    assert cond.allows_garment(dirty, ctx_clean)[0] is False
    assert cond.allows_garment(archived, ctx_clean)[0] is False

    ctx_all = asyncio.run(cond.resolve_context({"only_clean": False}, {}))
    assert cond.allows_garment(dirty, ctx_all) == (True, None)
    assert cond.allows_garment(archived, ctx_all)[0] is False


def test_weather_live_cache_grid_hit():
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(
            200,
            json={
                "current": {
                    "temperature_2m": 11.5,
                    "rain": 1.2,
                    "snowfall": 0.0,
                    "precipitation": 1.2,
                    "weather_code": 61,
                    "wind_speed_10m": 30.0,
                }
            },
        )

    cond = WeatherCondition(transport=httpx.MockTransport(handler))
    ctx1 = asyncio.run(
        cond.resolve_context({"mode": "live", "lat": 40.712, "lon": -74.006}, {})
    )
    # Within same 0.05° grid cell (40.70, -74.00)
    ctx2 = asyncio.run(
        cond.resolve_context({"mode": "live", "lat": 40.719, "lon": -74.001}, {})
    )

    assert calls == 1
    assert ctx1["source"] == "open_meteo"
    assert ctx1["precip"] == "rain"
    assert ctx1["windy"] is True
    assert ctx2["temp_c"] == 11.5


def test_weather_timeout_and_missing_coords_fallback():
    def timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out")

    cond = WeatherCondition(transport=httpx.MockTransport(timeout_handler))
    ctx_timeout = asyncio.run(
        cond.resolve_context(
            {"mode": "live", "lat": 40.7, "lon": -74.0, "temp_c": 16.0, "precip": "rain"},
            {},
        )
    )
    assert ctx_timeout["source"] == "fallback_preset"
    assert ctx_timeout["temp_c"] == 16.0
    assert ctx_timeout["precip"] == "rain"

    ctx_no_coords = asyncio.run(
        cond.resolve_context({"mode": "live", "temp_c": 22.0}, {})
    )
    assert ctx_no_coords["source"] == "fallback_preset"
    assert ctx_no_coords["temp_c"] == 22.0


def test_weather_warmth_targets_policy_and_exclusions():
    cond = WeatherCondition()

    cases = [
        (30.0, "none", False, 1.5, False, True),
        (23.0, "none", False, 2.2, False, False),
        (21.0, "rain", False, 2.2, True, False),
        (16.0, "none", False, 4.2, False, False),
        (16.0, "none", True, 4.2, True, False),
        (10.0, "none", False, 6.5, True, False),
        (2.0, "snow", False, 8.5, True, False),
    ]
    for temp, precip, windy, exp_t, req_outer, forbid_outer in cases:
        ctx = {"temp_c": temp, "precip": precip, "windy": windy}
        policy = cond.adjust_slot_policy(ctx, SlotSchedulePolicy())
        directives = cond.scoring_directives(ctx)
        assert directives["target_torso_warmth"] == exp_t
        assert ("outerwear" in policy.required_slots) is req_outer
        assert ("outerwear" in policy.forbidden_slots) is forbid_outer
        if temp < 14:
            assert {"mid_layer", "headwear", "accessory"} <= policy.optional_slots

    suede = _garment(slot="footwear", category="chelsea_boots", weather_traits_json=["delicate_suede"])
    sandals = _garment(slot="footwear", category="sandals", weather_traits_json=["open_toe"])
    sneakers = _garment(slot="footwear", category="low_top_sneakers", weather_traits_json=[])

    rain_ctx = {"temp_c": 18.0, "precip": "rain", "windy": False}
    assert cond.allows_garment(suede, rain_ctx)[0] is False
    assert cond.allows_garment(sandals, rain_ctx)[0] is False
    assert cond.allows_garment(sneakers, rain_ctx)[0] is True
    assert cond.scoring_directives(rain_ctx)["prefer_water_resistant"] is True

    cold_ctx = {"temp_c": 10.0, "precip": "none", "windy": False}
    assert cond.allows_garment(sandals, cold_ctx)[0] is False
    assert cond.allows_garment(suede, cold_ctx)[0] is True

    hot_ctx = {"temp_c": 29.0, "precip": "none", "windy": False}
    assert cond.scoring_directives(hot_ctx)["prefer_breathable"] is True


def test_event_type_bands_tolerance_and_denylists():
    cond = EventTypeCondition(models_dir="/nonexistent", vision_backend="fixture")
    ctx_office = asyncio.run(cond.resolve_context({"event": "work_office"}, {}))

    assert cond.allows_garment(_garment(slot="base_top", category="dress_shirt", formality=4), ctx_office)[0] is True
    # Denylisted even if formality somehow matches
    assert cond.allows_garment(_garment(slot="bottom", category="sweatpants", formality=3), ctx_office)[0] is False
    # Base top formality 2 is rejected for work_office (min_f=3)
    assert cond.allows_garment(_garment(slot="base_top", category="t_shirt", formality=2), ctx_office)[0] is False
    # Outerwear/accessory get ±1 tolerance -> formality 2 is allowed
    assert cond.allows_garment(_garment(slot="outerwear", category="denim_jacket", formality=2), ctx_office)[0] is True
    assert cond.allows_garment(_garment(slot="accessory", category="belt", formality=2), ctx_office)[0] is True

    directives = cond.scoring_directives(ctx_office)
    assert directives["target_formality"] == 3.5
    assert directives["context_clip_vector"].shape == (512,)


def test_mood_and_color_harmony_no_exclusions():
    mood = MoodCondition(models_dir="/nonexistent", vision_backend="fixture")
    m_ctx = asyncio.run(mood.resolve_context({"mood": "bold"}, {}))
    assert mood.allows_garment(_garment(formality=1, status="active"), m_ctx) == (True, None)
    m_dir = mood.scoring_directives(m_ctx)
    assert m_dir["mood"] == "bold"
    assert m_dir["preferred_harmony"] == "complementary"
    assert m_dir["mood_clip_vector"].shape == (512,)

    harmony = ColorHarmonyCondition()
    h_ctx = asyncio.run(harmony.resolve_context({"mode": "monochrome"}, {}))
    assert harmony.allows_garment(_garment(), h_ctx) == (True, None)
    assert harmony.scoring_directives(h_ctx) == {"harmony_mode": "monochrome"}
