"""Deterministic unit tests for the 4 ScoringRulePlugins (SPEC §7.2)."""

from __future__ import annotations

import math
import sys
import types
from types import SimpleNamespace

import numpy as np
import pytest
from pydantic import BaseModel

# protocols.py is owned by the plugins worker branch; shim only when absent.
if "app.plugins.protocols" not in sys.modules:
    try:
        import app.plugins.protocols  # noqa: F401
    except ImportError:
        _proto = types.ModuleType("app.plugins.protocols")

        class _RuleScore(BaseModel):
            rule_id: str
            score: float
            weight: float
            reasons: list[str]

        _proto.RuleScore = _RuleScore  # type: ignore[attr-defined]
        sys.modules["app.plugins.protocols"] = _proto

from app.plugins.scoring import (
    ColorHarmonyRule,
    FormalityRule,
    ThermalFitRule,
    VibeAffinityRule,
)
from app.plugins.scoring.vibe_rule import scale_cosine


def _garment(
    *,
    gid: str = "g1",
    primary_l: float = 0.5,
    primary_c: float = 0.02,
    primary_h: float = 0.0,
    primary_is_neutral: bool = True,
    family: str = "gray",
    pattern: str = "solid",
    warmth_weight: int = 2,
    formality: int = 2,
    weather_traits: list[str] | None = None,
    embedding: np.ndarray | list[float] | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        id=gid,
        primary_l=primary_l,
        primary_c=primary_c,
        primary_h=primary_h,
        primary_is_neutral=primary_is_neutral,
        colors_json=[{"family": family}],
        pattern=pattern,
        warmth_weight=warmth_weight,
        formality=formality,
        weather_traits_json=weather_traits or [],
        embedding=embedding,
    )


def _unit(seed: int, dim: int = 512) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(dim).astype(np.float32)
    return v / np.linalg.norm(v)


class TestColorHarmonyRule:
    rule = ColorHarmonyRule()

    def test_metadata(self):
        assert self.rule.rule_id == "color"
        assert self.rule.default_weight == pytest.approx(0.30)

    def test_neutral_anchor_base_scores(self):
        items = {
            "base_top": _garment(primary_is_neutral=True),
            "bottom": _garment(primary_is_neutral=True),
            "outerwear": _garment(primary_is_neutral=False, primary_h=20, primary_c=0.14),
        }
        r_default = self.rule.evaluate(items, {})
        assert r_default.rule_id == "color"
        assert r_default.weight == pytest.approx(0.30)
        assert r_default.score == pytest.approx(92.0)
        assert self.rule.score_fast(items, {}) == pytest.approx(r_default.score)
        assert len(r_default.reasons) >= 1

        assert self.rule.evaluate(items, {"harmony_mode": "neutral_anchor"}).score == pytest.approx(98.0)
        assert self.rule.evaluate(items, {"mood": "minimalist"}).score == pytest.approx(98.0)

    def test_monochrome_tonal_bonus(self):
        same_l = {
            "base_top": _garment(primary_is_neutral=False, primary_h=240, primary_l=0.50, primary_c=0.12),
            "bottom": _garment(primary_is_neutral=False, primary_h=250, primary_l=0.55, primary_c=0.12),
        }
        assert self.rule.score_fast(same_l, {}) == pytest.approx(90.0)

        tonal = {
            "base_top": _garment(primary_is_neutral=False, primary_h=240, primary_l=0.35, primary_c=0.12),
            "bottom": _garment(primary_is_neutral=False, primary_h=252, primary_l=0.65, primary_c=0.12),
        }
        assert self.rule.score_fast(tonal, {}) == pytest.approx(98.0)

    def test_analogous_harmony(self):
        items = {
            "base_top": _garment(primary_is_neutral=False, primary_h=10, primary_c=0.12),
            "bottom": _garment(primary_is_neutral=False, primary_h=45, primary_c=0.12),
        }
        assert self.rule.score_fast(items, {}) == pytest.approx(88.0)

    def test_complementary_and_dual_high_chroma(self):
        mod = {
            "base_top": _garment(primary_is_neutral=False, primary_h=20, primary_c=0.12),
            "bottom": _garment(primary_is_neutral=False, primary_h=195, primary_c=0.12),
        }
        assert self.rule.score_fast(mod, {}) == pytest.approx(86.0)
        assert self.rule.score_fast(mod, {"mood": "bold"}) == pytest.approx(95.0)
        assert self.rule.score_fast(mod, {"harmony_mode": "complementary"}) == pytest.approx(95.0)

        loud = {
            "base_top": _garment(primary_is_neutral=False, primary_h=20, primary_c=0.20),
            "bottom": _garment(primary_is_neutral=False, primary_h=195, primary_c=0.20),
        }
        assert self.rule.score_fast(loud, {}) == pytest.approx(71.0)
        assert self.rule.score_fast(loud, {"mood": "bold"}) == pytest.approx(95.0)

    def test_clash_zone_and_wraparound(self):
        clash = {
            "base_top": _garment(primary_is_neutral=False, primary_h=350, primary_c=0.12),
            "bottom": _garment(primary_is_neutral=False, primary_h=80, primary_c=0.12),
        }
        assert self.rule.score_fast(clash, {}) == pytest.approx(52.0)

    def test_polychrome_clutter_penalty(self):
        items = {
            "base_top": _garment(primary_is_neutral=False, primary_h=0, primary_c=0.12, family="red"),
            "mid_layer": _garment(primary_is_neutral=False, primary_h=25, primary_c=0.12, family="orange"),
            "bottom": _garment(primary_is_neutral=False, primary_h=145, primary_c=0.12, family="green"),
            "outerwear": _garment(primary_is_neutral=False, primary_h=260, primary_c=0.12, family="blue"),
        }
        normal = self.rule.evaluate(items, {})
        bold = self.rule.evaluate(items, {"mood": "bold"})
        assert any("Polychrome" in r for r in normal.reasons)
        assert bold.score > normal.score

    def test_pattern_clash_penalties(self):
        one_pat = {
            "base_top": _garment(pattern="floral_print"),
            "bottom": _garment(pattern="solid"),
        }
        assert self.rule.score_fast(one_pat, {}) == pytest.approx(92.0)

        striped_pair = {
            "base_top": _garment(pattern="striped"),
            "bottom": _garment(pattern="plaid_check"),
        }
        assert self.rule.score_fast(striped_pair, {}) == pytest.approx(82.0)

        hard_pair = {
            "base_top": _garment(pattern="floral_print"),
            "bottom": _garment(pattern="plaid_check"),
        }
        assert self.rule.score_fast(hard_pair, {}) == pytest.approx(70.0)

        triple = {
            "base_top": _garment(pattern="striped"),
            "mid_layer": _garment(pattern="plaid_check"),
            "bottom": _garment(pattern="graphic_logo"),
        }
        assert self.rule.score_fast(triple, {}) == pytest.approx(47.0)

    def test_empty_and_clamp(self):
        assert self.rule.score_fast({}, {}) == pytest.approx(100.0)


class TestThermalFitRule:
    rule = ThermalFitRule()

    def test_metadata(self):
        assert self.rule.rule_id == "thermal"
        assert self.rule.default_weight == pytest.approx(0.25)

    def test_exact_match_and_default_target(self):
        items = {
            "base_top": _garment(warmth_weight=2),
            "bottom": _garment(warmth_weight=5),  # non-torso ignored
            "footwear": _garment(warmth_weight=5),  # non-torso ignored
        }
        expected = 100.0 * math.exp(-((2.0 - 2.2) ** 2) / (2 * 1.5**2))
        res = self.rule.evaluate(items, {})
        assert res.score == pytest.approx(expected)
        assert self.rule.score_fast(items, {}) == pytest.approx(expected)

    def test_water_resistant_and_breathable_bonuses(self):
        rain_items = {
            "base_top": _garment(warmth_weight=2),
            "outerwear": _garment(warmth_weight=3, weather_traits=["water_resistant"]),
        }
        base = 100.0 * math.exp(-((5.0 - 6.5) ** 2) / (2 * 1.5**2))
        res = self.rule.evaluate(
            rain_items,
            {"target_torso_warmth": 6.5, "warmth_tolerance": 1.5, "precip": "rain"},
        )
        assert res.score == pytest.approx(min(100.0, base + 8.0))

        hot_items = {
            "base_top": _garment(warmth_weight=1, weather_traits=["breathable"]),
        }
        hot_res = self.rule.evaluate(
            hot_items,
            {"target_torso_warmth": 1.0, "temp_c": 29.0},
        )
        assert hot_res.score == pytest.approx(100.0)


class TestFormalityRule:
    rule = FormalityRule()

    def test_metadata(self):
        assert self.rule.rule_id == "formality"
        assert self.rule.default_weight == pytest.approx(0.20)

    def test_aligned_outfit_perfect_score(self):
        items = {
            "base_top": _garment(formality=3),
            "bottom": _garment(formality=3),
            "footwear": _garment(formality=2),
        }
        res = self.rule.evaluate(items, {"target_formality": 3.0})
        assert res.score == pytest.approx(100.0)
        assert self.rule.score_fast(items, {"target_formality": 3.0}) == pytest.approx(100.0)

    def test_target_distance_and_spread_clash(self):
        clash = {
            "base_top": _garment(formality=2),
            "bottom": _garment(formality=1),  # sweatpants
            "footwear": _garment(formality=5),  # oxford_derby
        }
        # mean = 8/3 = 2.6667, delta = 4.0 -> clash = (4 - 1) * 25 = 75
        res = self.rule.evaluate(clash, {})
        assert res.score == pytest.approx(25.0)
        assert self.rule.score_fast(clash, {}) == pytest.approx(25.0)

        off_target = {
            "base_top": _garment(formality=1),
            "bottom": _garment(formality=1),
            "footwear": _garment(formality=1),
        }
        # |1 - 4| - 0.5 = 2.5 -> 18 * 2.5 = 45 -> 55.0
        assert self.rule.score_fast(off_target, {"target_formality": 4.0}) == pytest.approx(55.0)

    def test_empty_core_slots(self):
        assert self.rule.score_fast({"accessory": _garment(formality=5)}, {}) == pytest.approx(100.0)


class TestVibeAffinityRule:
    rule = VibeAffinityRule()

    def test_metadata(self):
        assert self.rule.rule_id == "vibe"
        assert self.rule.default_weight == pytest.approx(0.25)

    def test_scale_cosine_piecewise_and_clamp(self):
        assert scale_cosine(0.55) == pytest.approx(50.0)
        assert scale_cosine(0.85) == pytest.approx(95.0)
        assert scale_cosine(0.70) == pytest.approx(72.5)
        assert scale_cosine(-0.25) == pytest.approx(35.0)
        assert scale_cosine(0.95) == pytest.approx(100.0)
        assert scale_cosine(-1.5) == pytest.approx(20.0)

    def test_zero_norm_returns_neutral_fallback(self):
        items = {
            "base_top": _garment(embedding=np.zeros(512, dtype=np.float32)),
            "bottom": _garment(embedding=np.zeros(512, dtype=np.float32)),
        }
        res = self.rule.evaluate(items, {})
        assert res.score == pytest.approx(72.5)
        assert self.rule.score_fast(items, {}) == pytest.approx(72.5)

    def test_pairwise_and_context_blend(self):
        e1 = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        e2 = np.array([0.8, 0.6, 0.0], dtype=np.float32)  # dot = 0.8
        items = {
            "base_top": _garment(gid="a", embedding=e1),
            "bottom": _garment(gid="b", embedding=e2),
        }
        s_pair = scale_cosine(0.8)
        assert self.rule.score_fast(items, {}) == pytest.approx(s_pair)

        ctx = e1.copy()
        mean_e = (e1 + e2) / 2.0
        mean_e /= np.linalg.norm(mean_e)
        s_ctx = scale_cosine(float(np.dot(mean_e, ctx)))
        expected = 0.5 * s_pair + 0.5 * s_ctx

        res = self.rule.evaluate(items, {"mood_clip_vector": ctx})
        assert res.score == pytest.approx(expected)

        # Verify precomputed cos_matrix fast path matches
        mat = np.array([[1.0, 0.8], [0.8, 1.0]], dtype=np.float32)
        fast = self.rule.score_fast(
            items,
            {"mood_clip_vector": ctx},
            cos_matrix=mat,
            id_to_idx={"a": 0, "b": 1},
        )
        assert fast == pytest.approx(expected)
