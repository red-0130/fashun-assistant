"""Thermal and weather-trait fit scoring rule (SPEC §7.2.2)."""

from __future__ import annotations

import math
from typing import Any

from app.plugins.protocols import RuleScore

TORSO_SLOTS = frozenset({"base_top", "one_piece", "mid_layer", "outerwear"})


def _compute(
    items_by_slot: dict[str, Any],
    directives: dict[str, Any],
    reasons: list[str] | None = None,
) -> float:
    w_torso = sum(
        float(getattr(item, "warmth_weight", 0.0))
        for slot, item in items_by_slot.items()
        if item is not None and slot in TORSO_SLOTS
    )

    raw_target = directives.get("target_torso_warmth")
    target = 2.2 if raw_target is None else float(raw_target)
    raw_tol = directives.get("warmth_tolerance")
    tol = 1.5 if raw_tol is None or float(raw_tol) <= 0.0 else float(raw_tol)

    diff = w_torso - target
    score = 100.0 * math.exp(-(diff * diff) / (2.0 * tol * tol))

    if reasons is not None:
        reasons.append(f"Torso warmth {w_torso:.1f} vs target {target:.1f} (tol {tol:.1f})")

    precip = directives.get("precip", "none")
    temp_c = directives.get("temp_c")

    has_water_resistant = precip in ("rain", "snow") and any(
        "water_resistant" in (getattr(items_by_slot.get(s), "weather_traits_json", None) or ())
        for s in ("outerwear", "footwear")
    )
    has_breathable = (temp_c is not None and float(temp_c) >= 26.0) and any(
        "breathable" in (getattr(it, "weather_traits_json", None) or ())
        for it in items_by_slot.values()
        if it is not None
    )

    if has_water_resistant or has_breathable:
        score = min(100.0, score + 8.0)
        if reasons is not None:
            if has_water_resistant:
                reasons.append("Water-resistant protection bonus (+8)")
            elif has_breathable:
                reasons.append("Warm-weather breathability bonus (+8)")

    return max(0.0, min(100.0, score))


class ThermalFitRule:
    rule_id: str = "thermal"
    default_weight: float = 0.25

    def score_fast(self, items_by_slot: dict[str, Any], directives: dict[str, Any]) -> float:
        return _compute(items_by_slot, directives, reasons=None)

    def evaluate(self, items_by_slot: dict[str, Any], directives: dict[str, Any]) -> RuleScore:
        reasons: list[str] = []
        score = _compute(items_by_slot, directives, reasons=reasons)
        return RuleScore(
            rule_id=self.rule_id,
            score=score,
            weight=self.default_weight,
            reasons=reasons,
        )
