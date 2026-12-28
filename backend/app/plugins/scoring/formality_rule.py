"""Formality and dress-code coherence scoring rule (SPEC §7.2.3)."""

from __future__ import annotations

from typing import Any

from app.plugins.protocols import RuleScore

CORE_SLOTS = frozenset({"base_top", "one_piece", "bottom", "mid_layer", "outerwear", "footwear"})


def _compute(
    items_by_slot: dict[str, Any],
    directives: dict[str, Any],
    reasons: list[str] | None = None,
) -> float:
    values = [
        float(getattr(item, "formality", 2.0))
        for slot, item in items_by_slot.items()
        if item is not None and slot in CORE_SLOTS
    ]
    if not values:
        return 100.0

    mean_f = sum(values) / len(values)
    delta_f = max(values) - min(values)
    target = directives.get("target_formality")

    score = 100.0
    if target is not None:
        t = float(target)
        t_pen = 18.0 * max(0.0, abs(mean_f - t) - 0.5)
        score -= t_pen
        if reasons is not None:
            if t_pen > 0:
                reasons.append(f"Mean formality {mean_f:.1f} off target {t:.1f} (-{t_pen:.1f})")
            else:
                reasons.append(f"Mean formality {mean_f:.1f} aligns with target {t:.1f}")
    elif reasons is not None:
        reasons.append(f"Mean formality {mean_f:.1f}")

    clash_pen = max(0.0, (delta_f - 1.0) * 25.0)
    score -= clash_pen
    if reasons is not None and clash_pen > 0:
        reasons.append(f"Formality spread Δf={delta_f:.1f} clash penalty (-{clash_pen:.1f})")

    return max(0.0, min(100.0, score))


class FormalityRule:
    rule_id: str = "formality"
    default_weight: float = 0.20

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
