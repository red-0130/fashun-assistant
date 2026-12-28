"""Perceptual OKLCH color harmony and pattern clash scoring rule (SPEC §7.2.1)."""

from __future__ import annotations

from typing import Any

from app.plugins.protocols import RuleScore

HIGH_SALIENCE_PATTERNS = frozenset(
    {"striped", "plaid_check", "graphic_logo", "floral_print", "animal_abstract"}
)


def _hue_diff(h1: float, h2: float) -> float:
    d = abs(float(h1) - float(h2)) % 360.0
    return d if d <= 180.0 else 360.0 - d


def _hue_family(item: Any) -> str:
    colors = getattr(item, "colors_json", None) or ()
    if colors and isinstance(colors[0], dict):
        fam = colors[0].get("family")
        if fam:
            return str(fam)
    return f"h{int((float(getattr(item, 'primary_h', 0.0)) % 360.0) // 30)}"


def _compute(
    items_by_slot: dict[str, Any],
    directives: dict[str, Any],
    reasons: list[str] | None = None,
) -> float:
    items = [it for it in items_by_slot.values() if it is not None]
    if not items:
        return 100.0

    harmony_mode = directives.get("harmony_mode", "auto")
    mood = directives.get("mood")
    is_bold = mood == "bold"

    chromatics = [it for it in items if not getattr(it, "primary_is_neutral", True)]

    if len(chromatics) <= 1:
        if harmony_mode == "neutral_anchor" or mood == "minimalist":
            score = 98.0
            if reasons is not None:
                reasons.append("Neutral-anchored palette matches minimalist/anchor goal")
        else:
            score = 92.0
            if reasons is not None:
                if chromatics:
                    reasons.append("Single accent color anchored by neutrals")
                else:
                    reasons.append("All-neutral cohesive palette")
    else:
        pair_scores: list[float] = []
        n = len(chromatics)
        for i in range(n):
            a = chromatics[i]
            h1 = float(getattr(a, "primary_h", 0.0))
            l1 = float(getattr(a, "primary_l", 0.5))
            c1 = float(getattr(a, "primary_c", 0.0))
            for j in range(i + 1, n):
                b = chromatics[j]
                h2 = float(getattr(b, "primary_h", 0.0))
                l2 = float(getattr(b, "primary_l", 0.5))
                c2 = float(getattr(b, "primary_c", 0.0))

                dh = _hue_diff(h1, h2)
                dl = abs(l1 - l2)

                if dh <= 18.0:
                    ps = 90.0 + (8.0 if dl >= 0.18 else 0.0)
                    if reasons is not None:
                        tag = " with strong tonal contrast" if dl >= 0.18 else ""
                        reasons.append(f"Monochrome/tonal hue pairing (ΔH={dh:.0f}°){tag}")
                elif dh <= 55.0:
                    ps = 88.0
                    if reasons is not None:
                        reasons.append(f"Analogous hue harmony (ΔH={dh:.0f}°)")
                elif dh >= 115.0:
                    ps = 95.0 if (is_bold or harmony_mode == "complementary") else 86.0
                    if c1 > 0.16 and c2 > 0.16 and not is_bold:
                        ps -= 15.0
                        if reasons is not None:
                            reasons.append(
                                f"Dual high-chroma complementary tension (ΔH={dh:.0f}°)"
                            )
                    elif reasons is not None:
                        reasons.append(f"Complementary/split contrast (ΔH={dh:.0f}°)")
                elif 65.0 < dh < 110.0 and c1 > 0.09 and c2 > 0.09:
                    ps = 52.0
                    if reasons is not None:
                        reasons.append(f"Chromatic clash zone (ΔH={dh:.0f}°)")
                else:
                    ps = 72.0

                pair_scores.append(ps)

        score = sum(pair_scores) / len(pair_scores)

        families = {_hue_family(it) for it in chromatics}
        if len(families) > 3:
            penalty = 9.0 if is_bold else 18.0
            score -= penalty
            if reasons is not None:
                reasons.append(
                    f"Polychrome clutter ({len(families)} hue families, -{penalty:.0f})"
                )

    patterned = [
        p
        for it in items
        if (p := getattr(it, "pattern", "solid")) in HIGH_SALIENCE_PATTERNS
    ]
    count = len(patterned)
    if count == 2:
        penalty = 10.0 if "striped" in patterned else 22.0
        score -= penalty
        if reasons is not None:
            reasons.append(f"Two patterned pieces ({', '.join(patterned)}, -{penalty:.0f})")
    elif count >= 3:
        score -= 45.0
        if reasons is not None:
            reasons.append(f"Pattern overload ({count} patterned pieces, -45)")

    return max(0.0, min(100.0, score))


class ColorHarmonyRule:
    rule_id: str = "color"
    default_weight: float = 0.30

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
