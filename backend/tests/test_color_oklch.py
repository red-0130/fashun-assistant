from __future__ import annotations

import numpy as np
from PIL import Image

from app.vision.color_oklch import (
    classify_color,
    extract_palette,
    hex_to_oklch_color,
    oklab_delta_e,
    oklab_to_srgb,
    srgb_to_oklab,
)


def test_oklab_roundtrip() -> None:
    rgb = np.array([[1.0, 0.0, 0.0], [0.12, 0.18, 0.27], [0.97, 0.95, 0.89]])
    lab = srgb_to_oklab(rgb)
    recovered = oklab_to_srgb(lab)
    assert np.allclose(rgb, recovered, atol=1e-6)


def test_known_hex_swatches() -> None:
    red = hex_to_oklch_color("#ff0000")
    assert abs(red["l"] - 0.628) < 0.005
    assert abs(red["c"] - 0.258) < 0.005
    assert abs(red["h"] - 29.2) < 0.5
    assert red["family"] == "red"
    assert red["is_neutral"] is False

    navy = hex_to_oklch_color("#1f2e46")
    assert navy["family"] == "navy"
    assert navy["is_neutral"] is True

    cream = hex_to_oklch_color("#f7f3e3")
    assert cream["family"] == "cream"
    assert cream["is_neutral"] is True

    charcoal = hex_to_oklch_color("#222222")
    assert charcoal["is_neutral"] is True
    fam, neu = classify_color(charcoal["l"], charcoal["c"], charcoal["h"])
    assert neu is True
    assert fam == "black"


def test_two_tone_palette_ratios_and_determinism() -> None:
    w, h = 100, 100
    arr = np.zeros((h, w, 4), dtype=np.uint8)
    # 75% red, 25% blue, solid opaque foreground
    arr[:75, :, :] = (220, 30, 30, 255)
    arr[75:, :, :] = (25, 80, 210, 255)
    img = Image.fromarray(arr, mode="RGBA")

    p1 = extract_palette(img)
    p2 = extract_palette(img)

    assert p1 == p2
    assert len(p1) == 2
    assert abs(p1[0]["ratio"] - 0.75) < 0.05
    assert abs(p1[1]["ratio"] - 0.25) < 0.05
    assert p1[0]["family"] == "red"
    assert p1[1]["family"] == "blue"
    assert abs(sum(c["ratio"] for c in p1) - 1.0) < 1e-3


def test_oklab_delta_e() -> None:
    navy = hex_to_oklch_color("#1f2e46")
    cream = hex_to_oklch_color("#f7f3e3")

    assert oklab_delta_e(navy["l"], navy["c"], navy["h"], navy["l"], navy["c"], navy["h"]) == 0.0
    d_ab = oklab_delta_e(navy["l"], navy["c"], navy["h"], cream["l"], cream["c"], cream["h"])
    d_ba = oklab_delta_e(cream["l"], cream["c"], cream["h"], navy["l"], navy["c"], navy["h"])
    assert d_ab == d_ba

    lab = srgb_to_oklab(
        np.array(
            [
                [0x1F / 255.0, 0x2E / 255.0, 0x46 / 255.0],
                [0xF7 / 255.0, 0xF3 / 255.0, 0xE3 / 255.0],
            ]
        )
    )
    expected = float(np.linalg.norm(lab[0] - lab[1]))
    assert abs(d_ab - expected) < 1e-3
