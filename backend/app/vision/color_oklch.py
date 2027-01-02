from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from PIL import Image, ImageFilter

_EPS = 1e-12


def _srgb_to_linear(srgb: np.ndarray) -> np.ndarray:
    c = np.clip(srgb, 0.0, 1.0)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _linear_to_srgb(linear: np.ndarray) -> np.ndarray:
    c = np.clip(linear, 0.0, 1.0)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * (c ** (1.0 / 2.4)) - 0.055)


def srgb_to_oklab(rgb: np.ndarray) -> np.ndarray:
    """Convert sRGB array (..., 3) in [0, 1] to Oklab (..., 3) using Ottosson matrices."""
    lin = _srgb_to_linear(np.asarray(rgb, dtype=np.float64))
    r, g, b = lin[..., 0], lin[..., 1], lin[..., 2]

    l = 0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b
    m = 0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b
    s = 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b

    l_ = np.cbrt(l)
    m_ = np.cbrt(m)
    s_ = np.cbrt(s)

    L = 0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_
    a = 1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_
    b_out = 0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_

    return np.stack([L, a, b_out], axis=-1)


def oklab_to_srgb(lab: np.ndarray) -> np.ndarray:
    """Convert Oklab array (..., 3) to sRGB (..., 3) in [0, 1] using Ottosson matrices."""
    arr = np.asarray(lab, dtype=np.float64)
    L, a, b = arr[..., 0], arr[..., 1], arr[..., 2]

    l_ = L + 0.3963377774 * a + 0.2158037573 * b
    m_ = L - 0.1055613458 * a - 0.0638541728 * b
    s_ = L - 0.0894841775 * a - 1.2914855480 * b

    l = l_ * l_ * l_
    m = m_ * m_ * m_
    s = s_ * s_ * s_

    r = +4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s
    g = -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s
    b_out = -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s

    return _linear_to_srgb(np.stack([r, g, b_out], axis=-1))


def _oklab_to_lch(l: float, a: float, b: float) -> tuple[float, float, float]:
    c = math.hypot(a, b)
    h = (math.degrees(math.atan2(b, a)) + 360.0) % 360.0
    return float(l), float(c), float(h)


def oklab_delta_e(
    l1: float, c1: float, h1: float, l2: float, c2: float, h2: float
) -> float:
    r1 = math.radians(float(h1))
    r2 = math.radians(float(h2))
    dl = float(l1) - float(l2)
    da = float(c1) * math.cos(r1) - float(c2) * math.cos(r2)
    db = float(c1) * math.sin(r1) - float(c2) * math.sin(r2)
    return math.sqrt(dl * dl + da * da + db * db)


def _srgb_to_hex(rgb: np.ndarray) -> str:
    arr = np.clip(np.round(np.asarray(rgb, dtype=np.float64) * 255.0), 0, 255).astype(int)
    return f"#{arr[0]:02x}{arr[1]:02x}{arr[2]:02x}"


def _hex_to_srgb(hex_str: str) -> np.ndarray:
    s = hex_str.strip().lstrip("#")
    if len(s) != 6:
        raise ValueError(f"Invalid hex color: {hex_str}")
    return np.array(
        [int(s[0:2], 16) / 255.0, int(s[2:4], 16) / 255.0, int(s[4:6], 16) / 255.0],
        dtype=np.float64,
    )


def classify_color(l: float, c: float, h: float) -> tuple[str, bool]:
    """Return (family, is_neutral) using SPEC §5.3 neutral rules and 17 family names."""
    h = h % 360.0

    is_neutral = (
        (c < 0.035)
        or (l < 0.20 and c < 0.055)
        or (l > 0.90 and c < 0.055 and 60.0 <= h <= 110.0)
        or (0.20 <= l <= 0.42 and c < 0.065 and 235.0 <= h <= 270.0)
        or (0.45 <= l <= 0.78 and c < 0.055 and 55.0 <= h <= 95.0)
    )

    if l > 0.90 and c < 0.055 and 60.0 <= h <= 110.0:
        return "cream", is_neutral
    if c < 0.035:
        if l < 0.26:
            return "black", is_neutral
        if l > 0.88:
            return "white", is_neutral
        return "gray", is_neutral
    if 0.20 <= l <= 0.42 and c < 0.065 and 235.0 <= h <= 270.0:
        return "navy", is_neutral
    if 0.45 <= l <= 0.78 and c < 0.055 and 55.0 <= h <= 95.0:
        return "beige_khaki", is_neutral
    if l < 0.20 and c < 0.055:
        if 30.0 <= h <= 95.0:
            return "brown", is_neutral
        return "black", is_neutral

    # Chromatic / remaining hue buckets
    if h < 18.0 or h >= 345.0:
        if l < 0.42:
            return "burgundy", is_neutral
        if l > 0.68 and c < 0.19:
            return "pink", is_neutral
        return "red", is_neutral
    if h < 45.0:
        if l < 0.50:
            return "brown", is_neutral
        if h < 34.0 and c >= 0.16:
            return "red", is_neutral
        return "orange", is_neutral
    if h < 75.0:
        if l < 0.52:
            return "brown", is_neutral
        return "orange", is_neutral
    if h < 110.0:
        if l < 0.50:
            return "olive", is_neutral
        if c < 0.09 and l >= 0.55:
            return "beige_khaki", is_neutral
        return "yellow", is_neutral
    if h < 135.0:
        if l < 0.56 and c < 0.14:
            return "olive", is_neutral
        return "green", is_neutral
    if h < 165.0:
        return "green", is_neutral
    if h < 215.0:
        return "teal", is_neutral
    if h < 275.0:
        if l < 0.36:
            return "navy", is_neutral
        return "blue", is_neutral
    if h < 320.0:
        return "purple", is_neutral
    # 320..345
    if l < 0.40:
        return "burgundy", is_neutral
    return "pink", is_neutral


def hex_to_oklch_color(hex_str: str, ratio: float = 1.0) -> dict[str, Any]:
    srgb = _hex_to_srgb(hex_str)
    lab = srgb_to_oklab(srgb)
    l, c, h = _oklab_to_lch(float(lab[0]), float(lab[1]), float(lab[2]))
    family, is_neutral = classify_color(l, c, h)
    return {
        "l": round(l, 4),
        "c": round(c, 4),
        "h": round(h, 2),
        "hex": f"#{hex_str.strip().lstrip('#').lower()}",
        "family": family,
        "is_neutral": is_neutral,
        "ratio": round(float(ratio), 4),
    }


def _compute_interior_mask(arr: np.ndarray) -> np.ndarray:
    alpha = arr[..., 3]
    binary = (alpha >= 210).astype(np.uint8) * 255
    mask = (
        np.asarray(Image.fromarray(binary, mode="L").filter(ImageFilter.MinFilter(7)))
        >= 128
    )
    if int(mask.sum()) < 16:
        mask = alpha >= 210
    return mask


def _kmeans_oklab(
    points: np.ndarray, k: int, seed: int = 42, max_iters: int = 20
) -> tuple[np.ndarray, np.ndarray]:
    n = len(points)
    k = max(1, min(k, n))
    rng = np.random.default_rng(seed)

    # k-means++ deterministic init
    centers = np.empty((k, 3), dtype=np.float64)
    first = int(rng.integers(0, n))
    centers[0] = points[first]
    for ci in range(1, k):
        dists = np.min(
            np.sum((points[:, None, :] - centers[None, :ci, :]) ** 2, axis=2),
            axis=1,
        )
        total = float(np.sum(dists))
        if total <= _EPS:
            centers[ci] = points[int(rng.integers(0, n))]
        else:
            probs = dists / total
            idx = int(rng.choice(n, p=probs))
            centers[ci] = points[idx]

    labels = np.zeros(n, dtype=np.int32)
    for _ in range(max_iters):
        d2 = np.sum((points[:, None, :] - centers[None, :, :]) ** 2, axis=2)
        new_labels = np.argmin(d2, axis=1).astype(np.int32)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for ci in range(k):
            mask = labels == ci
            if np.any(mask):
                centers[ci] = np.mean(points[mask], axis=0)

    counts = np.bincount(labels, minlength=k).astype(np.float64)
    nonzero = counts > 0
    return centers[nonzero], counts[nonzero]


def _merge_clusters(
    centers: np.ndarray, counts: np.ndarray, threshold: float = 0.045
) -> tuple[np.ndarray, np.ndarray]:
    cs = [c.copy() for c in centers]
    ws = [float(w) for w in counts]

    while len(cs) > 1:
        best_pair: tuple[int, int] | None = None
        best_dist = threshold
        for i in range(len(cs)):
            for j in range(i + 1, len(cs)):
                dist = float(np.linalg.norm(cs[i] - cs[j]))
                if dist < best_dist:
                    best_dist = dist
                    best_pair = (i, j)
        if best_pair is None:
            break
        i, j = best_pair
        wi, wj = ws[i], ws[j]
        wsum = wi + wj
        cs[i] = (cs[i] * wi + cs[j] * wj) / max(wsum, _EPS)
        ws[i] = wsum
        del cs[j]
        del ws[j]

    return np.asarray(cs, dtype=np.float64), np.asarray(ws, dtype=np.float64)


def _extract_palette_from_array(
    arr: np.ndarray, interior_mask: np.ndarray
) -> list[dict[str, Any]]:
    alpha = arr[..., 3]
    fg_mask = interior_mask
    if int(fg_mask.sum()) < 1:
        fg_mask = alpha > 0
    if int(fg_mask.sum()) < 1:
        fg_mask = np.ones_like(alpha, dtype=bool)
    rgb = arr[..., :3][fg_mask].astype(np.float64) / 255.0

    if len(rgb) > 12_000:
        rng = np.random.default_rng(42)
        idx = rng.choice(len(rgb), size=12_000, replace=False)
        rgb = rgb[idx]

    lab = srgb_to_oklab(rgb)
    centers, counts = _kmeans_oklab(lab, k=min(3, len(lab)), seed=42, max_iters=20)
    centers, counts = _merge_clusters(centers, counts, threshold=0.045)

    total = float(np.sum(counts))
    ratios = counts / max(total, _EPS)

    keep = ratios >= 0.08
    if not np.any(keep):
        keep = np.zeros_like(ratios, dtype=bool)
        keep[int(np.argmax(ratios))] = True

    centers = centers[keep]
    ratios = ratios[keep]
    ratios = ratios / max(float(np.sum(ratios)), _EPS)

    order = np.argsort(-ratios)
    centers = centers[order]
    ratios = ratios[order]

    palette: list[dict[str, Any]] = []
    for lab_c, ratio in zip(centers, ratios, strict=True):
        l, c, h = _oklab_to_lch(float(lab_c[0]), float(lab_c[1]), float(lab_c[2]))
        srgb = oklab_to_srgb(lab_c)
        family, is_neutral = classify_color(l, c, h)
        palette.append(
            {
                "l": round(l, 4),
                "c": round(c, 4),
                "h": round(h, 2),
                "hex": _srgb_to_hex(srgb),
                "family": family,
                "is_neutral": is_neutral,
                "ratio": round(float(ratio), 4),
            }
        )

    # Ensure ratios sum cleanly to 1.0 after rounding
    if palette:
        diff = round(1.0 - sum(item["ratio"] for item in palette), 4)
        palette[0]["ratio"] = round(palette[0]["ratio"] + diff, 4)
    return palette


def _estimate_pattern_from_array(
    arr: np.ndarray,
    interior_mask: np.ndarray,
    palette: list[dict[str, Any]],
) -> tuple[str, dict[str, float]]:
    gray = (
        0.299 * arr[..., 0].astype(np.float64)
        + 0.587 * arr[..., 1].astype(np.float64)
        + 0.114 * arr[..., 2].astype(np.float64)
    ) / 255.0

    lap_var = 0.0
    if gray.shape[0] >= 3 and gray.shape[1] >= 3:
        center = gray[1:-1, 1:-1]
        lap = (
            gray[:-2, 1:-1]
            + gray[2:, 1:-1]
            + gray[1:-1, :-2]
            + gray[1:-1, 2:]
            - 4.0 * center
        )
        inner_mask = interior_mask[1:-1, 1:-1]
        if int(inner_mask.sum()) >= 16:
            lap_var = float(np.var(lap[inner_mask]))

    ratios = [max(float(c["ratio"]), _EPS) for c in palette]
    entropy = -sum(p * math.log2(p) for p in ratios)

    boost: dict[str, float] = {}
    if entropy > 0.75 and lap_var > 0.015:
        boost["striped"] = 0.04
        boost["plaid_check"] = 0.03
        boost["floral_print"] = 0.02
        boost["graphic_logo"] = 0.02
        hint = "striped"
    elif entropy > 0.75:
        boost["striped"] = 0.02
        boost["plaid_check"] = 0.02
        hint = "solid"
    elif lap_var > 0.02:
        boost["heathered_textured"] = 0.03
        hint = "heathered_textured"
    else:
        boost["solid"] = 0.02
        hint = "solid"

    return hint, boost


def extract_palette_and_pattern(
    rgba: Image.Image,
) -> tuple[list[dict[str, Any]], str, dict[str, float]]:
    """Extract dominant OKLCH palette and pattern signal using a single mask erosion."""
    arr = np.asarray(rgba.convert("RGBA"))
    interior_mask = _compute_interior_mask(arr)
    palette = _extract_palette_from_array(arr, interior_mask)
    hint, boost = _estimate_pattern_from_array(arr, interior_mask, palette)
    return palette, hint, boost


def extract_palette(rgba: Image.Image) -> list[dict[str, Any]]:
    """Extract 1..3 dominant OKLCH color clusters from RGBA garment cutout."""
    arr = np.asarray(rgba.convert("RGBA"))
    interior_mask = _compute_interior_mask(arr)
    return _extract_palette_from_array(arr, interior_mask)


def estimate_pattern_signal(
    rgba: Image.Image, palette: list[dict[str, Any]]
) -> tuple[str, dict[str, float]]:
    """Compute interior Laplacian variance + color cluster entropy for pattern priors."""
    arr = np.asarray(rgba.convert("RGBA"))
    interior_mask = _compute_interior_mask(arr)
    return _estimate_pattern_from_array(arr, interior_mask, palette)


def recalibrate_cutout_colors(
    rgba: Image.Image, target_colors: Sequence[Mapping[str, Any]] | None
) -> Image.Image:
    """Gently align a flattened garment cutout's dominant OKLab tone to its source palette.

    Uses a power curve on OKLab lightness (preserving pure black/white trims and logos) and
    a midtone-weighted bounded chroma shift so diffusion relighting cannot wash out colors.
    """
    if not target_colors:
        return rgba

    primary = target_colors[0]
    if "l" in primary and "c" in primary and "h" in primary:
        l_t = float(primary["l"])
        c_t = float(primary["c"])
        h_t = float(primary["h"])
    elif primary.get("hex"):
        try:
            norm = hex_to_oklch_color(str(primary["hex"]), float(primary.get("ratio", 1.0)))
        except ValueError:
            return rgba
        l_t, c_t, h_t = float(norm["l"]), float(norm["c"]), float(norm["h"])
    else:
        return rgba

    if "ratio" in primary and float(primary["ratio"]) < 0.45:
        return rgba
    if not (0.12 < l_t < 0.90):
        return rgba

    gen_palette = extract_palette(rgba)
    if not gen_palette:
        return rgba
    gen = gen_palette[0]
    l_g = float(gen["l"])
    c_g = float(gen["c"])
    h_g = float(gen["h"])
    if float(gen.get("ratio", 0.0)) < 0.45 or not (0.12 < l_g < 0.92):
        return rgba

    # Avoid cross-shifting unrelated chromatic hues on multi-color garments.
    if c_t >= 0.06 and c_g >= 0.06:
        dh = abs(((h_t - h_g + 180.0) % 360.0) - 180.0)
        if dh > 65.0:
            return rgba

    a_t = c_t * math.cos(math.radians(h_t))
    b_t = c_t * math.sin(math.radians(h_t))
    a_g = c_g * math.cos(math.radians(h_g))
    b_g = c_g * math.sin(math.radians(h_g))
    da, db = a_t - a_g, b_t - b_g
    mag = math.hypot(da, db)
    if abs(l_t - l_g) < 0.02 and mag < 0.015:
        return rgba

    arr = np.asarray(rgba.convert("RGBA"), dtype=np.uint8).copy()
    fg = arr[..., 3] > 0
    if not np.any(fg):
        return rgba

    rgb = arr[fg, :3].astype(np.float64) / 255.0
    lab = srgb_to_oklab(rgb)

    gamma = max(0.45, min(2.5, math.log(l_t) / math.log(l_g)))
    l_new = np.clip(np.power(np.clip(lab[:, 0], 0.0, 1.0), gamma), 0.0, 1.0)

    if mag > 0.06:
        scale = 0.06 / mag
        da *= scale
        db *= scale

    ref_w = max(0.25, math.sin(math.pi * l_t))
    shift_w = np.clip(np.sin(math.pi * l_new) / ref_w, 0.0, 1.0)
    a_new = lab[:, 1] + da * shift_w
    b_new = lab[:, 2] + db * shift_w

    srgb_new = np.clip(oklab_to_srgb(np.stack([l_new, a_new, b_new], axis=-1)), 0.0, 1.0)
    arr[fg, :3] = np.round(srgb_new * 255.0).astype(np.uint8)
    return Image.fromarray(arr, mode="RGBA")
