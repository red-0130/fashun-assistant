from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from io import BytesIO
from typing import Any

import numpy as np
from PIL import Image, ImageFilter

_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
_BIREFNET_SIDE = 768

# SegFormer-B2-Clothes 18 classes: discard background & human body parts
_HUMAN_CLASSES = (2, 11, 12, 13, 14, 15)
_MIN_HUMAN_AREA = 0.01
_DISCARD_CLASSES = {0, *_HUMAN_CLASSES}
_CLASS_TO_SLOTS: dict[int, tuple[set[str], str | None]] = {
    1: ({"headwear"}, None),
    3: ({"accessory"}, "sunglasses"),
    4: ({"base_top", "mid_layer", "outerwear"}, None),
    5: ({"bottom"}, None),
    6: ({"bottom"}, None),
    7: ({"one_piece"}, None),
    8: ({"accessory"}, None),
    9: ({"footwear"}, None),  # merged with 10
    16: ({"accessory"}, None),
    17: ({"accessory"}, None),
}

@dataclass
class SegmentationResult:
    mask: np.ndarray  # float32 (H, W) in [0, 1]
    allowed_slots: set[str] | None
    category_hint: str | None
    mask_quality: float
    seg_source: str


def _center_weight(mask_bool: np.ndarray) -> float:
    h, w = mask_bool.shape
    ys, xs = np.nonzero(mask_bool)
    if ys.size == 0:
        return 0.0
    cy = float(np.mean(ys)) / max(h - 1, 1)
    cx = float(np.mean(xs)) / max(w - 1, 1)
    dist = float(np.hypot(cx - 0.5, cy - 0.5))
    return max(0.25, 1.0 - dist)


def _propagate_seed(
    seed: np.ndarray, allowed: np.ndarray, max_passes: int = 64
) -> np.ndarray:
    cur = (np.asarray(seed, dtype=bool) & np.asarray(allowed, dtype=bool)).copy()
    allow = np.asarray(allowed, dtype=bool)
    if not np.any(cur):
        return cur
    h, w = cur.shape
    for _ in range(max_passes):
        prev = cur.copy()
        for r in range(1, h):
            cur[r] |= cur[r - 1] & allow[r]
        for r in range(h - 2, -1, -1):
            cur[r] |= cur[r + 1] & allow[r]
        for c in range(1, w):
            cur[:, c] |= cur[:, c - 1] & allow[:, c]
        for c in range(w - 2, -1, -1):
            cur[:, c] |= cur[:, c + 1] & allow[:, c]
        if np.array_equal(cur, prev):
            break
    return cur


def _border_connected(cand: np.ndarray) -> np.ndarray:
    cand_bool = np.asarray(cand, dtype=bool)
    if cand_bool.size == 0 or not np.any(cand_bool):
        return np.zeros_like(cand_bool, dtype=bool)
    seed = np.zeros_like(cand_bool, dtype=bool)
    seed[0, :] = cand_bool[0, :]
    seed[-1, :] = cand_bool[-1, :]
    seed[:, 0] = cand_bool[:, 0]
    seed[:, -1] = cand_bool[:, -1]
    return _propagate_seed(seed, cand_bool)


def _connected_components(
    mask_bool: np.ndarray, max_side: int = 512
) -> list[np.ndarray]:
    full = np.asarray(mask_bool, dtype=bool)
    if not np.any(full):
        return []
    h, w = full.shape
    if max(h, w) <= max_side:
        small = full
        step = 1
    else:
        step = int(np.ceil(max(h, w) / max_side))
        pad_h = (-h) % step
        pad_w = (-w) % step
        padded = (
            np.pad(full, ((0, pad_h), (0, pad_w)), mode="constant", constant_values=False)
            if (pad_h or pad_w)
            else full
        )
        nh, nw = padded.shape
        small = padded.reshape(nh // step, step, nw // step, step).any(axis=(1, 3))

    remaining = small.copy()
    comps: list[np.ndarray] = []
    while np.any(remaining):
        ys, xs = np.nonzero(remaining)
        seed = np.zeros_like(remaining, dtype=bool)
        seed[ys[0], xs[0]] = True
        comp_s = _propagate_seed(seed, remaining)
        remaining &= ~comp_s
        if step == 1:
            comps.append(comp_s)
        else:
            up = np.repeat(np.repeat(comp_s, step, axis=0), step, axis=1)[:h, :w] & full
            if np.any(up):
                comps.append(up)
    return comps


def _fill_small_holes(fg_bool: np.ndarray, max_hole_ratio: float = 0.10) -> np.ndarray:
    fg = np.asarray(fg_bool, dtype=bool)
    fg_px = int(np.sum(fg))
    if fg_px == 0:
        return fg.copy()
    holes = ~_border_connected(~fg) & ~fg
    if not np.any(holes):
        return fg.copy()
    max_hole_px = fg_px * max_hole_ratio
    out = fg.copy()
    for comp in _connected_components(holes):
        if int(np.sum(comp)) <= max_hole_px:
            out |= comp
    return out


def _fit_border_surface(
    rgb: np.ndarray, bg_hint: np.ndarray | None = None
) -> tuple[np.ndarray, float, float]:
    h, w = rgb.shape[:2]
    b = max(1, min(6, h // 4, w // 4))
    border_mask = np.zeros((h, w), dtype=bool)
    border_mask[:b, :] = True
    border_mask[-b:, :] = True
    border_mask[:, :b] = True
    border_mask[:, -b:] = True

    sample_mask = border_mask
    if bg_hint is not None:
        hint_border = border_mask & np.asarray(bg_hint, dtype=bool)
        if int(np.sum(hint_border)) >= 12:
            sample_mask = hint_border

    xs = np.linspace(-1.0, 1.0, w, dtype=np.float64) if w > 1 else np.zeros(1, dtype=np.float64)
    ys = np.linspace(-1.0, 1.0, h, dtype=np.float64) if h > 1 else np.zeros(1, dtype=np.float64)
    by, bx = np.nonzero(sample_mask)
    px = xs[bx]
    py = ys[by]
    vals = rgb[by, bx].astype(np.float64)
    n = float(len(by))

    design = np.column_stack([np.ones_like(px), px, py, px * px, px * py, py * py])
    reg = np.diag([0.0, 1e-5, 1e-5, 1e-4, 1e-4, 1e-4]) * n

    w_irls = np.ones(len(by), dtype=np.float64)
    coef = np.zeros((6, 3), dtype=np.float64)
    for step_idx in range(2):
        dw = design * w_irls[:, None]
        coef = np.linalg.solve(dw.T @ design + reg, dw.T @ vals)
        if step_idx == 0:
            resid = np.linalg.norm(design @ coef - vals, axis=1)
            scale = max(float(np.median(resid)) * 2.5, 4.0)
            w_irls = np.where(
                resid <= scale, 1.0, (scale / np.maximum(resid, 1e-6)) ** 2
            )

    border_resid = np.linalg.norm(design @ coef - vals, axis=1)
    bp50 = float(np.percentile(border_resid, 50))
    bp75 = float(np.percentile(border_resid, 75))

    x_part = (
        coef[0][None, :]
        + xs[:, None] * coef[1][None, :]
        + (xs * xs)[:, None] * coef[3][None, :]
    )
    y_part = ys[:, None] * coef[2][None, :] + (ys * ys)[:, None] * coef[5][None, :]
    pred = (
        x_part[None, :, :]
        + y_part[:, None, :]
        + ys[:, None, None] * xs[None, :, None] * coef[4][None, None, :]
    )
    dist_full = np.linalg.norm(rgb.astype(np.float64) - pred, axis=2).astype(np.float32)
    return dist_full, bp50, bp75


def _studio_bg_mask(
    dist_full: np.ndarray, thresh: float, max_side: int = 512
) -> np.ndarray:
    cand = dist_full <= thresh
    h, w = cand.shape
    if max(h, w) <= max_side:
        return _border_connected(cand)

    step = int(np.ceil(max(h, w) / max_side))
    pad_h = (-h) % step
    pad_w = (-w) % step
    cand_pad = (
        np.pad(cand, ((0, pad_h), (0, pad_w)), mode="constant", constant_values=True)
        if (pad_h or pad_w)
        else cand
    )
    nh, nw = cand_pad.shape
    # Cell is bg-candidate only if every pixel is <= thresh so thin 1-2px rims survive.
    coarse = cand_pad.reshape(nh // step, step, nw // step, step).all(axis=(1, 3))
    bg_coarse = _border_connected(coarse)
    bg = np.repeat(np.repeat(bg_coarse, step, axis=0), step, axis=1)[:h, :w] & cand
    bg[0, :] |= cand[0, :]
    bg[-1, :] |= cand[-1, :]
    bg[:, 0] |= cand[:, 0]
    bg[:, -1] |= cand[:, -1]

    expanded = False
    for _ in range(step + 2):
        nxt = bg.copy()
        nxt[1:, :] |= bg[:-1, :]
        nxt[:-1, :] |= bg[1:, :]
        nxt[:, 1:] |= bg[:, :-1]
        nxt[:, :-1] |= bg[:, 1:]
        nxt &= cand
        if np.array_equal(nxt, bg):
            expanded = True
            break
        bg = nxt
    if not expanded:
        bg = _propagate_seed(bg, cand, max_passes=64)
    return bg


def _box_mean(arr: np.ndarray, r: int) -> np.ndarray:
    h, w = arr.shape
    k = 2 * r + 1
    xp = np.pad(arr, ((0, 0), (r, r)), mode="edge")
    cs_x = np.concatenate(
        [np.zeros((h, 1), dtype=np.float32), np.cumsum(xp, axis=1, dtype=np.float32)],
        axis=1,
    )
    hx = cs_x[:, k:] - cs_x[:, :-k]
    yp = np.pad(hx, ((r, r), (0, 0)), mode="edge")
    cs_y = np.concatenate(
        [np.zeros((1, w), dtype=np.float32), np.cumsum(yp, axis=0, dtype=np.float32)],
        axis=0,
    )
    return (cs_y[k:, :] - cs_y[:-k, :]) / float(k * k)


def _guided_filter_gray(
    guide: np.ndarray, src: np.ndarray, r: int = 8, eps: float = 1e-3
) -> np.ndarray:
    g = np.asarray(guide, dtype=np.float32)
    p = np.asarray(src, dtype=np.float32)
    mean_g = _box_mean(g, r)
    mean_p = _box_mean(p, r)
    cov_gp = _box_mean(g * p, r) - mean_g * mean_p
    var_g = _box_mean(g * g, r) - mean_g * mean_g
    a = cov_gp / (var_g + eps)
    b = mean_p - a * mean_g
    return np.clip(_box_mean(a, r) * g + _box_mean(b, r), 0.0, 1.0).astype(np.float32)


def _decontaminate_and_bleed_rgb(
    rgb: np.ndarray, alpha: np.ndarray, steps: int = 5
) -> np.ndarray:
    """Propagate confident foreground RGB into semi-transparent rim and exterior pixels."""
    src_rgb = np.asarray(rgb, dtype=np.float32)
    a = np.asarray(alpha, dtype=np.float32)
    known = a >= 0.90
    if not np.any(known):
        return src_rgb
    cur_rgb = np.where(known[..., None], src_rgb, 0.0).astype(np.float32)
    cur_w = known.astype(np.float32)
    for _ in range(steps):
        padded_rgb = np.pad(cur_rgb, ((1, 1), (1, 1), (0, 0)), mode="edge")
        padded_w = np.pad(cur_w, ((1, 1), (1, 1)), mode="edge")
        sum_rgb = np.zeros_like(cur_rgb)
        sum_w = np.zeros_like(cur_w)
        for dy in (-1, 0, 1):
            y0, y1 = 1 + dy, padded_w.shape[0] - 1 + dy
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                x0, x1 = 1 + dx, padded_w.shape[1] - 1 + dx
                sum_rgb += padded_rgb[y0:y1, x0:x1]
                sum_w += padded_w[y0:y1, x0:x1]
        fill = (~known) & (sum_w > 0.0)
        if not np.any(fill):
            break
        cur_rgb[fill] = sum_rgb[fill] / sum_w[fill, None]
        cur_w[fill] = 1.0
        known[fill] = True
    # Keep true RGB inside opaque core, diffused foreground RGB on rim & 5px bleed, zero far exterior.
    out = np.where((a >= 0.95)[..., None], src_rgb, cur_rgb)
    return np.where(known[..., None], out, 0.0)


def _run_segformer(
    img: Image.Image, session: Any
) -> SegmentationResult | None:
    orig_w, orig_h = img.size
    rgb = img.convert("RGB").resize((512, 512), Image.Resampling.BILINEAR)
    arr = np.asarray(rgb, dtype=np.float32) / 255.0
    arr = (arr - _IMAGENET_MEAN) / _IMAGENET_STD
    inp = np.transpose(arr, (2, 0, 1))[None, ...].astype(np.float32)

    input_name = session.get_inputs()[0].name
    logits = session.run(None, {input_name: inp})[0]  # (1, 18, h, w)
    logits = logits[0]
    logits = logits - np.max(logits, axis=0, keepdims=True)
    probs = np.exp(logits)
    probs = probs / np.maximum(np.sum(probs, axis=0, keepdims=True), 1e-8)

    pred = np.argmax(probs, axis=0)  # (h, w)
    # Merge Right-shoe (10) into Left-shoe (9)
    pred = np.where(pred == 10, 9, pred)

    total_px = float(pred.size)
    human_area = float(np.sum(np.isin(pred, _HUMAN_CLASSES))) / max(total_px, 1.0)
    if human_area < _MIN_HUMAN_AREA:
        return None

    best_cls: int | None = None
    best_score = 0.0
    best_area = 0.0

    for cls_id in _CLASS_TO_SLOTS:
        if cls_id in _DISCARD_CLASSES:
            continue
        cls_mask = pred == cls_id
        area_ratio = float(np.sum(cls_mask)) / max(total_px, 1.0)
        if area_ratio < 0.01:
            continue
        score = area_ratio * _center_weight(cls_mask)
        if score > best_score:
            best_score = score
            best_cls = cls_id
            best_area = area_ratio

    if best_cls is None or best_area < 0.08:
        return None

    cls_prob = probs[best_cls].copy()
    if best_cls == 9:
        cls_prob = np.clip(cls_prob + probs[10], 0.0, 1.0)

    cls_raw = pred == best_cls
    cls_filled = _fill_small_holes(cls_raw, max_hole_ratio=0.10)
    newly_filled = cls_filled & ~cls_raw
    mask_small = np.clip(cls_raw.astype(np.float32) * cls_prob, 0.0, 1.0)
    mask_small = np.where(newly_filled, 1.0, mask_small).astype(np.float32)
    mask_img = Image.fromarray((mask_small * 255.0).astype(np.uint8), mode="L")
    mask_up = mask_img.resize((orig_w, orig_h), Image.Resampling.BILINEAR)
    mask = np.asarray(mask_up, dtype=np.float32) / 255.0
    guide = np.asarray(img.convert("L"), dtype=np.float32) / 255.0
    mask = _guided_filter_gray(guide, mask, r=8, eps=1e-3)

    allowed_slots, category_hint = _CLASS_TO_SLOTS[best_cls]
    quality = float(np.clip(0.55 + min(best_area, 0.45), 0.55, 0.96))
    return SegmentationResult(
        mask=mask,
        allowed_slots=set(allowed_slots),
        category_hint=category_hint,
        mask_quality=round(quality, 4),
        seg_source="segformer_onnx",
    )


def _run_birefnet(img: Image.Image, session: Any) -> SegmentationResult | None:
    orig_w, orig_h = img.size
    rgb = img.convert("RGB").resize(
        (_BIREFNET_SIDE, _BIREFNET_SIDE), Image.Resampling.BILINEAR
    )
    arr = np.asarray(rgb, dtype=np.float32) / 255.0
    arr = (arr - _IMAGENET_MEAN) / _IMAGENET_STD
    inp = np.transpose(arr, (2, 0, 1))[None, ...].astype(np.float32)

    input_name = session.get_inputs()[0].name
    out = session.run(None, {input_name: inp})[0]
    logits = np.squeeze(out).astype(np.float32)
    if logits.ndim != 2:
        return None
    prob = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))

    fg_bin = prob >= 0.5
    filled = _fill_small_holes(fg_bin, max_hole_ratio=0.10)
    prob_filled = np.where(filled & ~fg_bin, 1.0, prob).astype(np.float32)

    mask_img = Image.fromarray((prob_filled * 255.0).astype(np.uint8), mode="L")
    mask = (
        np.asarray(
            mask_img.resize((orig_w, orig_h), Image.Resampling.BILINEAR),
            dtype=np.float32,
        )
        / 255.0
    )
    area = float(np.mean(mask >= 0.5))
    if area < 0.01:
        return None

    quality = float(np.clip(0.55 + min(area, 0.4), 0.55, 0.96))
    return SegmentationResult(
        mask=mask,
        allowed_slots=None,
        category_hint=None,
        mask_quality=round(quality, 4),
        seg_source="birefnet_onnx",
    )


def _run_fixture(img: Image.Image) -> SegmentationResult:
    w, h = img.size
    if "A" in img.getbands():
        alpha = np.asarray(img.getchannel("A"), dtype=np.uint8)
        if int(np.min(alpha)) < 250:
            return SegmentationResult(
                mask=(alpha.astype(np.float32) / 255.0),
                allowed_slots=None,
                category_hint=None,
                mask_quality=0.75,
                seg_source="fixture_alpha",
            )

    rgb = np.asarray(img.convert("RGB"), dtype=np.float32)
    dist_full, bp50, _ = _fit_border_surface(rgb)
    thresh = float(np.clip(bp50 * 2.5 + 6.0, 6.0, 28.0))
    mask = (~_studio_bg_mask(dist_full, thresh)).astype(np.float32)

    area = float(np.mean(mask))
    if area < 0.02:
        # Uniform frame fallback: center 70% box
        mask = np.zeros((h, w), dtype=np.float32)
        y0, y1 = int(h * 0.15), max(int(h * 0.85), int(h * 0.15) + 1)
        x0, x1 = int(w * 0.15), max(int(w * 0.85), int(w * 0.15) + 1)
        mask[y0:y1, x0:x1] = 1.0

    mask_img = Image.fromarray((mask * 255.0).astype(np.uint8), mode="L").filter(
        ImageFilter.GaussianBlur(0.75)
    )
    mask = np.asarray(mask_img, dtype=np.float32) / 255.0

    return SegmentationResult(
        mask=mask,
        allowed_slots=None,
        category_hint=None,
        mask_quality=0.75,
        seg_source="fixture_bg",
    )


def segment_garment(
    img: Image.Image,
    *,
    load_session: Callable[[str], Any | None] | None = None,
) -> SegmentationResult:
    """Segment garment via SegFormer -> BiRefNet-lite -> deterministic fixture fallback."""
    if load_session is not None:
        segformer = load_session("segformer_b2_clothes.onnx")
        if segformer is not None:
            res = _run_segformer(img, segformer)
            if res is not None:
                return res

        birefnet = load_session("birefnet_lite.onnx")
        if birefnet is not None:
            res = _run_birefnet(img, birefnet)
            if res is not None:
                return res

    return _run_fixture(img)


def encode_webp(img: Image.Image, max_side: int, *, quality: int = 86) -> bytes:
    out = img.copy() if img.mode == "RGBA" else img.convert("RGBA")
    out.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    buf = BytesIO()
    out.save(buf, format="WEBP", quality=quality)
    return buf.getvalue()


def build_cutouts(
    img: Image.Image, mask: np.ndarray
) -> tuple[bytes, bytes, Image.Image]:
    """Build cutout WebP (<=1024px), thumb WebP (<=256px), and cropped RGBA image."""
    rgb = img.convert("RGB")
    h, w = rgb.size[1], rgb.size[0]
    m = np.clip(np.asarray(mask, dtype=np.float32), 0.0, 1.0)
    if m.shape != (h, w):
        m = (
            np.asarray(
                Image.fromarray((m * 255.0).astype(np.uint8), mode="L").resize(
                    (w, h), Image.Resampling.BILINEAR
                ),
                dtype=np.float32,
            )
            / 255.0
        )

    alpha_img = Image.fromarray((m * 255.0).round().astype(np.uint8), mode="L")
    rgba = rgb.convert("RGBA")
    rgba.putalpha(alpha_img)

    alpha_arr = np.asarray(alpha_img)
    ys, xs = np.nonzero(alpha_arr > 8)
    if ys.size > 0 and xs.size > 0:
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        crop = rgba.crop((x0, y0, x1, y1))
    else:
        crop = rgba

    cw, ch = crop.size
    pad = max(1, int(round(max(cw, ch) * 0.04)))
    padded = Image.new("RGBA", (cw + 2 * pad, ch + 2 * pad), (0, 0, 0, 0))
    padded.paste(crop, (pad, pad))
    padded.thumbnail((1024, 1024), Image.Resampling.LANCZOS)

    # Decontaminate after tight-crop & 1024px cap to eliminate white halos on dark surfaces.
    p_arr = np.asarray(padded, dtype=np.float32)
    clean_rgb = _decontaminate_and_bleed_rgb(p_arr[..., :3], p_arr[..., 3] / 255.0)
    clean_rgba = np.empty_like(p_arr, dtype=np.uint8)
    clean_rgba[..., :3] = np.clip(clean_rgb, 0.0, 255.0).round().astype(np.uint8)
    clean_rgba[..., 3] = np.clip(p_arr[..., 3], 0.0, 255.0).round().astype(np.uint8)
    padded = Image.fromarray(clean_rgba, mode="RGBA")

    cutout_webp = encode_webp(padded, 1024)
    thumb_webp = encode_webp(padded, 256)
    return cutout_webp, thumb_webp, padded
