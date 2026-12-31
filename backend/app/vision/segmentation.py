from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from io import BytesIO
from typing import Any

import numpy as np
from PIL import Image, ImageFilter

_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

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


def _box_filter_bool(arr: np.ndarray, r: int, *, mode: str) -> np.ndarray:
    h, w = arr.shape
    k = 2 * r + 1
    pad_val = 1 if mode == "erode" else 0
    x = arr.astype(np.int32)
    xp = np.pad(x, ((0, 0), (r, r)), mode="constant", constant_values=pad_val)
    cs = np.concatenate([np.zeros((h, 1), dtype=np.int32), np.cumsum(xp, axis=1)], axis=1)
    h_sum = cs[:, k:] - cs[:, :-k]
    h_bool = (h_sum == k) if mode == "erode" else (h_sum > 0)

    yp = np.pad(
        h_bool.astype(np.int32), ((r, r), (0, 0)), mode="constant", constant_values=pad_val
    )
    cs = np.concatenate([np.zeros((1, w), dtype=np.int32), np.cumsum(yp, axis=0)], axis=0)
    v_sum = cs[k:, :] - cs[:-k, :]
    return (v_sum == k) if mode == "erode" else (v_sum > 0)


def _fast_open(mask_bool: np.ndarray, r: int) -> np.ndarray:
    m = np.asarray(mask_bool, dtype=bool)
    if r <= 0 or not np.any(m):
        return m.copy()
    return _box_filter_bool(_box_filter_bool(m, r, mode="erode"), r, mode="dilate")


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
    mask = np.clip((mask - 0.20) / 0.35, 0.0, 1.0).astype(np.float32)

    allowed_slots, category_hint = _CLASS_TO_SLOTS[best_cls]
    quality = float(np.clip(0.55 + min(best_area, 0.45), 0.55, 0.96))
    return SegmentationResult(
        mask=mask,
        allowed_slots=set(allowed_slots),
        category_hint=category_hint,
        mask_quality=round(quality, 4),
        seg_source="segformer_onnx",
    )


def _run_u2netp(img: Image.Image, session: Any) -> SegmentationResult | None:
    orig_w, orig_h = img.size
    img_rgb = img.convert("RGB")
    rgb = img_rgb.resize((320, 320), Image.Resampling.BILINEAR)
    arr = np.asarray(rgb, dtype=np.float32) / 255.0
    arr = (arr - _IMAGENET_MEAN) / _IMAGENET_STD
    inp = np.transpose(arr, (2, 0, 1))[None, ...].astype(np.float32)

    input_name = session.get_inputs()[0].name
    out = session.run(None, {input_name: inp})[0]
    sal = np.squeeze(out).astype(np.float32)
    if sal.ndim != 2:
        return None
    mn, mx = float(np.min(sal)), float(np.max(sal))
    if mx - mn > 1e-6:
        sal = (sal - mn) / (mx - mn)
    else:
        sal = np.zeros_like(sal)

    sal_bin = sal >= 0.35
    filled = _fill_small_holes(sal_bin, max_hole_ratio=0.10)
    sal_filled = np.where(filled & ~sal_bin, 1.0, sal).astype(np.float32)
    sal_soft = np.clip((sal_filled - 0.15) / 0.50, 0.0, 1.0)

    sal_img = Image.fromarray((sal_soft * 255.0).astype(np.uint8), mode="L")
    u2_up = (
        np.asarray(
            sal_img.resize((orig_w, orig_h), Image.Resampling.BILINEAR),
            dtype=np.float32,
        )
        / 255.0
    )
    u2_area = float(np.mean(u2_up >= 0.5))
    if u2_area < 0.01:
        return None

    mask = u2_up
    rgb_full = np.asarray(img_rgb, dtype=np.float32)
    h, w = rgb_full.shape[:2]
    dist_full, bp50, bp75 = _fit_border_surface(rgb_full, bg_hint=(u2_up < 0.2))
    # shortcut: blown-out zero-contrast edges, wrinkled white sheets, and piecewise non-quadratic seamless bends stay unmerged.
    if bp50 <= 4.0 and bp75 <= 8.0:
        thresh = float(np.clip(bp50 * 2.5 + 6.0, 6.0, 20.0))
        studio_fg = ~_studio_bg_mask(dist_full, thresh)
        if float(np.mean(studio_fg)) < 0.85:
            u2_bin = u2_up >= 0.5
            raw_added = studio_fg & ~u2_bin
            r = max(2, int(round(max(h, w) / 300)))
            opened = _fast_open(raw_added, r)
            u2_dilated = _box_filter_bool(u2_bin, 2, mode="dilate")
            accepted = np.zeros((h, w), dtype=bool)
            near_bg_thresh = max(thresh * 1.5, 10.0)
            for comp in _connected_components(opened):
                if not np.any(comp & u2_dilated):
                    continue
                c_area = float(np.mean(comp))
                c_dists = dist_full[comp]
                c_med_d = float(np.median(c_dists))
                c_near_bg = float(np.mean(c_dists <= near_bg_thresh))
                if (c_area <= max(u2_area * 0.35, 0.08) and c_med_d <= 18.0) or (
                    c_near_bg >= 0.5 and c_med_d <= 14.0 and c_area <= 0.55
                ):
                    accepted |= comp
            if np.any(accepted):
                allowed_corner = raw_added & (dist_full <= max(thresh * 1.5, 8.0))
                recovered = _propagate_seed(accepted, allowed_corner, max_passes=25)
                recovered |= accepted
                recovered |= _box_filter_bool(recovered, 2, mode="dilate") & raw_added
                mask = np.maximum(u2_up, recovered.astype(np.float32))

    area = float(np.mean(mask >= 0.5))
    quality = float(np.clip(0.5 + min(area, 0.4), 0.5, 0.88))
    return SegmentationResult(
        mask=mask,
        allowed_slots=None,
        category_hint=None,
        mask_quality=round(quality, 4),
        seg_source="u2netp_onnx",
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
    """Segment garment via SegFormer -> U2-Net-P -> deterministic fixture fallback."""
    if load_session is not None:
        segformer = load_session("segformer_b2_clothes.onnx")
        if segformer is not None:
            res = _run_segformer(img, segformer)
            if res is not None:
                return res

        u2net = load_session("u2netp.onnx")
        if u2net is not None:
            res = _run_u2netp(img, u2net)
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

    alpha_img = Image.fromarray((m * 255.0).astype(np.uint8), mode="L")
    # 3x3 morphological closing + 1.5px feather
    alpha_img = alpha_img.filter(ImageFilter.MaxFilter(3)).filter(
        ImageFilter.MinFilter(3)
    )
    alpha_img = alpha_img.filter(ImageFilter.GaussianBlur(1.5))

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

    cutout_webp = encode_webp(padded, 1024)
    thumb_webp = encode_webp(padded, 256)
    return cutout_webp, thumb_webp, padded
