from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
import os
import threading
from typing import Any

import numpy as np
from PIL import Image, ImageFilter

_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# SegFormer-B2-Clothes 18 classes: discard background & human body parts
_DISCARD_CLASSES = {0, 2, 11, 12, 13, 14, 15}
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

_CACHE_LOCK = threading.Lock()
_SEG_CACHE: dict[tuple[str, int, str], Any] = {}


@dataclass
class SegmentationResult:
    mask: np.ndarray  # float32 (H, W) in [0, 1]
    allowed_slots: set[str] | None
    category_hint: str | None
    mask_quality: float
    seg_source: str


def _load_session(models_dir: str, vision_threads: int, filename: str) -> Any | None:
    path = os.path.join(models_dir, filename)
    if not os.path.isfile(path):
        return None

    key = (os.path.abspath(models_dir), int(vision_threads), filename)
    with _CACHE_LOCK:
        cached = _SEG_CACHE.get(key)
        if cached is not None:
            return cached

        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = max(1, int(vision_threads))
        session = ort.InferenceSession(
            path, sess_options=opts, providers=["CPUExecutionProvider"]
        )
        _SEG_CACHE[key] = session
        return session


def _center_weight(mask_bool: np.ndarray) -> float:
    h, w = mask_bool.shape
    ys, xs = np.nonzero(mask_bool)
    if ys.size == 0:
        return 0.0
    cy = float(np.mean(ys)) / max(h - 1, 1)
    cx = float(np.mean(xs)) / max(w - 1, 1)
    dist = float(np.hypot(cx - 0.5, cy - 0.5))
    return max(0.25, 1.0 - dist)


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

    cls_bool = (pred == best_cls).astype(np.float32)
    mask_small = np.clip(cls_bool * cls_prob, 0.0, 1.0)
    mask_img = Image.fromarray((mask_small * 255.0).astype(np.uint8), mode="L")
    mask_up = mask_img.resize((orig_w, orig_h), Image.Resampling.BILINEAR)
    mask = np.asarray(mask_up, dtype=np.float32) / 255.0
    mask = np.where(mask >= 0.35, 1.0, 0.0).astype(np.float32)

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
    rgb = img.convert("RGB").resize((320, 320), Image.Resampling.BILINEAR)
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

    sal_img = Image.fromarray((np.clip(sal, 0.0, 1.0) * 255.0).astype(np.uint8), mode="L")
    sal_up = np.asarray(
        sal_img.resize((orig_w, orig_h), Image.Resampling.BILINEAR), dtype=np.float32
    ) / 255.0
    mask = (sal_up >= 0.5).astype(np.float32)
    area = float(np.mean(mask))
    if area < 0.01:
        return None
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
    b = max(1, min(4, h // 4, w // 4))
    border = np.concatenate(
        [
            rgb[:b, :, :].reshape(-1, 3),
            rgb[-b:, :, :].reshape(-1, 3),
            rgb[:, :b, :].reshape(-1, 3),
            rgb[:, -b:, :].reshape(-1, 3),
        ],
        axis=0,
    )
    bg = np.median(border, axis=0)
    dist = np.linalg.norm(rgb - bg[None, None, :], axis=2)
    mask = (dist > 24.0).astype(np.float32)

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
    models_dir: str,
    vision_backend: str,
    vision_threads: int,
) -> SegmentationResult:
    """Segment garment via SegFormer -> U2-Net-P -> deterministic fixture fallback."""
    if vision_backend != "fixture":
        segformer = _load_session(models_dir, vision_threads, "segformer_b2_clothes.onnx")
        if segformer is not None:
            res = _run_segformer(img, segformer)
            if res is not None:
                return res

        u2net = _load_session(models_dir, vision_threads, "u2netp.onnx")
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
