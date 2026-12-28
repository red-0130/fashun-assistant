from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any

import numpy as np
from PIL import Image

from app.vision.color_oklch import estimate_pattern_signal, extract_palette
from app.vision.fashion_clip import classify_garment
from app.vision.ingest import apply_crop_box
from app.vision.segmentation import build_cutouts, segment_garment


@dataclass
class ScanDraftResult:
    cutout_webp: bytes
    thumb_webp: bytes
    embedding: np.ndarray
    extracted_attributes: dict[str, Any]
    scan_confidence: float


def _run_sync(
    original_img: Image.Image,
    crop_box: dict[str, float] | None,
    *,
    models_dir: str,
    vision_backend: str,
    vision_threads: int,
) -> ScanDraftResult:
    cropped = apply_crop_box(original_img, crop_box)
    seg = segment_garment(
        cropped,
        models_dir=models_dir,
        vision_backend=vision_backend,
        vision_threads=vision_threads,
    )
    cutout_webp, thumb_webp, rgba = build_cutouts(cropped, seg.mask)
    palette = extract_palette(rgba)
    pattern_hint, pattern_boost = estimate_pattern_signal(rgba, palette)
    embedding, attrs, p_top1 = classify_garment(
        rgba,
        cutout_webp,
        allowed_slots=seg.allowed_slots,
        category_hint=seg.category_hint,
        pattern_hint=pattern_hint,
        pattern_boost=pattern_boost,
        models_dir=models_dir,
        vision_backend=vision_backend,
        vision_threads=vision_threads,
    )

    attrs["colors"] = palette
    attrs["seg_source"] = seg.seg_source
    attrs["mask_quality"] = seg.mask_quality
    attrs["p_top1"] = round(float(p_top1), 4)
    if crop_box is not None:
        attrs["crop_box"] = crop_box

    scan_confidence = round(0.65 * float(p_top1) + 0.35 * float(seg.mask_quality), 4)
    return ScanDraftResult(
        cutout_webp=cutout_webp,
        thumb_webp=thumb_webp,
        embedding=embedding,
        extracted_attributes=attrs,
        scan_confidence=scan_confidence,
    )


async def run_scan_pipeline(
    original_img: Image.Image,
    crop_box: dict[str, float] | None,
    *,
    models_dir: str,
    vision_backend: str,
    vision_threads: int,
) -> ScanDraftResult:
    """Run deterministic/local-ONNX garment scan pipeline off the event loop."""
    return await asyncio.to_thread(
        _run_sync,
        original_img,
        crop_box,
        models_dir=models_dir,
        vision_backend=vision_backend,
        vision_threads=vision_threads,
    )
