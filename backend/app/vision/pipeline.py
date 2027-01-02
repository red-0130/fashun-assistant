from __future__ import annotations

import asyncio
import os
import socket
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from io import BytesIO
from typing import TYPE_CHECKING, Any

import httpx
import numpy as np
from PIL import Image

from app.vision.color_oklch import extract_palette_and_pattern, recalibrate_cutout_colors
from app.vision.fashion_clip import (
    classify_garment,
    encode_text_embedding,
    load_prompt_banks,
)
from app.vision.ingest import apply_crop_box, fetch_image_from_url, sanitize_image
from app.vision.segmentation import build_cutouts, encode_webp, segment_garment

if TYPE_CHECKING:
    from app.config import Settings


@dataclass
class ScanDraftResult:
    cutout_webp: bytes
    thumb_webp: bytes
    embedding: np.ndarray
    extracted_attributes: dict[str, Any]
    scan_confidence: float


@dataclass
class ScanIngestResult:
    original_webp: bytes
    cutout_webp: bytes
    thumb_webp: bytes
    embedding: np.ndarray
    extracted_attributes: dict[str, Any]
    scan_confidence: float
    candidate_image_urls: list[str] = field(default_factory=list)


def _decode_image_bytes(raw: bytes) -> Image.Image:
    with Image.open(BytesIO(raw)) as img:
        img.load()
        return img.copy()


class VisionRuntime:
    """Owns vision config, single ONNX/text cache lifecycle, and scan ingestion."""

    def __init__(
        self,
        *,
        models_dir: str = "./data/models",
        vision_backend: str = "auto",
        vision_threads: int = 2,
        url_transport: httpx.AsyncBaseTransport | None = None,
        url_resolver: Callable[..., Any] = socket.getaddrinfo,
    ) -> None:
        self.models_dir = models_dir
        self.vision_backend = vision_backend
        self.vision_threads = max(1, int(vision_threads))
        self._url_transport = url_transport
        self._url_resolver = url_resolver
        self._lock = threading.Lock()
        self._onnx_sessions: dict[str, Any] = {}
        self._prompt_banks: dict[str, np.ndarray] | None = None
        self._tokenizer: Any | None = None
        self._text_embs: dict[str, np.ndarray] = {}

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        *,
        url_transport: httpx.AsyncBaseTransport | None = None,
        url_resolver: Callable[..., Any] = socket.getaddrinfo,
    ) -> VisionRuntime:
        return cls(
            models_dir=settings.models_dir,
            vision_backend=settings.vision_backend,
            vision_threads=settings.vision_threads,
            url_transport=url_transport,
            url_resolver=url_resolver,
        )

    def _load_onnx_session(self, filename: str) -> Any | None:
        if self.vision_backend == "fixture":
            return None
        path = os.path.join(self.models_dir, filename)
        if not os.path.isfile(path):
            return None

        with self._lock:
            cached = self._onnx_sessions.get(filename)
            if cached is not None:
                return cached

            import onnxruntime as ort

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = self.vision_threads
            opts.enable_cpu_mem_arena = False
            session = ort.InferenceSession(
                path, sess_options=opts, providers=["CPUExecutionProvider"]
            )
            self._onnx_sessions[filename] = session
            return session

    def _load_clip_artifacts(self) -> tuple[Any, dict[str, np.ndarray]] | None:
        if self.vision_backend == "fixture":
            return None
        vision_path = os.path.join(self.models_dir, "fashionclip_vision.onnx")
        banks_path = os.path.join(self.models_dir, "prompt_banks.npz")
        if not (os.path.isfile(vision_path) and os.path.isfile(banks_path)):
            return None

        session = self._load_onnx_session("fashionclip_vision.onnx")
        if session is None:
            return None
        with self._lock:
            if self._prompt_banks is None:
                self._prompt_banks = load_prompt_banks(banks_path)
            banks = self._prompt_banks
        return session, banks

    def _load_text_artifacts(self) -> tuple[Any, Any] | None:
        if self.vision_backend == "fixture":
            return None
        text_path = os.path.join(self.models_dir, "fashionclip_text.onnx")
        tok_path = os.path.join(self.models_dir, "tokenizer.json")
        if not (os.path.isfile(text_path) and os.path.isfile(tok_path)):
            return None

        session = self._load_onnx_session("fashionclip_text.onnx")
        if session is None:
            return None
        with self._lock:
            if self._tokenizer is None:
                from tokenizers import Padding, Tokenizer, Truncation

                tokenizer = Tokenizer.from_file(tok_path)
                tokenizer.truncation = Truncation(max_length=77)
                tokenizer.padding = Padding(length=77, pad_id=0)
                self._tokenizer = tokenizer.compile()
            tokenizer = self._tokenizer
        return session, tokenizer

    def _run_draft_sync(
        self,
        original_img: Image.Image,
        crop_box: dict[str, float] | None,
        *,
        target_colors: Sequence[Mapping[str, Any]] | None = None,
    ) -> ScanDraftResult:
        cropped = apply_crop_box(original_img, crop_box)
        load_session = (
            None if self.vision_backend == "fixture" else self._load_onnx_session
        )
        seg = segment_garment(cropped, load_session=load_session)
        cutout_webp, thumb_webp, rgba = build_cutouts(cropped, seg.mask)
        if target_colors:
            calibrated = recalibrate_cutout_colors(rgba, target_colors)
            if calibrated is not rgba:
                rgba = calibrated
                cutout_webp = encode_webp(rgba, 1024)
                thumb_webp = encode_webp(rgba, 256)
        palette, pattern_hint, pattern_boost = extract_palette_and_pattern(rgba)

        clip_artifacts = self._load_clip_artifacts()
        clip_session, prompt_banks = (
            clip_artifacts if clip_artifacts is not None else (None, None)
        )
        embedding, attrs, p_top1 = classify_garment(
            rgba,
            cutout_webp,
            allowed_slots=seg.allowed_slots,
            category_hint=seg.category_hint,
            pattern_hint=pattern_hint,
            pattern_boost=pattern_boost,
            clip_session=clip_session,
            prompt_banks=prompt_banks,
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

    def _ingest_and_analyze_sync(
        self,
        raw_bytes: bytes,
        crop_box: dict[str, float] | None,
        candidate_urls: list[str] | None = None,
    ) -> ScanIngestResult:
        original_img, original_webp = sanitize_image(raw_bytes)
        draft = self._run_draft_sync(original_img, crop_box)
        attrs = dict(draft.extracted_attributes)
        candidates = list(candidate_urls) if candidate_urls else []
        if candidates:
            attrs["candidate_image_urls"] = candidates
        return ScanIngestResult(
            original_webp=original_webp,
            cutout_webp=draft.cutout_webp,
            thumb_webp=draft.thumb_webp,
            embedding=draft.embedding,
            extracted_attributes=attrs,
            scan_confidence=draft.scan_confidence,
            candidate_image_urls=candidates,
        )

    def _recrop_sync(
        self,
        original_webp: bytes,
        crop_box: dict[str, float] | None,
    ) -> ScanDraftResult:
        original_img = _decode_image_bytes(original_webp)
        return self._run_draft_sync(original_img, crop_box)

    async def analyze_upload(
        self,
        raw_bytes: bytes,
        crop_box: dict[str, float] | None = None,
    ) -> ScanIngestResult:
        return await asyncio.to_thread(
            self._ingest_and_analyze_sync, raw_bytes, crop_box
        )

    async def analyze_url(
        self,
        source_url: str,
        crop_box: dict[str, float] | None = None,
    ) -> ScanIngestResult:
        raw_bytes, candidates = await fetch_image_from_url(
            source_url,
            transport=self._url_transport,
            resolver=self._url_resolver,
        )
        return await asyncio.to_thread(
            self._ingest_and_analyze_sync, raw_bytes, crop_box, candidates
        )

    async def recrop_original(
        self,
        original_webp: bytes,
        crop_box: dict[str, float] | None,
    ) -> ScanDraftResult:
        return await asyncio.to_thread(self._recrop_sync, original_webp, crop_box)

    def _segment_flattened_sync(
        self,
        raw_bytes: bytes,
        target_colors: Sequence[Mapping[str, Any]] | None = None,
    ) -> ScanDraftResult:
        img, _ = sanitize_image(raw_bytes)
        return self._run_draft_sync(img, None, target_colors=target_colors)

    async def segment_flattened(
        self,
        raw_bytes: bytes,
        *,
        target_colors: Sequence[Mapping[str, Any]] | None = None,
    ) -> ScanDraftResult:
        return await asyncio.to_thread(self._segment_flattened_sync, raw_bytes, target_colors)

    def encode_text_context(self, text: str) -> np.ndarray:
        """Return cached read-only L2-normalized 512-d float32 text embedding."""
        with self._lock:
            cached = self._text_embs.get(text)
            if cached is not None:
                return cached

        # Load artifacts outside self._lock to avoid deadlocking on _load_onnx_session.
        artifacts = self._load_text_artifacts()
        text_session, tokenizer = artifacts if artifacts is not None else (None, None)
        vec = encode_text_embedding(
            text, text_session=text_session, tokenizer=tokenizer
        )
        vec.setflags(write=False)

        with self._lock:
            return self._text_embs.setdefault(text, vec)
