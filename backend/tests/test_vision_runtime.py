from __future__ import annotations

import socket
import sys
import types
from io import BytesIO
from pathlib import Path

import httpx
import numpy as np
import pytest
from PIL import Image, ImageDraw

from app.vision import IngestError, VisionRuntime
from app.vision import color_oklch


def _make_garment_jpeg(
    size: tuple[int, int] = (320, 240),
    bg: tuple[int, int, int] = (255, 255, 255),
    fg: tuple[int, int, int] = (31, 46, 70),
    *,
    exif_orientation: int | None = None,
    include_gps: bool = False,
) -> bytes:
    img = Image.new("RGB", size, bg)
    draw = ImageDraw.Draw(img)
    w, h = size
    draw.rectangle((w // 4, h // 5, w * 3 // 4, h * 4 // 5), fill=fg)
    buf = BytesIO()
    if exif_orientation is not None or include_gps:
        exif = Image.Exif()
        if exif_orientation is not None:
            exif[0x0112] = exif_orientation
        if include_gps:
            exif[0x8825] = {1: "N", 2: (37, 46, 29), 3: "W", 4: (122, 25, 9)}
        img.save(buf, format="JPEG", quality=92, exif=exif.tobytes())
    else:
        img.save(buf, format="JPEG", quality=92)
    return buf.getvalue()


def _fake_resolver(mapping: dict[str, list[str]]):
    def _resolve(host: str, port: int, type: int = socket.SOCK_STREAM):
        ips = mapping.get(host, [host])
        return [
            (socket.AF_INET6 if ":" in ip else socket.AF_INET, type, 0, "", (ip, port))
            for ip in ips
        ]

    return _resolve


@pytest.mark.anyio
async def test_analyze_upload_strips_exif_transposes_and_returns_artifacts() -> None:
    runtime = VisionRuntime(vision_backend="fixture")
    raw = _make_garment_jpeg((160, 80), exif_orientation=6, include_gps=True)
    crop = {"x": 0.1, "y": 0.1, "w": 0.8, "h": 0.8}

    result = await runtime.analyze_upload(raw, crop_box=crop)

    with Image.open(BytesIO(result.original_webp)) as orig:
        assert orig.size == (80, 160)
        assert dict(orig.getexif()) == {}
        assert "exif" not in orig.info

    with Image.open(BytesIO(result.cutout_webp)) as cutout:
        assert cutout.mode == "RGBA"
        assert max(cutout.size) <= 1024

    with Image.open(BytesIO(result.thumb_webp)) as thumb:
        assert max(thumb.size) <= 256

    assert result.embedding.shape == (512,)
    assert result.embedding.dtype == np.float32
    assert np.isclose(float(np.linalg.norm(result.embedding)), 1.0, atol=1e-5)
    assert result.extracted_attributes["crop_box"] == crop
    assert result.extracted_attributes["colors"]
    assert 0.0 <= result.scan_confidence <= 1.0
    assert result.candidate_image_urls == []


@pytest.mark.anyio
async def test_analyze_upload_raises_typed_ingest_errors() -> None:
    runtime = VisionRuntime(vision_backend="fixture")

    with pytest.raises(IngestError) as bad_magic:
        await runtime.analyze_upload(b"not-an-image")
    assert bad_magic.value.code == "UNSUPPORTED_MEDIA_TYPE"

    with pytest.raises(IngestError) as bad_crop:
        await runtime.analyze_upload(
            _make_garment_jpeg(), crop_box={"x": 1.0, "y": 0.0, "w": 0.5, "h": 0.5}
        )
    assert bad_crop.value.code == "INVALID_CROP_BOX"


@pytest.mark.anyio
async def test_analyze_url_direct_html_and_ssrf_block() -> None:
    img_bytes = _make_garment_jpeg((120, 120))
    html = (
        b'<html><head><meta property="og:image" content="https://cdn.example/item.jpg" />'
        b'<meta name="twitter:image" content="https://cdn.example/alt.jpg" /></head></html>'
    )
    resolver = _fake_resolver(
        {
            "cdn.example": ["93.184.216.34"],
            "shop.example": ["93.184.216.35"],
            "private.local": ["169.254.169.254"],
        }
    )

    def handler(request: httpx.Request) -> httpx.Response:
        if request.headers["host"] == "shop.example":
            return httpx.Response(200, headers={"content-type": "text/html"}, content=html)
        return httpx.Response(200, headers={"content-type": "image/jpeg"}, content=img_bytes)

    runtime = VisionRuntime(
        vision_backend="fixture",
        url_transport=httpx.MockTransport(handler),
        url_resolver=resolver,
    )

    direct = await runtime.analyze_url("https://cdn.example/item.jpg")
    assert direct.candidate_image_urls == ["https://cdn.example/item.jpg"]
    assert direct.extracted_attributes["candidate_image_urls"] == [
        "https://cdn.example/item.jpg"
    ]

    page = await runtime.analyze_url("https://shop.example/product")
    assert page.candidate_image_urls == [
        "https://cdn.example/item.jpg",
        "https://cdn.example/alt.jpg",
    ]

    with pytest.raises(IngestError) as blocked:
        await runtime.analyze_url("https://private.local/meta")
    assert blocked.value.code == "URL_NOT_ALLOWED"


@pytest.mark.anyio
async def test_recrop_original_updates_cutout_and_crop_box() -> None:
    runtime = VisionRuntime(vision_backend="fixture")
    initial = await runtime.analyze_upload(_make_garment_jpeg((200, 200)))
    crop = {"x": 0.25, "y": 0.2, "w": 0.5, "h": 0.6}

    recropped = await runtime.recrop_original(initial.original_webp, crop_box=crop)

    assert recropped.extracted_attributes["crop_box"] == crop
    assert recropped.cutout_webp != initial.cutout_webp


def test_encode_text_context_cached_and_isolated_per_runtime() -> None:
    r1 = VisionRuntime(vision_backend="fixture")
    r2 = VisionRuntime(vision_backend="fixture")

    v1 = r1.encode_text_context("minimalist")
    v2 = r1.encode_text_context("minimalist")
    v3 = r1.encode_text_context("bold")
    v_other = r2.encode_text_context("minimalist")

    assert v1.shape == (512,)
    assert v1.dtype == np.float32
    assert v1.flags.writeable is False
    assert np.isclose(float(np.linalg.norm(v1)), 1.0, atol=1e-5)
    assert v1 is v2
    assert not np.allclose(v1, v3)
    assert v1 is not v_other
    assert np.allclose(v1, v_other)


@pytest.mark.anyio
async def test_single_pass_interior_mask_erosion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = 0
    orig = color_oklch._compute_interior_mask

    def spy(arr: np.ndarray) -> np.ndarray:
        nonlocal calls
        calls += 1
        return orig(arr)

    monkeypatch.setattr(color_oklch, "_compute_interior_mask", spy)

    runtime = VisionRuntime(vision_backend="fixture")
    await runtime.analyze_upload(_make_garment_jpeg((160, 160)))
    assert calls == 1


def test_onnx_session_cache_lifecycle_and_backend_guards(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model_file = tmp_path / "segformer_b2_clothes.onnx"
    model_file.write_bytes(b"fake-onnx")

    created: list[tuple[str, int]] = []

    class FakeSessionOptions:
        def __init__(self) -> None:
            self.intra_op_num_threads = 0

    class FakeInferenceSession:
        def __init__(self, path: str, sess_options=None, providers=None) -> None:
            created.append((path, sess_options.intra_op_num_threads))

    fake_ort = types.SimpleNamespace(
        SessionOptions=FakeSessionOptions,
        InferenceSession=FakeInferenceSession,
    )
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)

    # fixture backend never instantiates ONNX sessions even when files exist
    fixture_rt = VisionRuntime(models_dir=str(tmp_path), vision_backend="fixture")
    assert fixture_rt._load_onnx_session("segformer_b2_clothes.onnx") is None
    assert created == []

    # auto caches per filename and applies vision_threads
    rt1 = VisionRuntime(
        models_dir=str(tmp_path), vision_backend="auto", vision_threads=3
    )
    s1 = rt1._load_onnx_session("segformer_b2_clothes.onnx")
    s2 = rt1._load_onnx_session("segformer_b2_clothes.onnx")
    assert s1 is not None
    assert s1 is s2
    assert created == [(str(model_file), 3)]

    # separate VisionRuntime instances maintain separate caches
    rt2 = VisionRuntime(
        models_dir=str(tmp_path), vision_backend="auto", vision_threads=3
    )
    s3 = rt2._load_onnx_session("segformer_b2_clothes.onnx")
    assert s3 is not None
    assert s3 is not s1
    assert len(created) == 2

    # missing files fall back to None for both auto and onnx
    assert rt1._load_onnx_session("missing.onnx") is None
    onnx_rt = VisionRuntime(models_dir=str(tmp_path / "empty"), vision_backend="onnx")
    assert onnx_rt._load_onnx_session("segformer_b2_clothes.onnx") is None
