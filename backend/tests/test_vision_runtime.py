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


class _FakeOnnxSession:
    def __init__(self, output: np.ndarray) -> None:
        self._output = output

    def get_inputs(self):
        return [types.SimpleNamespace(name="input")]

    def run(self, _outputs, _feeds):
        return [self._output]


def test_fixture_bg_preserves_interior_white_and_outer_rimmed_white_cap() -> None:
    from app.vision.segmentation import segment_garment

    img = Image.new("RGB", (240, 200), (250, 250, 250))
    draw = ImageDraw.Draw(img)
    # Red garment body
    draw.rectangle((40, 60, 140, 140), fill=(150, 30, 40))
    # Interior white patch inside red garment
    draw.rectangle((70, 85, 110, 115), fill=(252, 252, 252))
    # Outer white cap attached on the right with a 2px shading rim
    draw.rectangle((140, 70, 200, 130), fill=(241, 241, 241))
    draw.rectangle((140, 72, 198, 128), fill=(248, 248, 248))

    res = segment_garment(img, load_session=None)
    assert res.seg_source == "fixture_bg"
    assert float(res.mask[100, 90]) >= 0.9  # interior white patch
    assert float(res.mask[100, 170]) >= 0.9  # outer rimmed white cap
    assert float(res.mask[10, 10]) == 0.0  # background border
    assert float(res.mask[100, 225]) == 0.0  # background outside cap


def test_u2netp_recovers_white_outer_cap_and_rejects_shadow_and_framed_room() -> None:
    from app.vision.segmentation import segment_garment

    img = Image.new("RGB", (320, 240), (250, 250, 250))
    draw = ImageDraw.Draw(img)
    # Red shoe body (u2netp detects this)
    draw.rectangle((60, 90, 160, 160), fill=(145, 32, 42))
    # White outer cap attached on right with thin shading rim (u2netp drops this)
    draw.rectangle((160, 100, 220, 160), fill=(241, 241, 241))
    draw.rectangle((160, 102, 218, 158), fill=(248, 248, 248))
    # Separate soft gray drop shadow below body (should be rejected)
    draw.rectangle((70, 175, 200, 195), fill=(236, 236, 236))

    sal = np.zeros((1, 1, 320, 320), dtype=np.float32)
    y0, y1 = int(90 / 240 * 320), int(160 / 240 * 320)
    x0, x1 = int(60 / 320 * 320), int(160 / 320 * 320)
    sal[0, 0, y0:y1, x0:x1] = 1.0
    u2_session = _FakeOnnxSession(sal)

    res = segment_garment(
        img,
        load_session=lambda name: u2_session if name == "u2netp.onnx" else None,
    )
    assert res.seg_source == "u2netp_onnx"
    assert float(res.mask[130, 190]) >= 0.9  # white outer cap recovered
    assert float(res.mask[185, 130]) < 0.5  # soft gray drop shadow rejected
    assert float(res.mask[10, 10]) == 0.0

    # White-bordered light-gray room touching body should be rejected
    room = Image.new("RGB", (320, 240), (250, 250, 250))
    rdraw = ImageDraw.Draw(room)
    rdraw.rectangle((20, 20, 300, 220), fill=(232, 232, 232))
    rdraw.rectangle((100, 80, 220, 170), fill=(140, 35, 45))
    sal_room = np.zeros((1, 1, 320, 320), dtype=np.float32)
    sal_room[
        0,
        0,
        int(80 / 240 * 320) : int(170 / 240 * 320),
        int(100 / 320 * 320) : int(220 / 320 * 320),
    ] = 1.0
    res_room = segment_garment(
        room,
        load_session=lambda name: _FakeOnnxSession(sal_room)
        if name == "u2netp.onnx"
        else None,
    )
    assert float(res_room.mask[40, 60]) < 0.5


def test_u2netp_radial_vignette_recovers_cap_without_bg_leak() -> None:
    from app.vision.segmentation import segment_garment

    w, h = 320, 240
    ys = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
    xs = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
    bg_val = np.clip(252.0 - 10.0 * (xs * xs + ys * ys), 232.0, 252.0)
    arr = np.repeat(bg_val[:, :, None], 3, axis=2).astype(np.uint8)
    img = Image.fromarray(arr, mode="RGB")
    draw = ImageDraw.Draw(img)
    # Red garment body
    draw.rectangle((60, 85, 160, 155), fill=(145, 32, 42))
    # Outer white cap with 2px shading rim relative to center brightness (~251)
    draw.rectangle((160, 95, 220, 155), fill=(240, 240, 240))
    draw.rectangle((160, 97, 218, 153), fill=(249, 249, 249))

    sal = np.zeros((1, 1, 320, 320), dtype=np.float32)
    sal[
        0,
        0,
        int(85 / h * 320) : int(155 / h * 320),
        int(60 / w * 320) : int(160 / w * 320),
    ] = 1.0
    u2_session = _FakeOnnxSession(sal)

    res = segment_garment(
        img,
        load_session=lambda name: u2_session if name == "u2netp.onnx" else None,
    )
    assert res.seg_source == "u2netp_onnx"
    assert float(res.mask[125, 190]) >= 0.9  # cap recovered
    assert float(res.mask[15, 15]) == 0.0  # dark vignetted corner stays bg
    assert float(res.mask[220, 300]) == 0.0


def test_capped_hole_fill_heals_small_logo_but_keeps_large_handle_opening() -> None:
    from app.vision.segmentation import _fill_small_holes

    # Small interior hole (10x10 = 100px inside ~9900px fg -> ~1%)
    small_fg = np.zeros((140, 140), dtype=bool)
    small_fg[20:120, 20:120] = True
    small_fg[65:75, 65:75] = False
    small_filled = _fill_small_holes(small_fg, max_hole_ratio=0.10)
    assert bool(small_filled[70, 70]) is True

    # Large enclosed opening (40x40 = 1600px inside 8400px fg -> ~19%)
    large_fg = np.zeros((140, 140), dtype=bool)
    large_fg[20:120, 20:120] = True
    large_fg[50:90, 50:90] = False
    large_filled = _fill_small_holes(large_fg, max_hole_ratio=0.10)
    assert bool(large_filled[70, 70]) is False


def test_segformer_skipped_without_human_pixels_and_runs_with_human_pixels() -> None:
    from app.vision.segmentation import segment_garment

    img = Image.new("RGB", (200, 200), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.rectangle((40, 40, 160, 160), fill=(40, 60, 120))

    # Standalone product: class 4 (upper-clothes) only, zero human pixels
    logits_no_human = np.full((1, 18, 128, 128), -5.0, dtype=np.float32)
    logits_no_human[0, 0] = 5.0
    logits_no_human[0, 4, 24:104, 24:104] = 8.0
    seg_no_human = _FakeOnnxSession(logits_no_human)

    sal = np.zeros((1, 1, 320, 320), dtype=np.float32)
    sal[0, 0, 64:256, 64:256] = 1.0
    u2_session = _FakeOnnxSession(sal)

    res_product = segment_garment(
        img,
        load_session=lambda name: seg_no_human
        if name == "segformer_b2_clothes.onnx"
        else u2_session,
    )
    assert res_product.seg_source == "u2netp_onnx"
    assert res_product.allowed_slots is None

    # Human-worn: includes face (class 11) >= 1% and a small interior hole in top (class 4)
    logits_human = np.full((1, 18, 128, 128), -5.0, dtype=np.float32)
    logits_human[0, 0] = 5.0
    logits_human[0, 11, 8:26, 52:76] = 8.0  # ~2.6% face pixels
    logits_human[0, 4, 28:104, 28:100] = 8.0
    logits_human[0, 4, 60:68, 60:68] = -5.0  # small enclosed hole
    logits_human[0, 0, 60:68, 60:68] = 8.0
    seg_human = _FakeOnnxSession(logits_human)

    res_human = segment_garment(
        img,
        load_session=lambda name: seg_human
        if name == "segformer_b2_clothes.onnx"
        else u2_session,
    )
    assert res_human.seg_source == "segformer_onnx"
    assert res_human.allowed_slots is not None
    assert float(res_human.mask[100, 100]) >= 0.9  # small hole filled


def test_fixture_bg_narrow_channel_and_uniform_frame_fallback() -> None:
    from app.vision.segmentation import segment_garment

    # >512px image with a narrow 5px background channel entering from the top
    img = Image.new("RGB", (600, 600), (250, 250, 250))
    draw = ImageDraw.Draw(img)
    draw.rectangle((150, 120, 450, 480), fill=(30, 50, 90))
    # Carve a 5px-wide background channel from top edge into interior cavity
    draw.rectangle((298, 0, 302, 320), fill=(250, 250, 250))
    draw.rectangle((270, 260, 330, 320), fill=(250, 250, 250))

    res_channel = segment_garment(img, load_session=None)
    assert res_channel.seg_source == "fixture_bg"
    assert float(res_channel.mask[290, 300]) == 0.0  # cavity connected via narrow channel
    assert float(res_channel.mask[200, 200]) == 1.0  # garment preserved

    # Solid-white uniform frame keeps center-70% fallback
    blank = Image.new("RGB", (200, 200), (255, 255, 255))
    res_blank = segment_garment(blank, load_session=None)
    assert res_blank.seg_source == "fixture_bg"
    assert float(res_blank.mask[100, 100]) == 1.0
    assert float(res_blank.mask[10, 10]) == 0.0
