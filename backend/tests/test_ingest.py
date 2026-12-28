from io import BytesIO

import pytest
from PIL import Image

from app.vision.ingest import (
    MAX_UPLOAD_BYTES,
    IngestError,
    apply_crop_box,
    sanitize_image,
    sniff_mime,
)


def _make_jpeg_with_gps_and_orientation(width: int = 80, height: int = 40) -> bytes:
    img = Image.new("RGB", (width, height), (20, 120, 200))
    exif = Image.Exif()
    exif[0x0112] = 6  # Orientation: rotate 90 CW -> transposed size (height, width)
    exif[0x8825] = {  # GPSInfo IFD
        1: "N",
        2: (37, 46, 29),
        3: "W",
        4: (122, 25, 9),
    }
    exif[0x010E] = "secret camera description"
    buf = BytesIO()
    img.save(buf, format="JPEG", exif=exif.tobytes(), comment=b"secret-comment")
    return buf.getvalue()


def test_sniff_mime_accepts_supported_magic():
    jpeg = BytesIO()
    Image.new("RGB", (4, 4), (1, 2, 3)).save(jpeg, format="JPEG")
    assert sniff_mime(jpeg.getvalue()) == "image/jpeg"

    png = BytesIO()
    Image.new("RGBA", (4, 4), (1, 2, 3, 255)).save(png, format="PNG")
    assert sniff_mime(png.getvalue()) == "image/png"

    webp = BytesIO()
    Image.new("RGB", (4, 4), (1, 2, 3)).save(webp, format="WEBP")
    assert sniff_mime(webp.getvalue()) == "image/webp"

    assert sniff_mime(b"\x00\x00\x00\x1cftypavif" + b"\x00" * 16) == "image/avif"
    assert sniff_mime(b"\x00\x00\x00\x1cftypavis" + b"\x00" * 16) == "image/avif"


def test_sniff_mime_rejects_bad_magic():
    with pytest.raises(IngestError) as exc_info:
        sniff_mime(b"MZ\x90\x00not an image")
    assert exc_info.value.code == "UNSUPPORTED_MEDIA_TYPE"


def test_sanitize_image_strips_gps_exif_and_transposes_orientation():
    raw = _make_jpeg_with_gps_and_orientation(80, 40)
    clean_img, webp_bytes = sanitize_image(raw)

    assert clean_img.size == (40, 80)
    assert clean_img.mode == "RGB"
    assert clean_img.info == {}
    assert dict(clean_img.getexif()) == {}

    reopened = Image.open(BytesIO(webp_bytes))
    assert reopened.size == (40, 80)
    assert dict(reopened.getexif()) == {}
    assert "exif" not in reopened.info
    assert "xmp" not in reopened.info


def test_sanitize_image_preserves_alpha_and_strips_info():
    buf = BytesIO()
    Image.new("RGBA", (20, 20), (10, 20, 30, 128)).save(buf, format="PNG")
    clean_img, webp_bytes = sanitize_image(buf.getvalue())
    assert clean_img.mode == "RGBA"
    assert clean_img.info == {}
    assert Image.open(BytesIO(webp_bytes)).mode == "RGBA"


def test_sanitize_image_rejects_oversize_bytes():
    oversize = b"\xff\xd8\xff" + b"\x00" * (MAX_UPLOAD_BYTES + 1)
    with pytest.raises(IngestError) as exc_info:
        sanitize_image(oversize)
    assert exc_info.value.code == "FILE_TOO_LARGE"


def test_sanitize_image_rejects_pixel_bomb():
    buf = BytesIO()
    # 6001 x 6001 = 36,012,001 > 36,000,000 pixels
    old_max = Image.MAX_IMAGE_PIXELS
    Image.MAX_IMAGE_PIXELS = None
    try:
        Image.new("1", (6001, 6001), 0).save(buf, format="PNG")
    finally:
        Image.MAX_IMAGE_PIXELS = old_max

    with pytest.raises(IngestError) as exc_info:
        sanitize_image(buf.getvalue())
    assert exc_info.value.code == "IMAGE_TOO_LARGE"


def test_apply_crop_box_expands_with_clamped_margin():
    img = Image.new("RGB", (100, 100), (255, 255, 255))
    assert apply_crop_box(img, None) is img

    cropped = apply_crop_box(img, {"x": 0.2, "y": 0.2, "w": 0.4, "h": 0.4})
    # 5% of 0.4 = 0.02 margin on each side -> [0.18, 0.62] -> 44x44
    assert cropped.size == (44, 44)

    clamped = apply_crop_box(img, {"x": 0.0, "y": 0.0, "w": 0.5, "h": 0.5})
    assert clamped.size == (52, 52)


def test_apply_crop_box_rejects_invalid_values():
    img = Image.new("RGB", (100, 100), (255, 255, 255))
    with pytest.raises(IngestError):
        apply_crop_box(img, {"x": 0.5, "y": 0.5, "w": 0.01, "h": 0.5})
    with pytest.raises(IngestError):
        apply_crop_box(img, {"x": 1.0, "y": 0.0, "w": 0.5, "h": 0.5})
