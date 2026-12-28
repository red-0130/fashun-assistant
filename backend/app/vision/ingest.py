import json
import math
import socket
import warnings
from collections.abc import Callable
from html.parser import HTMLParser
from io import BytesIO
from typing import Any
from urllib.parse import urljoin

import httpx
from PIL import Image, ImageOps, UnidentifiedImageError

from app.core.security import SSRFError, resolve_pinned_url_target

Image.MAX_IMAGE_PIXELS = 36_000_000
MAX_UPLOAD_BYTES = 15 * 1024 * 1024
MAX_URL_BYTES = 10 * 1024 * 1024
_MAX_REDIRECTS = 3
_MAX_CANDIDATES = 6
_REDIRECT_STATUSES = {301, 302, 303, 307, 308}
_BLOCKED_MARKERS = (b"cf-mitigated", b"captcha", b"challenge-platform")


class IngestError(ValueError):
    """Typed ingestion failure mapped to HTTP 422."""

    def __init__(self, code: str, detail: str) -> None:
        self.code = code
        self.detail = detail
        super().__init__(detail)


def sniff_mime(data: bytes) -> str:
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    if len(data) >= 12 and data[4:8] == b"ftyp" and data[8:12] in (b"avif", b"avis"):
        return "image/avif"
    raise IngestError("UNSUPPORTED_MEDIA_TYPE", "Only JPEG, PNG, WebP, and AVIF images are supported")


def sanitize_image(raw: bytes) -> tuple[Image.Image, bytes]:
    if len(raw) > MAX_UPLOAD_BYTES:
        raise IngestError("FILE_TOO_LARGE", f"Image exceeds {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit")
    sniff_mime(raw)

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(BytesIO(raw)) as opened:
                transposed = ImageOps.exif_transpose(opened)
                has_alpha = transposed.mode in ("RGBA", "LA") or (
                    transposed.mode == "P" and "transparency" in transposed.info
                )
                mode = "RGBA" if has_alpha else "RGB"
                converted = transposed.convert(mode)
                clean = Image.frombytes(mode, converted.size, converted.tobytes())
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise IngestError("IMAGE_TOO_LARGE", "Image exceeds maximum pixel limit") from exc
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise IngestError("INVALID_IMAGE", "Could not decode image") from exc

    clean.thumbnail((1600, 1600), Image.Resampling.LANCZOS)
    buf = BytesIO()
    clean.save(buf, format="WEBP", quality=86)
    return clean, buf.getvalue()


def apply_crop_box(img: Image.Image, crop_box: dict[str, float] | None) -> Image.Image:
    if crop_box is None:
        return img
    try:
        x = float(crop_box["x"])
        y = float(crop_box["y"])
        w = float(crop_box["w"])
        h = float(crop_box["h"])
    except (KeyError, TypeError, ValueError) as exc:
        raise IngestError("INVALID_CROP_BOX", "crop_box must contain numeric x, y, w, h") from exc

    if not all(math.isfinite(v) for v in (x, y, w, h)):
        raise IngestError("INVALID_CROP_BOX", "crop_box values must be finite")
    if not (0.0 <= x < 1.0 and 0.0 <= y < 1.0 and 0.05 <= w <= 1.0 and 0.05 <= h <= 1.0):
        raise IngestError("INVALID_CROP_BOX", "crop_box requires x,y in [0,1) and w,h in [0.05,1]")

    iw, ih = img.size
    margin_x = w * 0.05
    margin_y = h * 0.05
    left = max(0, int(round((x - margin_x) * iw)))
    top = max(0, int(round((y - margin_y) * ih)))
    right = min(iw, int(round((x + w + margin_x) * iw)))
    bottom = min(ih, int(round((y + h + margin_y) * ih)))
    if right <= left or bottom <= top:
        raise IngestError("INVALID_CROP_BOX", "crop_box produces an empty region")
    return img.crop((left, top, right, bottom))


def _extract_json_ld_images(node: Any) -> list[str]:
    found: list[str] = []
    if isinstance(node, list):
        for item in node:
            found.extend(_extract_json_ld_images(item))
        return found
    if not isinstance(node, dict):
        return found

    node_type = node.get("@type")
    is_product = node_type == "Product" or (isinstance(node_type, list) and "Product" in node_type)
    if is_product and "image" in node:
        img = node["image"]
        items = img if isinstance(img, list) else [img]
        for entry in items:
            if isinstance(entry, str) and entry.strip():
                found.append(entry.strip())
            elif isinstance(entry, dict) and isinstance(entry.get("url"), str) and entry["url"].strip():
                found.append(entry["url"].strip())

    if "@graph" in node:
        found.extend(_extract_json_ld_images(node["@graph"]))
    return found


class _ProductImageParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.json_ld_urls: list[str] = []
        self.og_urls: list[str] = []
        self.twitter_urls: list[str] = []
        self._in_json_ld = False
        self._script_chunks: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag_l = tag.lower()
        attr_map = {k.lower(): (v or "") for k, v in attrs}
        if tag_l == "script" and attr_map.get("type", "").split(";", 1)[0].strip().lower() == "application/ld+json":
            self._in_json_ld = True
            self._script_chunks = []
        elif tag_l == "meta":
            content = attr_map.get("content", "").strip()
            if not content:
                return
            prop = attr_map.get("property", "").strip().lower()
            name = attr_map.get("name", "").strip().lower()
            if prop == "og:image":
                self.og_urls.append(content)
            elif name == "twitter:image":
                self.twitter_urls.append(content)

    def handle_data(self, data: str) -> None:
        if self._in_json_ld:
            self._script_chunks.append(data)

    def handle_endtag(self, tag: str) -> None:
        if self._in_json_ld and tag.lower() == "script":
            self._in_json_ld = False
            raw = "".join(self._script_chunks).strip()
            self._script_chunks = []
            if not raw:
                return
            try:
                parsed = json.loads(raw)
            except json.JSONDecodeError:
                return
            self.json_ld_urls.extend(_extract_json_ld_images(parsed))


def _extract_candidate_urls(html_bytes: bytes, base_url: str) -> list[str]:
    parser = _ProductImageParser()
    parser.feed(html_bytes.decode("utf-8", errors="replace"))
    ordered = parser.json_ld_urls + parser.og_urls + parser.twitter_urls
    deduped: list[str] = []
    seen: set[str] = set()
    for candidate in ordered:
        resolved = urljoin(base_url, candidate)
        if resolved not in seen:
            seen.add(resolved)
            deduped.append(resolved)
        if len(deduped) >= _MAX_CANDIDATES:
            break
    return deduped


async def _read_limited(resp: httpx.Response, limit: int = MAX_URL_BYTES) -> bytes:
    chunks: list[bytes] = []
    total = 0
    async for chunk in resp.aiter_bytes():
        total += len(chunk)
        if total > limit:
            raise IngestError("FILE_TOO_LARGE", f"Remote resource exceeds {limit // (1024 * 1024)} MB limit")
        chunks.append(chunk)
    return b"".join(chunks)


async def _fetch_pinned(
    client: httpx.AsyncClient,
    raw_url: str,
    *,
    allow_html: bool,
    resolver: Callable[..., Any],
) -> tuple[bytes, list[str]]:
    current_url = raw_url
    for hop in range(_MAX_REDIRECTS + 1):
        try:
            logical_url, ip, host_hdr = await resolve_pinned_url_target(current_url, resolver=resolver)
        except SSRFError as exc:
            raise IngestError("URL_NOT_ALLOWED", str(exc)) from exc

        pinned_host = f"[{ip}]" if ":" in ip else ip
        pinned_url = logical_url.copy_with(host=pinned_host)
        headers = {
            "Host": host_hdr,
            "Accept": "image/*,text/html;q=0.8" if allow_html else "image/*",
        }
        extensions = {"sni_hostname": logical_url.host}

        async with client.stream("GET", pinned_url, headers=headers, extensions=extensions) as resp:
            if resp.status_code in _REDIRECT_STATUSES:
                if hop >= _MAX_REDIRECTS:
                    raise IngestError("URL_FETCH_BLOCKED", "Too many redirects")
                location = resp.headers.get("location")
                if not location:
                    raise IngestError("URL_FETCH_BLOCKED", "Redirect response missing Location header")
                current_url = urljoin(str(logical_url), location)
                continue

            ctype = resp.headers.get("content-type", "").split(";", 1)[0].strip().lower()
            if resp.status_code in (403, 429) or resp.headers.get("cf-mitigated"):
                raise IngestError("URL_FETCH_BLOCKED", f"Upstream blocked request (HTTP {resp.status_code})")
            if resp.status_code >= 400:
                raise IngestError("URL_FETCH_BLOCKED", f"Upstream returned HTTP {resp.status_code}")

            body = await _read_limited(resp, MAX_URL_BYTES)
            if ctype.startswith("image/"):
                return body, [raw_url]

            lowered = body.lower()
            if any(marker in lowered for marker in _BLOCKED_MARKERS):
                raise IngestError("URL_FETCH_BLOCKED", "Upstream returned a bot challenge page")

            if allow_html and ctype in ("text/html", "application/xhtml+xml"):
                candidates = _extract_candidate_urls(body, str(logical_url))
                if not candidates:
                    raise IngestError("URL_FETCH_BLOCKED", "No product image found on page")
                img_bytes, _ = await _fetch_pinned(
                    client, candidates[0], allow_html=False, resolver=resolver
                )
                return img_bytes, candidates

            raise IngestError("URL_FETCH_BLOCKED", f"Unsupported remote content type: {ctype or 'unknown'}")

    raise IngestError("URL_FETCH_BLOCKED", "Too many redirects")


async def fetch_image_from_url(
    raw_url: str,
    *,
    transport: httpx.AsyncBaseTransport | None = None,
    resolver: Callable[..., Any] = socket.getaddrinfo,
) -> tuple[bytes, list[str]]:
    async with httpx.AsyncClient(
        follow_redirects=False,
        trust_env=False,
        timeout=5.0,
        transport=transport,
    ) as client:
        return await _fetch_pinned(client, raw_url, allow_html=True, resolver=resolver)
