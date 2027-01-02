from __future__ import annotations

import asyncio
import base64
import binascii
from io import BytesIO

import httpx
from PIL import Image
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import Settings
from app.core.security import decrypt_secret
from app.db.models import User, UserImageGenConfig
from app.vision.ingest import MAX_UPLOAD_BYTES, apply_crop_box


class ImageGenError(RuntimeError):
    """Typed image-generation failure mapped to an HTTP error response."""

    def __init__(self, status_code: int, detail: str) -> None:
        self.status_code = status_code
        self.detail = detail
        super().__init__(detail)


def build_flatten_prompt(category: str | None = None, name: str | None = None) -> str:
    label = (name or "").strip() or (category or "").replace("_", " ").strip()
    subject = f"the {label}" if label else "the garment"
    return (
        f"Remake {subject} from this photo as a clean, completely flattened, unwrinkled, "
        "symmetrical full-view front flat-lay product photograph centered on a plain solid "
        "white background. Preserve the exact colors, fabric texture, pattern, prints, logos, "
        "stitching, and hardware. Remove any person, mannequin, hanger, hands, background, "
        "and props, showing only the complete flattened garment."
    )


def prepare_cropped_png(original_webp: bytes, crop_box: dict[str, float] | None) -> bytes:
    with Image.open(BytesIO(original_webp)) as opened:
        opened.load()
        img = opened.copy()
    cropped = apply_crop_box(img, crop_box)
    if cropped.mode not in ("RGB", "RGBA"):
        cropped = cropped.convert("RGBA")
    buf = BytesIO()
    cropped.save(buf, format="PNG")
    return buf.getvalue()


class ImageGenService:
    """External OpenAI-compatible /images/edits client for garment flattening."""

    def __init__(
        self,
        settings: Settings,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._settings = settings
        self._transport = transport

    async def is_configured(self, session: AsyncSession, user: User) -> bool:
        if not user.ai_features_enabled:
            return False
        cfg = await session.get(UserImageGenConfig, user.id)
        if cfg is not None and cfg.is_enabled:
            return bool(cfg.base_url.strip() and cfg.api_key_encrypted)
        return bool(
            self._settings.image_gen_base_url.strip()
            and self._settings.image_gen_api_key.strip()
        )

    async def _resolve_credential(
        self, session: AsyncSession, user: User
    ) -> tuple[str, str, str] | None:
        if not user.ai_features_enabled:
            return None

        cfg = await session.get(UserImageGenConfig, user.id)
        if cfg is not None and cfg.is_enabled:
            try:
                api_key = decrypt_secret(
                    cfg.api_key_encrypted,
                    self._settings.secret_key,
                    user.id,
                )
            except ValueError as exc:
                raise ImageGenError(
                    502,
                    "Stored image generation API key could not be decrypted; re-save it in Settings",
                ) from exc
            base_url = cfg.base_url.strip()
            if not base_url or not api_key.strip():
                return None
            model = cfg.model_name.strip() or self._settings.image_gen_model.strip() or "gpt-image-1"
            return base_url, api_key.strip(), model

        server_url = self._settings.image_gen_base_url.strip()
        server_key = self._settings.image_gen_api_key.strip()
        if not server_url or not server_key:
            return None
        model = self._settings.image_gen_model.strip() or "gpt-image-1"
        return server_url, server_key, model

    async def flatten_garment(
        self,
        session: AsyncSession,
        user: User,
        original_webp: bytes,
        *,
        crop_box: dict[str, float] | None = None,
        category: str | None = None,
        name: str | None = None,
    ) -> bytes:
        cred = await self._resolve_credential(session, user)
        if cred is None:
            raise ImageGenError(
                400, "Garment flattening is not configured or AI features are disabled"
            )
        base_url, api_key, model = cred

        png_bytes = await asyncio.to_thread(prepare_cropped_png, original_webp, crop_box)
        url = f"{base_url.rstrip('/')}/images/edits"
        prompt = build_flatten_prompt(category=category, name=name)

        try:
            async with httpx.AsyncClient(
                timeout=self._settings.image_gen_timeout_sec,
                transport=self._transport,
            ) as client:
                resp = await client.post(
                    url,
                    headers={"Authorization": f"Bearer {api_key}"},
                    files={"image": ("garment.png", png_bytes, "image/png")},
                    data={"model": model, "prompt": prompt},
                )
                if resp.status_code in (401, 403):
                    raise ImageGenError(502, "Image generation endpoint rejected the API key")
                if resp.status_code == 429:
                    raise ImageGenError(502, "Image generation endpoint rate-limited the request")
                if resp.status_code < 200 or resp.status_code >= 300:
                    raise ImageGenError(
                        502,
                        f"Image generation endpoint failed with HTTP {resp.status_code}",
                    )

                try:
                    payload = resp.json()
                    items = payload.get("data") if isinstance(payload, dict) else None
                    first = items[0] if isinstance(items, list) and items else None
                except ValueError as exc:
                    raise ImageGenError(
                        502, "Image generation endpoint returned invalid JSON"
                    ) from exc

                if not isinstance(first, dict):
                    raise ImageGenError(502, "Image generation endpoint returned no image data")

                b64_val = first.get("b64_json")
                if isinstance(b64_val, str) and b64_val.strip():
                    try:
                        raw = base64.b64decode(b64_val, validate=True)
                    except (binascii.Error, ValueError) as exc:
                        raise ImageGenError(
                            502, "Image generation endpoint returned invalid base64 image data"
                        ) from exc
                    if not raw or len(raw) > MAX_UPLOAD_BYTES:
                        raise ImageGenError(
                            502, "Generated image is empty or exceeds maximum allowed size"
                        )
                    return raw

                image_url = first.get("url")
                if isinstance(image_url, str) and image_url.strip():
                    clean_url = image_url.strip()
                    if not (clean_url.startswith("http://") or clean_url.startswith("https://")):
                        raise ImageGenError(
                            502, "Image generation endpoint returned an unsupported image URL"
                        )
                    return await self._download_bounded(client, clean_url)

                raise ImageGenError(502, "Image generation endpoint returned no image data")
        except ImageGenError:
            raise
        except httpx.TimeoutException as exc:
            raise ImageGenError(502, "Image generation endpoint timed out") from exc
        except httpx.HTTPError as exc:
            raise ImageGenError(502, "Could not reach image generation endpoint") from exc

    async def _download_bounded(self, client: httpx.AsyncClient, url: str) -> bytes:
        chunks = bytearray()
        async with client.stream("GET", url, follow_redirects=True) as resp:
            if resp.status_code < 200 or resp.status_code >= 300:
                raise ImageGenError(
                    502, f"Failed to download generated image (HTTP {resp.status_code})"
                )
            async for chunk in resp.aiter_bytes():
                chunks.extend(chunk)
                if len(chunks) > MAX_UPLOAD_BYTES:
                    raise ImageGenError(502, "Generated image exceeds maximum allowed size")
        if not chunks:
            raise ImageGenError(502, "Downloaded generated image was empty")
        return bytes(chunks)
