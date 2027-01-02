import base64
from io import BytesIO
from pathlib import Path

import httpx
import pytest
from PIL import Image

from app.config import Settings
from app.main import create_app
from tests.conftest import TEST_SECRET_KEY, register_user


def _make_png(color: tuple[int, int, int], size: tuple[int, int] = (128, 128)) -> bytes:
    img = Image.new("RGB", size, color)
    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_app(
    db_url: str,
    tmp_path: Path,
    *,
    image_gen_base_url: str = "",
    image_gen_api_key: str = "",
    image_gen_model: str = "gpt-image-1",
    image_gen_transport: httpx.AsyncBaseTransport | None = None,
):
    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        secret_key=TEST_SECRET_KEY,
        database_url=db_url,
        storage_backend="local",
        storage_dir=str(tmp_path / "blobs"),
        models_dir=str(tmp_path / "models"),
        vision_backend="fixture",
        cookie_secure=False,
        api_key="",
        image_gen_base_url=image_gen_base_url,
        image_gen_api_key=image_gen_api_key,
        image_gen_model=image_gen_model,
    )
    return create_app(settings=settings, image_gen_transport=image_gen_transport)


@pytest.mark.anyio
async def test_image_gen_settings_crud_and_status_flags(db_url: str, tmp_path: Path) -> None:
    app = _make_app(db_url, tmp_path)
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://testserver"
        ) as client:
            auth_a = await register_user(client, "imggen-a@example.com")
            headers_a = {"Authorization": f"Bearer {auth_a['access_token']}"}
            auth_b = await register_user(client, "imggen-b@example.com")
            headers_b = {"Authorization": f"Bearer {auth_b['access_token']}"}

            assert (await client.get("/api/v1/settings/image-gen", headers=headers_a)).status_code == 404
            st0 = await client.get("/api/v1/settings/llm-status", headers=headers_a)
            assert st0.status_code == 200
            assert st0.json()["image_gen_configured"] is False

            # Initial setup requires api_key
            missing_key = await client.put(
                "/api/v1/settings/image-gen",
                headers=headers_a,
                json={
                    "is_enabled": True,
                    "base_url": "https://images.example/v1",
                    "model_name": "gpt-image-1",
                },
            )
            assert missing_key.status_code == 422

            # Save config (never echoes raw api_key)
            saved = await client.put(
                "/api/v1/settings/image-gen",
                headers=headers_a,
                json={
                    "is_enabled": True,
                    "base_url": "https://images.example/v1",
                    "model_name": "gpt-image-1",
                    "api_key": "sk-img-secret-123",
                },
            )
            assert saved.status_code == 200, saved.text
            assert saved.json() == {
                "is_enabled": True,
                "base_url": "https://images.example/v1",
                "model_name": "gpt-image-1",
                "has_api_key": True,
            }
            assert "sk-img-secret-123" not in saved.text

            # Isolation: user B still 404 and unconfigured
            assert (await client.get("/api/v1/settings/image-gen", headers=headers_b)).status_code == 404
            assert (
                await client.get("/api/v1/settings/llm-status", headers=headers_b)
            ).json()["image_gen_configured"] is False

            # User A status now shows configured
            assert (
                await client.get("/api/v1/settings/llm-status", headers=headers_a)
            ).json()["image_gen_configured"] is True

            # Update without api_key keeps existing key; disabling flips status off
            updated = await client.put(
                "/api/v1/settings/image-gen",
                headers=headers_a,
                json={
                    "is_enabled": False,
                    "base_url": "http://localhost:8000/v1",
                    "model_name": "custom-flatlay",
                },
            )
            assert updated.status_code == 200
            assert updated.json()["base_url"] == "http://localhost:8000/v1"
            assert (
                await client.get("/api/v1/settings/llm-status", headers=headers_a)
            ).json()["image_gen_configured"] is False

            # Disabling global AI features hides flattening even when enabled
            await client.put(
                "/api/v1/settings/image-gen",
                headers=headers_a,
                json={
                    "is_enabled": True,
                    "base_url": "https://images.example/v1",
                    "model_name": "gpt-image-1",
                },
            )
            await client.patch(
                "/api/v1/auth/me",
                headers=headers_a,
                json={"ai_features_enabled": False},
            )
            assert (
                await client.get("/api/v1/settings/llm-status", headers=headers_a)
            ).json()["image_gen_configured"] is False

            # Delete clears config
            deleted = await client.delete("/api/v1/settings/image-gen", headers=headers_a)
            assert deleted.status_code == 204
            assert (await client.get("/api/v1/settings/image-gen", headers=headers_a)).status_code == 404
    finally:
        await app.state.engine.dispose()


@pytest.mark.anyio
async def test_scan_flatten_restore_and_commit_preserves_crop_and_flag(
    db_url: str, tmp_path: Path
) -> None:
    captured: list[dict] = []
    flat_png = _make_png((20, 120, 220))

    def handler(request: httpx.Request) -> httpx.Response:
        body = request.content.decode("latin1")
        captured.append(
            {
                "url": str(request.url),
                "auth": request.headers.get("authorization"),
                "body": body,
            }
        )
        return httpx.Response(
            200,
            json={"data": [{"b64_json": base64.b64encode(flat_png).decode("ascii")}]},
        )

    app = _make_app(
        db_url,
        tmp_path,
        image_gen_base_url="https://server-img.example/v1",
        image_gen_api_key="sk-server-img",
        image_gen_transport=httpx.MockTransport(handler),
    )
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://testserver"
        ) as client:
            auth = await register_user(client, "scan-flat@example.com")
            headers = {"Authorization": f"Bearer {auth['access_token']}"}

            # Server .env default marks image_gen_configured=True
            st = await client.get("/api/v1/settings/llm-status", headers=headers)
            assert st.json()["image_gen_configured"] is True

            # Upload scan
            orig_png = _make_png((200, 40, 40))
            scan_resp = await client.post(
                "/api/v1/scans",
                headers=headers,
                files={"file": ("shirt.png", orig_png, "image/png")},
                data={"mode": "closet_draft", "source_type": "upload"},
            )
            assert scan_resp.status_code == 201, scan_resp.text
            scan = scan_resp.json()
            assert scan["image_flattened"] is False
            orig_attrs = scan["extracted_attributes_json"]

            # Crop first
            crop_box = {"x": 0.1, "y": 0.1, "w": 0.8, "h": 0.8}
            cropped = await client.patch(
                f"/api/v1/scans/{scan['id']}/crop",
                headers=headers,
                json={"crop_box": crop_box},
            )
            assert cropped.status_code == 200
            orig_blob_before = await app.state.storage.get(scan["original_image_key"])
            cutout_before = await app.state.storage.get(scan["cutout_image_key"])

            # Flatten scan
            flattened = await client.post(
                f"/api/v1/scans/{scan['id']}/flatten", headers=headers
            )
            assert flattened.status_code == 200, flattened.text
            flat_data = flattened.json()
            assert flat_data["image_flattened"] is True
            assert flat_data["extracted_attributes_json"] == cropped.json()["extracted_attributes_json"]
            assert await app.state.storage.get(scan["original_image_key"]) == orig_blob_before
            assert await app.state.storage.get(scan["cutout_image_key"]) != cutout_before

            # Verify OpenAI /images/edits contract
            assert len(captured) == 1
            assert captured[0]["url"] == "https://server-img.example/v1/images/edits"
            assert captured[0]["auth"] == "Bearer sk-server-img"
            assert 'name="model"' in captured[0]["body"]
            assert 'name="prompt"' in captured[0]["body"]
            assert "response_format" not in captured[0]["body"]

            # Restore original resets flag
            restored = await client.post(
                f"/api/v1/scans/{scan['id']}/restore-original", headers=headers
            )
            assert restored.status_code == 200
            assert restored.json()["image_flattened"] is False

            # Flatten again then commit to closet -> garment inherits image_flattened & crop_box
            assert (
                await client.post(f"/api/v1/scans/{scan['id']}/flatten", headers=headers)
            ).status_code == 200
            committed = await client.post(
                f"/api/v1/scans/{scan['id']}/commit",
                headers=headers,
                json={
                    "name": "Red Tee",
                    "slot": "base_top",
                    "category": "t_shirt",
                    "colors": [{"hex": "#c82828", "ratio": 1.0}],
                    "pattern": "solid",
                    "formality": 2,
                    "warmth_weight": 2,
                    "weather_traits": [],
                },
            )
            assert committed.status_code == 201, committed.text
            garment = committed.json()
            assert garment["image_flattened"] is True
            assert orig_attrs is not None
    finally:
        await app.state.engine.dispose()


@pytest.mark.anyio
async def test_garment_flatten_url_response_restore_and_error_cases(
    db_url: str, tmp_path: Path
) -> None:
    flat_png = _make_png((30, 180, 90))
    mode = {"behavior": "url"}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/generated/flat.png":
            return httpx.Response(200, content=flat_png, headers={"Content-Type": "image/png"})
        if mode["behavior"] == "unauthorized":
            return httpx.Response(401, json={"error": "bad key"})
        if mode["behavior"] == "bad_b64":
            return httpx.Response(200, json={"data": [{"b64_json": "!!!not-base64!!!"}]})
        return httpx.Response(
            200,
            json={"data": [{"url": "https://cdn.example/generated/flat.png"}]},
        )

    app = _make_app(
        db_url,
        tmp_path,
        image_gen_transport=httpx.MockTransport(handler),
    )
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://testserver"
        ) as client:
            auth = await register_user(client, "garment-flat@example.com")
            headers = {"Authorization": f"Bearer {auth['access_token']}"}

            # Create garment via scan + commit
            scan_resp = await client.post(
                "/api/v1/scans",
                headers=headers,
                files={"file": ("jacket.png", _make_png((90, 90, 90)), "image/png")},
                data={"mode": "closet_draft", "source_type": "upload"},
            )
            scan_id = scan_resp.json()["id"]
            commit_resp = await client.post(
                f"/api/v1/scans/{scan_id}/commit",
                headers=headers,
                json={
                    "name": "Charcoal Jacket",
                    "slot": "outerwear",
                    "category": "bomber",
                    "colors": [{"hex": "#5a5a5a", "ratio": 1.0}],
                    "pattern": "solid",
                    "formality": 3,
                    "warmth_weight": 4,
                    "weather_traits": [],
                },
            )
            garment = commit_resp.json()
            gid = garment["id"]

            # Unconfigured -> 400
            unconf = await client.post(f"/api/v1/garments/{gid}/flatten", headers=headers)
            assert unconf.status_code == 400

            # Configure per-user endpoint
            await client.put(
                "/api/v1/settings/image-gen",
                headers=headers,
                json={
                    "is_enabled": True,
                    "base_url": "https://user-img.example/v1",
                    "model_name": "gpt-image-1",
                    "api_key": "sk-user-img",
                },
            )

            # Flatten via URL response
            flattened = await client.post(f"/api/v1/garments/{gid}/flatten", headers=headers)
            assert flattened.status_code == 200, flattened.text
            f_body = flattened.json()
            assert f_body["image_flattened"] is True
            assert f_body["name"] == "Charcoal Jacket"

            # Restore original
            restored = await client.post(
                f"/api/v1/garments/{gid}/restore-original", headers=headers
            )
            assert restored.status_code == 200
            assert restored.json()["image_flattened"] is False

            # Upstream 401 -> 502
            mode["behavior"] = "unauthorized"
            err401 = await client.post(f"/api/v1/garments/{gid}/flatten", headers=headers)
            assert err401.status_code == 502

            # Upstream invalid base64 -> 502
            mode["behavior"] = "bad_b64"
            err_b64 = await client.post(f"/api/v1/garments/{gid}/flatten", headers=headers)
            assert err_b64.status_code == 502
    finally:
        await app.state.engine.dispose()


def test_flatten_prompt_includes_color_anchor_and_recalibration_preserves_trims() -> None:
    import numpy as np

    from app.image_gen import build_flatten_prompt
    from app.vision.color_oklch import (
        extract_palette,
        hex_to_oklch_color,
        recalibrate_cutout_colors,
    )

    charcoal = hex_to_oklch_color("#575554", 1.0)
    prompt = build_flatten_prompt(category="sweatpants", colors=[charcoal])
    assert "medium-dark gray (#575554)" in prompt
    assert "STRICT COLOR ACCURACY" in prompt

    # Synthetic washed-out light grey garment cutout with black trim + white logo
    arr = np.zeros((100, 100, 4), dtype=np.uint8)
    arr[10:90, 10:90] = (156, 156, 156, 255)  # washed-out #9c9c9c body
    arr[15:85, 12:18] = (0, 0, 0, 255)  # pure black side stripe
    arr[14:20, 45:55] = (255, 255, 255, 255)  # pure white logo
    cutout = Image.fromarray(arr, mode="RGBA")

    calibrated = recalibrate_cutout_colors(cutout, [charcoal])
    cal_palette = extract_palette(calibrated)
    assert abs(cal_palette[0]["l"] - charcoal["l"]) < 0.03

    cal_arr = np.asarray(calibrated)
    # Pure black trim stays black and pure white logo stays white
    assert tuple(cal_arr[50, 15, :3]) == (0, 0, 0)
    assert tuple(cal_arr[17, 50, :3]) == (255, 255, 255)

    # Guard: unrelated chromatic hue mismatch (e.g. blue target vs bright red body) is skipped
    red_arr = np.zeros((64, 64, 4), dtype=np.uint8)
    red_arr[8:56, 8:56] = (210, 40, 40, 255)
    red_cutout = Image.fromarray(red_arr, mode="RGBA")
    blue_target = hex_to_oklch_color("#2050c0", 1.0)
    skipped = recalibrate_cutout_colors(red_cutout, [blue_target])
    assert skipped is red_cutout
