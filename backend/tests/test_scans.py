import uuid
from datetime import datetime, timedelta, timezone
from io import BytesIO

import httpx
import pytest
from fastapi import FastAPI
from PIL import Image, ImageDraw
from sqlalchemy import update

from app.db.models import StagedScan
from tests.conftest import register_user

pytestmark = pytest.mark.anyio


def _make_garment_jpeg(
    size: tuple[int, int] = (400, 400),
    bg: tuple[int, int, int] = (255, 255, 255),
    fg: tuple[int, int, int] = (31, 46, 70),
    box: tuple[int, int, int, int] = (100, 80, 300, 320),
) -> bytes:
    img = Image.new("RGB", size, bg)
    draw = ImageDraw.Draw(img)
    draw.rectangle(box, fill=fg)
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=92)
    return buf.getvalue()


def _csrf(client: httpx.AsyncClient) -> dict[str, str]:
    return {"X-CSRF-Token": client.cookies["csrf_token"]}


async def test_scan_crop_refine_commit_and_closet_flow(
    client: httpx.AsyncClient,
) -> None:
    await register_user(client, "alice@example.com")
    csrf = _csrf(client)

    jpeg_bytes = _make_garment_jpeg()
    upload_resp = await client.post(
        "/api/v1/scans",
        files={"file": ("sweater.jpg", jpeg_bytes, "image/jpeg")},
        data={"mode": "closet_draft", "source_type": "upload"},
        headers=csrf,
    )
    assert upload_resp.status_code == 201, upload_resp.text
    scan = upload_resp.json()
    scan_id = scan["id"]
    assert scan["ai_status"] == "disabled"
    assert scan["mode"] == "closet_draft"
    assert scan["source_type"] == "upload"
    assert scan["llm_refined"] is False

    # GET scan works while active
    get_scan_resp = await client.get(f"/api/v1/scans/{scan_id}")
    assert get_scan_resp.status_code == 200
    assert get_scan_resp.json()["id"] == scan_id

    # Cutout blob: RGBA WebP <=1024, corner alpha==0, center alpha>240, ETag + 304
    cutout_key = scan["cutout_image_key"]
    blob_resp = await client.get(f"/api/v1/blobs/{cutout_key}")
    assert blob_resp.status_code == 200
    assert blob_resp.headers["content-type"] == "image/webp"
    assert blob_resp.headers["cache-control"] == "private, no-cache"
    etag1 = blob_resp.headers["etag"]
    assert etag1

    with Image.open(BytesIO(blob_resp.content)) as cutout:
        assert cutout.mode == "RGBA"
        w, h = cutout.size
        assert max(w, h) <= 1024
        assert cutout.getpixel((0, 0))[3] == 0
        assert cutout.getpixel((w // 2, h // 2))[3] > 240

    thumb_resp = await client.get(f"/api/v1/blobs/{scan['thumb_image_key']}")
    assert thumb_resp.status_code == 200
    with Image.open(BytesIO(thumb_resp.content)) as thumb:
        assert max(thumb.size) <= 256

    not_mod_resp = await client.get(
        f"/api/v1/blobs/{cutout_key}",
        headers={"If-None-Match": etag1},
    )
    assert not_mod_resp.status_code == 304
    assert not_mod_resp.headers["etag"] == etag1

    # Re-crop updates cutout and produces new ETag
    crop_resp = await client.patch(
        f"/api/v1/scans/{scan_id}/crop",
        json={"crop_box": {"x": 0.25, "y": 0.2, "w": 0.5, "h": 0.6}},
        headers=csrf,
    )
    assert crop_resp.status_code == 200, crop_resp.text
    assert crop_resp.json()["crop_box_json"] == {"x": 0.25, "y": 0.2, "w": 0.5, "h": 0.6}

    blob_after_crop = await client.get(f"/api/v1/blobs/{cutout_key}")
    assert blob_after_crop.status_code == 200
    assert blob_after_crop.headers["etag"] != etag1

    # Stubbed refine-ai returns ai_status="disabled"
    refine_resp = await client.post(f"/api/v1/scans/{scan_id}/refine-ai", headers=csrf)
    assert refine_resp.status_code == 200
    assert refine_resp.json()["ai_status"] == "disabled"

    # Mismatched slot/category returns 422 on commit
    bad_commit = await client.post(
        f"/api/v1/scans/{scan_id}/commit",
        json={
            "name": "Bad Combo",
            "slot": "footwear",
            "category": "blazer",
            "colors": [{"hex": "#1f2e46", "ratio": 1.0}],
            "pattern": "solid",
            "formality": 3,
            "warmth_weight": 3,
        },
        headers=csrf,
    )
    assert bad_commit.status_code == 422

    # Valid commit creates Garment and deletes StagedScan
    commit_resp = await client.post(
        f"/api/v1/scans/{scan_id}/commit",
        json={
            "name": "Navy Wool Sweater",
            "brand": "Northloom",
            "slot": "mid_layer",
            "category": "crewneck_sweater",
            "colors": [
                {"hex": "#1f2e46", "ratio": 0.6},
                {"hex": "#f7f3e3", "ratio": 0.2},
            ],
            "pattern": "striped",
            "formality": 3,
            "warmth_weight": 4,
            "weather_traits": ["breathable"],
            "purchase_price_cents": 12000,
        },
        headers=csrf,
    )
    assert commit_resp.status_code == 201, commit_resp.text
    garment = commit_resp.json()
    gid = garment["id"]
    assert garment["name"] == "Navy Wool Sweater"
    assert garment["brand"] == "Northloom"
    assert garment["seasons_json"] == ["autumn", "winter"]
    assert garment["purchase_price_cents"] == 12000
    assert garment["currency"] == "CAD"
    assert abs(sum(c["ratio"] for c in garment["colors_json"]) - 1.0) < 1e-4
    assert garment["colors_json"][0]["hex"] == "#1f2e46"
    assert garment["primary_is_neutral"] is True

    # StagedScan deleted in same transaction
    assert (await client.get(f"/api/v1/scans/{scan_id}")).status_code == 404

    # Search & season filter
    hit = await client.get("/api/v1/garments", params={"q": "northloom", "season": "winter"})
    assert hit.status_code == 200
    assert [g["id"] for g in hit.json()] == [gid]

    miss = await client.get("/api/v1/garments", params={"q": "northloom", "season": "summer"})
    assert miss.status_code == 200
    assert miss.json() == []

    # PATCH garment updates palette + tags
    bad_patch = await client.patch(
        f"/api/v1/garments/{gid}",
        json={"slot": "footwear", "category": "blazer"},
        headers=csrf,
    )
    assert bad_patch.status_code == 422

    patch_resp = await client.patch(
        f"/api/v1/garments/{gid}",
        json={
            "slot": "outerwear",
            "category": "blazer",
            "colors": [{"hex": "#ff0000", "ratio": 1.0}],
            "pattern": "plaid_check",
            "formality": 4,
            "warmth_weight": 3,
            "weather_traits": ["windproof"],
            "seasons": ["spring", "autumn"],
            "purchase_price_cents": 19900,
        },
        headers=csrf,
    )
    assert patch_resp.status_code == 200, patch_resp.text
    updated = patch_resp.json()
    assert updated["slot"] == "outerwear"
    assert updated["category"] == "blazer"
    assert updated["pattern"] == "plaid_check"
    assert updated["formality"] == 4
    assert updated["warmth_weight"] == 3
    assert updated["weather_traits_json"] == ["windproof"]
    assert updated["seasons_json"] == ["spring", "autumn"]
    assert updated["purchase_price_cents"] == 19900
    assert updated["colors_json"][0]["hex"] == "#ff0000"
    assert updated["primary_is_neutral"] is False

    # Stubbed garment refine-ai returns ai_status="disabled" and current attributes without mutating DB
    g_refine = await client.post(f"/api/v1/garments/{gid}/refine-ai", headers=csrf)
    assert g_refine.status_code == 200, g_refine.text
    g_refine_body = g_refine.json()
    assert g_refine_body["ai_status"] == "disabled"
    assert g_refine_body["attributes"]["slot"] == "outerwear"
    assert g_refine_body["attributes"]["category"] == "blazer"
    assert g_refine_body["attributes"]["pattern"] == "plaid_check"

    # PATCH clears nullable fields (brand, purchase_price_cents) when sent as null
    clear_resp = await client.patch(
        f"/api/v1/garments/{gid}",
        json={"brand": None, "purchase_price_cents": None},
        headers=csrf,
    )
    assert clear_resp.status_code == 200, clear_resp.text
    cleared = clear_resp.json()
    assert cleared["brand"] is None
    assert cleared["purchase_price_cents"] is None


async def test_garment_refine_ai_isolation_and_missing_blob(app_instance: FastAPI) -> None:
    transport = httpx.ASGITransport(app=app_instance)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client_a:
        await register_user(client_a, "garment-owner@example.com")
        csrf_a = _csrf(client_a)
        scan_resp = await client_a.post(
            "/api/v1/scans",
            files={"file": ("item.jpg", _make_garment_jpeg(), "image/jpeg")},
            headers=csrf_a,
        )
        assert scan_resp.status_code == 201
        scan_id = scan_resp.json()["id"]
        commit_resp = await client_a.post(
            f"/api/v1/scans/{scan_id}/commit",
            json={
                "name": "Owner Tee",
                "slot": "base_top",
                "category": "t_shirt",
                "colors": [{"hex": "#112233", "ratio": 1.0}],
                "formality": 2,
                "warmth_weight": 2,
            },
            headers=csrf_a,
        )
        assert commit_resp.status_code == 201
        garment = commit_resp.json()
        gid = garment["id"]

        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client_b:
            await register_user(client_b, "garment-other@example.com")
            assert (
                await client_b.post(f"/api/v1/garments/{gid}/refine-ai", headers=_csrf(client_b))
            ).status_code == 404

        await app_instance.state.storage.delete(garment["cutout_image_key"])
        assert (
            await client_a.post(f"/api/v1/garments/{gid}/refine-ai", headers=csrf_a)
        ).status_code == 404


async def test_scan_and_blob_cross_tenant_isolation(app_instance: FastAPI) -> None:
    transport = httpx.ASGITransport(app=app_instance)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client_a:
        await register_user(client_a, "owner@example.com")
        resp = await client_a.post(
            "/api/v1/scans",
            files={"file": ("item.jpg", _make_garment_jpeg(), "image/jpeg")},
            headers=_csrf(client_a),
        )
        assert resp.status_code == 201
        scan = resp.json()
        scan_id = scan["id"]
        cutout_key = scan["cutout_image_key"]

    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client_b:
        await register_user(client_b, "other@example.com")
        csrf_b = _csrf(client_b)
        assert (await client_b.get(f"/api/v1/scans/{scan_id}")).status_code == 404
        assert (
            await client_b.patch(
                f"/api/v1/scans/{scan_id}/crop",
                json={"crop_box": None},
                headers=csrf_b,
            )
        ).status_code == 404
        assert (await client_b.post(f"/api/v1/scans/{scan_id}/refine-ai", headers=csrf_b)).status_code == 404
        assert (
            await client_b.post(
                f"/api/v1/scans/{scan_id}/commit",
                json={
                    "name": "Stolen",
                    "slot": "base_top",
                    "category": "t_shirt",
                    "colors": [{"hex": "#000000", "ratio": 1.0}],
                    "formality": 2,
                    "warmth_weight": 2,
                },
                headers=csrf_b,
            )
        ).status_code == 404
        assert (await client_b.get(f"/api/v1/blobs/{cutout_key}")).status_code == 404


async def test_expired_scan_returns_404_and_invalid_inputs(
    app_instance: FastAPI,
    client: httpx.AsyncClient,
) -> None:
    await register_user(client, "expire@example.com")
    csrf = _csrf(client)

    # Neither file nor source_url
    assert (await client.post("/api/v1/scans", headers=csrf)).status_code == 422
    # Both file and source_url
    assert (
        await client.post(
            "/api/v1/scans",
            files={"file": ("item.jpg", _make_garment_jpeg(), "image/jpeg")},
            data={"source_url": "https://example.com/item.jpg"},
            headers=csrf,
        )
    ).status_code == 422
    # Unsupported media type mapped via app-level IngestError handler
    bad_media = await client.post(
        "/api/v1/scans",
        files={"file": ("bad.bin", b"MZ\x90\x00not-an-image", "application/octet-stream")},
        headers=csrf,
    )
    assert bad_media.status_code == 422
    assert bad_media.json()["code"] == "UNSUPPORTED_MEDIA_TYPE"

    # Valid upload, then force expiry
    resp = await client.post(
        "/api/v1/scans",
        files={"file": ("item.jpg", _make_garment_jpeg(), "image/jpeg")},
        headers=csrf,
    )
    assert resp.status_code == 201
    scan_id = uuid.UUID(resp.json()["id"])

    async with app_instance.state.session_maker() as session:
        await session.execute(
            update(StagedScan)
            .where(StagedScan.id == scan_id)
            .values(expires_at=datetime.now(timezone.utc) - timedelta(minutes=1))
        )
        await session.commit()

    assert (await client.get(f"/api/v1/scans/{scan_id}")).status_code == 404
    assert (
        await client.patch(f"/api/v1/scans/{scan_id}/crop", json={"crop_box": None}, headers=csrf)
    ).status_code == 404
    assert (await client.post(f"/api/v1/scans/{scan_id}/refine-ai", headers=csrf)).status_code == 404
    assert (
        await client.post(
            f"/api/v1/scans/{scan_id}/commit",
            json={
                "name": "Expired",
                "slot": "base_top",
                "category": "t_shirt",
                "colors": [{"hex": "#000000", "ratio": 1.0}],
                "formality": 2,
                "warmth_weight": 2,
            },
            headers=csrf,
        )
    ).status_code == 404
