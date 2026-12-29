from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone
from io import BytesIO

import numpy as np
import pytest
from fastapi import FastAPI
from PIL import Image, ImageDraw
from sqlalchemy import update

from app.core.garment import (
    ColorSwatchIn,
    GarmentAttributesIn,
    GarmentAttributesPatch,
    GarmentConflictError,
    GarmentNotFoundError,
    GarmentPatchIn,
    GarmentValidationError,
    merge_scan_attributes,
    normalize_colors,
    validate_slot_category,
)
from app.core.vector import EMBEDDING_DIM
from app.db.models import SavedOutfit, SavedOutfitItem, StagedScan, User
from app.modules.closet import service as closet_service
from app.modules.scanner import service as scanner_service

pytestmark = pytest.mark.anyio


def _make_jpeg(fg: tuple[int, int, int] = (31, 46, 70)) -> bytes:
    img = Image.new("RGB", (320, 320), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.rectangle((80, 60, 240, 260), fill=fg)
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


async def _create_user(app_instance: FastAPI, email: str) -> User:
    async with app_instance.state.session_maker() as session:
        user = User(email=email, password_hash="unused", display_name="Lifecycle User")
        session.add(user)
        await session.commit()
        await session.refresh(user)
        return user


def test_normalize_colors_and_slot_validation() -> None:
    colors = normalize_colors(
        [
            ColorSwatchIn(hex="#1f2e46", ratio=0.6),
            ColorSwatchIn(hex="#ff0000", ratio=0.2),
        ]
    )
    assert len(colors) == 2
    assert colors[0]["hex"] == "#1f2e46"
    assert colors[0]["is_neutral"] is True
    assert abs(sum(c["ratio"] for c in colors) - 1.0) < 1e-4

    # Fallback mode returns neutral gray on empty
    fallback = normalize_colors([], allow_empty_fallback=True)
    assert len(fallback) == 1
    assert fallback[0]["hex"] == "#808080"

    # Strict mode rejects empty
    with pytest.raises(GarmentValidationError):
        normalize_colors([])

    # Invalid slot/category pair
    validate_slot_category("outerwear", "blazer")
    with pytest.raises(GarmentValidationError):
        validate_slot_category("footwear", "blazer")


def test_merge_scan_attributes_seasons_rules() -> None:
    extracted = {
        "slot": "outerwear",
        "category": "blazer",
        "warmth_weight": 3,
        "seasons": ["spring", "autumn"],
        "brand": "Northloom",
    }

    # Preserves AI-refined/extracted seasons when omitted
    preserved = merge_scan_attributes(extracted, {"name": "Navy Blazer"})
    assert preserved["seasons"] == ["spring", "autumn"]

    # Recomputes when warmth_weight changes without explicit seasons
    warm_changed = merge_scan_attributes(extracted, {"warmth_weight": 5})
    assert warm_changed["seasons"] == ["autumn", "winter"]

    # Explicit seasons wins even when warmth_weight changes
    explicit = merge_scan_attributes(
        extracted, {"warmth_weight": 5, "seasons": ["spring"]}
    )
    assert explicit["seasons"] == ["spring"]

    # Explicit None clears nullable brand
    cleared = merge_scan_attributes(extracted, {"brand": None})
    assert cleared["brand"] is None


async def test_staged_scan_lifecycle_and_promotion_without_http(
    app_instance: FastAPI,
) -> None:
    user = await _create_user(app_instance, "lifecycle-scan@example.com")
    storage = app_instance.state.storage
    settings = app_instance.state.settings
    llm = app_instance.state.llm
    events = app_instance.state.events

    fired: list[str] = []

    async def _on_event(**_kw: object) -> None:
        fired.append("ok")

    events.subscribe("garment.created", _on_event)

    async with app_instance.state.session_maker() as session:
        with pytest.raises(GarmentValidationError):
            await scanner_service.create_staged_scan(
                session, storage, settings, llm, user, raw_bytes=None, source_url=None
            )

        scan, ai_status = await scanner_service.create_staged_scan(
            session,
            storage,
            settings,
            llm,
            user,
            raw_bytes=_make_jpeg(),
            mode="closet_draft",
        )
        assert ai_status == "disabled"

        active = await scanner_service.get_active_scan(session, scan.id, user.id)
        assert active.id == scan.id

        recropped, _ = await scanner_service.recrop_staged_scan(
            session,
            storage,
            settings,
            llm,
            user,
            scan.id,
            crop_box={"x": 0.2, "y": 0.2, "w": 0.6, "h": 0.6},
        )
        assert recropped.crop_box_json == {"x": 0.2, "y": 0.2, "w": 0.6, "h": 0.6}

        # Seed custom AI-refined seasons and verify promotion preserves them
        recropped.extracted_attributes_json = {
            **(recropped.extracted_attributes_json or {}),
            "slot": "outerwear",
            "category": "blazer",
            "warmth_weight": 3,
            "seasons": ["spring", "autumn"],
        }
        await session.commit()

        garment = await scanner_service.promote_staged_scan(
            session,
            scan.id,
            user.id,
            overrides=GarmentAttributesPatch(name="Preserved Blazer"),
            events=events,
        )
        assert garment.name == "Preserved Blazer"
        assert garment.seasons_json == ["spring", "autumn"]
        assert fired == ["ok"]

        with pytest.raises(GarmentNotFoundError):
            await scanner_service.get_active_scan(session, scan.id, user.id)


async def test_scan_expiry_discard_and_gc(app_instance: FastAPI) -> None:
    user = await _create_user(app_instance, "lifecycle-gc@example.com")
    storage = app_instance.state.storage
    settings = app_instance.state.settings
    llm = app_instance.state.llm

    async with app_instance.state.session_maker() as session:
        scan_exp, _ = await scanner_service.create_staged_scan(
            session, storage, settings, llm, user, raw_bytes=_make_jpeg()
        )
        scan_disc, _ = await scanner_service.create_staged_scan(
            session, storage, settings, llm, user, raw_bytes=_make_jpeg((10, 10, 10))
        )

        await session.execute(
            update(StagedScan)
            .where(StagedScan.id == scan_exp.id)
            .values(expires_at=datetime.now(timezone.utc) - timedelta(minutes=1))
        )
        await session.commit()

        with pytest.raises(GarmentNotFoundError):
            await scanner_service.get_active_scan(session, scan_exp.id, user.id)

        purged = await scanner_service.purge_expired_staged_scans(session, storage)
        assert purged == 1
        with pytest.raises(FileNotFoundError):
            await storage.get(scan_exp.cutout_image_key)

        await scanner_service.discard_staged_scan(session, storage, scan_disc.id, user.id)
        with pytest.raises(FileNotFoundError):
            await storage.get(scan_disc.cutout_image_key)


async def test_closet_service_patch_archive_and_hard_delete_conflict(
    app_instance: FastAPI,
) -> None:
    user = await _create_user(app_instance, "lifecycle-closet@example.com")
    storage = app_instance.state.storage
    settings = app_instance.state.settings
    llm = app_instance.state.llm
    events = app_instance.state.events

    fired: list[str] = []

    async def _on_updated(**_kw: object) -> None:
        fired.append("updated")

    async def _on_archived(**_kw: object) -> None:
        fired.append("archived")

    events.subscribe("garment.updated", _on_updated)
    events.subscribe("garment.archived", _on_archived)

    async with app_instance.state.session_maker() as session:
        scan, _ = await scanner_service.create_staged_scan(
            session, storage, settings, llm, user, raw_bytes=_make_jpeg()
        )
        garment = await scanner_service.promote_staged_scan(
            session,
            scan.id,
            user.id,
            commit=GarmentAttributesIn(
                name="Original Coat",
                slot="outerwear",
                category="wool_coat",
                colors=[ColorSwatchIn(hex="#1f2e46", ratio=1.0)],
                formality=4,
                warmth_weight=5,
            ),
        )
        assert garment.primary_is_neutral is True
        assert garment.seasons_json == ["autumn", "winter"]
        gid = garment.id
        orig_key = garment.original_image_key

        patched = await closet_service.patch_garment(
            session,
            gid,
            user.id,
            GarmentPatchIn(
                name="Red Blazer",
                category="blazer",
                colors=[ColorSwatchIn(hex="#ff0000", ratio=1.0)],
            ),
            events=events,
        )
        assert patched.name == "Red Blazer"
        assert patched.primary_is_neutral is False
        assert fired == ["updated"]

        # Link to saved outfit -> hard delete raises GarmentConflictError and preserves blobs
        outfit = SavedOutfit(
            user_id=user.id,
            name="Work",
            conditions_snapshot_json={},
            total_score=85.0,
            score_breakdown_json={},
        )
        session.add(outfit)
        await session.flush()
        session.add(
            SavedOutfitItem(
                outfit_id=outfit.id,
                garment_id=gid,
                slot=garment.slot,
                layer_order=1,
            )
        )
        await session.commit()

        with pytest.raises(GarmentConflictError):
            await closet_service.delete_garment(
                session, storage, gid, user.id, hard=True
            )
        assert await storage.get(orig_key)

        # Soft delete archives cleanly
        await closet_service.delete_garment(
            session, storage, gid, user.id, hard=False, events=events
        )
        assert fired == ["updated", "archived"]
        assert await closet_service.list_garments(session, user.id, status="active") == []
        archived = await closet_service.list_garments(session, user.id, status="archived")
        assert [g.id for g in archived] == [gid]

        # Delete outfit so hard delete succeeds and removes blobs
        await session.delete(outfit)
        await session.commit()
        await closet_service.delete_garment(
            session, storage, gid, user.id, hard=True
        )
        with pytest.raises(FileNotFoundError):
            await storage.get(orig_key)

        # Ensure numpy/embedding import path works cleanly for future tests
        assert np.zeros(EMBEDDING_DIM, dtype=np.float32).shape == (EMBEDDING_DIM,)
