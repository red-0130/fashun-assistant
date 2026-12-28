import os
import uuid
from collections.abc import AsyncIterator
from pathlib import Path

os.environ.setdefault("SECRET_KEY", "test-secret-key-for-pytest-32chars!")

import httpx
import numpy as np
import pytest
from alembic import command
from alembic.config import Config
from fastapi import FastAPI
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import Settings
from app.core.vector import EMBEDDING_DIM
from app.db.models import Garment
from app.main import create_app

BACKEND_DIR = Path(__file__).resolve().parent.parent
TEST_SECRET_KEY = "test-secret-key-for-pytest-32chars!"


def _alembic_config(database_url: str) -> Config:
    cfg = Config(str(BACKEND_DIR / "alembic.ini"))
    cfg.set_main_option("script_location", str(BACKEND_DIR / "alembic"))
    cfg.set_main_option("sqlalchemy.url", database_url)
    return cfg


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture(
    params=[
        "sqlite",
        pytest.param(
            "postgres",
            marks=pytest.mark.skipif(
                not os.getenv("TEST_POSTGRES_URL"),
                reason="TEST_POSTGRES_URL not set",
            ),
        ),
    ]
)
def db_url(request: pytest.FixtureRequest, tmp_path: Path) -> str:
    if request.param == "postgres":
        url = os.environ["TEST_POSTGRES_URL"]
        cfg = _alembic_config(url)
        command.downgrade(cfg, "base")
        command.upgrade(cfg, "head")
        return url

    db_path = tmp_path / "test.db"
    url = f"sqlite+aiosqlite:///{db_path}"
    cfg = _alembic_config(url)
    command.upgrade(cfg, "head")
    return url


@pytest.fixture
async def app_instance(db_url: str, tmp_path: Path) -> AsyncIterator[FastAPI]:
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
    )
    app = create_app(settings=settings)
    yield app
    await app.state.engine.dispose()


@pytest.fixture
async def client(app_instance: FastAPI) -> AsyncIterator[httpx.AsyncClient]:
    transport = httpx.ASGITransport(app=app_instance)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as ac:
        yield ac


async def register_user(
    client: httpx.AsyncClient,
    email: str,
    password: str = "correct-horse-battery",
    display_name: str = "Test User",
) -> dict:
    resp = await client.post(
        "/api/v1/auth/register",
        json={"email": email, "password": password, "display_name": display_name},
    )
    assert resp.status_code == 201, resp.text
    return resp.json()


async def seed_garment(
    session: AsyncSession,
    user_id: uuid.UUID,
    *,
    name: str = "Navy Merino Sweater",
    slot: str = "mid_layer",
    category: str = "crewneck_sweater",
    embedding: np.ndarray | None = None,
) -> Garment:
    vec = embedding if embedding is not None else np.zeros(EMBEDDING_DIM, dtype=np.float32)
    gid = uuid.uuid4()
    garment = Garment(
        id=gid,
        user_id=user_id,
        name=name,
        brand="Acme",
        slot=slot,
        category=category,
        colors_json=[
            {
                "l": 0.31,
                "c": 0.048,
                "h": 255.4,
                "hex": "#1f2e46",
                "family": "navy",
                "is_neutral": True,
                "ratio": 1.0,
            }
        ],
        primary_l=0.31,
        primary_c=0.048,
        primary_h=255.4,
        primary_is_neutral=True,
        pattern="solid",
        formality=3,
        warmth_weight=4,
        weather_traits_json=["breathable"],
        seasons_json=["autumn", "winter"],
        original_image_key=f"{user_id}/{gid}/orig.webp",
        cutout_image_key=f"{user_id}/{gid}/cutout.webp",
        thumb_image_key=f"{user_id}/{gid}/thumb.webp",
        embedding=vec,
    )
    session.add(garment)
    await session.commit()
    await session.refresh(garment)
    return garment
