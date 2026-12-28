from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import APIRouter, FastAPI
from sqlalchemy.ext.asyncio import async_sessionmaker

from app.config import Settings
from app.core.storage import StorageBackend, build_storage
from app.db.session import build_engine
from app.modules.auth.router import router as auth_router
from app.modules.closet.router import router as closet_router
from app.modules.scanner.router import router as scanner_router


def create_app(
    settings: Settings | None = None,
    storage: StorageBackend | None = None,
) -> FastAPI:
    cfg = settings or Settings()
    engine = build_engine(cfg.database_url)
    session_maker = async_sessionmaker(engine, expire_on_commit=False)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            await engine.dispose()

    app = FastAPI(title="Fashun Assistant API", version="0.1.0", lifespan=lifespan)
    app.state.settings = cfg
    app.state.engine = engine
    app.state.session_maker = session_maker
    app.state.storage = storage or build_storage(cfg)

    api = APIRouter(prefix="/api/v1")

    @api.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    api.include_router(auth_router)
    api.include_router(closet_router)
    api.include_router(scanner_router)
    app.include_router(api)
    return app


app = create_app()
