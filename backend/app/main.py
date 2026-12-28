import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress

from fastapi import APIRouter, FastAPI
from sqlalchemy.ext.asyncio import async_sessionmaker

from app.config import Settings
from app.core.events import DomainEventBus
from app.core.storage import StorageBackend, build_storage
from app.db.session import build_engine
from app.llm.client import LLMService
from app.modules.auth.router import router as auth_router
from app.modules.buy_or_not.router import router as buy_or_not_router
from app.modules.closet.router import router as closet_router
from app.modules.outfits.router import router as outfits_router
from app.modules.scanner.router import purge_expired_staged_scans, router as scanner_router
from app.plugins.registry import build_default_registry

logger = logging.getLogger(__name__)


def create_app(
    settings: Settings | None = None,
    storage: StorageBackend | None = None,
    llm_service: LLMService | None = None,
) -> FastAPI:
    cfg = settings or Settings()
    engine = build_engine(cfg.database_url)
    session_maker = async_sessionmaker(engine, expire_on_commit=False)

    async def _cleanup_loop() -> None:
        interval = max(1.0, float(cfg.scan_cleanup_interval_sec))
        while True:
            try:
                async with session_maker() as session:
                    await purge_expired_staged_scans(session, app.state.storage)
            except Exception:
                logger.exception("Expired staged scan cleanup failed")
            await asyncio.sleep(interval)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        task = asyncio.create_task(_cleanup_loop())
        try:
            yield
        finally:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task
            await engine.dispose()

    app = FastAPI(title="Fashun Assistant API", version="0.1.0", lifespan=lifespan)
    app.state.settings = cfg
    app.state.engine = engine
    app.state.session_maker = session_maker
    app.state.storage = storage or build_storage(cfg)
    app.state.llm = llm_service or LLMService(cfg, session_maker)
    app.state.events = DomainEventBus()
    app.state.registry = build_default_registry(cfg)

    api = APIRouter(prefix="/api/v1")

    @api.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    api.include_router(auth_router)
    api.include_router(buy_or_not_router)
    api.include_router(closet_router)
    api.include_router(outfits_router)
    api.include_router(scanner_router)
    app.include_router(api)
    return app


app = create_app()
