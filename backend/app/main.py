import asyncio
import logging
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager, suppress
from datetime import datetime

import httpx
from fastapi import APIRouter, FastAPI, Request
from fastapi.responses import JSONResponse
from sqlalchemy.ext.asyncio import async_sessionmaker

from app.config import Settings
from app.core.garment import (
    GarmentConflictError,
    GarmentNotFoundError,
    GarmentValidationError,
)
from app.core.storage import StorageBackend, build_storage
from app.db.session import build_engine
from app.image_gen import ImageGenError, ImageGenService
from app.llm import LLMService
from app.modules.auth.router import router as auth_router
from app.modules.buy_or_not.router import router as buy_or_not_router
from app.modules.closet.router import router as closet_router
from app.modules.outfits.router import router as outfits_router
from app.modules.outfits.solver import SolverValidationError
from app.modules.scanner.router import router as scanner_router
from app.modules.scanner.service import purge_expired_staged_scans
from app.plugins.registry import build_default_registry
from app.vision import IngestError, VisionRuntime

logger = logging.getLogger(__name__)


def create_app(
    settings: Settings | None = None,
    storage: StorageBackend | None = None,
    *,
    vision: VisionRuntime | None = None,
    llm_transport: httpx.AsyncBaseTransport | None = None,
    image_gen_transport: httpx.AsyncBaseTransport | None = None,
    llm_now_fn: Callable[[], datetime] | None = None,
    llm_jitter_fn: Callable[[], float] | None = None,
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

    app = FastAPI(title="Fashun Assistant API", version="1.4.1", lifespan=lifespan)

    @app.exception_handler(GarmentValidationError)
    async def _handle_garment_validation(
        _request: Request, exc: GarmentValidationError
    ) -> JSONResponse:
        return JSONResponse(status_code=422, content={"detail": str(exc)})

    @app.exception_handler(GarmentNotFoundError)
    async def _handle_garment_not_found(
        _request: Request, exc: GarmentNotFoundError
    ) -> JSONResponse:
        return JSONResponse(status_code=404, content={"detail": str(exc)})

    @app.exception_handler(GarmentConflictError)
    async def _handle_garment_conflict(
        _request: Request, exc: GarmentConflictError
    ) -> JSONResponse:
        return JSONResponse(status_code=409, content={"detail": str(exc)})

    @app.exception_handler(SolverValidationError)
    async def _handle_solver_validation(
        _request: Request, exc: SolverValidationError
    ) -> JSONResponse:
        return JSONResponse(status_code=422, content={"detail": str(exc)})

    @app.exception_handler(IngestError)
    async def _handle_ingest_error(
        _request: Request, exc: IngestError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=422, content={"detail": exc.detail, "code": exc.code}
        )

    @app.exception_handler(ImageGenError)
    async def _handle_image_gen_error(
        _request: Request, exc: ImageGenError
    ) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})

    vision_runtime = vision or VisionRuntime.from_settings(cfg)
    registry = build_default_registry(cfg, vision=vision_runtime)
    app.state.settings = cfg
    app.state.engine = engine
    app.state.session_maker = session_maker
    app.state.storage = storage or build_storage(cfg)
    app.state.vision = vision_runtime
    app.state.registry = registry
    app.state.llm = LLMService(
        cfg,
        session_maker,
        registry,
        transport=llm_transport,
        now_fn=llm_now_fn,
        jitter_fn=llm_jitter_fn,
    )
    app.state.image_gen = ImageGenService(cfg, transport=image_gen_transport)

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
