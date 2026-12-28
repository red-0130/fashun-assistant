import uuid
from collections.abc import AsyncIterator
from pathlib import Path
from typing import TypeVar

from fastapi import HTTPException, Request
from sqlalchemy import event, select
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, create_async_engine

T = TypeVar("T")


def build_engine(database_url: str) -> AsyncEngine:
    url = make_url(database_url)
    is_sqlite = url.get_backend_name() == "sqlite"
    if is_sqlite and url.database and url.database != ":memory:":
        Path(url.database).parent.mkdir(parents=True, exist_ok=True)

    engine = create_async_engine(database_url)
    if is_sqlite:
        @event.listens_for(engine.sync_engine, "connect")
        def _enable_sqlite_fks(dbapi_connection, _connection_record) -> None:
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.execute("PRAGMA busy_timeout=5000")
            cursor.close()

    return engine


async def get_session(request: Request) -> AsyncIterator[AsyncSession]:
    async with request.app.state.session_maker() as session:
        yield session


async def get_owned(
    session: AsyncSession,
    model: type[T],
    obj_id: uuid.UUID,
    user_id: uuid.UUID,
) -> T:
    # Return 404 on cross-tenant UUID lookups so ownership is never leaked.
    stmt = select(model).where(model.id == obj_id, model.user_id == user_id)  # type: ignore[attr-defined]
    obj = await session.scalar(stmt)
    if obj is None:
        raise HTTPException(status_code=404, detail="Not found")
    return obj
