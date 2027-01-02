import hmac

from fastapi import Depends, HTTPException, Request
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import Settings
from app.core.security import decode_access_token
from app.core.storage import StorageBackend
from app.db.models import User
from app.db.session import get_session
from app.image_gen import ImageGenService
from app.llm import LLMService
from app.plugins.registry import PluginRegistry
from app.vision import VisionRuntime

ACCESS_COOKIE = "access_token"
CSRF_COOKIE = "csrf_token"
CSRF_HEADER = "X-CSRF-Token"
_UNSAFE_METHODS = frozenset({"POST", "PUT", "PATCH", "DELETE"})


def get_settings(request: Request) -> Settings:
    return request.app.state.settings


def get_storage(request: Request) -> StorageBackend:
    return request.app.state.storage


def get_llm_service(request: Request) -> LLMService:
    return request.app.state.llm


def get_image_gen_service(request: Request) -> ImageGenService:
    return request.app.state.image_gen


def get_vision_runtime(request: Request) -> VisionRuntime:
    return request.app.state.vision


def get_registry(request: Request) -> PluginRegistry:
    return request.app.state.registry


async def get_current_user(
    request: Request,
    session: AsyncSession = Depends(get_session),
    settings: Settings = Depends(get_settings),
) -> User:
    auth_header = request.headers.get("Authorization")
    if auth_header is not None:
        scheme, _, raw_token = auth_header.partition(" ")
        if scheme.lower() != "bearer" or not raw_token:
            raise HTTPException(status_code=401, detail="Invalid authorization header")
        token = raw_token.strip()
        used_cookie = False
    else:
        token = request.cookies.get(ACCESS_COOKIE, "")
        if not token:
            raise HTTPException(status_code=401, detail="Authentication required")
        used_cookie = True

    try:
        user_id = decode_access_token(token, settings.secret_key)
    except ValueError as exc:
        raise HTTPException(status_code=401, detail="Invalid or expired token") from exc

    user = await session.get(User, user_id)
    if user is None:
        raise HTTPException(status_code=401, detail="User not found")

    if used_cookie and request.method in _UNSAFE_METHODS:
        csrf_cookie = request.cookies.get(CSRF_COOKIE, "")
        csrf_header = request.headers.get(CSRF_HEADER, "")
        if not csrf_cookie or not csrf_header or not hmac.compare_digest(csrf_cookie, csrf_header):
            raise HTTPException(status_code=403, detail="CSRF validation failed")

    return user
