import secrets
import uuid

from fastapi import APIRouter, Depends, HTTPException, Response
from pydantic import BaseModel, EmailStr, Field, field_validator
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import Settings
from app.core.security import (
    create_access_token,
    encrypt_secret,
    hash_password,
    verify_password,
)
from app.db.models import (
    DEFAULT_CURRENCY,
    User,
    UserImageGenConfig,
    UserLLMConfig,
    normalize_currency_code,
)
from app.db.session import get_session
from app.image_gen import ImageGenService
from app.llm import LLMService
from app.modules.auth.deps import (
    ACCESS_COOKIE,
    CSRF_COOKIE,
    get_current_user,
    get_image_gen_service,
    get_llm_service,
    get_settings,
)

router = APIRouter(tags=["auth"])


class RegisterIn(BaseModel):
    email: EmailStr
    password: str = Field(min_length=8, max_length=128)
    display_name: str = Field(min_length=1, max_length=120)


class LoginIn(BaseModel):
    email: EmailStr
    password: str


class UserOut(BaseModel):
    id: uuid.UUID
    email: str
    display_name: str
    default_lat: float | None = None
    default_lon: float | None = None
    default_currency: str = DEFAULT_CURRENCY
    ai_features_enabled: bool

    model_config = {"from_attributes": True}


class UserPatchIn(BaseModel):
    display_name: str | None = Field(default=None, min_length=1, max_length=120)
    default_lat: float | None = Field(default=None, ge=-90.0, le=90.0)
    default_lon: float | None = Field(default=None, ge=-180.0, le=180.0)
    default_currency: str | None = Field(default=None, min_length=3, max_length=3)
    ai_features_enabled: bool | None = None

    @field_validator("default_currency")
    @classmethod
    def _validate_currency(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return normalize_currency_code(value)


class AuthOut(BaseModel):
    user: UserOut
    access_token: str


class BYOKIn(BaseModel):
    is_enabled: bool
    base_url: str = Field(min_length=1, max_length=512)
    api_key: str | None = None
    model_name: str = Field(min_length=1, max_length=128)
    vision_enabled: bool = True

    @field_validator("base_url")
    @classmethod
    def _validate_url(cls, value: str) -> str:
        trimmed = value.strip()
        if not (trimmed.startswith("http://") or trimmed.startswith("https://")):
            raise ValueError("base_url must start with http:// or https://")
        return trimmed


class BYOKOut(BaseModel):
    is_enabled: bool
    base_url: str
    model_name: str
    vision_enabled: bool
    has_api_key: bool = True


class ImageGenConfigIn(BaseModel):
    is_enabled: bool
    base_url: str = Field(min_length=1, max_length=512)
    api_key: str | None = None
    model_name: str = Field(min_length=1, max_length=128)

    @field_validator("base_url")
    @classmethod
    def _validate_url(cls, value: str) -> str:
        trimmed = value.strip()
        if not (trimmed.startswith("http://") or trimmed.startswith("https://")):
            raise ValueError("base_url must start with http:// or https://")
        return trimmed


class ImageGenConfigOut(BaseModel):
    is_enabled: bool
    base_url: str
    model_name: str
    has_api_key: bool = True


class LLMStatusOut(BaseModel):
    mode: str
    provider_active: bool
    rpm_remaining: int
    rpd_user_remaining: int
    rpd_global_remaining: int
    pt_resets_at: str
    circuit_open: bool
    byok_configured: bool
    ai_features_enabled: bool = True
    vision_configured: bool = False
    image_gen_configured: bool = False


def _set_auth_cookies(response: Response, token: str, settings: Settings) -> None:
    max_age = settings.jwt_expire_minutes * 60
    response.set_cookie(
        key=ACCESS_COOKIE,
        value=token,
        max_age=max_age,
        httponly=True,
        samesite="lax",
        secure=settings.cookie_secure,
        path="/",
    )
    response.set_cookie(
        key=CSRF_COOKIE,
        value=secrets.token_urlsafe(32),
        max_age=max_age,
        httponly=False,
        samesite="lax",
        secure=settings.cookie_secure,
        path="/",
    )


@router.post("/auth/register", response_model=AuthOut, status_code=201)
async def register(
    payload: RegisterIn,
    response: Response,
    session: AsyncSession = Depends(get_session),
    settings: Settings = Depends(get_settings),
) -> AuthOut:
    email = payload.email.strip().lower()
    display_name = payload.display_name.strip()
    if not display_name:
        raise HTTPException(status_code=422, detail="display_name must not be empty")

    existing = await session.scalar(select(User.id).where(User.email == email))
    if existing is not None:
        raise HTTPException(status_code=409, detail="Email already registered")

    user = User(
        email=email,
        password_hash=hash_password(payload.password),
        display_name=display_name,
    )
    session.add(user)
    try:
        await session.commit()
    except IntegrityError as exc:
        await session.rollback()
        raise HTTPException(status_code=409, detail="Email already registered") from exc
    await session.refresh(user)

    token = create_access_token(user.id, settings.secret_key, settings.jwt_expire_minutes)
    _set_auth_cookies(response, token, settings)
    return AuthOut(user=UserOut.model_validate(user), access_token=token)


@router.post("/auth/login", response_model=AuthOut)
async def login(
    payload: LoginIn,
    response: Response,
    session: AsyncSession = Depends(get_session),
    settings: Settings = Depends(get_settings),
) -> AuthOut:
    email = payload.email.strip().lower()
    user = await session.scalar(select(User).where(User.email == email))
    if user is None or user.password_hash is None or not verify_password(payload.password, user.password_hash):
        raise HTTPException(status_code=401, detail="Invalid email or password")

    token = create_access_token(user.id, settings.secret_key, settings.jwt_expire_minutes)
    _set_auth_cookies(response, token, settings)
    return AuthOut(user=UserOut.model_validate(user), access_token=token)


@router.post("/auth/logout", status_code=204)
async def logout(
    _current_user: User = Depends(get_current_user),
) -> Response:
    response = Response(status_code=204)
    response.delete_cookie(key=ACCESS_COOKIE, path="/")
    response.delete_cookie(key=CSRF_COOKIE, path="/")
    return response


@router.get("/auth/me", response_model=UserOut)
async def me(current_user: User = Depends(get_current_user)) -> UserOut:
    return UserOut.model_validate(current_user)


@router.patch("/auth/me", response_model=UserOut)
async def patch_me(
    payload: UserPatchIn,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
) -> UserOut:
    fields = payload.model_fields_set
    if "display_name" in fields:
        if payload.display_name is None or not payload.display_name.strip():
            raise HTTPException(status_code=422, detail="display_name must not be empty")
        current_user.display_name = payload.display_name.strip()
    if "default_lat" in fields:
        current_user.default_lat = payload.default_lat
    if "default_lon" in fields:
        current_user.default_lon = payload.default_lon
    if "default_currency" in fields:
        if payload.default_currency is None:
            raise HTTPException(status_code=422, detail="default_currency must not be null")
        current_user.default_currency = payload.default_currency
    if "ai_features_enabled" in fields:
        if payload.ai_features_enabled is None:
            raise HTTPException(status_code=422, detail="ai_features_enabled must not be null")
        current_user.ai_features_enabled = payload.ai_features_enabled

    await session.commit()
    await session.refresh(current_user)
    return UserOut.model_validate(current_user)


@router.put("/settings/byok", response_model=BYOKOut)
async def upsert_byok(
    payload: BYOKIn,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
    settings: Settings = Depends(get_settings),
) -> BYOKOut:
    if payload.api_key is not None and not payload.api_key.strip():
        raise HTTPException(status_code=422, detail="api_key must not be empty")

    cfg = await session.get(UserLLMConfig, current_user.id)
    if cfg is None:
        if payload.api_key is None:
            raise HTTPException(status_code=422, detail="api_key is required on initial BYOK setup")
        cfg = UserLLMConfig(
            user_id=current_user.id,
            is_enabled=payload.is_enabled,
            base_url=payload.base_url,
            api_key_encrypted=encrypt_secret(payload.api_key.strip(), settings.secret_key, current_user.id),
            model_name=payload.model_name.strip(),
            vision_enabled=payload.vision_enabled,
        )
        session.add(cfg)
    else:
        cfg.is_enabled = payload.is_enabled
        cfg.base_url = payload.base_url
        cfg.model_name = payload.model_name.strip()
        cfg.vision_enabled = payload.vision_enabled
        if payload.api_key is not None:
            cfg.api_key_encrypted = encrypt_secret(payload.api_key.strip(), settings.secret_key, current_user.id)

    await session.commit()
    return BYOKOut(
        is_enabled=cfg.is_enabled,
        base_url=cfg.base_url,
        model_name=cfg.model_name,
        vision_enabled=cfg.vision_enabled,
        has_api_key=True,
    )


@router.get("/settings/byok", response_model=BYOKOut)
async def get_byok(
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
) -> BYOKOut:
    cfg = await session.get(UserLLMConfig, current_user.id)
    if cfg is None:
        raise HTTPException(status_code=404, detail="BYOK configuration not found")
    return BYOKOut(
        is_enabled=cfg.is_enabled,
        base_url=cfg.base_url,
        model_name=cfg.model_name,
        vision_enabled=cfg.vision_enabled,
        has_api_key=True,
    )


@router.delete("/settings/byok", status_code=204)
async def delete_byok(
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
) -> Response:
    cfg = await session.get(UserLLMConfig, current_user.id)
    if cfg is not None:
        await session.delete(cfg)
        await session.commit()
    return Response(status_code=204)


@router.put("/settings/image-gen", response_model=ImageGenConfigOut)
async def upsert_image_gen(
    payload: ImageGenConfigIn,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
    settings: Settings = Depends(get_settings),
) -> ImageGenConfigOut:
    if payload.api_key is not None and not payload.api_key.strip():
        raise HTTPException(status_code=422, detail="api_key must not be empty")

    cfg = await session.get(UserImageGenConfig, current_user.id)
    if cfg is None:
        if payload.api_key is None:
            raise HTTPException(
                status_code=422, detail="api_key is required on initial image-gen setup"
            )
        cfg = UserImageGenConfig(
            user_id=current_user.id,
            is_enabled=payload.is_enabled,
            base_url=payload.base_url,
            api_key_encrypted=encrypt_secret(
                payload.api_key.strip(), settings.secret_key, current_user.id
            ),
            model_name=payload.model_name.strip(),
        )
        session.add(cfg)
    else:
        cfg.is_enabled = payload.is_enabled
        cfg.base_url = payload.base_url
        cfg.model_name = payload.model_name.strip()
        if payload.api_key is not None:
            cfg.api_key_encrypted = encrypt_secret(
                payload.api_key.strip(), settings.secret_key, current_user.id
            )

    await session.commit()
    return ImageGenConfigOut(
        is_enabled=cfg.is_enabled,
        base_url=cfg.base_url,
        model_name=cfg.model_name,
        has_api_key=True,
    )


@router.get("/settings/image-gen", response_model=ImageGenConfigOut)
async def get_image_gen(
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
) -> ImageGenConfigOut:
    cfg = await session.get(UserImageGenConfig, current_user.id)
    if cfg is None:
        raise HTTPException(status_code=404, detail="Image generation configuration not found")
    return ImageGenConfigOut(
        is_enabled=cfg.is_enabled,
        base_url=cfg.base_url,
        model_name=cfg.model_name,
        has_api_key=True,
    )


@router.delete("/settings/image-gen", status_code=204)
async def delete_image_gen(
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
) -> Response:
    cfg = await session.get(UserImageGenConfig, current_user.id)
    if cfg is not None:
        await session.delete(cfg)
        await session.commit()
    return Response(status_code=204)


@router.get("/settings/llm-status", response_model=LLMStatusOut)
async def get_llm_status(
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_session),
    llm: LLMService = Depends(get_llm_service),
    image_gen: ImageGenService = Depends(get_image_gen_service),
) -> LLMStatusOut:
    status = await llm.get_status(session, current_user)
    status["image_gen_configured"] = await image_gen.is_configured(session, current_user)
    return LLMStatusOut.model_validate(status)
