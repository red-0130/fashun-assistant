from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    secret_key: str = Field(min_length=16)
    database_url: str = "sqlite+aiosqlite:///./data/fashun.db"
    jwt_expire_minutes: int = 60 * 24 * 7
    cookie_secure: bool = False
    storage_backend: Literal["local", "s3"] = "local"
    storage_dir: str = "./data/blobs"
    s3_bucket: str = ""
    s3_endpoint_url: str | None = None
    s3_region: str | None = None
    models_dir: str = "./data/models"
    vision_backend: Literal["auto", "onnx", "fixture"] = "auto"
    vision_threads: int = 2
    open_meteo_url: str = "https://api.open-meteo.com/v1/forecast"
    open_meteo_timeout_sec: float = 3.0
    scan_cleanup_interval_sec: float = 3600.0
