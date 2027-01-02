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
    vision_threads: int = 4
    open_meteo_url: str = "https://api.open-meteo.com/v1/forecast"
    open_meteo_timeout_sec: float = 3.0
    scan_cleanup_interval_sec: float = 3600.0
    api_key: str = ""
    llm_base_url: str = "https://generativelanguage.googleapis.com/v1beta/openai/"
    llm_model: str = "gemini-2.5-flash"
    llm_timeout_sec: float = 8.0
    image_gen_base_url: str = ""
    image_gen_api_key: str = ""
    image_gen_model: str = "gpt-image-1"
    image_gen_timeout_sec: float = 60.0
    throttle_mode: Literal["free_tier", "custom", "off"] = "free_tier"
    throttle_rpm_limit: int = 8
    throttle_tpm_limit: int = 150_000
    throttle_rpd_limit: int = 200
    throttle_user_rpd_limit: int = 20
    throttle_circuit_base_sec: int = 60
