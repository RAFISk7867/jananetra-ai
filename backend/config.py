"""Application settings loaded from environment variables and .env."""

from __future__ import annotations

import secrets
from functools import lru_cache
from pathlib import Path
from typing import List

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "Jananetra AI"
    app_env: str = "development"
    debug: bool = False
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173,http://localhost:4173"

    # Authentication & Security
    jwt_secret_key: str = secrets.token_urlsafe(48)
    jwt_algorithm: str = "HS256"
    access_token_expire_minutes: int = 1440

    # Database (SQLite local development by default; PostgreSQL supported via DATABASE_URL)
    database_url: str = f"sqlite:///{(PROJECT_ROOT / 'database' / 'jananetra.db').as_posix()}"

    # Directories
    upload_dir: str = str(PROJECT_ROOT / "uploads")
    results_dir: str = str(PROJECT_ROOT / "results")
    model_checkpoint_dir: str = str(PROJECT_ROOT / "models" / "checkpoints")
    dataset_dir: str = str(PROJECT_ROOT / "datasets")
    max_upload_size_mb: int = 20

    # Model Inference Configuration
    inference_device: str = "auto"
    default_confidence_threshold: float = 0.35
    default_iou_threshold: float = 0.45
    enable_small_object_tiling: bool = True
    tile_size: int = 640
    tile_overlap: float = 0.20

    yolov12_dualattn_weights: str = str(
        PROJECT_ROOT / "models" / "checkpoints" / "yolov12_dualattn.pt"
    )
    rtdetr_swindconv_weights: str = str(
        PROJECT_ROOT / "models" / "checkpoints" / "rtdetr_swindconv.pt"
    )

    @property
    def cors_origin_list(self) -> List[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    @property
    def upload_path(self) -> Path:
        path = Path(self.upload_dir)
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def results_path(self) -> Path:
        path = Path(self.results_dir)
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def checkpoint_dir_path(self) -> Path:
        path = Path(self.model_checkpoint_dir)
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        path.mkdir(parents=True, exist_ok=True)
        return path

    def resolve_path(self, configured: str) -> Path:
        path = Path(configured)
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        return path


@lru_cache
def get_settings() -> Settings:
    return Settings()
