"""Jananetra AI — FastAPI Application Entrypoint."""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from backend.config import get_settings
from backend.database import SessionLocal, init_db
from backend.models import ModelConfig
from backend.routers import analytics, auth, detection, explainability, models
from computer_vision.adapters import get_model_registry

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("jananetra")
settings = get_settings()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    logger.info("Initializing Jananetra AI database...")
    init_db()
    lazy_models = os.getenv("LAZY_MODEL_LOADING", "false").lower() == "true" or settings.app_env == "production"
    if lazy_models:
        logger.info("Skipping eager PyTorch model loading (low-memory production mode).")
    else:
        logger.info("Eagerly initializing PyTorch model registry...")
        registry = get_model_registry()
        db = SessionLocal()
        try:
            for adapter in registry.all_adapters():
                cfg = db.query(ModelConfig).filter(ModelConfig.model_key == adapter.model_key).first()
                if cfg is not None:
                    cfg.parameter_count = adapter.parameter_count
            db.commit()
        finally:
            db.close()
    yield
    logger.info("Shutting down Jananetra AI backend.")


app = FastAPI(
    title="Jananetra AI API",
    description=(
        "Precision Vision for Smarter Aquaculture — REST API for post-larval shrimp "
        "detection, automated counting, YOLOv12-DualAttn & RT-DETR-SwinDConv model comparison, "
        "EigenCAM explainability, and aquaculture analytics."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(auth.router)
app.include_router(detection.router)
app.include_router(models.router)
app.include_router(explainability.router)
app.include_router(analytics.router)


@app.get("/api/health", tags=["System"])
def health_check() -> dict:
    lazy_models = os.getenv("LAZY_MODEL_LOADING", "false").lower() == "true" or settings.app_env == "production"
    if lazy_models:
        return {
            "status": "healthy",
            "service": settings.app_name,
            "environment": settings.app_env,
            "lazy_model_loading": True,
        }
    registry = get_model_registry()
    model_states = {a.model_key: a.weights_loaded for a in registry.all_adapters()}
    return {
        "status": "healthy",
        "service": settings.app_name,
        "environment": settings.app_env,
        "models_weights_loaded": model_states,
    }


def _safe_media_response(base_dir: Path, filename: str) -> FileResponse:
    safe_name = Path(filename).name
    if safe_name != filename or safe_name.startswith("."):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid filename.")
    target = (base_dir / safe_name).resolve()
    if not target.is_relative_to(base_dir.resolve()) or not target.is_file():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Media asset not found.")
    return FileResponse(target)


@app.get("/media/uploads/{filename}", tags=["Media"])
def serve_upload(filename: str) -> FileResponse:
    return _safe_media_response(settings.upload_path, filename)


@app.get("/media/results/{filename}", tags=["Media"])
def serve_result(filename: str) -> FileResponse:
    return _safe_media_response(settings.results_path, filename)
