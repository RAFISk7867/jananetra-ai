"""Database engine, session management, and initialization helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Generator

from sqlalchemy import create_engine, event
from sqlalchemy.orm import Session, sessionmaker

from backend.config import get_settings
from backend.models import Base, ModelConfig

settings = get_settings()

_is_sqlite = settings.database_url.startswith("sqlite")
if _is_sqlite:
    db_file = settings.database_url.replace("sqlite:///", "", 1)
    if db_file and db_file != ":memory:":
        Path(db_file).parent.mkdir(parents=True, exist_ok=True)

engine = create_engine(
    settings.database_url,
    connect_args={"check_same_thread": False} if _is_sqlite else {},
    pool_pre_ping=True,
)

if _is_sqlite:
    @event.listens_for(engine, "connect")
    def _set_sqlite_pragma(dbapi_connection, _connection_record):
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.execute("PRAGMA journal_mode=WAL")
        cursor.close()


SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def get_db() -> Generator[Session, None, None]:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


DEFAULT_MODEL_CONFIGS = [
    {
        "model_key": "yolov12_dualattn",
        "display_name": "YOLOv12-DualAttn",
        "architecture_family": "Single-Stage Anchor-Free Attention Detector",
        "input_size": 640,
        "backbone_name": "R-ELAN + Area-Channel-Spatial Dual Attention (C2f-DA)",
        "neck_name": "BiFPN / PANet Multi-Scale Fusion (P2-P4 Small-Object Strides)",
        "head_name": "Decoupled Anchor-Free DFL + Classification Head",
        "eigencam_target_layer": "neck.p3_out",
        "eigencam_compatible": True,
        "checkpoint_path": settings.yolov12_dualattn_weights,
        "description": (
            "YOLOv12 variant enhanced with Dual Spatial-Channel Attention blocks and a "
            "high-resolution P2/P3 feature pyramid optimized for densely clustered, "
            "translucent post-larval shrimp detection."
        ),
    },
    {
        "model_key": "rtdetr_swindconv",
        "display_name": "RT-DETR-SwinDConv",
        "architecture_family": "Real-Time Detection Transformer",
        "input_size": 640,
        "backbone_name": "Swin Shifted-Window + Depthwise Separable Conv (SwinDConv)",
        "neck_name": "AIFI Intra-Scale Transformer + CCFF Cross-Scale Fusion",
        "head_name": "IoU-Aware Query Selection + Multi-Layer Transformer Decoder",
        "eigencam_target_layer": "encoder.ccff_p3",
        "eigencam_compatible": True,
        "checkpoint_path": settings.rtdetr_swindconv_weights,
        "description": (
            "Real-Time Detection Transformer integrating SwinDConv hierarchical window "
            "representations with NMS-free bipartite object query decoding for overlapping "
            "post-larval shrimp."
        ),
    },
]


def init_db() -> None:
    """Create tables if needed and seed default model configurations."""
    Base.metadata.create_all(bind=engine)
    db = SessionLocal()
    try:
        for cfg in DEFAULT_MODEL_CONFIGS:
            existing = db.query(ModelConfig).filter(ModelConfig.model_key == cfg["model_key"]).first()
            if existing is None:
                db.add(ModelConfig(**cfg))
            else:
                # Keep architectural metadata synchronized with configuration
                for field in (
                    "display_name",
                    "architecture_family",
                    "input_size",
                    "backbone_name",
                    "neck_name",
                    "head_name",
                    "eigencam_target_layer",
                    "eigencam_compatible",
                    "checkpoint_path",
                    "description",
                ):
                    setattr(existing, field, cfg[field])
        db.commit()
    finally:
        db.close()
