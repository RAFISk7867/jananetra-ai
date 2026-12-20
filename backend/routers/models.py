"""Model registry status, architectural specs, comparison, and evaluation history endpoints."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.concurrency import run_in_threadpool
from sqlalchemy.orm import Session

from backend.config import get_settings
from backend.database import get_db
from backend.models import (
    BoundingBox,
    DetectionJob,
    DetectionResult,
    ModelConfig,
    ModelEvaluationRun,
    UploadedImage,
    User,
    UserActivity,
)
from backend.routers.detection import _build_detail_response
from backend.schemas import (
    ModelCompareRequest,
    ModelEvaluationRecord,
    ModelStatusItem,
)
from backend.security import get_current_user
from computer_vision.adapters import get_model_registry
from computer_vision.preprocessing import render_annotated_image

router = APIRouter(prefix="/api/models", tags=["Models & Comparison"])
settings = get_settings()


@router.get("", response_model=list[ModelStatusItem])
def list_models(db: Session = Depends(get_db)) -> list[ModelStatusItem]:
    registry = get_model_registry()
    configs = {c.model_key: c for c in db.query(ModelConfig).all()}
    items: list[ModelStatusItem] = []

    for adapter in registry.all_adapters():
        live = adapter.status_dict()
        cfg = configs.get(adapter.model_key)
        items.append(
            ModelStatusItem(
                model_key=adapter.model_key,
                display_name=adapter.display_name,
                architecture_family=cfg.architecture_family if cfg else adapter.architecture_family,
                input_size=cfg.input_size if cfg else adapter.input_size,
                backbone_name=cfg.backbone_name if cfg else "Custom PyTorch Backbone",
                neck_name=cfg.neck_name if cfg else "Multi-Scale Neck",
                head_name=cfg.head_name if cfg else "Detection Head",
                eigencam_target_layer=adapter.eigencam_target_layer,
                eigencam_compatible=adapter.eigencam_compatible,
                checkpoint_path=live["checkpoint_path"],
                weights_loaded=live["weights_loaded"],
                status=live["status"],
                device=live["device"],
                parameter_count=live["parameter_count"],
                missing_requirements=live["missing_requirements"],
                description=cfg.description if cfg else "",
            )
        )
    return items


@router.get("/status")
def models_status(db: Session = Depends(get_db)) -> dict:
    items = list_models(db=db)
    ready_count = sum(1 for item in items if item.weights_loaded)
    return {
        "models_ready_count": ready_count,
        "models_total_count": len(items),
        "all_ready": ready_count == len(items),
        "models": [item.model_dump() for item in items],
    }


@router.get("/evaluations", response_model=list[ModelEvaluationRecord])
def list_evaluations(db: Session = Depends(get_db)) -> list[ModelEvaluationRecord]:
    runs = (
        db.query(ModelEvaluationRun)
        .order_by(ModelEvaluationRun.created_at.desc())
        .limit(50)
        .all()
    )
    records: list[ModelEvaluationRecord] = []
    for run in runs:
        cm = None
        if run.confusion_matrix_json:
            try:
                cm = json.loads(run.confusion_matrix_json)
            except json.JSONDecodeError:
                cm = None
        records.append(
            ModelEvaluationRecord(
                id=run.id,
                model_key=run.model_key,
                dataset_name=run.dataset_name,
                dataset_split=run.dataset_split,
                num_images=run.num_images,
                num_ground_truth_boxes=run.num_ground_truth_boxes,
                precision_score=run.precision_score,
                recall_score=run.recall_score,
                f1_score=run.f1_score,
                map_50=run.map_50,
                map_50_95=run.map_50_95,
                mean_inference_time_ms=run.mean_inference_time_ms,
                confusion_matrix=cm,
                notes=run.notes,
                created_at=run.created_at,
            )
        )
    return records


@router.post("/compare")
async def compare_models(
    payload: ModelCompareRequest,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict:
    """
    Compare YOLOv12-DualAttn and RT-DETR-SwinDConv.
    If `image_id` is provided, runs genuine inference for every ready model on that image.
    Also returns measured evaluation metrics from DB (or empty / 'Not evaluated' if unavailable).
    """
    registry = get_model_registry()
    evaluations = list_evaluations(db=db)

    latest_eval_by_model: dict[str, Optional[dict]] = {
        "yolov12_dualattn": None,
        "rtdetr_swindconv": None,
    }
    for ev in evaluations:
        if ev.model_key in latest_eval_by_model and latest_eval_by_model[ev.model_key] is None:
            latest_eval_by_model[ev.model_key] = ev.model_dump()

    image_comparisons: dict[str, dict] = {}
    if payload.image_id:
        uploaded = (
            db.query(UploadedImage)
            .filter(UploadedImage.id == payload.image_id, UploadedImage.user_id == user.id)
            .first()
        )
        if uploaded is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Uploaded image not found.")
        img_path = Path(uploaded.storage_path)
        if not img_path.exists():
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Image file missing on disk.")

        for adapter in registry.all_adapters():
            if not adapter.weights_loaded:
                image_comparisons[adapter.model_key] = {
                    "status": "weights_missing",
                    "model_key": adapter.model_key,
                    "model_display_name": adapter.display_name,
                    "message": adapter.load_error,
                    "checkpoint_path": str(adapter.checkpoint_path),
                    "result": None,
                }
                continue

            job = DetectionJob(
                user_id=user.id,
                image_id=uploaded.id,
                model_key=adapter.model_key,
                confidence_threshold=payload.confidence_threshold,
                iou_threshold=payload.iou_threshold,
                small_object_tiling=payload.small_object_tiling,
                status="processing",
                started_at=datetime.now(timezone.utc),
            )
            db.add(job)
            db.commit()
            db.refresh(job)

            def _infer_one(adp=adapter, j_id=job.id):
                bgr = cv2.imread(str(img_path))
                out = adp.predict(
                    bgr_image=bgr,
                    conf_threshold=payload.confidence_threshold,
                    iou_threshold=payload.iou_threshold,
                    small_object_tiling=payload.small_object_tiling,
                    tile_size=settings.tile_size,
                    tile_overlap=settings.tile_overlap,
                )
                annotated = render_annotated_image(
                    bgr_image=bgr,
                    boxes_xyxy=out.boxes_xyxy,
                    scores=out.scores,
                    model_name=adp.display_name,
                )
                out_path = (settings.results_path / f"cmp_{j_id}.jpg").resolve()
                cv2.imwrite(str(out_path), annotated, [cv2.IMWRITE_JPEG_QUALITY, 94])
                return out, out_path

            output, out_path = await run_in_threadpool(_infer_one)
            scores = output.scores
            result = DetectionResult(
                job_id=job.id,
                shrimp_count=output.shrimp_count,
                mean_confidence=round(float(np.mean(scores)), 4) if len(scores) > 0 else None,
                min_confidence=round(float(np.min(scores)), 4) if len(scores) > 0 else None,
                max_confidence=round(float(np.max(scores)), 4) if len(scores) > 0 else None,
                inference_time_ms=output.inference_time_ms,
                preprocessing_time_ms=output.preprocessing_time_ms,
                annotated_image_path=str(out_path),
                image_width=output.image_width,
                image_height=output.image_height,
            )
            db.add(result)
            db.flush()
            for box, score in zip(output.boxes_xyxy, output.scores):
                x1, y1, x2, y2 = [float(v) for v in box]
                db.add(
                    BoundingBox(
                        result_id=result.id,
                        class_id=0,
                        class_name="post_larval_shrimp",
                        confidence=float(score),
                        x_min=x1,
                        y_min=y1,
                        x_max=x2,
                        y_max=y2,
                        area_px=max(0.0, x2 - x1) * max(0.0, y2 - y1),
                    )
                )
            job.status = "completed"
            job.completed_at = datetime.now(timezone.utc)
            db.commit()
            db.refresh(job)
            image_comparisons[adapter.model_key] = {
                "status": "completed",
                "model_key": adapter.model_key,
                "model_display_name": adapter.display_name,
                "result": _build_detail_response(job).model_dump(),
            }

        db.add(
            UserActivity(
                user_id=user.id,
                action_type="model_comparison",
                entity_type="uploaded_image",
                entity_id=uploaded.id,
                summary=f"Ran side-by-side model comparison on '{uploaded.original_filename}'.",
            )
        )
        db.commit()

    return {
        "models": [m.model_dump() for m in list_models(db=db)],
        "evaluations": latest_eval_by_model,
        "image_comparisons": image_comparisons,
    }
