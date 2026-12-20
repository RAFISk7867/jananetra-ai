"""Image upload, shrimp detection inference, counting, and detection history endpoints."""

from __future__ import annotations

import hashlib
import io
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile, status
from fastapi.concurrency import run_in_threadpool
from PIL import Image, UnidentifiedImageError
from sqlalchemy.orm import Session

from backend.config import get_settings
from backend.database import get_db
from backend.models import (
    BoundingBox,
    DetectionJob,
    DetectionResult,
    UploadedImage,
    User,
    UserActivity,
)
from backend.schemas import (
    BoundingBoxResponse,
    DetectionDetailResponse,
    DetectionHistoryItem,
    DetectionPredictRequest,
    UploadedImageResponse,
)
from backend.security import get_current_user
from computer_vision.adapters import ModelWeightsNotLoadedError, get_model_registry
from computer_vision.preprocessing import render_annotated_image

router = APIRouter(prefix="/api/detection", tags=["Shrimp Detection"])
settings = get_settings()

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
ALLOWED_MIME_TYPES = {
    "image/jpeg",
    "image/png",
    "image/webp",
    "image/bmp",
    "image/tiff",
}

MODEL_NAMES = {
    "yolov12_dualattn": "YOLOv12-DualAttn",
    "rtdetr_swindconv": "RT-DETR-SwinDConv",
    "baseline_convfpn": "Baseline Conv-FPN",
}


def _media_url(kind: str, stored_filename: str) -> str:
    return f"/media/{kind}/{Path(stored_filename).name}"


def _build_detail_response(job: DetectionJob) -> DetectionDetailResponse:
    img = job.image
    res = job.result
    boxes = (
        [
            BoundingBoxResponse(
                id=b.id,
                class_id=b.class_id,
                class_name=b.class_name,
                confidence=round(b.confidence, 4),
                x_min=round(b.x_min, 2),
                y_min=round(b.y_min, 2),
                x_max=round(b.x_max, 2),
                y_max=round(b.y_max, 2),
                area_px=round(b.area_px, 2),
            )
            for b in res.boxes
        ]
        if res
        else []
    )
    return DetectionDetailResponse(
        job_id=job.id,
        status=job.status,
        model_key=job.model_key,
        model_display_name=MODEL_NAMES.get(job.model_key, job.model_key),
        confidence_threshold=job.confidence_threshold,
        iou_threshold=job.iou_threshold,
        small_object_tiling=job.small_object_tiling,
        image_id=img.id,
        original_filename=img.original_filename,
        original_image_url=_media_url("uploads", img.stored_filename),
        annotated_image_url=_media_url("results", Path(res.annotated_image_path).name) if res else None,
        shrimp_count=res.shrimp_count if res else 0,
        mean_confidence=res.mean_confidence if res else None,
        min_confidence=res.min_confidence if res else None,
        max_confidence=res.max_confidence if res else None,
        inference_time_ms=res.inference_time_ms if res else 0.0,
        preprocessing_time_ms=res.preprocessing_time_ms if res else 0.0,
        image_width=res.image_width if res else img.width,
        image_height=res.image_height if res else img.height,
        boxes=boxes,
        error_message=job.error_message,
        created_at=job.created_at,
        completed_at=job.completed_at,
    )


@router.post("/upload", response_model=UploadedImageResponse, status_code=status.HTTP_201_CREATED)
async def upload_image(
    file: UploadFile = File(...),
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> UploadedImageResponse:
    original_name = Path(file.filename or "upload.png").name
    ext = Path(original_name).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file extension '{ext}'. Allowed: {', '.join(sorted(ALLOWED_EXTENSIONS))}.",
        )
    if file.content_type and file.content_type.lower() not in ALLOWED_MIME_TYPES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported MIME type '{file.content_type}'.",
        )

    raw_bytes = await file.read()
    max_bytes = settings.max_upload_size_mb * 1024 * 1024
    if not raw_bytes:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Uploaded file is empty.")
    if len(raw_bytes) > max_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File exceeds maximum allowed size of {settings.max_upload_size_mb} MB.",
        )

    try:
        with Image.open(io.BytesIO(raw_bytes)) as pil_img:
            pil_img.verify()
        with Image.open(io.BytesIO(raw_bytes)) as pil_img2:
            width, height = pil_img2.size
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is not a valid image.",
        ) from exc

    stored_filename = f"{uuid.uuid4().hex}{ext}"
    dest_path = (settings.upload_path / stored_filename).resolve()
    if not dest_path.is_relative_to(settings.upload_path.resolve()):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid upload path.")

    dest_path.write_bytes(raw_bytes)
    sha256_hash = hashlib.sha256(raw_bytes).hexdigest()

    record = UploadedImage(
        user_id=user.id,
        original_filename=original_name,
        stored_filename=stored_filename,
        storage_path=str(dest_path),
        content_type=file.content_type or "image/png",
        file_size_bytes=len(raw_bytes),
        width=width,
        height=height,
        sha256_hash=sha256_hash,
    )
    db.add(record)
    db.add(
        UserActivity(
            user_id=user.id,
            action_type="image_upload",
            entity_type="uploaded_image",
            entity_id=record.id,
            summary=f"Uploaded '{original_name}' ({width}x{height}px).",
        )
    )
    db.commit()
    db.refresh(record)

    return UploadedImageResponse(
        id=record.id,
        original_filename=record.original_filename,
        content_type=record.content_type,
        file_size_bytes=record.file_size_bytes,
        width=record.width,
        height=record.height,
        image_url=_media_url("uploads", record.stored_filename),
        created_at=record.created_at,
    )


@router.post("/predict", response_model=DetectionDetailResponse)
async def run_prediction(
    payload: DetectionPredictRequest,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> DetectionDetailResponse:
    uploaded = (
        db.query(UploadedImage)
        .filter(UploadedImage.id == payload.image_id, UploadedImage.user_id == user.id)
        .first()
    )
    if uploaded is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Uploaded image not found.")

    img_path = Path(uploaded.storage_path)
    if not img_path.exists():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Stored image file is missing on disk.")

    registry = get_model_registry()
    adapter = registry.get(payload.model_key)

    job = DetectionJob(
        user_id=user.id,
        image_id=uploaded.id,
        model_key=payload.model_key,
        confidence_threshold=payload.confidence_threshold,
        iou_threshold=payload.iou_threshold,
        small_object_tiling=payload.small_object_tiling,
        status="processing",
        started_at=datetime.now(timezone.utc),
    )
    db.add(job)
    db.commit()
    db.refresh(job)

    if not adapter.weights_loaded:
        job.status = "weights_missing"
        job.error_message = adapter.load_error
        job.completed_at = datetime.now(timezone.utc)
        db.commit()
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail={
                "code": "MODEL_WEIGHTS_MISSING",
                "model_key": adapter.model_key,
                "model_display_name": adapter.display_name,
                "checkpoint_path": str(adapter.checkpoint_path),
                "message": adapter.load_error,
                "job_id": job.id,
            },
        )

    def _run_cv_inference():
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            raise ValueError("Unable to decode uploaded image with OpenCV.")
        output = adapter.predict(
            bgr_image=bgr,
            conf_threshold=payload.confidence_threshold,
            iou_threshold=payload.iou_threshold,
            small_object_tiling=payload.small_object_tiling,
            tile_size=settings.tile_size,
            tile_overlap=settings.tile_overlap,
            macro_part_merge=payload.macro_part_merge,
        )
        annotated = render_annotated_image(
            bgr_image=bgr,
            boxes_xyxy=output.boxes_xyxy,
            scores=output.scores,
            model_name=adapter.display_name,
        )
        out_name = f"det_{job.id}.jpg"
        out_path = (settings.results_path / out_name).resolve()
        cv2.imwrite(str(out_path), annotated, [cv2.IMWRITE_JPEG_QUALITY, 94])
        return output, out_path

    try:
        output, out_path = await run_in_threadpool(_run_cv_inference)
    except ModelWeightsNotLoadedError as exc:
        job.status = "weights_missing"
        job.error_message = str(exc)
        job.completed_at = datetime.now(timezone.utc)
        db.commit()
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc
    except Exception as exc:
        job.status = "failed"
        job.error_message = str(exc)
        job.completed_at = datetime.now(timezone.utc)
        db.commit()
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Inference failed.") from exc

    scores = output.scores
    mean_conf = float(np.mean(scores)) if len(scores) > 0 else None
    min_conf = float(np.min(scores)) if len(scores) > 0 else None
    max_conf = float(np.max(scores)) if len(scores) > 0 else None

    result = DetectionResult(
        job_id=job.id,
        shrimp_count=output.shrimp_count,
        mean_confidence=round(mean_conf, 4) if mean_conf is not None else None,
        min_confidence=round(min_conf, 4) if min_conf is not None else None,
        max_confidence=round(max_conf, 4) if max_conf is not None else None,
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
        area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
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
                area_px=area,
            )
        )

    job.status = "completed"
    job.completed_at = datetime.now(timezone.utc)
    db.add(
        UserActivity(
            user_id=user.id,
            action_type="detection_completed",
            entity_type="detection_job",
            entity_id=job.id,
            summary=(
                f"Ran {adapter.display_name} on '{uploaded.original_filename}': "
                f"detected {output.shrimp_count} post-larval shrimp in {output.inference_time_ms:.1f} ms."
            ),
        )
    )
    db.commit()
    db.refresh(job)
    return _build_detail_response(job)


@router.get("/history", response_model=list[DetectionHistoryItem])
def list_history(
    model_key: Optional[str] = Query(default=None),
    search: Optional[str] = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> list[DetectionHistoryItem]:
    query = (
        db.query(DetectionJob)
        .join(UploadedImage, DetectionJob.image_id == UploadedImage.id)
        .filter(DetectionJob.user_id == user.id)
    )
    if model_key:
        query = query.filter(DetectionJob.model_key == model_key)
    if search:
        like_pat = f"%{search.strip()}%"
        query = query.filter(UploadedImage.original_filename.ilike(like_pat))

    jobs = query.order_by(DetectionJob.created_at.desc()).limit(limit).all()
    items: list[DetectionHistoryItem] = []
    for job in jobs:
        res = job.result
        items.append(
            DetectionHistoryItem(
                job_id=job.id,
                image_id=job.image_id,
                original_filename=job.image.original_filename,
                original_image_url=_media_url("uploads", job.image.stored_filename),
                annotated_image_url=(
                    _media_url("results", Path(res.annotated_image_path).name) if res else None
                ),
                model_key=job.model_key,
                model_display_name=MODEL_NAMES.get(job.model_key, job.model_key),
                status=job.status,
                shrimp_count=res.shrimp_count if res else None,
                mean_confidence=res.mean_confidence if res else None,
                confidence_threshold=job.confidence_threshold,
                inference_time_ms=res.inference_time_ms if res else None,
                created_at=job.created_at,
            )
        )
    return items


@router.get("/{job_id}", response_model=DetectionDetailResponse)
def get_detection_detail(
    job_id: str,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> DetectionDetailResponse:
    job = (
        db.query(DetectionJob)
        .filter(DetectionJob.id == job_id, DetectionJob.user_id == user.id)
        .first()
    )
    if job is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Detection record not found.")
    return _build_detail_response(job)


@router.delete("/{job_id}")
def delete_detection(
    job_id: str,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict:
    job = (
        db.query(DetectionJob)
        .filter(DetectionJob.id == job_id, DetectionJob.user_id == user.id)
        .first()
    )
    if job is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Detection record not found.")

    if job.result and job.result.annotated_image_path:
        out_file = Path(job.result.annotated_image_path)
        if out_file.exists():
            out_file.unlink(missing_ok=True)

    db.delete(job)
    db.add(
        UserActivity(
            user_id=user.id,
            action_type="detection_deleted",
            entity_type="detection_job",
            entity_id=job_id,
            summary=f"Deleted detection record {job_id[:8]}.",
        )
    )
    db.commit()
    return {"message": "Detection record deleted."}
