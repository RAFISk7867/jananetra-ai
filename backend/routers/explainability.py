"""EigenCAM visual explainability endpoints."""

from __future__ import annotations

from pathlib import Path

import cv2
from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.concurrency import run_in_threadpool
from sqlalchemy.orm import Session

from backend.config import get_settings
from backend.database import get_db
from backend.models import ExplainabilityResult, UploadedImage, User, UserActivity
from backend.schemas import EigenCAMRequest, EigenCAMResponse
from backend.security import get_current_user
from computer_vision.adapters import ModelWeightsNotLoadedError, get_model_registry

router = APIRouter(prefix="/api/explainability", tags=["Explainability"])
settings = get_settings()


def _to_response(rec: ExplainabilityResult) -> EigenCAMResponse:
    return EigenCAMResponse(
        id=rec.id,
        image_id=rec.image_id,
        model_key=rec.model_key,
        target_layer=rec.target_layer,
        original_image_url=f"/media/uploads/{Path(rec.image_id).name}" if False else "",  # filled by caller
        heatmap_url=f"/media/results/{Path(rec.heatmap_path).name}",
        overlay_url=f"/media/results/{Path(rec.overlay_path).name}",
        generation_time_ms=rec.generation_time_ms,
        activation_summary=rec.activation_summary,
        created_at=rec.created_at,
    )


@router.post("/eigencam", response_model=EigenCAMResponse)
async def generate_eigencam(
    payload: EigenCAMRequest,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> EigenCAMResponse:
    uploaded = (
        db.query(UploadedImage)
        .filter(UploadedImage.id == payload.image_id, UploadedImage.user_id == user.id)
        .first()
    )
    if uploaded is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Uploaded image not found.")

    img_path = Path(uploaded.storage_path)
    if not img_path.exists():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Uploaded image file missing on disk.")

    adapter = get_model_registry().get(payload.model_key)
    if not adapter.weights_loaded:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail={
                "code": "MODEL_WEIGHTS_MISSING",
                "model_key": adapter.model_key,
                "model_display_name": adapter.display_name,
                "checkpoint_path": str(adapter.checkpoint_path),
                "message": (
                    f"EigenCAM requires loaded model weights for {adapter.display_name} "
                    f"so spatial activations reflect genuine learned features. {adapter.load_error}"
                ),
            },
        )

    def _run_cam():
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            raise ValueError("Unable to decode image.")
        cam_out = adapter.explain_eigencam(bgr)
        hm_name = f"cam_hm_{uploaded.id}_{adapter.model_key}.jpg"
        ov_name = f"cam_ov_{uploaded.id}_{adapter.model_key}.jpg"
        hm_path = (settings.results_path / hm_name).resolve()
        ov_path = (settings.results_path / ov_name).resolve()
        cv2.imwrite(str(hm_path), cam_out.heatmap_bgr, [cv2.IMWRITE_JPEG_QUALITY, 94])
        cv2.imwrite(str(ov_path), cam_out.overlay_bgr, [cv2.IMWRITE_JPEG_QUALITY, 94])
        return cam_out, hm_path, ov_path

    try:
        cam_out, hm_path, ov_path = await run_in_threadpool(_run_cam)
    except ModelWeightsNotLoadedError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc

    rec = ExplainabilityResult(
        user_id=user.id,
        image_id=uploaded.id,
        job_id=payload.job_id,
        model_key=adapter.model_key,
        target_layer=cam_out.target_layer,
        heatmap_path=str(hm_path),
        overlay_path=str(ov_path),
        generation_time_ms=cam_out.generation_time_ms,
        activation_summary=cam_out.activation_summary,
    )
    db.add(rec)
    db.add(
        UserActivity(
            user_id=user.id,
            action_type="eigencam_generated",
            entity_type="explainability_result",
            entity_id=rec.id,
            summary=f"Generated EigenCAM ({cam_out.target_layer}) for '{uploaded.original_filename}'.",
        )
    )
    db.commit()
    db.refresh(rec)

    return EigenCAMResponse(
        id=rec.id,
        image_id=rec.image_id,
        model_key=rec.model_key,
        target_layer=rec.target_layer,
        original_image_url=f"/media/uploads/{uploaded.stored_filename}",
        heatmap_url=f"/media/results/{hm_path.name}",
        overlay_url=f"/media/results/{ov_path.name}",
        generation_time_ms=rec.generation_time_ms,
        activation_summary=rec.activation_summary,
        created_at=rec.created_at,
    )


@router.get("/history", response_model=list[EigenCAMResponse])
def list_eigencam_history(
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> list[EigenCAMResponse]:
    rows = (
        db.query(ExplainabilityResult, UploadedImage)
        .join(UploadedImage, ExplainabilityResult.image_id == UploadedImage.id)
        .filter(ExplainabilityResult.user_id == user.id)
        .order_by(ExplainabilityResult.created_at.desc())
        .limit(30)
        .all()
    )
    return [
        EigenCAMResponse(
            id=rec.id,
            image_id=rec.image_id,
            model_key=rec.model_key,
            target_layer=rec.target_layer,
            original_image_url=f"/media/uploads/{img.stored_filename}",
            heatmap_url=f"/media/results/{Path(rec.heatmap_path).name}",
            overlay_url=f"/media/results/{Path(rec.overlay_path).name}",
            generation_time_ms=rec.generation_time_ms,
            activation_summary=rec.activation_summary,
            created_at=rec.created_at,
        )
        for rec, img in rows
    ]
