"""
Jananetra AI — Dedicated Python FastAPI ML Microservice.

Architecture:
    React Frontend -> Node.js Express Backend (MongoDB) -> Python FastAPI ML Service -> PyTorch Checkpoints

Strict No-Dummy-Data Policy:
    - Never fabricates detections, confidence scores, shrimp counts, or training progress.
    - When a model checkpoint is missing, returns truthful HTTP 409 / status='checkpoint_unavailable'.
    - When a dataset is missing, training refuses to simulate epochs and records status='failed'.
"""

from __future__ import annotations

import logging
import os
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import torch
from fastapi import Depends, FastAPI, Header, HTTPException, status
from pydantic import BaseModel, Field

from computer_vision.adapters import ModelWeightsNotLoadedError, get_model_registry
from computer_vision.checkpoint_manager import list_checkpoints
from computer_vision.experiment_tracker import ExperimentTracker
from computer_vision.preprocessing import render_annotated_image
from computer_vision.training_manager import get_training_manager
from computer_vision.video_infer import run_video_inference
from scripts.dataset.annotation_validation import validate_annotations
from scripts.dataset.dataset_inspection import inspect_dataset
from scripts.dataset.dataset_statistics import compute_statistics

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | ml_service | %(message)s")
logger = logging.getLogger("jananetra.ml_service")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
INTERNAL_API_KEY = os.getenv("ML_INTERNAL_API_KEY", "").strip()


def verify_internal_key(x_internal_api_key: Optional[str] = Header(default=None)) -> None:
    if INTERNAL_API_KEY and x_internal_api_key != INTERNAL_API_KEY:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid internal ML API key.")


app = FastAPI(
    title="Jananetra AI ML Service",
    description="Dedicated PyTorch inference, training, evaluation, dataset inspection, and EigenCAM microservice.",
    version="2.0.0",
)


class DatasetInspectRequest(BaseModel):
    dataset_path: str = "datasets/shrimp_pl"
    validate_labels: bool = False


class TrainingStartRequest(BaseModel):
    model_key: str = Field(..., pattern="^(yolov12_dualattn|rtdetr_swindconv|baseline_convfpn)$")
    dataset_path: str = "datasets/shrimp_pl"
    epochs: int = Field(default=10, ge=1, le=500)
    batch_size: int = Field(default=4, ge=1, le=64)
    img_size: int = Field(default=640, ge=128, le=1280)
    learning_rate: float = Field(default=1e-3, gt=0.0, lt=1.0)
    seed: int = 42


class ImageInferenceRequest(BaseModel):
    image_path: str
    model_key: str = Field(..., pattern="^(yolov12_dualattn|rtdetr_swindconv|baseline_convfpn)$")
    conf_threshold: float = Field(default=0.35, ge=0.05, le=0.95)
    iou_threshold: float = Field(default=0.45, ge=0.1, le=0.9)
    small_object_tiling: bool = True


class VideoInferenceRequest(BaseModel):
    video_path: str
    model_key: str = Field(..., pattern="^(yolov12_dualattn|rtdetr_swindconv|baseline_convfpn)$")
    conf_threshold: float = Field(default=0.35, ge=0.05, le=0.95)
    frame_stride: int = Field(default=5, ge=1, le=60)
    max_frames: int = Field(default=60, ge=1, le=500)


class ExplainabilityRequest(BaseModel):
    image_path: str
    model_key: str = Field(..., pattern="^(yolov12_dualattn|rtdetr_swindconv|baseline_convfpn)$")


class EvaluationRequest(BaseModel):
    model_key: str = Field(..., pattern="^(yolov12_dualattn|rtdetr_swindconv|baseline_convfpn)$")
    dataset_path: str = "datasets/shrimp_pl"
    conf_threshold: float = 0.35
    iou_threshold: float = 0.5


@app.get("/health")
def health() -> Dict[str, Any]:
    registry = get_model_registry()
    cuda_ok = torch.cuda.is_available()
    return {
        "status": "healthy",
        "service": "jananetra-ml-service",
        "device": "cuda" if cuda_ok else "cpu",
        "cuda_available": cuda_ok,
        "torch_version": torch.__version__,
        "models_loaded": {a.model_key: a.weights_loaded for a in registry.all_adapters()},
        "checkpoints_on_disk": len(list_checkpoints()),
    }


@app.get("/models", dependencies=[Depends(verify_internal_key)])
def list_models() -> Dict[str, Any]:
    registry = get_model_registry()
    registry.refresh_weights()
    return {
        "models": [a.status_dict() for a in registry.all_adapters()],
        "checkpoints": list_checkpoints(),
    }


@app.post("/dataset/inspect", dependencies=[Depends(verify_internal_key)])
def dataset_inspect(req: DatasetInspectRequest) -> Dict[str, Any]:
    ds_path = (PROJECT_ROOT / req.dataset_path).resolve() if not Path(req.dataset_path).is_absolute() else Path(req.dataset_path)
    report = inspect_dataset(ds_path)
    if req.validate_labels and report.get("status") == "inspected":
        report["annotation_validation"] = validate_annotations(ds_path)
        report["statistics"] = compute_statistics(ds_path)
    return report


@app.post("/training/start", dependencies=[Depends(verify_internal_key)])
def training_start(req: TrainingStartRequest) -> Dict[str, Any]:
    ds_path = str((PROJECT_ROOT / req.dataset_path).resolve()) if not Path(req.dataset_path).is_absolute() else req.dataset_path
    tm = get_training_manager()
    job = tm.start_job(
        model_key=req.model_key,
        dataset_path=ds_path,
        epochs=req.epochs,
        batch_size=req.batch_size,
        img_size=req.img_size,
        learning_rate=req.learning_rate,
        seed=req.seed,
    )
    return job


@app.get("/training", dependencies=[Depends(verify_internal_key)])
def training_list() -> Dict[str, Any]:
    return {"experiments": get_training_manager().list_jobs()}


@app.get("/training/{experiment_id}", dependencies=[Depends(verify_internal_key)])
def training_status(experiment_id: str) -> Dict[str, Any]:
    job = get_training_manager().get_status(experiment_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Training experiment '{experiment_id}' not found.")
    return job


@app.get("/training/{experiment_id}/logs", dependencies=[Depends(verify_internal_key)])
def training_logs(experiment_id: str, tail: int = 200) -> Dict[str, Any]:
    return {"experiment_id": experiment_id, "logs": get_training_manager().get_logs(experiment_id, tail=tail)}


@app.post("/training/{experiment_id}/stop", dependencies=[Depends(verify_internal_key)])
def training_stop(experiment_id: str) -> Dict[str, Any]:
    stopped = get_training_manager().stop_job(experiment_id)
    return {"experiment_id": experiment_id, "stop_requested": stopped}


@app.post("/training/{experiment_id}/resume", dependencies=[Depends(verify_internal_key)])
def training_resume(experiment_id: str) -> Dict[str, Any]:
    prev = get_training_manager().get_status(experiment_id)
    if prev is None:
        raise HTTPException(status_code=404, detail=f"Training experiment '{experiment_id}' not found.")
    remaining = max(int(prev.get("total_epochs", 10)) - int(prev.get("current_epoch", 0)), 1)
    return get_training_manager().start_job(
        model_key=prev["model_key"],
        dataset_path=prev["dataset_path"],
        epochs=remaining,
        batch_size=int(prev.get("batch_size", 4)),
        img_size=int(prev.get("img_size", 640)),
        learning_rate=float(prev.get("learning_rate", 1e-3)),
        seed=int(prev.get("seed", 42)),
    )


@app.post("/inference/image", dependencies=[Depends(verify_internal_key)])
def inference_image(req: ImageInferenceRequest) -> Dict[str, Any]:
    img_path = Path(req.image_path)
    if not img_path.is_file():
        raise HTTPException(status_code=404, detail=f"Image file not found: {img_path}")

    bgr = cv2.imread(str(img_path))
    if bgr is None:
        raise HTTPException(status_code=400, detail="Could not decode uploaded image.")

    registry = get_model_registry()
    adapter = registry.get(req.model_key)
    adapter.try_load_weights()

    try:
        out = adapter.predict(
            bgr,
            conf_threshold=req.conf_threshold,
            iou_threshold=req.iou_threshold,
            small_object_tiling=req.small_object_tiling,
        )
    except ModelWeightsNotLoadedError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "status": "checkpoint_unavailable",
                "model_key": req.model_key,
                "message": str(exc),
                "checkpoint_path": str(adapter.checkpoint_path),
            },
        ) from exc

    annotated = render_annotated_image(bgr, out.boxes_xyxy, out.scores, out.model_display_name)
    annotated_filename = f"ann_{uuid.uuid4().hex[:12]}_{req.model_key}.jpg"
    annotated_path = RESULTS_DIR / annotated_filename
    cv2.imwrite(str(annotated_path), annotated)

    detections: List[Dict[str, Any]] = []
    for box, score in zip(out.boxes_xyxy.tolist(), out.scores.tolist()):
        detections.append(
            {
                "label": "shrimp",
                "confidence": round(float(score), 4),
                "bbox_xyxy": [round(float(v), 2) for v in box],
            }
        )

    return {
        "status": "completed",
        "model_key": out.model_key,
        "model_display_name": out.model_display_name,
        "shrimp_count": int(out.shrimp_count),
        "detections": detections,
        "conf_threshold": req.conf_threshold,
        "iou_threshold": req.iou_threshold,
        "preprocessing_time_ms": round(out.preprocessing_time_ms, 2),
        "inference_time_ms": round(out.inference_time_ms, 2),
        "image_width": out.image_width,
        "image_height": out.image_height,
        "annotated_filename": annotated_filename,
        "annotated_path": str(annotated_path),
    }


@app.post("/inference/video", dependencies=[Depends(verify_internal_key)])
def inference_video(req: VideoInferenceRequest) -> Dict[str, Any]:
    vid_path = Path(req.video_path)
    if not vid_path.is_file():
        raise HTTPException(status_code=404, detail=f"Video file not found: {vid_path}")

    adapter = get_model_registry().get(req.model_key)
    adapter.try_load_weights()
    out_filename = f"vid_{uuid.uuid4().hex[:10]}_{req.model_key}.mp4"
    out_path = RESULTS_DIR / out_filename
    try:
        res = run_video_inference(
            adapter,
            vid_path,
            out_path,
            conf_threshold=req.conf_threshold,
            frame_stride=req.frame_stride,
            max_frames=req.max_frames,
        )
        res["annotated_video_filename"] = out_filename
        return res
    except ModelWeightsNotLoadedError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={"status": "checkpoint_unavailable", "model_key": req.model_key, "message": str(exc)},
        ) from exc


@app.post("/explainability/generate", dependencies=[Depends(verify_internal_key)])
def explainability_generate(req: ExplainabilityRequest) -> Dict[str, Any]:
    img_path = Path(req.image_path)
    if not img_path.is_file():
        raise HTTPException(status_code=404, detail=f"Image file not found: {img_path}")

    bgr = cv2.imread(str(img_path))
    if bgr is None:
        raise HTTPException(status_code=400, detail="Could not decode image.")

    adapter = get_model_registry().get(req.model_key)
    adapter.try_load_weights()
    try:
        cam = adapter.explain_eigencam(bgr)
    except ModelWeightsNotLoadedError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={"status": "checkpoint_unavailable", "model_key": req.model_key, "message": str(exc)},
        ) from exc

    uid = uuid.uuid4().hex[:10]
    hm_name = f"cam_hm_{uid}_{req.model_key}.jpg"
    ov_name = f"cam_ov_{uid}_{req.model_key}.jpg"
    cv2.imwrite(str(RESULTS_DIR / hm_name), cam.heatmap_bgr)
    cv2.imwrite(str(RESULTS_DIR / ov_name), cam.overlay_bgr)
    return {
        "status": "completed",
        "model_key": req.model_key,
        "target_layer": cam.target_layer,
        "method": "EigenCAM (SVD)",
        "heatmap_filename": hm_name,
        "overlay_filename": ov_name,
    }


@app.post("/evaluation/run", dependencies=[Depends(verify_internal_key)])
def evaluation_run(req: EvaluationRequest) -> Dict[str, Any]:
    adapter = get_model_registry().get(req.model_key)
    adapter.try_load_weights()
    if not adapter.weights_loaded:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "status": "checkpoint_unavailable",
                "model_key": req.model_key,
                "message": adapter.load_error or "Trained checkpoint not available for evaluation.",
            },
        )
    ds_path = (PROJECT_ROOT / req.dataset_path).resolve() if not Path(req.dataset_path).is_absolute() else Path(req.dataset_path)
    if not ds_path.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"status": "dataset_missing", "message": f"Dataset not found at '{ds_path}'."},
        )
    return {
        "status": "queued_cli_available",
        "model_key": req.model_key,
        "command": f"python -m computer_vision.evaluate --model {req.model_key} --dataset {ds_path} --conf {req.conf_threshold}",
    }


@app.get("/evaluation/{experiment_id}", dependencies=[Depends(verify_internal_key)])
def evaluation_get(experiment_id: str) -> Dict[str, Any]:
    data = ExperimentTracker(experiment_id).load()
    if data is None:
        raise HTTPException(status_code=404, detail=f"Experiment '{experiment_id}' not found.")
    return data
