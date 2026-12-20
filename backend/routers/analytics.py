"""Real database-backed analytics endpoints for overview, trends, and model performance."""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, Depends, Query
from sqlalchemy import func
from sqlalchemy.orm import Session

from backend.database import get_db
from backend.models import (
    DetectionJob,
    DetectionResult,
    ModelEvaluationRun,
    UploadedImage,
    User,
    UserActivity,
)
from backend.routers.detection import MODEL_NAMES
from backend.schemas import DetectionHistoryItem, OverviewAnalyticsResponse
from backend.security import get_current_user
from computer_vision.adapters import get_model_registry

router = APIRouter(prefix="/api/analytics", tags=["Analytics"])


@router.get("/overview", response_model=OverviewAnalyticsResponse)
def get_overview(
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> OverviewAnalyticsResponse:
    total_images = db.query(func.count(UploadedImage.id)).filter(UploadedImage.user_id == user.id).scalar() or 0
    total_jobs = db.query(func.count(DetectionJob.id)).filter(DetectionJob.user_id == user.id).scalar() or 0

    completed_results = (
        db.query(DetectionResult, DetectionJob)
        .join(DetectionJob, DetectionResult.job_id == DetectionJob.id)
        .filter(DetectionJob.user_id == user.id, DetectionJob.status == "completed")
        .all()
    )
    completed_count = len(completed_results)
    total_shrimp = sum(res.shrimp_count for res, _ in completed_results)
    avg_shrimp = round(total_shrimp / completed_count, 2) if completed_count > 0 else None
    avg_inf = (
        round(sum(res.inference_time_ms for res, _ in completed_results) / completed_count, 2)
        if completed_count > 0
        else None
    )

    # Model usage breakdown across all user jobs
    usage_rows = (
        db.query(DetectionJob.model_key, func.count(DetectionJob.id))
        .filter(DetectionJob.user_id == user.id)
        .group_by(DetectionJob.model_key)
        .all()
    )
    model_usage = [
        {
            "model_key": mk,
            "model_display_name": MODEL_NAMES.get(mk, mk),
            "job_count": cnt,
        }
        for mk, cnt in usage_rows
    ]

    recent_job_rows = (
        db.query(DetectionJob)
        .filter(DetectionJob.user_id == user.id)
        .order_by(DetectionJob.created_at.desc())
        .limit(6)
        .all()
    )
    recent_jobs = [
        DetectionHistoryItem(
            job_id=job.id,
            image_id=job.image_id,
            original_filename=job.image.original_filename,
            original_image_url=f"/media/uploads/{job.image.stored_filename}",
            annotated_image_url=(
                f"/media/results/{Path(job.result.annotated_image_path).name}"
                if job.result
                else None
            ),
            model_key=job.model_key,
            model_display_name=MODEL_NAMES.get(job.model_key, job.model_key),
            status=job.status,
            shrimp_count=job.result.shrimp_count if job.result else None,
            mean_confidence=job.result.mean_confidence if job.result else None,
            confidence_threshold=job.confidence_threshold,
            inference_time_ms=job.result.inference_time_ms if job.result else None,
            created_at=job.created_at,
        )
        for job in recent_job_rows
    ]

    activities = (
        db.query(UserActivity)
        .filter(UserActivity.user_id == user.id)
        .order_by(UserActivity.created_at.desc())
        .limit(10)
        .all()
    )
    recent_activity = [
        {
            "id": a.id,
            "action_type": a.action_type,
            "summary": a.summary,
            "created_at": a.created_at.isoformat(),
        }
        for a in activities
    ]

    adapters = get_model_registry().all_adapters()
    models_ready = sum(1 for a in adapters if a.weights_loaded)

    return OverviewAnalyticsResponse(
        total_images_uploaded=total_images,
        total_detection_jobs=total_jobs,
        completed_jobs=completed_count,
        total_shrimp_detected=total_shrimp,
        average_shrimp_per_image=avg_shrimp,
        average_inference_time_ms=avg_inf,
        models_ready_count=models_ready,
        models_total_count=len(adapters),
        model_usage=model_usage,
        recent_jobs=recent_jobs,
        recent_activity=recent_activity,
    )


@router.get("/trends")
def get_trends(
    days: int = Query(default=30, ge=1, le=365),
    model_key: Optional[str] = Query(default=None),
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict:
    cutoff = datetime.now(timezone.utc) - timedelta(days=days)
    query = (
        db.query(DetectionJob, DetectionResult)
        .outerjoin(DetectionResult, DetectionJob.id == DetectionResult.job_id)
        .filter(DetectionJob.user_id == user.id, DetectionJob.created_at >= cutoff)
    )
    if model_key:
        query = query.filter(DetectionJob.model_key == model_key)

    rows = query.order_by(DetectionJob.created_at.asc()).all()

    daily_map: dict[str, dict] = defaultdict(
        lambda: {"date": "", "jobs": 0, "completed_jobs": 0, "shrimp_detected": 0, "durations_ms": []}
    )
    count_buckets = {"0": 0, "1-10": 0, "11-25": 0, "26-50": 0, "51+": 0}

    for job, res in rows:
        day_str = job.created_at.strftime("%Y-%m-%d")
        bucket = daily_map[day_str]
        bucket["date"] = day_str
        bucket["jobs"] += 1
        if job.status == "completed" and res is not None:
            bucket["completed_jobs"] += 1
            bucket["shrimp_detected"] += res.shrimp_count
            bucket["durations_ms"].append(res.inference_time_ms)
            c = res.shrimp_count
            if c == 0:
                count_buckets["0"] += 1
            elif c <= 10:
                count_buckets["1-10"] += 1
            elif c <= 25:
                count_buckets["11-25"] += 1
            elif c <= 50:
                count_buckets["26-50"] += 1
            else:
                count_buckets["51+"] += 1

    daily_series = []
    for day in sorted(daily_map.keys()):
        item = daily_map[day]
        durs = item.pop("durations_ms")
        item["avg_duration_ms"] = round(sum(durs) / len(durs), 2) if durs else None
        daily_series.append(item)

    distribution = [
        {"range": label, "count": cnt} for label, cnt in count_buckets.items()
    ]
    return {
        "days": days,
        "model_key": model_key,
        "daily_series": daily_series,
        "count_distribution": distribution,
        "total_records": len(rows),
    }


@router.get("/model-performance")
def get_model_performance(
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict:
    # Observed runtime stats from real completed jobs for this user
    runtime_rows = (
        db.query(
            DetectionJob.model_key,
            func.count(DetectionResult.id),
            func.avg(DetectionResult.inference_time_ms),
            func.avg(DetectionResult.shrimp_count),
            func.avg(DetectionResult.mean_confidence),
        )
        .join(DetectionResult, DetectionJob.id == DetectionResult.job_id)
        .filter(DetectionJob.user_id == user.id, DetectionJob.status == "completed")
        .group_by(DetectionJob.model_key)
        .all()
    )
    runtime_stats = [
        {
            "model_key": mk,
            "model_display_name": MODEL_NAMES.get(mk, mk),
            "completed_jobs": int(cnt),
            "avg_inference_time_ms": round(float(avg_ms), 2) if avg_ms is not None else None,
            "avg_shrimp_count": round(float(avg_cnt), 2) if avg_cnt is not None else None,
            "avg_confidence": round(float(avg_conf), 4) if avg_conf is not None else None,
        }
        for mk, cnt, avg_ms, avg_cnt, avg_conf in runtime_rows
    ]

    # Measured ground-truth evaluations
    eval_rows = (
        db.query(ModelEvaluationRun)
        .order_by(ModelEvaluationRun.created_at.desc())
        .limit(20)
        .all()
    )
    evaluations = [
        {
            "id": r.id,
            "model_key": r.model_key,
            "model_display_name": MODEL_NAMES.get(r.model_key, r.model_key),
            "dataset_name": r.dataset_name,
            "precision_score": r.precision_score,
            "recall_score": r.recall_score,
            "f1_score": r.f1_score,
            "map_50": r.map_50,
            "map_50_95": r.map_50_95,
            "mean_inference_time_ms": r.mean_inference_time_ms,
            "created_at": r.created_at.isoformat(),
        }
        for r in eval_rows
    ]

    return {
        "runtime_stats": runtime_stats,
        "evaluations": evaluations,
    }
