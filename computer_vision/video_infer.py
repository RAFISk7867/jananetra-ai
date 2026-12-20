"""
Frame-by-frame video shrimp detection utility.
NOTE: Frame-level detection counts are NOT unique shrimp population counts
unless a validated multi-object tracker & deduplicator is applied.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List

import cv2

from computer_vision.adapters import BaseShrimpDetectorAdapter, ModelWeightsNotLoadedError
from computer_vision.preprocessing import render_annotated_image


def run_video_inference(
    adapter: BaseShrimpDetectorAdapter,
    video_path: Path,
    output_path: Path,
    conf_threshold: float = 0.35,
    frame_stride: int = 5,
    max_frames: int = 120,
) -> Dict[str, Any]:
    if not adapter.weights_loaded:
        raise ModelWeightsNotLoadedError(
            adapter.load_error or f"Checkpoint for {adapter.model_key} is not loaded."
        )

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video file: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_video_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, max(fps / max(frame_stride, 1), 1.0), (width, height))

    t0 = time.perf_counter()
    frame_idx = 0
    processed = 0
    frame_counts: List[Dict[str, Any]] = []

    try:
        while processed < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_idx % max(frame_stride, 1) == 0:
                pred = adapter.predict(frame, conf_threshold=conf_threshold, small_object_tiling=False)
                annotated = render_annotated_image(frame, pred.boxes_xyxy, pred.scores, pred.model_display_name)
                writer.write(annotated)
                frame_counts.append(
                    {
                        "frame_index": frame_idx,
                        "frame_level_count": int(pred.shrimp_count),
                        "inference_time_ms": round(pred.inference_time_ms, 2),
                    }
                )
                processed += 1
            frame_idx += 1
    finally:
        cap.release()
        writer.release()

    counts_only = [f["frame_level_count"] for f in frame_counts]
    return {
        "model_key": adapter.model_key,
        "output_video_path": str(output_path),
        "total_video_frames": total_video_frames,
        "processed_frames": processed,
        "frame_stride": frame_stride,
        "mean_frame_level_count": round(sum(counts_only) / max(len(counts_only), 1), 2),
        "max_frame_level_count": max(counts_only) if counts_only else 0,
        "min_frame_level_count": min(counts_only) if counts_only else 0,
        "unique_population_note": (
            "Reported counts are per-frame detections and NOT unique shrimp population totals. "
            "Multi-object tracking and deduplication are required for unique counting."
        ),
        "processing_time_seconds": round(time.perf_counter() - t0, 2),
        "frames": frame_counts,
    }
