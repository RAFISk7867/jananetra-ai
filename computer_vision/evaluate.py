"""
Standalone Model Evaluation Script for Jananetra AI.
Runs a loaded checkpoint against a labeled YOLO validation dataset, computes genuine
Precision, Recall, F1-score, mAP@0.5, mAP@0.5:0.95, Confusion Matrix, and saves
the measured evaluation run to the database.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List

import cv2
import numpy as np

from backend.database import SessionLocal, init_db
from backend.models import ModelEvaluationRun
from computer_vision.adapters import get_model_registry
from computer_vision.dataset import IMAGE_EXTENSIONS, validate_yolo_dataset
from computer_vision.metrics import ImagePredictionRecord, evaluate_detections


def evaluate_model_on_dataset(
    model_key: str,
    dataset_dir: Path,
    dataset_name: str,
    split: str = "val",
    conf_threshold: float = 0.35,
    iou_threshold: float = 0.45,
    save_to_db: bool = True,
) -> dict:
    # Resolve Roboflow-style split folder (test/valid/val) automatically if present
    effective_dir = dataset_dir
    for candidate in (dataset_dir / split, dataset_dir / ("valid" if split == "val" else split)):
        if (candidate / "images").is_dir():
            effective_dir = candidate
            break
    report = validate_yolo_dataset(effective_dir)
    if not report.valid:
        raise RuntimeError(f"Invalid dataset at {effective_dir}: {report.warnings}")

    registry = get_model_registry()
    adapter = registry.get(model_key)
    adapter.try_load_weights()
    if not adapter.weights_loaded:
        raise RuntimeError(f"Cannot evaluate {model_key}: {adapter.load_error}")

    images_dir = effective_dir / "images"
    labels_dir = effective_dir / "labels"
    image_paths = sorted(
        [p for p in images_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]
    )

    records: List[ImagePredictionRecord] = []
    inf_times: list[float] = []

    for img_path in image_paths:
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            continue
        h, w = bgr.shape[:2]

        rel = img_path.relative_to(images_dir).with_suffix(".txt")
        label_path = labels_dir / rel
        gt_list: list[list[float]] = []
        if label_path.exists():
            with open(label_path, "r", encoding="utf-8") as fh:
                for raw in fh:
                    parts = raw.strip().split()
                    if len(parts) < 5:
                        continue
                    cx, cy, bw, bh = [float(v) for v in parts[1:5]]
                    gt_list.append([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h])

        gt_boxes = np.array(gt_list, dtype=np.float32).reshape(-1, 4)
        pred = adapter.predict(bgr, conf_threshold=conf_threshold, iou_threshold=iou_threshold)
        inf_times.append(pred.inference_time_ms)
        records.append(
            ImagePredictionRecord(
                image_id=img_path.name,
                pred_boxes=pred.boxes_xyxy,
                pred_scores=pred.scores,
                gt_boxes=gt_boxes,
            )
        )

    metrics = evaluate_detections(records)
    mean_inf = round(float(np.mean(inf_times)), 2) if inf_times else None
    metrics["mean_inference_time_ms"] = mean_inf
    metrics["fps"] = round(1000.0 / mean_inf, 2) if mean_inf and mean_inf > 0 else None
    abs_errs = [abs(len(r.pred_boxes) - len(r.gt_boxes)) for r in records]
    sq_errs = [(len(r.pred_boxes) - len(r.gt_boxes)) ** 2 for r in records]
    metrics["mae"] = round(float(np.mean(abs_errs)), 4) if abs_errs else None
    metrics["rmse"] = round(float(np.sqrt(np.mean(sq_errs))), 4) if sq_errs else None

    if save_to_db:
        init_db()
        db = SessionLocal()
        try:
            run = ModelEvaluationRun(
                model_key=model_key,
                dataset_name=dataset_name,
                dataset_split=split,
                num_images=metrics["num_images"],
                num_ground_truth_boxes=metrics["num_ground_truth_boxes"],
                precision_score=metrics["precision"],
                recall_score=metrics["recall"],
                f1_score=metrics["f1_score"],
                map_50=metrics["map_50"],
                map_50_95=metrics["map_50_95"],
                mean_inference_time_ms=mean_inf,
                confusion_matrix_json=json.dumps(metrics["confusion_matrix"]),
                notes=f"conf={conf_threshold}, iou={iou_threshold}",
            )
            db.add(run)
            db.commit()
        finally:
            db.close()

    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Jananetra AI shrimp detection model.")
    parser.add_argument("--model", required=True, choices=["yolov12_dualattn", "rtdetr_swindconv", "baseline_convfpn"])
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--name", default="aquaculture_val")
    parser.add_argument("--split", default="test")
    parser.add_argument("--conf", type=float, default=0.35)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--no-db", action="store_true")
    args = parser.parse_args()

    result = evaluate_model_on_dataset(
        model_key=args.model,
        dataset_dir=args.dataset,
        dataset_name=args.name,
        split=args.split,
        conf_threshold=args.conf,
        iou_threshold=args.iou,
        save_to_db=not args.no_db,
    )
    text = json.dumps(result, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
