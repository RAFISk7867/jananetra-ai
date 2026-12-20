"""
Genuine object detection evaluation metrics (Precision, Recall, F1, mAP@0.5,
mAP@0.5:0.95, and Confusion Matrix) calculated strictly from predictions vs ground truth.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np


@dataclass
class ImagePredictionRecord:
    image_id: str
    pred_boxes: np.ndarray  # [N, 4] xyxy
    pred_scores: np.ndarray  # [N]
    gt_boxes: np.ndarray  # [M, 4] xyxy


def compute_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU between [N, 4] and [M, 4] xyxy boxes."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)

    ax1, ay1, ax2, ay2 = np.split(boxes_a, 4, axis=1)
    bx1, by1, bx2, by2 = np.split(boxes_b, 4, axis=1)

    ix1 = np.maximum(ax1, bx1.T)
    iy1 = np.maximum(ay1, by1.T)
    ix2 = np.minimum(ax2, bx2.T)
    iy2 = np.minimum(ay2, by2.T)

    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    area_a = np.maximum(0.0, ax2 - ax1) * np.maximum(0.0, ay2 - ay1)
    area_b = np.maximum(0.0, bx2 - bx1) * np.maximum(0.0, by2 - by1)
    union = area_a + area_b.T - inter
    return np.where(union > 0, inter / union, 0.0).astype(np.float32)


def _match_at_iou(
    records: List[ImagePredictionRecord],
    iou_threshold: float,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Return sorted prediction scores, binary TP flags, and total GT count."""
    all_scores: list[float] = []
    all_tp: list[int] = []
    total_gt = 0

    for rec in records:
        total_gt += len(rec.gt_boxes)
        if len(rec.pred_boxes) == 0:
            continue

        order = np.argsort(-rec.pred_scores)
        p_boxes = rec.pred_boxes[order]
        p_scores = rec.pred_scores[order]

        if len(rec.gt_boxes) == 0:
            all_scores.extend(p_scores.tolist())
            all_tp.extend([0] * len(p_scores))
            continue

        ious = compute_iou_matrix(p_boxes, rec.gt_boxes)
        matched_gt = set()

        for i in range(len(p_boxes)):
            best_j = int(np.argmax(ious[i]))
            best_iou = float(ious[i, best_j])
            all_scores.append(float(p_scores[i]))
            if best_iou >= iou_threshold and best_j not in matched_gt:
                matched_gt.add(best_j)
                all_tp.append(1)
            else:
                all_tp.append(0)

    if not all_scores:
        return np.zeros((0,), dtype=np.float32), np.zeros((0,), dtype=np.int32), total_gt

    scores_arr = np.array(all_scores, dtype=np.float32)
    tp_arr = np.array(all_tp, dtype=np.int32)
    sort_idx = np.argsort(-scores_arr)
    return scores_arr[sort_idx], tp_arr[sort_idx], total_gt


def compute_ap(tp_sorted: np.ndarray, total_gt: int) -> float:
    """Compute area under precision-recall curve using continuous monotonic interpolation."""
    if total_gt == 0 or len(tp_sorted) == 0:
        return 0.0

    fp_sorted = 1 - tp_sorted
    tp_cum = np.cumsum(tp_sorted).astype(np.float64)
    fp_cum = np.cumsum(fp_sorted).astype(np.float64)

    recalls = tp_cum / float(total_gt)
    precisions = tp_cum / np.maximum(tp_cum + fp_cum, 1e-12)

    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([1.0], precisions, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])

    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def evaluate_detections(records: List[ImagePredictionRecord]) -> Dict[str, object]:
    """Calculate Precision, Recall, F1, mAP@0.50, mAP@0.50:0.95, and Confusion Matrix."""
    _, tp_50, total_gt = _match_at_iou(records, iou_threshold=0.50)

    tp_count = int(tp_50.sum())
    fp_count = int(len(tp_50) - tp_count)
    fn_count = int(max(0, total_gt - tp_count))

    precision = float(tp_count / (tp_count + fp_count)) if (tp_count + fp_count) > 0 else 0.0
    recall = float(tp_count / total_gt) if total_gt > 0 else 0.0
    f1 = (
        float(2 * precision * recall / (precision + recall))
        if (precision + recall) > 0
        else 0.0
    )

    map_50 = compute_ap(tp_50, total_gt)
    aps: list[float] = []
    for thr in np.linspace(0.50, 0.95, 10):
        _, tp_thr, gt_thr = _match_at_iou(records, iou_threshold=float(thr))
        aps.append(compute_ap(tp_thr, gt_thr))
    map_50_95 = float(np.mean(aps)) if aps else 0.0

    return {
        "num_images": len(records),
        "num_ground_truth_boxes": total_gt,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
        "map_50": round(map_50, 4),
        "map_50_95": round(map_50_95, 4),
        "confusion_matrix": {
            "labels": ["Post-Larval Shrimp", "Background"],
            "true_positives": tp_count,
            "false_positives": fp_count,
            "false_negatives": fn_count,
            "true_negatives": None,  # Object detection has unbounded background regions
        },
    }
