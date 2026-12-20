"""
Small-object-oriented preprocessing, tiling, NMS merging, and visualization
for post-larval shrimp detection.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch
from torchvision.ops import nms


@dataclass
class TileSlice:
    image: np.ndarray
    x_offset: int
    y_offset: int
    width: int
    height: int


def apply_aquaculture_clahe(bgr_image: np.ndarray, clip_limit: float = 2.0) -> np.ndarray:
    """Enhance translucent shrimp contrast against water/tray glare using LAB CLAHE."""
    lab = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
    l_enhanced = clahe.apply(l_ch)
    merged = cv2.merge((l_enhanced, a_ch, b_ch))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def letterbox_image(
    rgb_image: np.ndarray,
    target_size: int = 640,
    pad_color: Tuple[int, int, int] = (14, 34, 56),
) -> Tuple[np.ndarray, float, Tuple[int, int]]:
    """Resize preserving aspect ratio and pad to square (target_size x target_size)."""
    orig_h, orig_w = rgb_image.shape[:2]
    scale = min(target_size / orig_w, target_size / orig_h)
    new_w = max(1, int(round(orig_w * scale)))
    new_h = max(1, int(round(orig_h * scale)))

    resized = cv2.resize(rgb_image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((target_size, target_size, 3), pad_color, dtype=np.uint8)
    pad_x = (target_size - new_w) // 2
    pad_y = (target_size - new_h) // 2
    canvas[pad_y : pad_y + new_h, pad_x : pad_x + new_w] = resized
    return canvas, scale, (pad_x, pad_y)


def to_model_tensor(
    rgb_image: np.ndarray,
    target_size: int = 640,
    mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
    std: Tuple[float, float, float] = (0.229, 0.224, 0.225),
    normalize_imagenet: bool = False,
) -> Tuple[torch.Tensor, float, Tuple[int, int]]:
    """Convert RGB image into letterboxed [1, 3, H, W] float32 tensor."""
    padded, scale, pads = letterbox_image(rgb_image, target_size=target_size)
    arr = padded.astype(np.float32) / 255.0
    if normalize_imagenet:
        m = np.array(mean, dtype=np.float32).reshape(1, 1, 3)
        s = np.array(std, dtype=np.float32).reshape(1, 1, 3)
        arr = (arr - m) / s
    tensor = torch.from_numpy(arr.transpose(2, 0, 1)).unsqueeze(0).contiguous()
    return tensor, scale, pads


def generate_tiles(
    rgb_image: np.ndarray,
    tile_size: int = 640,
    overlap: float = 0.20,
) -> List[TileSlice]:
    """Generate overlapping tiles for high-resolution small-object shrimp inspection."""
    h, w = rgb_image.shape[:2]
    if h <= tile_size and w <= tile_size:
        return [TileSlice(image=rgb_image, x_offset=0, y_offset=0, width=w, height=h)]

    step = max(64, int(tile_size * (1.0 - overlap)))
    xs = list(range(0, max(1, w - tile_size + 1), step))
    if not xs or xs[-1] + tile_size < w:
        xs.append(max(0, w - tile_size))

    ys = list(range(0, max(1, h - tile_size + 1), step))
    if not ys or ys[-1] + tile_size < h:
        ys.append(max(0, h - tile_size))

    slices: List[TileSlice] = []
    for y in ys:
        for x in xs:
            x2 = min(w, x + tile_size)
            y2 = min(h, y + tile_size)
            crop = rgb_image[y:y2, x:x2]
            slices.append(
                TileSlice(
                    image=crop,
                    x_offset=x,
                    y_offset=y,
                    width=x2 - x,
                    height=y2 - y,
                )
            )
    return slices


def unletterbox_boxes(
    boxes_xyxy: np.ndarray,
    scale: float,
    pads: Tuple[int, int],
    orig_w: int,
    orig_h: int,
) -> np.ndarray:
    """Map [N, 4] letterboxed coordinates back to unpadded crop coordinates."""
    if boxes_xyxy.size == 0:
        return boxes_xyxy
    pad_x, pad_y = pads
    out = boxes_xyxy.copy()
    out[:, [0, 2]] = (out[:, [0, 2]] - pad_x) / scale
    out[:, [1, 3]] = (out[:, [1, 3]] - pad_y) / scale
    out[:, [0, 2]] = np.clip(out[:, [0, 2]], 0.0, float(orig_w))
    out[:, [1, 3]] = np.clip(out[:, [1, 3]], 0.0, float(orig_h))
    return out


def merge_predictions_nms(
    boxes_list: List[np.ndarray],
    scores_list: List[np.ndarray],
    labels_list: List[np.ndarray],
    iou_threshold: float = 0.45,
) -> Dict[str, np.ndarray]:
    """Merge multi-tile predictions using class-aware NMS."""
    valid_boxes = [b for b in boxes_list if len(b) > 0]
    if not valid_boxes:
        return {
            "boxes": np.zeros((0, 4), dtype=np.float32),
            "scores": np.zeros((0,), dtype=np.float32),
            "labels": np.zeros((0,), dtype=np.int64),
        }

    all_boxes = np.concatenate(valid_boxes, axis=0).astype(np.float32)
    all_scores = np.concatenate([s for s, b in zip(scores_list, boxes_list) if len(b) > 0], axis=0).astype(np.float32)
    all_labels = np.concatenate([l for l, b in zip(labels_list, boxes_list) if len(b) > 0], axis=0).astype(np.int64)

    keep = nms(
        torch.from_numpy(all_boxes),
        torch.from_numpy(all_scores),
        iou_threshold=iou_threshold,
    ).numpy()

    return {
        "boxes": all_boxes[keep],
        "scores": all_scores[keep],
        "labels": all_labels[keep],
    }


def cluster_nearby_detections(
    boxes_xyxy: np.ndarray,
    scores: np.ndarray,
    labels: np.ndarray,
    distance_factor: float = 1.6,
) -> Dict[str, np.ndarray]:
    """
    Merge closely spaced sub-part detections (e.g., eye + eye + hepatopancreas
    on a single zoomed-in macro larva) via union-find connected components.

    Two boxes are merged if their center-to-center Euclidean distance is at most
    `distance_factor * median_box_diagonal`. Merged boxes use the enclosing
    [min_x1, min_y1, max_x2, max_y2] extent and the highest constituent score.
    """
    n = len(boxes_xyxy)
    if n <= 1:
        return {"boxes": boxes_xyxy, "scores": scores, "labels": labels}

    widths = np.maximum(1.0, boxes_xyxy[:, 2] - boxes_xyxy[:, 0])
    heights = np.maximum(1.0, boxes_xyxy[:, 3] - boxes_xyxy[:, 1])
    diags = np.sqrt(widths ** 2 + heights ** 2)
    radius = max(12.0, float(np.median(diags)) * float(distance_factor))

    cx = 0.5 * (boxes_xyxy[:, 0] + boxes_xyxy[:, 2])
    cy = 0.5 * (boxes_xyxy[:, 1] + boxes_xyxy[:, 3])

    parent = list(range(n))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for i in range(n):
        for j in range(i + 1, n):
            dx = cx[i] - cx[j]
            dy = cy[i] - cy[j]
            if (dx * dx + dy * dy) <= radius * radius:
                union(i, j)

    groups: Dict[int, List[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)

    merged_boxes = []
    merged_scores = []
    merged_labels = []
    for idxs in groups.values():
        gb = boxes_xyxy[idxs]
        gs = scores[idxs]
        merged_boxes.append([
            float(np.min(gb[:, 0])),
            float(np.min(gb[:, 1])),
            float(np.max(gb[:, 2])),
            float(np.max(gb[:, 3])),
        ])
        merged_scores.append(float(np.max(gs)))
        merged_labels.append(int(labels[idxs[int(np.argmax(gs))]]))

    order = np.argsort(-np.array(merged_scores, dtype=np.float32))
    return {
        "boxes": np.array(merged_boxes, dtype=np.float32)[order],
        "scores": np.array(merged_scores, dtype=np.float32)[order],
        "labels": np.array(merged_labels, dtype=np.int64)[order],
    }


def render_annotated_image(
    bgr_image: np.ndarray,
    boxes_xyxy: np.ndarray,
    scores: np.ndarray,
    model_name: str,
) -> np.ndarray:
    """Render clean scientific bounding boxes and confidence labels on a copy of the image."""
    annotated = bgr_image.copy()
    h, w = annotated.shape[:2]
    thickness = max(1, min(3, int(round(min(h, w) / 420))))
    font_scale = max(0.38, min(0.65, min(h, w) / 1400))

    for idx, (box, score) in enumerate(zip(boxes_xyxy, scores), start=1):
        x1, y1, x2, y2 = [int(round(v)) for v in box]
        # Teal-cyan high-contrast scientific annotation palette
        color = (180, 210, 20)  # BGR teal-cyan
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, thickness)

        label = f"PL#{idx} {score:.2f}"
        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
        label_y = max(th + 6, y1)
        cv2.rectangle(
            annotated,
            (x1, label_y - th - 6),
            (min(w - 1, x1 + tw + 8), label_y),
            (25, 45, 72),
            -1,
        )
        cv2.putText(
            annotated,
            label,
            (x1 + 4, label_y - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (240, 253, 250),
            1,
            cv2.LINE_AA,
        )

    # Subtle scientific summary bar in top-left corner
    summary_text = f"Jananetra AI | {model_name} | Count: {len(boxes_xyxy)}"
    (stw, sth), _ = cv2.getTextSize(summary_text, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)
    cv2.rectangle(annotated, (10, 10), (min(w - 10, 24 + stw), 22 + sth), (11, 29, 51), -1)
    cv2.putText(
        annotated,
        summary_text,
        (17, 17 + sth),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (94, 234, 212),
        1,
        cv2.LINE_AA,
    )
    return annotated
