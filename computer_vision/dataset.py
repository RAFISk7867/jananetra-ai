"""
Dataset loading, annotation validation (YOLO & COCO), small-object-oriented augmentation,
and deterministic train/validation splitting for post-larval shrimp detection.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from computer_vision.preprocessing import apply_aquaculture_clahe, letterbox_image

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


@dataclass
class DatasetValidationReport:
    valid: bool
    format_detected: str
    total_images: int
    total_annotations: int
    corrupt_images: list[str]
    missing_labels: list[str]
    invalid_boxes: list[str]
    warnings: list[str]


def validate_yolo_dataset(dataset_root: Path) -> DatasetValidationReport:
    """Validate a YOLO-format dataset directory containing images/ and labels/."""
    images_dir = dataset_root / "images"
    labels_dir = dataset_root / "labels"
    corrupt: list[str] = []
    missing_labels: list[str] = []
    invalid_boxes: list[str] = []
    warnings: list[str] = []

    if not images_dir.exists():
        return DatasetValidationReport(
            valid=False,
            format_detected="yolo",
            total_images=0,
            total_annotations=0,
            corrupt_images=[],
            missing_labels=[],
            invalid_boxes=[],
            warnings=[f"Missing images directory: {images_dir}"],
        )

    image_files = sorted(
        [p for p in images_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]
    )
    total_boxes = 0

    for img_path in image_files:
        img = cv2.imread(str(img_path))
        if img is None:
            corrupt.append(str(img_path.relative_to(dataset_root)))
            continue

        rel = img_path.relative_to(images_dir).with_suffix(".txt")
        label_path = labels_dir / rel
        if not label_path.exists():
            missing_labels.append(str(rel))
            continue

        with open(label_path, "r", encoding="utf-8") as fh:
            for line_no, raw in enumerate(fh, start=1):
                line = raw.strip()
                if not line:
                    continue
                parts = line.split()
                if len(parts) < 5:
                    invalid_boxes.append(f"{rel}:{line_no} (expected 5 columns)")
                    continue
                try:
                    _cls = int(parts[0])
                    cx, cy, w, h = [float(v) for v in parts[1:5]]
                except ValueError:
                    invalid_boxes.append(f"{rel}:{line_no} (non-numeric values)")
                    continue
                if not (0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0 and 0.0 < w <= 1.0 and 0.0 < h <= 1.0):
                    invalid_boxes.append(f"{rel}:{line_no} (normalized coords out of range)")
                    continue
                total_boxes += 1

    if not image_files:
        warnings.append("No image files found in dataset.")

    is_valid = len(image_files) > 0 and not corrupt and not invalid_boxes
    return DatasetValidationReport(
        valid=is_valid,
        format_detected="yolo",
        total_images=len(image_files),
        total_annotations=total_boxes,
        corrupt_images=corrupt,
        missing_labels=missing_labels,
        invalid_boxes=invalid_boxes,
        warnings=warnings,
    )


def load_coco_annotations(json_path: Path, images_dir: Path) -> List[Tuple[Path, np.ndarray]]:
    """Parse COCO-format JSON annotations into (image_path, boxes_xyxy[N,4]) pairs."""
    with open(json_path, "r", encoding="utf-8") as fh:
        data = json.load(fh)

    id_to_file: Dict[int, Path] = {
        int(img["id"]): images_dir / img["file_name"] for img in data.get("images", [])
    }
    boxes_by_img: Dict[int, list[list[float]]] = {img_id: [] for img_id in id_to_file}
    for ann in data.get("annotations", []):
        img_id = int(ann["image_id"])
        if img_id not in boxes_by_img:
            continue
        x, y, w, h = [float(v) for v in ann["bbox"]]
        if w > 1.0 and h > 1.0:
            boxes_by_img[img_id].append([x, y, x + w, y + h])

    records: List[Tuple[Path, np.ndarray]] = []
    for img_id, path in id_to_file.items():
        if path.exists():
            arr = np.array(boxes_by_img[img_id], dtype=np.float32).reshape(-1, 4)
            records.append((path, arr))
    return records


def create_train_val_split(
    image_paths: List[Path],
    val_ratio: float = 0.2,
    seed: int = 42,
) -> Tuple[List[Path], List[Path]]:
    """Deterministic shuffled train/validation split."""
    items = list(image_paths)
    rng = random.Random(seed)
    rng.shuffle(items)
    val_count = max(1, int(round(len(items) * val_ratio))) if len(items) > 1 else 0
    return items[val_count:], items[:val_count]


class ShrimpDetectionDataset(Dataset):
    """
    PyTorch Dataset for post-larval shrimp object detection (YOLO txt labels).
    Applies small-object-oriented augmentations: CLAHE, horizontal/vertical flips,
    gentle brightness/contrast jitter, and letterbox resizing.
    """

    def __init__(
        self,
        images_dir: Path,
        labels_dir: Path,
        image_paths: List[Path] | None = None,
        img_size: int = 640,
        augment: bool = False,
        normalize_imagenet: bool = False,
    ) -> None:
        self.images_dir = images_dir
        self.labels_dir = labels_dir
        self.img_size = img_size
        self.augment = augment
        self.normalize_imagenet = normalize_imagenet
        if image_paths is None:
            self.image_paths = sorted(
                [p for p in images_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]
            )
        else:
            self.image_paths = image_paths

    def __len__(self) -> int:
        return len(self.image_paths)

    def _load_yolo_boxes(self, img_path: Path, orig_w: int, orig_h: int) -> np.ndarray:
        rel = img_path.relative_to(self.images_dir).with_suffix(".txt")
        label_path = self.labels_dir / rel
        if not label_path.exists():
            return np.zeros((0, 4), dtype=np.float32)

        boxes: list[list[float]] = []
        with open(label_path, "r", encoding="utf-8") as fh:
            for raw in fh:
                parts = raw.strip().split()
                if len(parts) < 5:
                    continue
                cx, cy, bw, bh = [float(v) for v in parts[1:5]]
                x1 = (cx - bw / 2.0) * orig_w
                y1 = (cy - bh / 2.0) * orig_h
                x2 = (cx + bw / 2.0) * orig_w
                y2 = (cy + bh / 2.0) * orig_h
                if x2 > x1 + 1.0 and y2 > y1 + 1.0:
                    boxes.append([x1, y1, x2, y2])
        if not boxes:
            return np.zeros((0, 4), dtype=np.float32)
        return np.array(boxes, dtype=np.float32)

    def __getitem__(self, idx: int) -> Dict[str, object]:
        img_path = self.image_paths[idx]
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            raise FileNotFoundError(f"Unable to read image: {img_path}")

        bgr = apply_aquaculture_clahe(bgr)
        orig_h, orig_w = bgr.shape[:2]
        boxes = self._load_yolo_boxes(img_path, orig_w, orig_h)

        if self.augment:
            if random.random() < 0.5:
                bgr = cv2.flip(bgr, 1)
                if len(boxes) > 0:
                    x1 = orig_w - boxes[:, 2]
                    x2 = orig_w - boxes[:, 0]
                    boxes[:, 0], boxes[:, 2] = x1, x2
            if random.random() < 0.5:
                bgr = cv2.flip(bgr, 0)
                if len(boxes) > 0:
                    y1 = orig_h - boxes[:, 3]
                    y2 = orig_h - boxes[:, 1]
                    boxes[:, 1], boxes[:, 3] = y1, y2
            if random.random() < 0.4:
                alpha = random.uniform(0.88, 1.15)
                beta = random.uniform(-12, 12)
                bgr = np.clip(bgr.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        padded, scale, (pad_x, pad_y) = letterbox_image(rgb, target_size=self.img_size)
        if len(boxes) > 0:
            boxes[:, [0, 2]] = boxes[:, [0, 2]] * scale + pad_x
            boxes[:, [1, 3]] = boxes[:, [1, 3]] * scale + pad_y

        arr = padded.astype(np.float32) / 255.0
        if self.normalize_imagenet:
            mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
            std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)
            arr = (arr - mean) / std

        tensor = torch.from_numpy(arr.transpose(2, 0, 1)).contiguous()
        return {
            "image": tensor,
            "boxes": torch.from_numpy(boxes),
            "image_path": str(img_path),
            "orig_size": (orig_h, orig_w),
            "scale_pad": (scale, pad_x, pad_y),
        }
