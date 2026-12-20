"""
YOLO annotation validation and image integrity checker for Jananetra AI.
Detects corrupt images, malformed label lines, out-of-range coordinates,
non-positive box widths/heights, and unexpected class IDs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import cv2

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def validate_annotations(dataset_dir: Path, num_classes: int = 1) -> Dict[str, Any]:
    if not dataset_dir.exists():
        return {"status": "dataset_missing", "path": str(dataset_dir.resolve()), "valid": False}

    corrupt_images: List[str] = []
    invalid_boxes: List[Dict[str, Any]] = []
    valid_boxes = 0
    empty_files = 0
    scanned_images = 0
    scanned_labels = 0

    for img_path in sorted(dataset_dir.rglob("*")):
        if img_path.is_file() and img_path.suffix.lower() in IMAGE_EXTS:
            scanned_images += 1
            img = cv2.imread(str(img_path))
            if img is None or img.size == 0:
                corrupt_images.append(str(img_path.relative_to(dataset_dir)))

    for lbl_path in sorted(dataset_dir.rglob("*.txt")):
        if lbl_path.name in {"classes.txt", "README.roboflow.txt", "README.dataset.txt"}:
            continue
        if "labels" not in lbl_path.parts and lbl_path.parent != dataset_dir:
            continue
        scanned_labels += 1
        rel = str(lbl_path.relative_to(dataset_dir))
        content = lbl_path.read_text(encoding="utf-8", errors="ignore").strip()
        if not content:
            empty_files += 1
            continue
        for line_no, line in enumerate(content.splitlines(), start=1):
            parts = line.strip().split()
            if len(parts) != 5:
                invalid_boxes.append({"file": rel, "line": line_no, "reason": f"expected 5 values, got {len(parts)}"})
                continue
            try:
                cls_id = int(parts[0])
                xc, yc, w, h = map(float, parts[1:])
            except ValueError:
                invalid_boxes.append({"file": rel, "line": line_no, "reason": "non-numeric token"})
                continue

            if not (0 <= cls_id < num_classes):
                invalid_boxes.append({"file": rel, "line": line_no, "reason": f"class_id {cls_id} out of range [0,{num_classes - 1}]"})
            elif not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and 0.0 < w <= 1.0 and 0.0 < h <= 1.0):
                invalid_boxes.append({"file": rel, "line": line_no, "reason": f"bbox out of normalized range: {(xc, yc, w, h)}"})
            else:
                valid_boxes += 1

    return {
        "status": "validated" if scanned_images > 0 or scanned_labels > 0 else "empty_dataset",
        "path": str(dataset_dir.resolve()),
        "scanned_images": scanned_images,
        "scanned_labels": scanned_labels,
        "valid_boxes": valid_boxes,
        "empty_label_files": empty_files,
        "corrupt_image_count": len(corrupt_images),
        "invalid_box_count": len(invalid_boxes),
        "corrupt_images_sample": corrupt_images[:25],
        "invalid_boxes_sample": invalid_boxes[:50],
        "valid": len(corrupt_images) == 0 and len(invalid_boxes) == 0 and scanned_images > 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate YOLO annotations and image integrity.")
    parser.add_argument("--dataset", type=Path, default=Path("datasets/shrimp_pl"))
    parser.add_argument("--num-classes", type=int, default=1)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    result = validate_annotations(args.dataset, num_classes=args.num_classes)
    text = json.dumps(result, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
