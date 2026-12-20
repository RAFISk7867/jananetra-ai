"""
Computes truthful dataset statistics: resolution distribution, bounding-box
counts per image, box area ratios, and class distribution.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def compute_statistics(dataset_dir: Path) -> Dict[str, Any]:
    if not dataset_dir.exists():
        return {"status": "dataset_missing", "path": str(dataset_dir.resolve())}

    widths: List[int] = []
    heights: List[int] = []
    boxes_per_image: List[int] = []
    box_areas: List[float] = []
    class_counts: Dict[str, int] = {}

    for img_path in sorted(dataset_dir.rglob("*")):
        if not (img_path.is_file() and img_path.suffix.lower() in IMAGE_EXTS):
            continue
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        widths.append(w)
        heights.append(h)

        # Locate matching label file
        lbl_path = img_path.with_suffix(".txt")
        if "images" in img_path.parts:
            parts = list(img_path.parts)
            idx = len(parts) - 1 - parts[::-1].index("images")
            parts[idx] = "labels"
            candidate = Path(*parts).with_suffix(".txt")
            if candidate.is_file():
                lbl_path = candidate

        count = 0
        if lbl_path.is_file():
            for line in lbl_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                toks = line.strip().split()
                if len(toks) == 5:
                    try:
                        cls_id = str(int(toks[0]))
                        bw, bh = float(toks[3]), float(toks[4])
                        box_areas.append(bw * bh)
                        class_counts[cls_id] = class_counts.get(cls_id, 0) + 1
                        count += 1
                    except ValueError:
                        continue
        boxes_per_image.append(count)

    if not widths:
        return {"status": "empty_dataset", "path": str(dataset_dir.resolve()), "image_count": 0}

    return {
        "status": "computed",
        "path": str(dataset_dir.resolve()),
        "image_count": len(widths),
        "resolution": {
            "width_min": int(np.min(widths)),
            "width_max": int(np.max(widths)),
            "width_mean": round(float(np.mean(widths)), 1),
            "height_min": int(np.min(heights)),
            "height_max": int(np.max(heights)),
            "height_mean": round(float(np.mean(heights)), 1),
        },
        "annotations": {
            "total_boxes": int(sum(boxes_per_image)),
            "boxes_per_image_mean": round(float(np.mean(boxes_per_image)), 2),
            "boxes_per_image_max": int(np.max(boxes_per_image)),
            "boxes_per_image_min": int(np.min(boxes_per_image)),
            "median_box_area_ratio": round(float(np.median(box_areas)), 6) if box_areas else 0.0,
            "class_counts": class_counts,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute shrimp dataset statistics.")
    parser.add_argument("--dataset", type=Path, default=Path("datasets/shrimp_pl"))
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    text = json.dumps(compute_statistics(args.dataset), indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
