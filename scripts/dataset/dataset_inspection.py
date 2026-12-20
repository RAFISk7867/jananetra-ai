"""
Dataset inspection utility for Jananetra AI.

Inspects a YOLO-format dataset directory and produces a truthful JSON report
with actual image counts, label counts, splits, class names, and missing pairs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _inspect_split(split_dir: Path) -> Dict[str, Any]:
    images_dir = split_dir / "images" if (split_dir / "images").is_dir() else split_dir
    labels_dir = split_dir / "labels" if (split_dir / "labels").is_dir() else split_dir

    images = sorted(p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS) if images_dir.is_dir() else []
    labels = sorted(p for p in labels_dir.iterdir() if p.is_file() and p.suffix.lower() == ".txt" and p.name != "classes.txt") if labels_dir.is_dir() else []

    image_stems = {p.stem for p in images}
    label_stems = {p.stem for p in labels}

    missing_labels = sorted(image_stems - label_stems)
    orphan_labels = sorted(label_stems - image_stems)
    empty_labels: List[str] = []
    for lp in labels:
        if lp.stem in image_stems and not lp.read_text(encoding="utf-8", errors="ignore").strip():
            empty_labels.append(lp.name)

    return {
        "image_count": len(images),
        "label_count": len(labels),
        "paired_count": len(image_stems & label_stems),
        "missing_label_count": len(missing_labels),
        "orphan_label_count": len(orphan_labels),
        "empty_label_count": len(empty_labels),
        "missing_labels_sample": missing_labels[:20],
        "orphan_labels_sample": orphan_labels[:20],
        "empty_labels_sample": empty_labels[:20],
    }


def inspect_dataset(dataset_dir: Path) -> Dict[str, Any]:
    if not dataset_dir.exists():
        return {
            "status": "dataset_missing",
            "path": str(dataset_dir.resolve()),
            "message": "Dataset directory does not exist. Download the dataset before inspection.",
            "total_images": 0,
            "total_labels": 0,
            "splits": {},
            "class_names": [],
        }

    splits: Dict[str, Any] = {}
    for candidate in ("train", "valid", "val", "test"):
        split_path = dataset_dir / candidate
        if split_path.is_dir():
            splits[candidate] = _inspect_split(split_path)

    if not splits:
        splits["root"] = _inspect_split(dataset_dir)

    class_names: List[str] = []
    data_yaml = dataset_dir / "data.yaml"
    if data_yaml.is_file():
        for line in data_yaml.read_text(encoding="utf-8", errors="ignore").splitlines():
            stripped = line.strip()
            if stripped.startswith("names:"):
                raw = stripped.split(":", 1)[1].strip().strip("[]")
                if raw:
                    class_names = [x.strip().strip("'\"") for x in raw.split(",") if x.strip()]

    total_images = sum(s["image_count"] for s in splits.values())
    total_labels = sum(s["label_count"] for s in splits.values())

    return {
        "status": "inspected" if total_images > 0 else "empty_dataset",
        "path": str(dataset_dir.resolve()),
        "total_images": total_images,
        "total_labels": total_labels,
        "class_names": class_names or (["shrimp"] if total_labels > 0 else []),
        "splits": splits,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect a YOLO-format shrimp detection dataset.")
    parser.add_argument("--dataset", type=Path, default=Path("datasets/shrimp_pl"))
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    report = inspect_dataset(args.dataset)
    text = json.dumps(report, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
