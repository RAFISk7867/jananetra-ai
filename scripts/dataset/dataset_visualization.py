"""
Renders genuine dataset sample grids with ground-truth YOLO bounding boxes.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

import cv2

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def render_samples(dataset_dir: Path, out_dir: Path, limit: int = 8) -> List[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: List[str] = []

    for img_path in sorted(dataset_dir.rglob("*")):
        if len(saved) >= limit:
            break
        if not (img_path.is_file() and img_path.suffix.lower() in IMAGE_EXTS):
            continue
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]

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
                    _, xc, yc, bw, bh = map(float, toks)
                    x1 = int((xc - bw / 2.0) * w)
                    y1 = int((yc - bh / 2.0) * h)
                    x2 = int((xc + bw / 2.0) * w)
                    y2 = int((yc + bh / 2.0) * h)
                    cv2.rectangle(img, (x1, y1), (x2, y2), (16, 185, 129), 2)
                    count += 1

        cv2.putText(img, f"GT count: {count}", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        out_path = out_dir / f"gt_{img_path.name}"
        cv2.imwrite(str(out_path), img)
        saved.append(str(out_path))
    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize YOLO ground-truth annotations.")
    parser.add_argument("--dataset", type=Path, default=Path("datasets/shrimp_pl"))
    parser.add_argument("--out", type=Path, default=Path("results/dataset_samples"))
    parser.add_argument("--limit", type=int, default=8)
    args = parser.parse_args()
    saved = render_samples(args.dataset, args.out, args.limit)
    print(f"Rendered {len(saved)} annotated ground-truth samples to {args.out}")


if __name__ == "__main__":
    main()
