"""
Exact and perceptual near-duplicate detection (with cross-split leakage check)
for Jananetra AI datasets.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _dhash(path: Path, hash_size: int = 8) -> str | None:
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    resized = cv2.resize(img, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    bits = "".join("1" if b else "0" for b in diff.flatten())
    return f"{int(bits, 2):0{hash_size * hash_size // 4}x}"


def _infer_split(rel_parts: tuple[str, ...]) -> str:
    for part in rel_parts:
        if part.lower() in {"train", "valid", "val", "test"}:
            return "val" if part.lower() == "valid" else part.lower()
    return "root"


def detect_duplicates(dataset_dir: Path) -> Dict[str, Any]:
    if not dataset_dir.exists():
        return {"status": "dataset_missing", "path": str(dataset_dir.resolve())}

    exact_map: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    dhash_map: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    scanned = 0

    for p in sorted(dataset_dir.rglob("*")):
        if not (p.is_file() and p.suffix.lower() in IMAGE_EXTS):
            continue
        scanned += 1
        rel = p.relative_to(dataset_dir)
        entry = {"path": str(rel), "split": _infer_split(rel.parts)}
        exact_map[_sha256(p)].append(entry)
        dh = _dhash(p)
        if dh is not None:
            dhash_map[dh].append(entry)

    exact_groups = [v for v in exact_map.values() if len(v) > 1]
    near_groups = [v for v in dhash_map.values() if len(v) > 1]
    cross_split_exact = [g for g in exact_groups if len({x["split"] for x in g}) > 1]
    cross_split_near = [g for g in near_groups if len({x["split"] for x in g}) > 1]

    return {
        "status": "checked" if scanned > 0 else "empty_dataset",
        "scanned_images": scanned,
        "exact_duplicate_groups": len(exact_groups),
        "near_duplicate_groups": len(near_groups),
        "cross_split_exact_leakage_groups": len(cross_split_exact),
        "cross_split_near_leakage_groups": len(cross_split_near),
        "exact_samples": exact_groups[:10],
        "leakage_samples": cross_split_exact[:10],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Detect exact and near-duplicate images and cross-split leakage.")
    parser.add_argument("--dataset", type=Path, default=Path("datasets/shrimp_pl"))
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    report = detect_duplicates(args.dataset)
    text = json.dumps(report, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
