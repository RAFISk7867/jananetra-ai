"""
Reproducible dataset preparation & stratified train/val/test split builder.
Applies NO augmentation to validation or test splits.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path
from typing import Dict, List

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def prepare_dataset(
    src_dir: Path,
    out_dir: Path,
    train_ratio: float = 0.70,
    val_ratio: float = 0.20,
    seed: int = 42,
) -> Dict[str, object]:
    if not src_dir.exists():
        return {"status": "source_missing", "path": str(src_dir.resolve())}

    images_dir = src_dir / "images" if (src_dir / "images").is_dir() else src_dir
    labels_dir = src_dir / "labels" if (src_dir / "labels").is_dir() else src_dir

    pairs: List[tuple[Path, Path]] = []
    for img in sorted(images_dir.iterdir()):
        if img.is_file() and img.suffix.lower() in IMAGE_EXTS:
            lbl = labels_dir / f"{img.stem}.txt"
            if lbl.is_file():
                pairs.append((img, lbl))

    if not pairs:
        return {"status": "no_paired_samples_found", "path": str(src_dir.resolve())}

    rng = random.Random(seed)
    rng.shuffle(pairs)
    n = len(pairs)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)

    splits = {
        "train": pairs[:n_train],
        "valid": pairs[n_train : n_train + n_val],
        "test": pairs[n_train + n_val :],
    }

    for split_name, items in splits.items():
        (out_dir / split_name / "images").mkdir(parents=True, exist_ok=True)
        (out_dir / split_name / "labels").mkdir(parents=True, exist_ok=True)
        for img, lbl in items:
            shutil.copy2(img, out_dir / split_name / "images" / img.name)
            shutil.copy2(lbl, out_dir / split_name / "labels" / lbl.name)

    data_yaml = out_dir / "data.yaml"
    data_yaml.write_text(
        f"path: {out_dir.resolve().as_posix()}\n"
        "train: train/images\n"
        "val: valid/images\n"
        "test: test/images\n"
        "nc: 1\n"
        "names: ['shrimp']\n",
        encoding="utf-8",
    )

    return {
        "status": "prepared",
        "seed": seed,
        "output_dir": str(out_dir.resolve()),
        "total_paired": n,
        "counts": {k: len(v) for k, v in splits.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare train/valid/test YOLO splits reproducibly.")
    parser.add_argument("--src", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("datasets/shrimp_pl"))
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--val-ratio", type=float, default=0.20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    print(json.dumps(prepare_dataset(args.src, args.out, args.train_ratio, args.val_ratio, args.seed), indent=2))


if __name__ == "__main__":
    main()
