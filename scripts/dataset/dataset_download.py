"""
Dataset download utility for Jananetra AI.

Downloads genuine post-larval shrimp detection datasets from Roboflow Universe
using an authorized API key (ROBOFLOW_API_KEY). Never fabricates images or labels.

Usage:
    set ROBOFLOW_API_KEY=your_key
    python scripts/dataset/dataset_download.py --source primary --out ./datasets/shrimp_pl
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

CANDIDATE_DATASETS = {
    "primary": {
        "workspace": "saijaswanthbehara",
        "project": "pl-detection-gktye",
        "version": 1,
        "url": "https://universe.roboflow.com/saijaswanthbehara/pl-detection-gktye/dataset/1",
        "license_hint": "CC BY 4.0 (verify README.roboflow.txt after download)",
    },
    "secondary": {
        "workspace": "teramina",
        "project": "pl-detection",
        "version": 1,
        "url": "https://universe.roboflow.com/teramina/pl-detection/dataset/1",
        "license_hint": "MIT License (verify README.roboflow.txt after download)",
    },
}


def download_dataset(source: str, out_dir: Path, fmt: str = "yolov8", api_key: str | None = None) -> int:
    if source not in CANDIDATE_DATASETS:
        print(f"[ERROR] Unknown source '{source}'. Choose from: {list(CANDIDATE_DATASETS)}", file=sys.stderr)
        return 1

    meta = CANDIDATE_DATASETS[source]
    key = api_key or os.getenv("ROBOFLOW_API_KEY", "").strip()
    out_dir.mkdir(parents=True, exist_ok=True)

    if not key:
        report = {
            "status": "blocked_missing_api_key",
            "source": source,
            "metadata": meta,
            "message": (
                "ROBOFLOW_API_KEY is not set in the environment. "
                "Automatic download from Roboflow Universe requires an authorized API key."
            ),
            "manual_steps": [
                f"1. Visit {meta['url']}",
                "2. Sign in to Roboflow and export Version 1 in YOLO format.",
                f"3. Extract into {out_dir.resolve()}",
                "4. Run: python scripts/dataset/dataset_inspection.py --dataset " + str(out_dir),
            ],
        }
        (out_dir / "download_status.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
        return 2

    try:
        from roboflow import Roboflow  # type: ignore[import-not-found]
    except ImportError:
        print(
            "[ERROR] The 'roboflow' package is not installed. Run: python -m pip install roboflow",
            file=sys.stderr,
        )
        return 3

    print(f"[INFO] Downloading {meta['workspace']}/{meta['project']} v{meta['version']} ({fmt})...")
    rf = Roboflow(api_key=key)
    project = rf.workspace(meta["workspace"]).project(meta["project"])
    version = project.version(meta["version"])
    dataset = version.download(fmt, location=str(out_dir))

    status = {
        "status": "downloaded",
        "source": source,
        "location": str(getattr(dataset, "location", out_dir)),
        "metadata": meta,
        "format": fmt,
    }
    (out_dir / "download_status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
    print(f"[OK] Dataset downloaded to {status['location']}")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Download PL-Detection shrimp dataset from Roboflow Universe.")
    parser.add_argument("--source", choices=["primary", "secondary"], default="primary")
    parser.add_argument("--out", type=Path, default=Path("datasets/shrimp_pl"))
    parser.add_argument("--format", default="yolov8", dest="fmt")
    parser.add_argument("--api-key", default=None)
    args = parser.parse_args()
    raise SystemExit(download_dataset(args.source, args.out, fmt=args.fmt, api_key=args.api_key))


if __name__ == "__main__":
    main()
