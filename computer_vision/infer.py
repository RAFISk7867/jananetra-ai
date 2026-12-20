"""
Standalone CLI Inference Script for Jananetra AI.

Usage:
    python -m computer_vision.infer --model yolov12_dualattn --image path/to/shrimp.jpg --output annotated.jpg
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2

from computer_vision.adapters import get_model_registry
from computer_vision.preprocessing import render_annotated_image


def main() -> None:
    parser = argparse.ArgumentParser(description="Run shrimp detection inference from CLI.")
    parser.add_argument("--model", required=True, choices=["yolov12_dualattn", "rtdetr_swindconv"])
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=Path("results/cli_annotated.jpg"))
    parser.add_argument("--conf", type=float, default=0.35)
    parser.add_argument("--iou", type=float, default=0.45)
    args = parser.parse_args()

    bgr = cv2.imread(str(args.image))
    if bgr is None:
        raise FileNotFoundError(f"Could not read image: {args.image}")

    adapter = get_model_registry().get(args.model)
    out = adapter.predict(bgr, conf_threshold=args.conf, iou_threshold=args.iou)

    annotated = render_annotated_image(bgr, out.boxes_xyxy, out.scores, adapter.display_name)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.output), annotated)

    print(
        json.dumps(
            {
                "model": adapter.display_name,
                "shrimp_count": out.shrimp_count,
                "inference_time_ms": out.inference_time_ms,
                "preprocessing_time_ms": out.preprocessing_time_ms,
                "annotated_output": str(args.output),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
