"""Model-specific CLI training wrapper for YOLOv12-DualAttn."""

from __future__ import annotations

import argparse

from computer_vision.training_manager import get_training_manager


def main() -> None:
    parser = argparse.ArgumentParser(description="Train YOLOv12-DualAttn on a verified YOLO shrimp dataset.")
    parser.add_argument("--data", default="./datasets/shrimp_pl")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()
    tm = get_training_manager()
    job = tm.start_job("yolov12_dualattn", args.data, epochs=args.epochs, batch_size=args.batch, img_size=args.imgsz, learning_rate=args.lr, blocking=True)
    print(job)
    if job.get("status") != "completed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
