"""
Real PyTorch background TrainingManager for Jananetra AI.
Executes genuine training epochs on disk-verified YOLO datasets only.
Never simulates epochs, losses, or metrics when a dataset is absent.
"""

from __future__ import annotations

import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from torch.utils.data import DataLoader

from computer_vision.architectures.baseline_detector import BaselineConvFPN
from computer_vision.architectures.rtdetr_swindconv import RTDETRSwinDConv
from computer_vision.architectures.yolov12_dualattn import YOLOv12DualAttn
from computer_vision.checkpoint_manager import get_checkpoints_dir, save_checkpoint
from computer_vision.dataset import ShrimpDetectionDataset, validate_yolo_dataset
from computer_vision.experiment_tracker import ExperimentTracker
from computer_vision.train import _collate_fn, _rtdetr_set_loss, _yolo_focal_l1_loss


def build_model_by_key(model_key: str) -> torch.nn.Module:
    if model_key == "yolov12_dualattn":
        return YOLOv12DualAttn(num_classes=1)
    if model_key == "rtdetr_swindconv":
        return RTDETRSwinDConv(num_classes=1)
    if model_key == "baseline_convfpn":
        return BaselineConvFPN(num_classes=1)
    raise ValueError(f"Unsupported model key: {model_key}")


def resolve_split_dir(dataset_root: Path, split: str = "train") -> Path:
    """Resolve Roboflow-style split folders (train/valid/val/test) or flat dataset root."""
    candidates = [dataset_root / split]
    if split in ("val", "valid"):
        candidates.extend([dataset_root / "valid", dataset_root / "val"])
    for c in candidates:
        if (c / "images").is_dir():
            return c
    return dataset_root


class TrainingManager:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._stop_flags: Dict[str, threading.Event] = {}
        self._threads: Dict[str, threading.Thread] = {}
        self._states: Dict[str, Dict[str, Any]] = {}

    def _hardware_info(self) -> Dict[str, Any]:
        cuda_ok = torch.cuda.is_available()
        return {
            "device": "cuda" if cuda_ok else "cpu",
            "cuda_available": cuda_ok,
            "gpu_name": torch.cuda.get_device_name(0) if cuda_ok else None,
            "torch_version": torch.__version__,
        }

    def start_job(
        self,
        model_key: str,
        dataset_path: str,
        epochs: int = 10,
        batch_size: int = 4,
        img_size: int = 640,
        learning_rate: float = 1e-3,
        seed: int = 42,
        experiment_id: Optional[str] = None,
        blocking: bool = False,
    ) -> Dict[str, Any]:
        exp_id = experiment_id or f"exp-{uuid.uuid4().hex[:10]}"
        tracker = ExperimentTracker(exp_id)
        ds_path = resolve_split_dir(Path(dataset_path), "train")

        # Strict honesty: refuse to simulate training if dataset is missing or invalid
        validation = validate_yolo_dataset(ds_path)
        hw = self._hardware_info()
        state: Dict[str, Any] = {
            "experiment_id": exp_id,
            "model_key": model_key,
            "dataset_path": str(ds_path),
            "status": "pending",
            "current_epoch": 0,
            "total_epochs": epochs,
            "learning_rate": learning_rate,
            "batch_size": batch_size,
            "img_size": img_size,
            "seed": seed,
            "hardware": hw,
            "loss_history": [],
            "val_history": [],
            "best_loss": None,
            "best_checkpoint": None,
            "duration_seconds": 0.0,
            "error": None,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }

        if not validation.valid or validation.total_images == 0:
            state["status"] = "failed"
            state["error"] = (
                f"Dataset at '{ds_path}' is missing or has no valid paired YOLO samples. "
                "Download and validate PL-Detection before launching real training."
            )
            tracker.save(state)
            tracker.log(f"ERROR: {state['error']}")
            with self._lock:
                self._states[exp_id] = state
            return state

        stop_event = threading.Event()
        with self._lock:
            self._stop_flags[exp_id] = stop_event
            self._states[exp_id] = state
        tracker.save(state)
        tracker.log(f"Queued training job {exp_id} for {model_key} on {hw['device']} ({epochs} epochs)")

        t = threading.Thread(
            target=self._run_training_loop,
            args=(exp_id, model_key, ds_path, epochs, batch_size, img_size, learning_rate, seed, stop_event, tracker),
            daemon=True,
        )
        with self._lock:
            self._threads[exp_id] = t
        t.start()
        if blocking:
            t.join()
            return self.get_status(exp_id) or state
        return state

    def _run_training_loop(
        self,
        exp_id: str,
        model_key: str,
        ds_path: Path,
        epochs: int,
        batch_size: int,
        img_size: int,
        lr: float,
        seed: int,
        stop_event: threading.Event,
        tracker: ExperimentTracker,
    ) -> None:
        t0 = time.perf_counter()
        try:
            torch.manual_seed(seed)
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

            train_img_dir = ds_path / "train" / "images" if (ds_path / "train" / "images").is_dir() else ds_path / "images"
            train_lbl_dir = ds_path / "train" / "labels" if (ds_path / "train" / "labels").is_dir() else ds_path / "labels"
            dataset = ShrimpDetectionDataset(train_img_dir, train_lbl_dir, img_size=img_size)
            loader = DataLoader(
                dataset,
                batch_size=batch_size,
                shuffle=True,
                collate_fn=_collate_fn,
                num_workers=2 if torch.cuda.is_available() else 0,
                pin_memory=torch.cuda.is_available(),
            )

            model = build_model_by_key(model_key).to(device)
            optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))

            with self._lock:
                self._states[exp_id]["status"] = "running"
            tracker.save(self._states[exp_id])
            tracker.log(f"Started training with {len(dataset)} images on {device}")

            best_loss = float("inf")
            ckpt_path = get_checkpoints_dir() / f"{model_key}.pt"

            for epoch in range(1, epochs + 1):
                if stop_event.is_set():
                    with self._lock:
                        self._states[exp_id]["status"] = "stopped"
                        self._states[exp_id]["duration_seconds"] = round(time.perf_counter() - t0, 2)
                    tracker.save(self._states[exp_id])
                    tracker.log(f"Training stopped by request at epoch {epoch - 1}")
                    return

                model.train()
                epoch_loss = 0.0
                steps = 0
                for batch in loader:
                    images = batch["images"].to(device)  # type: ignore[union-attr]
                    boxes = batch["boxes"]  # type: ignore[assignment]
                    optimizer.zero_grad()
                    outputs = model(images)
                    if model_key == "rtdetr_swindconv":
                        loss = _rtdetr_set_loss(outputs, boxes, img_size=img_size)  # type: ignore[arg-type]
                    else:
                        loss = _yolo_focal_l1_loss(outputs, boxes)  # type: ignore[arg-type]
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
                    optimizer.step()
                    epoch_loss += float(loss.item())
                    steps += 1

                scheduler.step()
                avg_loss = epoch_loss / max(steps, 1)
                current_lr = float(optimizer.param_groups[0]["lr"])

                with self._lock:
                    st = self._states[exp_id]
                    st["current_epoch"] = epoch
                    st["duration_seconds"] = round(time.perf_counter() - t0, 2)
                    st["loss_history"].append({"epoch": epoch, "train_loss": round(avg_loss, 5), "lr": current_lr})
                    if avg_loss < best_loss:
                        best_loss = avg_loss
                        save_checkpoint(
                            ckpt_path,
                            model,
                            optimizer,
                            epoch=epoch,
                            metrics={"train_loss": round(avg_loss, 5)},
                            config={"model_key": model_key, "img_size": img_size, "batch_size": batch_size, "lr": lr},
                        )
                        st["best_loss"] = round(best_loss, 5)
                        st["best_checkpoint"] = str(ckpt_path)
                    tracker.save(st)
                tracker.log(f"Epoch {epoch}/{epochs} | train_loss={avg_loss:.5f} | lr={current_lr:.6f}")

            with self._lock:
                self._states[exp_id]["status"] = "completed"
                self._states[exp_id]["duration_seconds"] = round(time.perf_counter() - t0, 2)
                tracker.save(self._states[exp_id])
            tracker.log(f"Training completed. Best checkpoint: {ckpt_path}")
        except Exception as exc:
            with self._lock:
                self._states[exp_id]["status"] = "failed"
                self._states[exp_id]["error"] = str(exc)
                self._states[exp_id]["duration_seconds"] = round(time.perf_counter() - t0, 2)
                tracker.save(self._states[exp_id])
            tracker.log(f"FATAL: {exc}")

    def get_status(self, exp_id: str) -> Dict[str, Any] | None:
        with self._lock:
            if exp_id in self._states:
                return dict(self._states[exp_id])
        return ExperimentTracker(exp_id).load()

    def get_logs(self, exp_id: str, tail: int = 200) -> List[str]:
        return ExperimentTracker(exp_id).read_logs(tail=tail)

    def stop_job(self, exp_id: str) -> bool:
        with self._lock:
            flag = self._stop_flags.get(exp_id)
            if flag is not None:
                flag.set()
                return True
        return False

    def list_jobs(self) -> List[Dict[str, Any]]:
        persisted = {e["experiment_id"]: e for e in ExperimentTracker.list_all()}
        with self._lock:
            for k, v in self._states.items():
                persisted[k] = dict(v)
        return list(persisted.values())


_TRAINING_MANAGER = TrainingManager()


def get_training_manager() -> TrainingManager:
    return _TRAINING_MANAGER
