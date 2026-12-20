"""Checkpoint save/load/inspection utilities for Jananetra AI."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import torch


def get_checkpoints_dir() -> Path:
    d = Path(__file__).resolve().parent.parent / "models" / "checkpoints"
    d.mkdir(parents=True, exist_ok=True)
    return d


def save_checkpoint(
    path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    epoch: int = 0,
    metrics: Dict[str, Any] | None = None,
    config: Dict[str, Any] | None = None,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        "model_state_dict": model.state_dict(),
        "epoch": epoch,
        "metrics": metrics or {},
        "config": config or {},
        "saved_at": datetime.now(timezone.utc).isoformat(),
    }
    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()
    torch.save(payload, path)
    return path


def load_checkpoint(path: Path, device: torch.device | str = "cpu") -> Dict[str, Any]:
    return torch.load(path, map_location=device, weights_only=True)


def list_checkpoints() -> List[Dict[str, Any]]:
    ckpt_dir = get_checkpoints_dir()
    items: List[Dict[str, Any]] = []
    for p in sorted(ckpt_dir.glob("*.pt")):
        stat = p.stat()
        items.append(
            {
                "filename": p.name,
                "path": str(p),
                "size_mb": round(stat.st_size / (1024 * 1024), 3),
                "modified_at": datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat(),
            }
        )
    return items
