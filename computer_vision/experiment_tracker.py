"""Persistent JSON experiment tracker for Jananetra AI training runs."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List


def get_experiments_dir() -> Path:
    d = Path(__file__).resolve().parent.parent / "results" / "experiments"
    d.mkdir(parents=True, exist_ok=True)
    return d


class ExperimentTracker:
    def __init__(self, experiment_id: str) -> None:
        self.experiment_id = experiment_id
        self.exp_dir = get_experiments_dir() / experiment_id
        self.exp_dir.mkdir(parents=True, exist_ok=True)
        self.meta_path = self.exp_dir / "experiment.json"
        self.log_path = self.exp_dir / "train.log"

    def save(self, data: Dict[str, Any]) -> None:
        data["updated_at"] = datetime.now(timezone.utc).isoformat()
        self.meta_path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    def load(self) -> Dict[str, Any] | None:
        if not self.meta_path.is_file():
            return None
        return json.loads(self.meta_path.read_text(encoding="utf-8"))

    def log(self, message: str) -> None:
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        line = f"[{ts}] {message}\n"
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(line)

    def read_logs(self, tail: int = 200) -> List[str]:
        if not self.log_path.is_file():
            return []
        lines = self.log_path.read_text(encoding="utf-8", errors="ignore").splitlines()
        return lines[-tail:]

    @staticmethod
    def list_all() -> List[Dict[str, Any]]:
        root = get_experiments_dir()
        results: List[Dict[str, Any]] = []
        for meta in sorted(root.glob("*/experiment.json"), reverse=True):
            try:
                results.append(json.loads(meta.read_text(encoding="utf-8")))
            except Exception:
                continue
        return results
