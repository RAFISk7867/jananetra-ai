"""Tests for BaselineConvFPN, dataset verification utilities, and ML microservice."""

from __future__ import annotations

from pathlib import Path

import torch
from fastapi.testclient import TestClient

from computer_vision.architectures.baseline_detector import BaselineConvFPN
from ml_service.main import app as ml_app
from scripts.dataset.annotation_validation import validate_annotations
from scripts.dataset.dataset_inspection import inspect_dataset
from scripts.dataset.duplicate_detection import detect_duplicates


def test_baseline_convfpn_forward_and_decode() -> None:
    model = BaselineConvFPN(num_classes=1, base_ch=16)
    model.eval()
    x = torch.randn(1, 3, 128, 128)
    out = model(x)
    assert len(out["boxes"]) == 3
    assert len(out["scores"]) == 3
    decoded = model.decode(out, conf_threshold=0.99)
    assert len(decoded) == 1
    assert "boxes" in decoded[0] and "scores" in decoded[0]


def test_dataset_scripts_handle_missing_directory_honestly(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist"
    assert inspect_dataset(missing)["status"] == "dataset_missing"
    assert validate_annotations(missing)["status"] == "dataset_missing"
    assert detect_duplicates(missing)["status"] == "dataset_missing"


def test_ml_service_health_and_models() -> None:
    client = TestClient(ml_app)
    r_health = client.get("/health")
    assert r_health.status_code == 200
    body = r_health.json()
    assert body["service"] == "jananetra-ml-service"
    assert "yolov12_dualattn" in body["models_loaded"]
    assert "rtdetr_swindconv" in body["models_loaded"]
    assert "baseline_convfpn" in body["models_loaded"]

    r_models = client.get("/models")
    assert r_models.status_code == 200
    assert len(r_models.json()["models"]) == 3


def test_ml_service_training_refuses_fake_epochs_without_dataset(tmp_path: Path) -> None:
    client = TestClient(ml_app)
    res = client.post(
        "/training/start",
        json={
            "model_key": "baseline_convfpn",
            "dataset_path": str(tmp_path / "missing_dataset"),
            "epochs": 2,
        },
    )
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "failed"
    assert data["current_epoch"] == 0
