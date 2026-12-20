"""End-to-end FastAPI tests covering Auth, Upload, Models, Honest Missing-Weights Handling,
Live PyTorch Inference (with temporary checkpoint), EigenCAM, Analytics, and History CRUD."""

from __future__ import annotations

import io
from pathlib import Path

import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

from backend.main import app
from computer_vision.adapters import get_model_registry


@pytest.fixture()
def client():
    with TestClient(app) as c:
        yield c


def _make_png_bytes(width: int = 320, height: int = 240) -> bytes:
    img = Image.new("RGB", (width, height), color=(18, 65, 92))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_health_and_models_status(client: TestClient):
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json()["service"] == "Jananetra AI"

    r_models = client.get("/api/models")
    assert r_models.status_code == 200
    keys = {m["model_key"] for m in r_models.json()}
    assert {"yolov12_dualattn", "rtdetr_swindconv"}.issubset(keys)


def test_full_user_journey_auth_upload_predict_history_analytics(client: TestClient, tmp_path: Path):
    email = "qa.researcher@example.com"
    password = "StrongPassword123!"

    # 1. Register (or login if already present from prior local run)
    reg = client.post(
        "/api/auth/register",
        json={
            "email": email,
            "full_name": "QA Researcher",
            "organization": "Aquaculture QA Lab",
            "role": "researcher",
            "password": password,
        },
    )
    if reg.status_code == 409:
        reg = client.post("/api/auth/login", json={"email": email, "password": password})
    assert reg.status_code in (200, 201)
    token = reg.json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}

    # 2. Me & Settings update
    me = client.get("/api/auth/me", headers=headers)
    assert me.status_code == 200
    assert me.json()["email"] == email

    upd = client.patch(
        "/api/auth/settings",
        headers=headers,
        json={"organization": "Coastal Hatchery QA", "default_confidence": 0.4},
    )
    assert upd.status_code == 200
    assert upd.json()["organization"] == "Coastal Hatchery QA"

    # 3. Invalid file upload rejection
    bad_up = client.post(
        "/api/detection/upload",
        headers=headers,
        files={"file": ("bad.txt", b"not an image", "text/plain")},
    )
    assert bad_up.status_code == 400

    # 4. Valid image upload
    png_bytes = _make_png_bytes(400, 300)
    up = client.post(
        "/api/detection/upload",
        headers=headers,
        files={"file": ("shrimp_tray_test.png", png_bytes, "image/png")},
    )
    assert up.status_code == 201
    image_id = up.json()["id"]

    # 5. Missing weights honest 422 response when no checkpoint exists
    registry = get_model_registry()
    adapter = registry.get("yolov12_dualattn")
    was_loaded = adapter.weights_loaded
    orig_ckpt = adapter.checkpoint_path
    if not was_loaded:
        pred_missing = client.post(
            "/api/detection/predict",
            headers=headers,
            json={"image_id": image_id, "model_key": "yolov12_dualattn", "confidence_threshold": 0.35},
        )
        assert pred_missing.status_code == 422
        assert pred_missing.json()["detail"]["code"] == "MODEL_WEIGHTS_MISSING"

    # 6. Temporary valid PyTorch checkpoint test for full real inference + EigenCAM + history + delete
    temp_ckpt = tmp_path / "yolov12_test.pt"
    torch.save({"model_state_dict": adapter.model.state_dict()}, temp_ckpt)
    try:
        adapter.checkpoint_path = temp_ckpt
        assert adapter.try_load_weights() is True

        pred_ok = client.post(
            "/api/detection/predict",
            headers=headers,
            json={
                "image_id": image_id,
                "model_key": "yolov12_dualattn",
                "confidence_threshold": 0.5,
                "small_object_tiling": False,
            },
        )
        assert pred_ok.status_code == 200
        job_id = pred_ok.json()["job_id"]
        assert pred_ok.json()["status"] == "completed"
        assert pred_ok.json()["annotated_image_url"].startswith("/media/results/")

        # EigenCAM endpoint
        cam = client.post(
            "/api/explainability/eigencam",
            headers=headers,
            json={"image_id": image_id, "model_key": "yolov12_dualattn", "job_id": job_id},
        )
        assert cam.status_code == 200
        assert cam.json()["target_layer"] == "neck.p3_out"

        # Analytics & History
        ov = client.get("/api/analytics/overview", headers=headers)
        assert ov.status_code == 200
        assert ov.json()["completed_jobs"] >= 1

        hist = client.get("/api/detection/history", headers=headers)
        assert hist.status_code == 200
        assert any(item["job_id"] == job_id for item in hist.json())

        # Delete record
        dele = client.delete(f"/api/detection/{job_id}", headers=headers)
        assert dele.status_code == 200
    finally:
        adapter.checkpoint_path = orig_ckpt
        adapter.try_load_weights()

    # 7. Logout revokes session
    lo = client.post("/api/auth/logout", headers=headers)
    assert lo.status_code == 200
    me_after = client.get("/api/auth/me", headers=headers)
    assert me_after.status_code == 401
