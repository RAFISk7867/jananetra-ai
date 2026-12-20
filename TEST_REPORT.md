# Jananetra AI — Verified Test & Smoke-Test Report

**Date:** 2026-12-20

## 1. Automated Python Tests (`pytest`)
- **Result:** **11 passed, 0 failed**
  - `test_yolov12_dualattn_forward_and_decode` — PASSED
  - `test_rtdetr_swindconv_forward_and_decode` — PASSED
  - `test_small_object_preprocessing_and_nms` — PASSED
  - `test_eigencam_svd_on_both_architectures` — PASSED
  - `test_detection_metrics_calculation` — PASSED
  - `test_baseline_convfpn_forward_and_decode` — PASSED
  - `test_dataset_scripts_handle_missing_directory_honestly` — PASSED
  - `test_ml_service_health_and_models` — PASSED
  - `test_ml_service_training_refuses_fake_epochs_without_dataset` — PASSED
  - `test_health_and_models_status` — PASSED
  - `test_full_user_journey_auth_upload_predict_history_analytics` — PASSED

## 2. Genuine PyTorch Training Smoke Test (3 Steps on `assets/shrimp/shrimp-larva-2.jpg`)
> **Honest Scope Note:** This verifies forward propagation, loss computation, backpropagation, AdamW updates, and strict checkpoint save/reload. It is **NOT** a full PL-Detection dataset training run and produces **NO** benchmark accuracy metrics.

| Model | Verified Parameters | Losses (Steps 1→3) | Final Grad Norm | Checkpoint Size & Reload | Time (CPU, 256×256) |
|---|---:|---|---:|---|---:|
| `yolov12_dualattn` | 7,715,955 | `[13.5908, 12.1599, 10.2010]` | 299.014 | 88.77 MB — OK | 1.04s |
| `rtdetr_swindconv` | 4,926,560 | `[0.7367, 0.1846, 0.1508]` | 2.235 | 56.64 MB — OK | 0.54s |
| `baseline_convfpn` | 3,448,559 | `[13.8330, 7.4017, 9.8400]` | 93.603 | 39.61 MB — OK | 0.53s |

## 3. Builds & Live Integration
- **Node.js TypeScript Backend (`server/`):** `npm run build` (`tsc`) — exit `0`.
- **Live Express + MongoDB v8.0.10 Test:** Verified `/api/health`, `/api/models` (3 models persisted), `/api/datasets` (2 Roboflow candidates persisted), `/api/auth/register` & `/api/auth/login` (JWT issued), `/api/dashboard/stats` (truthful zeros).
- **React Vite Frontend (`frontend/`):** `npm run build` (`tsc -b && vite build`) — exit `0` (2,370 modules).
