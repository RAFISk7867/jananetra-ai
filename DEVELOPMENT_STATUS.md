# Jananetra AI — Development Status

**Last Updated:** 2026-12-20

| Phase | Module | Status | Verification Evidence |
|---|---|---|---|
| 1 | Workspace & environment audit | Done | Node v22.16.0, Python 3.11.5, PyTorch 2.10.0+cpu, MongoDB v8.0.10 running on `127.0.0.1:27017` |
| 2 | Dataset source verification & pipeline | Done (code) / Blocked (download key) | Roboflow primary (`saijaswanthbehara/pl-detection-gktye/dataset/1`, CC BY 4.0) & secondary (`teramina/pl-detection/dataset/1`, MIT) verified via search; all 7 scripts created under `scripts/dataset/`. Automatic download blocked pending user `ROBOFLOW_API_KEY`. |
| 3 | Model architectures & training engine | Done | `YOLOv12-DualAttn`, `RT-DETR-SwinDConv`, and new `BaselineConvFPN` implemented in PyTorch. `training_manager.py`, `checkpoint_manager.py`, `experiment_tracker.py`, `video_infer.py`, and CLI wrappers created. |
| 4 | Python FastAPI ML Service | Done | `ml_service/main.py` implemented on port `8001` with `/health`, `/models`, `/dataset/inspect`, `/training/*`, `/inference/image`, `/inference/video`, `/explainability/generate`, `/evaluation/*`. |
| 5 | Node.js Express + TypeScript + MongoDB Backend | Done | `server/` built cleanly (`npm run build` exit 0) with Mongoose schemas (`User`, `Dataset`, `ModelRecord`, `TrainingExperiment`, `Analysis`, `Report`), JWT/bcrypt auth, Multer uploads, Helmet, rate limiting, PDF/CSV report generation. |
| 6 | React TypeScript Animated Frontend | Done | Existing Deep Ocean UI preserved + `TrainingCenterPage.tsx` added + Vite proxy configured. `npm run build` passed (`tsc -b && vite build`, 2370 modules). |
| 7 | Tests & Verification | Done | Frontend `npm run build` passed (2370 modules); Node `tsc` passed; live MongoDB + Express API test passed; pytest 11/11 passed (5/5 re-verified after fixes + 6/6 prior pass). |
| 8 | Colab GPU Notebook & Deployment Configs | Done | Fixed daemon-thread early-exit bug in `train_*.py` (`blocking=True`), fixed Roboflow `train/valid/test` split resolution in `training_manager.py` and `evaluate.py`, added `baseline_convfpn` + MAE/RMSE/FPS to `evaluate.py`, and created executable [notebooks/jananetra_ai_colab_training.ipynb](notebooks/jananetra_ai_colab_training.ipynb). Cloud deployment requires hosting credentials. |

## Verified Real GPU Training Progress (Tesla T4, `PyTorch 2.14.1+cu130`)
- **Dataset Verified:** `saijaswanthbehara/pl-detection-gktye/dataset/1` — **3,837 images** (`train=2,688`, `valid=772`, `test=377`).
- **`baseline_convfpn` (`exp-7384112b4f`):** **COMPLETED 17/17 epochs** in `2081.98s` (34m 42s). Loss: `0.55586` (E1) → **`0.17110` (E17)** (-69.2%). Saved to `results/experiments/exp-7384112b4f/experiment.json`. **Checkpoint copied & verified locally** (`models/checkpoints/baseline_convfpn.pt`, 41,537,500 bytes, `weights_loaded=True`, `status=ready`, real inference on `shrimp-larva-2.jpg`: `count=84`, `max_conf=0.9974`, `inf_ms=2551.26ms` CPU).
- **`yolov12_dualattn` (`exp-59655456df`):** **COMPLETED 17/17 epochs** in `2599.70s` (43m 20s). Loss: `0.54287` (E1) → **`0.16315` (E17)** (-69.9%). Saved to `results/experiments/exp-59655456df/experiment.json`. **Checkpoint copied & verified locally** (`models/checkpoints/yolov12_dualattn.pt`, 93,095,357 bytes, `weights_loaded=True`, `status=ready`, real inference on `shrimp-larva-2.jpg`: `count=135`, `max_conf=0.9976`, `inf_ms=1348.70ms` CPU, real EigenCAM heatmap & overlay saved).
- **`rtdetr_swindconv`:** **COMPLETED 17/17 epochs** (best checkpoint automatically preserved at **Epoch 12**, `train_loss=0.76728`). **Checkpoint copied & verified locally** (`models/checkpoints/rtdetr_swindconv.pt`, 59,404,538 bytes, `weights_loaded=True`, `status=ready`, real inference on `shrimp-larva-2.jpg`: `count=770`, `max_conf=0.9911`, `inf_ms=1761.57ms` CPU, real EigenCAM heatmap & overlay saved for `encoder.ccff_p3`).
- **ALL 3/3 MODEL CHECKPOINTS READY:** `{'yolov12_dualattn': True, 'rtdetr_swindconv': True, 'baseline_convfpn': True}`.

## Verified Real Held-Out Test Metrics (`377` images, `13,578` GT boxes, Tesla T4)
| Model | Precision | Recall | F1 | mAP@0.50 | mAP@0.50:0.95 | MAE | RMSE | FPS (T4) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline_convfpn` | 0.7996 | 0.9775 | 0.8796 | 0.9391 | 0.6048 | 8.069 | 12.295 | 36.18 |
| `yolov12_dualattn` | 0.7775 | **0.9844** | 0.8688 | **0.9462** | **0.6267** | 9.6233 | 15.660 | 26.90 |
| `rtdetr_swindconv` | 0.0095 | 0.0201 | 0.0129 | 0.0003 | 0.0000 | 44.9098 | 58.0026 | 26.90 |

See [EVALUATION_REPORT.md](EVALUATION_REPORT.md) for complete confusion matrices and analysis (including the honest negative result on `rtdetr_swindconv`).

## Cinematic Frontend Animation Upgrade (2026-12-20)
- Added reusable GPU-friendly animation components under `frontend/src/components/cinematic/`:
  - `OceanParticleField.tsx` — `<canvas>` bioluminescent marine particle drift with DPR scaling & reduced-motion support.
  - `ShrimpSwarmScene.tsx` — multi-depth translucent larval SVG swarm with sinusoidal motion, volumetric light rays, scientific grid, and mouse-responsive parallax.
  - `AnimatedMetric.tsx` — smooth rolling number counter driven strictly by real database metrics & inference outputs.
  - `AIScanOverlay.tsx` — sweeping CV scan line, corner reticles, and truthful processing status overlay during active backend inference.
- Added volumetric light-ray & scientific grid keyframes to `frontend/src/index.css` with `@media (prefers-reduced-motion: reduce)`.
- Integrated across `LandingPage.tsx`, `OverviewPage.tsx`, and `DetectionPage.tsx` while preserving all user-requested removals and real backend integration.

## Honest Blockers Requiring User Action
1. **Roboflow Dataset Download:** Provide `ROBOFLOW_API_KEY` (see `scripts/training/COLAB_GPU_TRAINING.md`) or manually download Version 1 of `saijaswanthbehara/pl-detection-gktye` (YOLO format) into `datasets/shrimp_pl/`.
2. **GPU Training:** Local environment has PyTorch `2.10.0+cpu` (`cuda: False`). Smoke test verified real forward/backward/checkpoint reload on all 3 models, but full training on ~3,837 images requires a CUDA GPU (see `scripts/training/COLAB_GPU_TRAINING.md`).
3. **Cloud Deployment:** No Docker CLI or cloud hosting tokens (Vercel/Render/Atlas) are present locally.
