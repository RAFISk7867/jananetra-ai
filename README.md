# Jananetra AI

**Precision Vision for Smarter Aquaculture.**

Jananetra AI is an end-to-end aquaculture computer vision platform for post-larval shrimp detection, automated counting, dual-model benchmarking (`YOLOv12-DualAttn` vs. `RT-DETR-SwinDConv`), and `EigenCAM` spatial explainability.

---

## Key Features

- **Public Landing Page & 12-Slide Startup Pitch Deck (`/pitch-deck`)**: Scientific presentation, interactive 5-step sample detection demonstration, curated Wikimedia Commons shrimp asset library, and keyboard-navigable investor deck with PDF print export.
- **Signature Rotating Shrimp Loader (`ShrimpLoader`)**: Custom 360-degree rotating anatomical prawn vector with orbital ring and water ripples shown during initialization, authentication, image verification, detection inference, model comparison, and EigenCAM generation.
- **Dual Deep-Learning Model Integration**:
  - **YOLOv12-DualAttn**: R-ELAN + Spatial-Channel Dual Attention backbone with high-resolution P2/P3/P4 neck (`neck.p3_out` EigenCAM target).
  - **RT-DETR-SwinDConv**: Shifted-Window Attention + Depthwise Separable Conv backbone with AIFI/CCFF hybrid encoder and 150-query transformer decoder (`encoder.ccff_p3` EigenCAM target).
- **Small-Object Preprocessing**: Aquaculture LAB-CLAHE contrast enhancement + overlapping `640px` tile slicing + class-aware NMS merging.
- **Scientific Integrity**: Zero fabricated weights, fake counts, or invented benchmarks. Unloaded checkpoints trigger explicit setup guidance and an isolated **Sample Demonstration Mode** that is never mixed with live predictions. Unmeasured validation metrics display `"Not evaluated"`.
- **Full-Stack Persistence**: FastAPI REST API + SQLAlchemy ORM (SQLite local dev / PostgreSQL production), bcrypt password hashing, JWT + revocable session tracking, detection history, and Recharts analytics.

---

## Project Structure

```text
jananetra-ai/
├── frontend/               # React 18, TypeScript, Vite, Tailwind CSS, Framer Motion, Recharts
├── backend/                # FastAPI REST APIs, JWT/bcrypt auth, SQLAlchemy models
├── computer_vision/        # PyTorch architectures, preprocessing, dataset loader, train/eval/infer, EigenCAM
├── models/checkpoints/     # Trained .pt model weights (not committed to git)
├── datasets/               # Aquaculture shrimp datasets (YOLO/COCO format)
├── database/migrations/    # SQL schema definitions (PostgreSQL & SQLite compatible)
├── uploads/                # Uploaded user imagery (gitignored)
├── results/                # Annotated detection outputs & EigenCAM heatmaps (gitignored)
├── assets/shrimp/          # Curated shrimp photography & attribution manifest
├── documentation/          # API, model/dataset, and deployment guides
├── tests/                  # Automated pytest suite
└── deployment/             # Dockerfiles, nginx.conf, docker-compose.yml
```

---

## Quick Start (Local Development)

### 1. Environment Configuration
Copy `.env.example` to `.env` in the project root and set a strong `JWT_SECRET_KEY`.

### 2. Backend Setup (FastAPI + SQLite)
```powershell
cd C:\Users\rafi1\.gemini\antigravity\scratch\jananetra-ai
python -m pip install -r requirements.txt
uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
```
Swagger API documentation is available at `http://localhost:8000/docs`.

### 3. Frontend Setup (React + Vite)
```powershell
cd C:\Users\rafi1\.gemini\antigravity\scratch\jananetra-ai\frontend
npm install
npm run dev
```
Open `http://localhost:5173`.

---

## Model Checkpoints & Dataset Pipeline

Trained `.pt` weights are **not** bundled in this repository. To enable live inference and genuine EigenCAM explanations:

1. Prepare a YOLO-format post-larval shrimp dataset under `datasets/shrimp_pl/` (`images/` + `labels/`).
2. Train models independently:
   ```powershell
   python -m computer_vision.train --model yolov12_dualattn --dataset ./datasets/shrimp_pl --epochs 50
   python -m computer_vision.train --model rtdetr_swindconv --dataset ./datasets/shrimp_pl --epochs 50
   ```
3. Evaluate against validation ground truth to populate `ModelComparison` metrics:
   ```powershell
   python -m computer_vision.evaluate --model yolov12_dualattn --dataset ./datasets/shrimp_pl --name shrimp_val
   ```
4. Checkpoints are loaded automatically from `models/checkpoints/yolov12_dualattn.pt` and `models/checkpoints/rtdetr_swindconv.pt`.

See [MODEL_AND_DATASET_SETUP.md](documentation/MODEL_AND_DATASET_SETUP.md) for complete instructions.

---

## Testing

```powershell
# Backend & Computer Vision tests
python -m pytest -v tests/

# Frontend TypeScript check & production build
cd frontend
npm run build
```
