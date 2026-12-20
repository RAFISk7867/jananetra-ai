# Jananetra AI — Training & Evaluation Guide

## 0. One-Click Google Colab GPU Notebook (Recommended)
Open [notebooks/jananetra_ai_colab_training.ipynb](notebooks/jananetra_ai_colab_training.ipynb) in Google Colab with a **T4/L4/A100 GPU runtime**. It handles Roboflow download, validation, foreground training for all 3 models, held-out test evaluation, loss curve plotting, and artifact zip download.

## 1. Download & Validate Genuine Dataset
```powershell
$env:ROBOFLOW_API_KEY="YOUR_ROBOFLOW_API_KEY"
python scripts/dataset/dataset_download.py --source primary --out ./datasets/shrimp_pl
python scripts/dataset/dataset_inspection.py --dataset ./datasets/shrimp_pl --output results/dataset_inspection.json
python scripts/dataset/annotation_validation.py --dataset ./datasets/shrimp_pl --output results/annotation_validation.json
python scripts/dataset/duplicate_detection.py --dataset ./datasets/shrimp_pl --output results/duplicate_report.json
python scripts/dataset/dataset_statistics.py --dataset ./datasets/shrimp_pl --output results/dataset_stats.json
```

## 2. Train Models (GPU Recommended)
```powershell
# Proposed Model A
python -m computer_vision.train_yolo12_dualattn --data ./datasets/shrimp_pl --epochs 100 --batch 16 --imgsz 640

# Proposed Model B
python -m computer_vision.train_rtdetr_swindconv --data ./datasets/shrimp_pl --epochs 100 --batch 8 --imgsz 640

# Baseline Model C
python -m computer_vision.train_baseline --data ./datasets/shrimp_pl --epochs 100 --batch 16 --imgsz 640
```

Checkpoints are automatically saved to `models/checkpoints/<model_key>.pt`.

## 3. Evaluate Against Validation / Test Split
```powershell
python -m computer_vision.evaluate --model yolov12_dualattn --dataset ./datasets/shrimp_pl --name shrimp_val
python -m computer_vision.evaluate --model rtdetr_swindconv --dataset ./datasets/shrimp_pl --name shrimp_val
```

## 4. Local Service Startup (3 Terminals)
```powershell
# Terminal 1: Python ML Service (:8001)
uvicorn ml_service.main:app --host 127.0.0.1 --port 8001 --reload

# Terminal 2: Node.js Express + MongoDB Backend (:5000)
cd server
npm run dev

# Terminal 3: React Vite Frontend (:5173)
cd frontend
npm run dev
```
