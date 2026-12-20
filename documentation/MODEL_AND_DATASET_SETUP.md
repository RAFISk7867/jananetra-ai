# Model, Dataset & Evaluation Setup Guide

## 1. Missing Assets Notice

By design, **no fabricated or dummy trained weights** are shipped in `models/checkpoints/`. Until trained `.pt` checkpoints are provided:
- `GET /api/models/status` reports `weights_loaded: false` (`status: "awaiting_weights"`).
- `POST /api/detection/predict` and `POST /api/explainability/eigencam` return HTTP `422` (`MODEL_WEIGHTS_MISSING`).
- The UI exposes a clearly labeled **Sample Demonstration Mode** separate from live model inference.
- **Model Comparison** displays `"Not evaluated"` until `computer_vision.evaluate` records real measurements against labeled ground truth.

---

## 2. Dataset Folder Structure

### YOLO Format (Supported by `train.py` & `evaluate.py`)
```text
datasets/shrimp_pl/
├── images/
│   ├── tray_001.jpg
│   └── tray_002.jpg
└── labels/
    ├── tray_001.txt
    └── tray_002.txt
```
Each `.txt` file contains normalized bounding boxes (`class_id cx cy w h`, one shrimp per line):
```text
0 0.4125 0.3080 0.0420 0.0290
0 0.6510 0.5440 0.0390 0.0310
```

### COCO JSON Format
Supported via `computer_vision.dataset.load_coco_annotations(json_path, images_dir)`.

---

## 3. Commands

### Validate Dataset
```powershell
python -c "from pathlib import Path; from computer_vision.dataset import validate_yolo_dataset; print(validate_yolo_dataset(Path('datasets/shrimp_pl')))"
```

### Train Models
```powershell
python -m computer_vision.train --model yolov12_dualattn --dataset ./datasets/shrimp_pl --epochs 50 --batch-size 4
python -m computer_vision.train --model rtdetr_swindconv --dataset ./datasets/shrimp_pl --epochs 50 --batch-size 4
```

### Evaluate Models (Populates Database Evaluation Metrics)
```powershell
python -m computer_vision.evaluate --model yolov12_dualattn --dataset ./datasets/shrimp_pl --name shrimp_val --split val
python -m computer_vision.evaluate --model rtdetr_swindconv --dataset ./datasets/shrimp_pl --name shrimp_val --split val
```

### CLI Single-Image Inference
```powershell
python -m computer_vision.infer --model yolov12_dualattn --image path/to/tray.jpg --output results/tray_out.jpg --conf 0.35
```
