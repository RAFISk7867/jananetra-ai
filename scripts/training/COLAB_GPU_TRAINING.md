# Jananetra AI — Cloud GPU Training Workflow (Colab / Kaggle / RunPod)

Because the local environment has `PyTorch 2.10.0+cpu` (`cuda: False`), full multi-epoch training on the PL-Detection dataset (~3,837 images) should run on a CUDA GPU.

## Step 1: Clone / Upload Repository & Install Dependencies
```bash
pip install torch torchvision opencv-python numpy pandas matplotlib seaborn scikit-learn roboflow fastapi uvicorn pydantic
```

## Step 2: Obtain & Configure Your Roboflow API Key
1. Create a free account at https://app.roboflow.com
2. Go to **Settings → Roboflow API** and copy your **Private API Key**.
3. Never commit this key to git. Set it in your shell/notebook:
```bash
export ROBOFLOW_API_KEY="your_private_api_key_here"
```

## Step 3: Download & Verify the Genuine Dataset
```bash
python scripts/dataset/dataset_download.py --source primary --out ./datasets/shrimp_pl
python scripts/dataset/dataset_inspection.py --dataset ./datasets/shrimp_pl --output results/dataset_inspection.json
python scripts/dataset/annotation_validation.py --dataset ./datasets/shrimp_pl --output results/annotation_validation.json
python scripts/dataset/duplicate_detection.py --dataset ./datasets/shrimp_pl --output results/duplicate_report.json
python scripts/dataset/dataset_statistics.py --dataset ./datasets/shrimp_pl --output results/dataset_stats.json
```

## Step 4: Train All 3 Models on CUDA GPU
```bash
python -m computer_vision.train_yolo12_dualattn --data ./datasets/shrimp_pl --epochs 100 --batch 16 --imgsz 640
python -m computer_vision.train_rtdetr_swindconv --data ./datasets/shrimp_pl --epochs 100 --batch 8 --imgsz 640
python -m computer_vision.train_baseline --data ./datasets/shrimp_pl --epochs 100 --batch 16 --imgsz 640
```

## Step 5: Evaluate on Held-Out Test Split
```bash
python -m computer_vision.evaluate --model yolov12_dualattn --dataset ./datasets/shrimp_pl --name test_eval
python -m computer_vision.evaluate --model rtdetr_swindconv --dataset ./datasets/shrimp_pl --name test_eval
```

## Step 6: Bring Checkpoints Back Locally
Download:
- `models/checkpoints/yolov12_dualattn.pt`
- `models/checkpoints/rtdetr_swindconv.pt`
- `models/checkpoints/baseline_convfpn.pt`

Place them into `C:\Users\rafi1\.gemini\antigravity\scratch\jananetra-ai\models\checkpoints\`.
The Python ML service (`ml_service/main.py`) and Node.js backend (`server/`) will automatically detect and load them for real live inference and EigenCAM heatmaps.
