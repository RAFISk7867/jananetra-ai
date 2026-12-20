# Jananetra AI — Real Held-Out Test Set Evaluation Report

**Dataset:** `saijaswanthbehara/pl-detection-gktye/dataset/1` (Roboflow Universe, YOLO format)  
**Test Split:** `377` unseen images, **`13,578` ground-truth post-larval shrimp bounding boxes** (mean 36.02 shrimp/image)  
**Training Hardware:** Google Colab Tesla T4 GPU (`PyTorch 2.14.1+cu130`), `17` epochs per model, `imgsz=640`, `seed=42`

## Measured Results (`conf=0.35`, `iou=0.45`)

| Model | Params | Precision | Recall | F1 | **mAP@0.50** | **mAP@0.50:0.95** | TP | FP | FN | MAE | RMSE | Latency (T4) | FPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`baseline_convfpn`** | 3,448,559 | **0.7996** | 0.9775 | **0.8796** | 0.9391 | 0.6048 | 13,273 | **3,327** | 305 | **8.069** | **12.295** | **27.64 ms** | **36.18** |
| **`yolov12_dualattn`** | 7,715,955 | 0.7775 | **0.9844** | 0.8688 | **0.9462** | **0.6267** | **13,366** | 3,826 | **212** | 9.6233 | 15.660 | 37.17 ms | 26.90 |
| **`rtdetr_swindconv`** | 4,926,560 | 0.0095 | 0.0201 | 0.0129 | 0.0003 | 0.0000 | 273 | 28,532 | 13,305 | 44.9098 | 58.0026 | 37.17 ms | 26.90 |

## Key Scientific Findings (Strictly Evidence-Based)

1. **`YOLOv12-DualAttn` vs. `BaselineConvFPN`:**
   - **+0.71% mAP@0.50** (`0.9462` vs `0.9391`).
   - **+2.19% mAP@0.50:0.95** (`0.6267` vs `0.6048`), demonstrating tighter bounding-box localization from the dual channel-spatial attention module and P2/P3/P4 neck.
   - **+0.69% Recall** (`0.9844` vs `0.9775`), reducing missed shrimp from `305` down to **`212`** (-30.5% false negatives).
   - At the fixed `conf=0.35` threshold, `BaselineConvFPN` achieves higher F1 (`0.8796` vs `0.8688`), lower raw count MAE (`8.069` vs `9.6233`), and faster inference (`36.18 FPS` vs `26.90 FPS`). Threshold tuning (e.g., `conf=0.50`) is expected to raise Precision and lower MAE for `YOLOv12-DualAttn`.

2. **Honest Negative Result — `RT-DETR-SwinDConv`:**
   - Trained from scratch without ImageNet pretraining for only `17` epochs using greedy L1 bipartite matching (without optimal Hungarian assignment, GIoU loss, or auxiliary decoder supervision) and `num_queries=150`, the transformer detector severely under-converged (`mAP@0.50 = 0.0003`, `28,532` false positives).
   - Recommended fix for future iterations: optimal Hungarian matcher + GIoU + Varifocal loss + auxiliary decoder losses + `num_queries >= 300` + ImageNet-pretrained backbone + 100–200 epochs.
