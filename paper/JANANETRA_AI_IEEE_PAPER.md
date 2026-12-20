# Jananetra AI: Dual-Attention Deep Learning, Transformer Benchmarking, and Explainable Deployment for Post-Larval Shrimp Detection and Counting

**Shaik Rafi**  
*Department of Artificial Intelligence and Data Science — Final-Year B.Tech Major Project*

---

## Abstract
Accurate counting of post-larval (PL) shrimp is critical for feed budgeting, stocking density calibration, and economic transparency in commercial aquaculture hatcheries. This paper presents **Jananetra AI**, an end-to-end deep-learning computer vision platform integrating dataset verification, custom object-detection architectures, real GPU training, held-out test benchmarking, EigenCAM spatial explainability, and full-stack web deployment. On the verified public **PL-Detection** dataset (`3,837` images, `146,583` bounding boxes; `2,688` train / `772` validation / `377` test; uniform `640×640`; median box area ratio `0.000742`; max `300` shrimp/image), three PyTorch architectures were trained on a Tesla T4 GPU for `17` epochs: *BaselineConvFPN* (`3,448,559` params), *YOLOv12-DualAttn* (`7,715,955` params), and *RT-DETR-SwinDConv* (`4,926,560` params). On the `377`-image held-out test set (`13,578` ground-truth boxes, `conf=0.35`, `iou=0.45`), **YOLOv12-DualAttn** achieved **mAP@0.50 = 0.9462** (+0.71 pp over baseline), **mAP@0.50:0.95 = 0.6267** (+2.19 pp), and **Recall = 0.9844** (`212` missed shrimp vs. `305` for baseline) at `26.90 FPS`. **BaselineConvFPN** achieved higher speed (`36.18 FPS`), F1 (`0.8796`), and lower MAE (`8.069`) at the fixed threshold. We also honestly report transformer under-convergence in **RT-DETR-SwinDConv** (`mAP@0.50 = 0.0003`) due to `Q=150 < 300` max object density, simplified greedy L1 matching, and lack of pretraining.

---

## Key Verified Tables

### Table I — Dataset Audit (`saijaswanthbehara/pl-detection-gktye/dataset/1`)
| Split | Images | Labels | Corrupt / Invalid | Empty |
|---|---:|---:|---:|---:|
| Train | 2,688 | 2,688 | 0 / 0 | 0 |
| Validation | 772 | 772 | 0 / 0 | 0 |
| Test | 377 | 377 | 0 / 0 | 0 |
| **Total** | **3,837** | **3,837** | **0 / 0** | **0** |

*Total valid boxes: `146,583` | Mean density: `38.2`/image | Max density: `300`/image | Median box area ratio: `0.000742` | Exact duplicates: `0` | Exact cross-split leakage: `0` | Near-duplicate groups (dHash): `1`.*

### Table II — Held-Out Test Set Benchmark (`377` images, `13,578` GT boxes, Tesla T4)
| Model | Params | Prec. | Recall | F1 | **mAP@0.50** | **mAP@0.50:0.95** | TP | FP | FN | MAE | RMSE | T4 FPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `BaselineConvFPN` | 3,448,559 | **0.7996** | 0.9775 | **0.8796** | 0.9391 | 0.6048 | 13,273 | **3,327** | 305 | **8.069** | **12.295** | **36.18** |
| `YOLOv12-DualAttn` | 7,715,955 | 0.7775 | **0.9844** | 0.8688 | **0.9462** | **0.6267** | **13,366** | 3,826 | **212** | 9.6233 | 15.660 | 26.90 |
| `RT-DETR-SwinDConv` | 4,926,560 | 0.0095 | 0.0201 | 0.0129 | 0.0003 | 0.0000 | 273 | 28,532 | 13,305 | 44.9098 | 58.0026 | 26.90 |

---

## Live Figures Available in `results/`
- Training loss curves: [training_loss_curves.png](file:///C:/Users/rafi1/.gemini/antigravity/scratch/jananetra-ai/results/training_loss_curves.png)
- `YOLOv12-DualAttn` annotated output: [real_yolo12_larva2_annotated.jpg](file:///C:/Users/rafi1/.gemini/antigravity/scratch/jananetra-ai/results/real_yolo12_larva2_annotated.jpg)
- `YOLOv12-DualAttn` EigenCAM overlay: [real_yolo12_larva2_eigencam_overlay.jpg](file:///C:/Users/rafi1/.gemini/antigravity/scratch/jananetra-ai/results/real_yolo12_larva2_eigencam_overlay.jpg)

> Full compilable LaTeX IEEEtran manuscript: [jananetra_ai_ieee.tex](file:///C:/Users/rafi1/.gemini/antigravity/scratch/jananetra-ai/paper/jananetra_ai_ieee.tex) + [references.bib](file:///C:/Users/rafi1/.gemini/antigravity/scratch/jananetra-ai/paper/references.bib).
