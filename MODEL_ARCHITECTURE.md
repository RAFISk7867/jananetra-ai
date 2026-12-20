# Jananetra AI — Model Architectures & System Diagrams

## End-to-End Architecture

```mermaid
flowchart LR
  UI["React + Vite + TypeScript\n(Framer Motion, Recharts)"] -->|REST / JWT| NODE["Node.js + Express + TS\n(:5000)"]
  NODE -->|Mongoose| DB[("MongoDB\n(jananetra_ai)")]
  NODE -->|Internal API Key| ML["Python FastAPI ML Service\n(:8001)"]
  ML --> Y["YOLOv12-DualAttn\n(neck.p3_out)"]
  ML --> R["RT-DETR-SwinDConv\n(encoder.ccff_p3)"]
  ML --> B["Baseline Conv-FPN\n(fpn.p3_out)"]
  ML --> CAM["EigenCAM SVD\nExplainability"]
  ML --> CKPT[("models/checkpoints/*.pt")]
```

## Model A — `YOLOv12-DualAttn`
- **File:** `computer_vision/architectures/yolov12_dualattn.py`
- **Core Idea:** R-ELAN-inspired multi-branch backbone + **DualAttentionBlock** (Channel Squeeze-Excitation MLP via avg+max pooling + Spatial Area Attention + depthwise 3×3 local mixing) + high-resolution P2/P3/P4 neck + anchor-free decoupled head.
- **EigenCAM Layer:** `neck.p3_out`

## Model B — `RT-DETR-SwinDConv`
- **File:** `computer_vision/architectures/rtdetr_swindconv.py`
- **Core Idea:** Hierarchical Swin-style Shifted-Window Multi-Head Self-Attention + Depthwise Separable Convolution (`SwinDConvBlock`) backbone + hybrid AIFI/CCFF encoder + 150-query NMS-free transformer decoder.
- **EigenCAM Layer:** `encoder.ccff_p3`

## Model C — `BaselineConvFPN`
- **File:** `computer_vision/architectures/baseline_detector.py`
- **Core Idea:** Standard anchor-free CNN + top-down FPN baseline **without** dual attention or transformer self-attention, sharing the exact same strides `(4, 8, 16)`, loss, and IoU evaluation pipeline for fair comparison.
- **EigenCAM Layer:** `fpn.p3_out`

## Audited Parameter Counts & Architectural Verification

| Model | Verified Parameters | Key Modifications Verified in Code | EigenCAM Target |
|---|---:|---|---|
| `YOLOv12-DualAttn` | 7,715,955 | `DualAttentionBlock` (Channel avg+max MLP + 7×7 Spatial Area Attention + 3×3 depthwise `area_mix`), `RELANAttnStage`, Bi-directional P2/P3/P4 neck (`SmallObjectDualAttnNeck`), anchor-free decoupled head | `neck.p3_out` |
| `RT-DETR-SwinDConv` | 4,926,560 | `DepthwiseSeparableConv`, `WindowSelfAttention` (cyclic `torch.roll` shifted-window MHSA), `SwinDConvBlock`, Hybrid AIFI+CCFF encoder, 150-query NMS-free transformer decoder | `encoder.ccff_p3` |
| `BaselineConvFPN` | 3,448,559 | Standard Conv+BN+SiLU backbone + top-down FPN + decoupled anchor-free head (no attention / transformer blocks) | `fpn.p3_out` |

> **Audit Note on `RT-DETR-SwinDConv`:** `WindowSelfAttention` implements cyclic roll shifting without a border attention mask when `shift_size > 0` (unlike masked Swin attention). It runs and backpropagates cleanly, and this simplification is explicitly documented for research transparency.

## Scientific Integrity
All models are initialized honestly in PyTorch. No checkpoints are fabricated. Until trained `.pt` weights exist under `models/checkpoints/`, adapters report `status = "awaiting_weights"` and refuse to return fake detections.
