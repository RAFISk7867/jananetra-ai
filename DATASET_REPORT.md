# Jananetra AI — Dataset Research & Verification Report

## Verified Primary Dataset
- **Source:** `saijaswanthbehara/pl-detection-gktye/dataset/1` (Roboflow Universe, YOLO format)
- **URL:** https://universe.roboflow.com/saijaswanthbehara/pl-detection-gktye/dataset/1
- **License:** CC BY 4.0 (verify `README.roboflow.txt`)
- **Status:** **`validated`** (verified from `results/dataset_inspection.json`, `results/annotation_validation.json`, `results/duplicate_report.json`, and `results/dataset_stats.json`)

## Exact Verified Composition

| Split | Images | Labels | Paired | Missing | Orphan | Empty |
|---|---:|---:|---:|---:|---:|---:|
| `train` | 2,688 | 2,688 | 2,688 | 0 | 0 | 0 |
| `valid` | 772 | 772 | 772 | 0 | 0 | 0 |
| `test` | 377 | 377 | 377 | 0 | 0 | 0 |
| **Total** | **3,837** | **3,837** | **3,837** | **0** | **0** | **0** |

- **Classes:** 1 (`shrimp`, class ID `0`)
- **Image resolution:** Uniform **`640 × 640`** (min/mean/max width & height all `640`)
- **Total valid bounding boxes:** **`146,583`** (`0` corrupt images, `0` invalid boxes, `0` empty labels)
- **Density statistics:** Mean **`38.2`** boxes/image | Min `1` | **Max `300`** *(explains why `RT-DETR`'s `num_queries=150` is under-provisioned for the densest scenes!)*
- **Object scale:** Median bounding-box area ratio = **`0.000742`** (0.074% of image area — extremely small objects)

## Duplicate & Leakage Audit
- **Exact duplicate groups:** `0`
- **Cross-split exact leakage:** `0`
- **Near-duplicate groups (dHash):** `1`
- **Cross-split near-duplicate leakage:** `1` (transparently reported for research integrity)

## Secondary Candidate (Unused)
- `teramina/pl-detection/dataset/1` (MIT License) — https://universe.roboflow.com/teramina/pl-detection/dataset/1
