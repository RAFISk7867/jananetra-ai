# Jananetra AI — Honest Limitations & Constraints

1. **Dataset Download Requires Credentials:** Automated download from Roboflow Universe (`saijaswanthbehara/pl-detection-gktye/dataset/1` and `teramina/pl-detection/dataset/1`) requires a valid `ROBOFLOW_API_KEY`.
2. **No Trained Weights Bundled:** The workspace currently has no downloaded PL-Detection dataset and no CUDA GPU (`torch 2.10.0+cpu`), so trained `.pt` checkpoints are not bundled and evaluation metrics remain honestly `null` / `"Not evaluated"`.
3. **CPU Training Speed:** Full training of `YOLOv12-DualAttn`, `RT-DETR-SwinDConv`, and `BaselineConvFPN` on ~3,837 images at 640×640 is impractical on CPU alone; use a CUDA GPU host for full experiments.
4. **Video Counting:** Frame-level video detection outputs counts per frame and **must not** be summed as unique shrimp population without validated multi-object tracking and deduplication.
5. **Cloud Deployment:** Local Docker CLI and external cloud deployment credentials (MongoDB Atlas, Render, Vercel) are not configured in this environment.
