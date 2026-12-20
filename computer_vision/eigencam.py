"""
Genuine EigenCAM implementation via SVD of PyTorch target-layer feature activations.

Reference: Muhammad & Yeasin (2020), "Eigen-CAM: Class Activation Map using Principal Components".
Hooks the architecture-specific spatial feature layer, computes the first principal component
projection of the activation tensor [C, H*W], normalizes, and overlays on the input image.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn

from computer_vision.preprocessing import to_model_tensor


@dataclass
class EigenCAMOutput:
    heatmap_bgr: np.ndarray
    overlay_bgr: np.ndarray
    target_layer: str
    generation_time_ms: float
    activation_summary: str


def _resolve_module(model: nn.Module, dotted_path: str) -> nn.Module:
    module: nn.Module = model
    for part in dotted_path.split("."):
        if not hasattr(module, part):
            raise ValueError(f"Target layer '{dotted_path}' not found on {model.__class__.__name__}")
        module = getattr(module, part)
    return module


def compute_eigencam(
    model: nn.Module,
    target_layer_path: str,
    bgr_image: np.ndarray,
    input_size: int = 640,
    normalize_imagenet: bool = False,
    device: torch.device | str = "cpu",
) -> EigenCAMOutput:
    """
    Run a forward pass through `model`, capture activations from `target_layer_path`,
    compute the 1st principal component activation map via SVD, and generate heatmap & overlay.
    """
    t0 = time.perf_counter()
    orig_h, orig_w = bgr_image.shape[:2]
    rgb_image = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
    tensor, scale, pads = to_model_tensor(
        rgb_image,
        target_size=input_size,
        normalize_imagenet=normalize_imagenet,
    )
    tensor = tensor.to(device)

    captured: list[torch.Tensor] = []
    target_module = _resolve_module(model, target_layer_path)

    def _hook(_module: nn.Module, _inputs: Tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
        if isinstance(output, (tuple, list)):
            captured.append(output[0].detach())
        else:
            captured.append(output.detach())

    handle = target_module.register_forward_hook(_hook)
    try:
        model.eval()
        with torch.no_grad():
            _ = model(tensor)
    finally:
        handle.remove()

    if not captured:
        raise RuntimeError(f"Forward hook on '{target_layer_path}' captured no activations.")

    acts = captured[0][0]  # [C, H_f, W_f]
    if acts.ndim != 3:
        raise ValueError(f"Expected 3D feature map [C, H, W], got shape {tuple(acts.shape)}")

    c, fh, fw = acts.shape
    flat = acts.reshape(c, fh * fw).float()  # [C, N]
    flat_centered = flat - flat.mean(dim=1, keepdim=True)

    # SVD: flat_centered = U @ S @ Vh; 1st principal spatial projection is U[:, 0]^T @ flat_centered
    u, s, _ = torch.linalg.svd(flat_centered, full_matrices=False)
    cam_flat = torch.matmul(u[:, 0].unsqueeze(0), flat_centered).squeeze(0)  # [N]
    # Ensure positive orientation matching mean activation energy
    if torch.dot(cam_flat, flat.mean(dim=0)) < 0:
        cam_flat = -cam_flat
    cam = torch.relu(cam_flat).reshape(fh, fw).cpu().numpy()

    cam_min, cam_max = float(cam.min()), float(cam.max())
    if cam_max - cam_min > 1e-8:
        cam_norm = (cam - cam_min) / (cam_max - cam_min)
    else:
        cam_norm = np.zeros_like(cam, dtype=np.float32)

    # Resize to letterbox dimensions, crop out padding, then resize to original image
    cam_letterbox = cv2.resize(cam_norm, (input_size, input_size), interpolation=cv2.INTER_CUBIC)
    pad_x, pad_y = pads
    content_w = max(1, int(round(orig_w * scale)))
    content_h = max(1, int(round(orig_h * scale)))
    cam_cropped = cam_letterbox[pad_y : pad_y + content_h, pad_x : pad_x + content_w]
    cam_full = cv2.resize(cam_cropped, (orig_w, orig_h), interpolation=cv2.INTER_CUBIC)
    cam_full = np.clip(cam_full, 0.0, 1.0)

    heatmap_u8 = np.uint8(255 * cam_full)
    heatmap_bgr = cv2.applyColorMap(heatmap_u8, cv2.COLORMAP_TURBO)
    overlay_bgr = cv2.addWeighted(bgr_image, 0.58, heatmap_bgr, 0.42, 0)

    # Compute genuine quantitative activation summary
    high_focus_pct = float((cam_full >= 0.65).mean() * 100.0)
    explained_var = float((s[0] ** 2) / (torch.sum(s ** 2) + 1e-8) * 100.0)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    summary = (
        f"EigenCAM SVD on layer '{target_layer_path}' ({c} channels, {fh}x{fw} spatial map): "
        f"PC1 explains {explained_var:.1f}% of activation variance; "
        f"{high_focus_pct:.1f}% of image area exhibits >=0.65 normalized spatial salience."
    )

    return EigenCAMOutput(
        heatmap_bgr=heatmap_bgr,
        overlay_bgr=overlay_bgr,
        target_layer=target_layer_path,
        generation_time_ms=round(elapsed_ms, 2),
        activation_summary=summary,
    )
