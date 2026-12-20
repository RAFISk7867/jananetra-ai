"""
Modular deep-learning model adapters for YOLOv12-DualAttn and RT-DETR-SwinDConv.

Handles:
- Architecture instantiation and genuine PyTorch parameter counting
- Safe checkpoint inspection & loading
- Small-object preprocessing and tiled inference
- Post-processing, confidence filtering, NMS, and timing
- EigenCAM activation extraction when weights are loaded
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
import torch

from backend.config import get_settings
from computer_vision.architectures.baseline_detector import BaselineConvFPN
from computer_vision.architectures.rtdetr_swindconv import RTDETRSwinDConv
from computer_vision.architectures.yolov12_dualattn import YOLOv12DualAttn
from computer_vision.eigencam import EigenCAMOutput, compute_eigencam
from computer_vision.preprocessing import (
    apply_aquaculture_clahe,
    cluster_nearby_detections,
    generate_tiles,
    merge_predictions_nms,
    to_model_tensor,
    unletterbox_boxes,
)


class ModelWeightsNotLoadedError(RuntimeError):
    """Raised when real inference is requested without a trained checkpoint on disk."""


@dataclass
class InferenceOutput:
    model_key: str
    model_display_name: str
    boxes_xyxy: np.ndarray  # [N, 4]
    scores: np.ndarray  # [N]
    labels: np.ndarray  # [N]
    shrimp_count: int
    preprocessing_time_ms: float
    inference_time_ms: float
    image_width: int
    image_height: int


def resolve_device(preference: str = "auto") -> torch.device:
    if preference == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if preference == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class BaseShrimpDetectorAdapter(ABC):
    model_key: str
    display_name: str
    architecture_family: str
    input_size: int
    eigencam_target_layer: str
    eigencam_compatible: bool = True
    normalize_imagenet: bool = False

    def __init__(self, checkpoint_path: Path, device_pref: str = "auto") -> None:
        self.checkpoint_path = checkpoint_path
        self.device = resolve_device(device_pref)
        self.model = self._build_model().to(self.device)
        self.model.eval()
        self.parameter_count = sum(p.numel() for p in self.model.parameters())
        self.weights_loaded = False
        self.load_error: Optional[str] = None
        self.try_load_weights()

    @abstractmethod
    def _build_model(self) -> torch.nn.Module:
        raise NotImplementedError

    @abstractmethod
    def _forward_and_decode(
        self,
        tensor: torch.Tensor,
        conf_threshold: float,
    ) -> Dict[str, torch.Tensor]:
        raise NotImplementedError

    def try_load_weights(self) -> bool:
        if not self.checkpoint_path.exists():
            self.weights_loaded = False
            self.load_error = (
                f"Trained checkpoint not found at '{self.checkpoint_path}'. "
                f"Train or place a valid .pt checkpoint to enable live inference."
            )
            return False

        try:
            ckpt = torch.load(self.checkpoint_path, map_location=self.device, weights_only=True)
            state_dict = ckpt.get("model_state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
            self.model.load_state_dict(state_dict, strict=True)
            self.model.eval()
            self.weights_loaded = True
            self.load_error = None
            return True
        except Exception as exc:
            self.weights_loaded = False
            self.load_error = f"Failed to load checkpoint '{self.checkpoint_path}': {exc}"
            return False

    def status_dict(self) -> dict:
        missing = [] if self.weights_loaded else [self.load_error or "Trained checkpoint missing."]
        status = "ready" if self.weights_loaded else "awaiting_weights"
        return {
            "model_key": self.model_key,
            "display_name": self.display_name,
            "architecture_family": self.architecture_family,
            "input_size": self.input_size,
            "eigencam_target_layer": self.eigencam_target_layer,
            "eigencam_compatible": self.eigencam_compatible,
            "checkpoint_path": str(self.checkpoint_path),
            "weights_loaded": self.weights_loaded,
            "status": status,
            "device": str(self.device),
            "parameter_count": self.parameter_count,
            "missing_requirements": missing,
        }

    def predict(
        self,
        bgr_image: np.ndarray,
        conf_threshold: float = 0.35,
        iou_threshold: float = 0.45,
        small_object_tiling: bool = True,
        tile_size: int = 640,
        tile_overlap: float = 0.20,
        macro_part_merge: bool = False,
        merge_distance_factor: float = 2.5,
    ) -> InferenceOutput:
        if not self.weights_loaded:
            raise ModelWeightsNotLoadedError(
                self.load_error
                or f"{self.display_name} weights are not loaded at {self.checkpoint_path}."
            )

        orig_h, orig_w = bgr_image.shape[:2]

        t_prep0 = time.perf_counter()
        enhanced_bgr = apply_aquaculture_clahe(bgr_image)
        rgb_image = cv2.cvtColor(enhanced_bgr, cv2.COLOR_BGR2RGB)
        tiles = (
            generate_tiles(rgb_image, tile_size=tile_size, overlap=tile_overlap)
            if small_object_tiling
            else []
        )
        if not tiles:
            from computer_vision.preprocessing import TileSlice

            tiles = [TileSlice(image=rgb_image, x_offset=0, y_offset=0, width=orig_w, height=orig_h)]
        prep_ms = (time.perf_counter() - t_prep0) * 1000.0

        t_inf0 = time.perf_counter()
        boxes_list: List[np.ndarray] = []
        scores_list: List[np.ndarray] = []
        labels_list: List[np.ndarray] = []

        with torch.no_grad():
            for tile in tiles:
                tensor, scale, pads = to_model_tensor(
                    tile.image,
                    target_size=self.input_size,
                    normalize_imagenet=self.normalize_imagenet,
                )
                tensor = tensor.to(self.device)
                decoded = self._forward_and_decode(tensor, conf_threshold=conf_threshold)

                tile_boxes = decoded["boxes"].cpu().numpy()
                tile_scores = decoded["scores"].cpu().numpy()
                tile_labels = decoded["labels"].cpu().numpy()

                if len(tile_boxes) > 0:
                    unpadded = unletterbox_boxes(
                        tile_boxes,
                        scale=scale,
                        pads=pads,
                        orig_w=tile.width,
                        orig_h=tile.height,
                    )
                    unpadded[:, [0, 2]] += float(tile.x_offset)
                    unpadded[:, [1, 3]] += float(tile.y_offset)
                    boxes_list.append(unpadded)
                    scores_list.append(tile_scores)
                    labels_list.append(tile_labels)

        merged = merge_predictions_nms(
            boxes_list, scores_list, labels_list, iou_threshold=iou_threshold
        )
        if macro_part_merge and len(merged["boxes"]) > 1:
            merged = cluster_nearby_detections(
                merged["boxes"],
                merged["scores"],
                merged["labels"],
                distance_factor=merge_distance_factor,
            )
        inf_ms = (time.perf_counter() - t_inf0) * 1000.0

        return InferenceOutput(
            model_key=self.model_key,
            model_display_name=self.display_name,
            boxes_xyxy=merged["boxes"],
            scores=merged["scores"],
            labels=merged["labels"],
            shrimp_count=int(len(merged["boxes"])),
            preprocessing_time_ms=round(prep_ms, 2),
            inference_time_ms=round(inf_ms, 2),
            image_width=orig_w,
            image_height=orig_h,
        )

    def explain_eigencam(self, bgr_image: np.ndarray) -> EigenCAMOutput:
        if not self.weights_loaded:
            raise ModelWeightsNotLoadedError(
                f"Cannot generate EigenCAM for {self.display_name}: {self.load_error}"
            )
        enhanced_bgr = apply_aquaculture_clahe(bgr_image)
        return compute_eigencam(
            model=self.model,
            target_layer_path=self.eigencam_target_layer,
            bgr_image=enhanced_bgr,
            input_size=self.input_size,
            normalize_imagenet=self.normalize_imagenet,
            device=self.device,
        )


class YOLOv12DualAttnAdapter(BaseShrimpDetectorAdapter):
    model_key = "yolov12_dualattn"
    display_name = "YOLOv12-DualAttn"
    architecture_family = "Single-Stage Anchor-Free Attention Detector"
    input_size = 640
    eigencam_target_layer = "neck.p3_out"
    eigencam_compatible = True
    normalize_imagenet = False

    def _build_model(self) -> torch.nn.Module:
        return YOLOv12DualAttn(num_classes=1, base_ch=32)

    def _forward_and_decode(
        self,
        tensor: torch.Tensor,
        conf_threshold: float,
    ) -> Dict[str, torch.Tensor]:
        outputs = self.model(tensor)
        return self.model.decode_predictions(
            outputs,
            img_size=(self.input_size, self.input_size),
            conf_threshold=conf_threshold,
        )[0]


class RTDETRSwinDConvAdapter(BaseShrimpDetectorAdapter):
    model_key = "rtdetr_swindconv"
    display_name = "RT-DETR-SwinDConv"
    architecture_family = "Real-Time Detection Transformer"
    input_size = 640
    eigencam_target_layer = "encoder.ccff_p3"
    eigencam_compatible = True
    normalize_imagenet = True

    def _build_model(self) -> torch.nn.Module:
        return RTDETRSwinDConv(num_classes=1, embed_dim=64, hidden_dim=192, num_queries=150)

    def _forward_and_decode(
        self,
        tensor: torch.Tensor,
        conf_threshold: float,
    ) -> Dict[str, torch.Tensor]:
        outputs = self.model(tensor)
        return self.model.decode_predictions(
            outputs,
            img_size=(self.input_size, self.input_size),
            conf_threshold=conf_threshold,
        )[0]


class BaselineConvFPNAdapter(BaseShrimpDetectorAdapter):
    model_key = "baseline_convfpn"
    display_name = "Baseline Conv-FPN"
    architecture_family = "Standard Anchor-Free CNN-FPN Baseline"
    input_size = 640
    eigencam_target_layer = "fpn.p3_out"
    eigencam_compatible = True
    normalize_imagenet = False

    def _build_model(self) -> torch.nn.Module:
        return BaselineConvFPN(num_classes=1, base_ch=32)

    def _forward_and_decode(
        self,
        tensor: torch.Tensor,
        conf_threshold: float,
    ) -> Dict[str, torch.Tensor]:
        outputs = self.model(tensor)
        return self.model.decode(outputs, conf_threshold=conf_threshold)[0]


class ModelRegistry:
    """Lazy-initialized singleton registry managing all detection model adapters."""

    def __init__(self) -> None:
        settings = get_settings()
        self._adapters: Dict[str, BaseShrimpDetectorAdapter] = {
            "yolov12_dualattn": YOLOv12DualAttnAdapter(
                checkpoint_path=settings.resolve_path(settings.yolov12_dualattn_weights),
                device_pref=settings.inference_device,
            ),
            "rtdetr_swindconv": RTDETRSwinDConvAdapter(
                checkpoint_path=settings.resolve_path(settings.rtdetr_swindconv_weights),
                device_pref=settings.inference_device,
            ),
            "baseline_convfpn": BaselineConvFPNAdapter(
                checkpoint_path=settings.resolve_path("models/checkpoints/baseline_convfpn.pt"),
                device_pref=settings.inference_device,
            ),
        }

    def get(self, model_key: str) -> BaseShrimpDetectorAdapter:
        if model_key not in self._adapters:
            raise KeyError(f"Unknown model_key '{model_key}'.")
        return self._adapters[model_key]

    def all_adapters(self) -> List[BaseShrimpDetectorAdapter]:
        return list(self._adapters.values())

    def refresh_weights(self) -> None:
        for adapter in self._adapters.values():
            adapter.try_load_weights()


_registry_instance: Optional[ModelRegistry] = None


def get_model_registry() -> ModelRegistry:
    global _registry_instance
    if _registry_instance is None:
        _registry_instance = ModelRegistry()
    return _registry_instance
