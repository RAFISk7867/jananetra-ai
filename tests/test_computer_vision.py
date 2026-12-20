"""Unit & integration tests for computer vision models, preprocessing, metrics, and EigenCAM."""

from __future__ import annotations

import numpy as np
import torch

from computer_vision.architectures.rtdetr_swindconv import RTDETRSwinDConv
from computer_vision.architectures.yolov12_dualattn import YOLOv12DualAttn
from computer_vision.eigencam import compute_eigencam
from computer_vision.metrics import ImagePredictionRecord, evaluate_detections
from computer_vision.preprocessing import (
    apply_aquaculture_clahe,
    generate_tiles,
    merge_predictions_nms,
    render_annotated_image,
)


def test_yolov12_dualattn_forward_and_decode():
    model = YOLOv12DualAttn(num_classes=1, base_ch=16).eval()
    x = torch.randn(1, 3, 256, 256)
    with torch.no_grad():
        outputs = model(x)
    assert len(outputs["boxes"]) == 3
    assert len(outputs["scores"]) == 3
    decoded = model.decode_predictions(outputs, img_size=(256, 256), conf_threshold=0.01)
    assert len(decoded) == 1
    assert decoded[0]["boxes"].ndim == 2
    assert decoded[0]["boxes"].shape[1] == 4


def test_rtdetr_swindconv_forward_and_decode():
    model = RTDETRSwinDConv(num_classes=1, embed_dim=32, hidden_dim=96, num_queries=40).eval()
    x = torch.randn(1, 3, 256, 256)
    with torch.no_grad():
        outputs = model(x)
    assert outputs["pred_logits"].shape == (1, 40, 1)
    assert outputs["pred_boxes"].shape == (1, 40, 4)
    decoded = model.decode_predictions(outputs, img_size=(256, 256), conf_threshold=0.01)
    assert len(decoded) == 1
    assert decoded[0]["boxes"].shape[1] == 4


def test_small_object_preprocessing_and_nms():
    img = np.random.randint(0, 255, (900, 1100, 3), dtype=np.uint8)
    enhanced = apply_aquaculture_clahe(img)
    assert enhanced.shape == img.shape

    tiles = generate_tiles(enhanced, tile_size=640, overlap=0.2)
    assert len(tiles) >= 4

    b1 = np.array([[10, 10, 40, 40], [12, 12, 42, 42]], dtype=np.float32)
    s1 = np.array([0.9, 0.7], dtype=np.float32)
    l1 = np.array([0, 0], dtype=np.int64)
    merged = merge_predictions_nms([b1], [s1], [l1], iou_threshold=0.45)
    assert len(merged["boxes"]) == 1

    annotated = render_annotated_image(img, merged["boxes"], merged["scores"], "YOLOv12-DualAttn")
    assert annotated.shape == img.shape


def test_eigencam_svd_on_both_architectures():
    img = np.random.randint(0, 255, (320, 320, 3), dtype=np.uint8)

    yolo = YOLOv12DualAttn(num_classes=1, base_ch=16).eval()
    cam_yolo = compute_eigencam(yolo, "neck.p3_out", img, input_size=256)
    assert cam_yolo.heatmap_bgr.shape == img.shape
    assert cam_yolo.overlay_bgr.shape == img.shape
    assert "neck.p3_out" in cam_yolo.activation_summary

    rtdetr = RTDETRSwinDConv(num_classes=1, embed_dim=32, hidden_dim=96, num_queries=30).eval()
    cam_rt = compute_eigencam(rtdetr, "encoder.ccff_p3", img, input_size=256, normalize_imagenet=True)
    assert cam_rt.heatmap_bgr.shape == img.shape
    assert "encoder.ccff_p3" in cam_rt.activation_summary


def test_detection_metrics_calculation():
    gt = np.array([[10, 10, 50, 50], [100, 100, 140, 140]], dtype=np.float32)
    pred_boxes = np.array([[11, 11, 49, 49], [200, 200, 230, 230]], dtype=np.float32)
    pred_scores = np.array([0.92, 0.75], dtype=np.float32)

    metrics = evaluate_detections(
        [ImagePredictionRecord(image_id="sample.jpg", pred_boxes=pred_boxes, pred_scores=pred_scores, gt_boxes=gt)]
    )
    assert metrics["precision"] == 0.5
    assert metrics["recall"] == 0.5
    assert metrics["f1_score"] == 0.5
    assert metrics["confusion_matrix"]["true_positives"] == 1
    assert metrics["confusion_matrix"]["false_positives"] == 1
    assert metrics["confusion_matrix"]["false_negatives"] == 1
