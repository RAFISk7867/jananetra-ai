"""
Standalone Training Pipeline for Jananetra AI (YOLOv12-DualAttn & RT-DETR-SwinDConv).
Kept completely separate from the web server so training never runs automatically on app startup.

Usage:
    python -m computer_vision.train --model yolov12_dualattn --dataset ./datasets/shrimp_pl --epochs 50
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from computer_vision.architectures.rtdetr_swindconv import RTDETRSwinDConv
from computer_vision.architectures.yolov12_dualattn import YOLOv12DualAttn
from computer_vision.dataset import (
    ShrimpDetectionDataset,
    create_train_val_split,
    validate_yolo_dataset,
)


def _collate_fn(batch: List[Dict[str, object]]) -> Dict[str, object]:
    images = torch.stack([b["image"] for b in batch], dim=0)  # type: ignore[arg-type]
    boxes = [b["boxes"] for b in batch]
    return {"images": images, "boxes": boxes}


def _yolo_focal_l1_loss(
    outputs: Dict[str, List[torch.Tensor]],
    gt_boxes_batch: List[torch.Tensor],
    strides: tuple[int, ...] = (4, 8, 16),
) -> torch.Tensor:
    """Vectorized multi-scale center-assigned focal BCE + L1 distance loss (zero per-box .item() stalls)."""
    device = outputs["scores"][0].device
    total_loss = torch.tensor(0.0, device=device)
    pos_w = torch.tensor([6.0], device=device)

    for reg_map, cls_map, stride in zip(outputs["boxes"], outputs["scores"], strides):
        b, _, fh, fw = cls_map.shape
        target_cls = torch.zeros_like(cls_map)
        target_reg = torch.zeros_like(reg_map)
        reg_mask = torch.zeros((b, 1, fh, fw), device=device)

        for bi, boxes in enumerate(gt_boxes_batch):
            if len(boxes) == 0:
                continue
            bx = boxes.to(device=device, dtype=reg_map.dtype)
            x1, y1, x2, y2 = bx[:, 0], bx[:, 1], bx[:, 2], bx[:, 3]
            cx = 0.5 * (x1 + x2)
            cy = 0.5 * (y1 + y2)
            gx = torch.clamp((cx / stride).long(), 0, fw - 1)
            gy = torch.clamp((cy / stride).long(), 0, fh - 1)
            cell_x = (gx.float() + 0.5) * stride
            cell_y = (gy.float() + 0.5) * stride
            target_cls[bi, 0, gy, gx] = 1.0
            target_reg[bi, 0, gy, gx] = torch.clamp((cell_x - x1) / stride, min=0.0)
            target_reg[bi, 1, gy, gx] = torch.clamp((cell_y - y1) / stride, min=0.0)
            target_reg[bi, 2, gy, gx] = torch.clamp((x2 - cell_x) / stride, min=0.0)
            target_reg[bi, 3, gy, gx] = torch.clamp((y2 - cell_y) / stride, min=0.0)
            reg_mask[bi, 0, gy, gx] = 1.0

        cls_loss = F.binary_cross_entropy_with_logits(cls_map, target_cls, pos_weight=pos_w)
        pred_dist = F.softplus(reg_map)
        reg_loss = (
            F.l1_loss(pred_dist * reg_mask, target_reg * reg_mask, reduction="sum")
            / torch.clamp(reg_mask.sum() * 4.0, min=1.0)
        )
        total_loss = total_loss + cls_loss + 1.5 * reg_loss

    return total_loss / len(strides)


def _rtdetr_set_loss(
    outputs: Dict[str, torch.Tensor],
    gt_boxes_batch: List[torch.Tensor],
    img_size: int,
) -> torch.Tensor:
    """Hungarian-lite greedy bipartite matching loss for RT-DETR-SwinDConv."""
    pred_logits = outputs["pred_logits"]  # [B, Q, 1]
    pred_boxes = outputs["pred_boxes"]    # [B, Q, 4] cxcywh norm
    device = pred_logits.device
    b, q, _ = pred_logits.shape
    total_loss = torch.tensor(0.0, device=device)

    for bi, gt_xyxy in enumerate(gt_boxes_batch):
        gt_xyxy = gt_xyxy.to(device)
        target_cls = torch.zeros((q, 1), device=device)
        if len(gt_xyxy) == 0:
            total_loss = total_loss + F.binary_cross_entropy_with_logits(pred_logits[bi], target_cls)
            continue

        gt_cxcywh = torch.stack(
            [
                (gt_xyxy[:, 0] + gt_xyxy[:, 2]) / (2.0 * img_size),
                (gt_xyxy[:, 1] + gt_xyxy[:, 3]) / (2.0 * img_size),
                (gt_xyxy[:, 2] - gt_xyxy[:, 0]) / float(img_size),
                (gt_xyxy[:, 3] - gt_xyxy[:, 1]) / float(img_size),
            ],
            dim=-1,
        )
        cost = torch.cdist(pred_boxes[bi], gt_cxcywh, p=1)  # [Q, M]
        matched_q = []
        used_q = set()
        for m_idx in range(len(gt_cxcywh)):
            order = torch.argsort(cost[:, m_idx])
            for q_idx in order.tolist():
                if q_idx not in used_q:
                    used_q.add(q_idx)
                    matched_q.append((q_idx, m_idx))
                    break

        box_loss = torch.tensor(0.0, device=device)
        for q_idx, m_idx in matched_q:
            target_cls[q_idx, 0] = 1.0
            box_loss = box_loss + F.l1_loss(pred_boxes[bi, q_idx], gt_cxcywh[m_idx])

        cls_loss = F.binary_cross_entropy_with_logits(
            pred_logits[bi], target_cls, pos_weight=torch.tensor([4.0], device=device)
        )
        total_loss = total_loss + cls_loss + 2.0 * (box_loss / max(1, len(matched_q)))

    return total_loss / b


def train_model(
    model_key: str,
    dataset_dir: Path,
    output_checkpoint: Path,
    epochs: int = 50,
    batch_size: int = 4,
    lr: float = 3e-4,
    img_size: int = 640,
) -> None:
    report = validate_yolo_dataset(dataset_dir)
    if not report.valid:
        raise RuntimeError(
            f"Dataset validation failed: corrupt={report.corrupt_images}, "
            f"invalid_boxes={report.invalid_boxes}, warnings={report.warnings}"
        )

    images_dir = dataset_dir / "images"
    labels_dir = dataset_dir / "labels"
    all_images = sorted(
        [p for p in images_dir.rglob("*") if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}]
    )
    train_paths, val_paths = create_train_val_split(all_images, val_ratio=0.2)

    normalize_imagenet = model_key == "rtdetr_swindconv"
    train_ds = ShrimpDetectionDataset(
        images_dir, labels_dir, image_paths=train_paths, img_size=img_size, augment=True, normalize_imagenet=normalize_imagenet
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=_collate_fn)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if model_key == "yolov12_dualattn":
        model = YOLOv12DualAttn(num_classes=1, base_ch=32).to(device)
    elif model_key == "rtdetr_swindconv":
        model = RTDETRSwinDConv(num_classes=1, embed_dim=64, hidden_dim=192, num_queries=150).to(device)
    else:
        raise ValueError(f"Unsupported model_key: {model_key}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for batch in train_loader:
            imgs = batch["images"].to(device)
            gt_boxes = batch["boxes"]
            optimizer.zero_grad()
            outputs = model(imgs)
            if model_key == "yolov12_dualattn":
                loss = _yolo_focal_l1_loss(outputs, gt_boxes)
            else:
                loss = _rtdetr_set_loss(outputs, gt_boxes, img_size=img_size)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            running_loss += float(loss.item())
        scheduler.step()
        avg_loss = running_loss / max(1, len(train_loader))
        print(f"Epoch {epoch:03d}/{epochs:03d} | loss={avg_loss:.4f} | val_samples={len(val_paths)}")

    output_checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_key": model_key, "model_state_dict": model.state_dict()}, output_checkpoint)
    print(f"Saved trained checkpoint to {output_checkpoint}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Jananetra AI shrimp detection models.")
    parser.add_argument("--model", required=True, choices=["yolov12_dualattn", "rtdetr_swindconv"])
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    args = parser.parse_args()

    out = args.output or Path("models/checkpoints") / f"{args.model}.pt"
    train_model(
        model_key=args.model,
        dataset_dir=args.dataset,
        output_checkpoint=out,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
    )


if __name__ == "__main__":
    main()
