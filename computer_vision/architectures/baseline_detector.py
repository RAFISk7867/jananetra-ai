"""
BaselineConvFPN: Standard CNN + Feature Pyramid Network (FPN) anchor-free detector
used as the experimental baseline (Model C) for fair apples-to-apples comparison
against YOLOv12-DualAttn and RT-DETR-SwinDConv.

Deliberately omits:
- Dual Spatial-Channel Area Attention blocks
- Shifted-Window Transformer self-attention
- Depthwise separable Swin-DConv blocks
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class BasicConvBlock(nn.Module):
    """Standard Conv2d + BatchNorm2d + SiLU block."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, stride: int = 1) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size, stride=stride, padding=kernel_size // 2, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


class BaselineHead(nn.Module):
    """Decoupled anchor-free detection head predicting box distances and class logits."""

    def __init__(self, in_ch: int, num_classes: int = 1) -> None:
        super().__init__()
        self.cls_tower = nn.Sequential(BasicConvBlock(in_ch, in_ch, 3), BasicConvBlock(in_ch, in_ch, 3))
        self.reg_tower = nn.Sequential(BasicConvBlock(in_ch, in_ch, 3), BasicConvBlock(in_ch, in_ch, 3))
        self.cls_pred = nn.Conv2d(in_ch, num_classes, kernel_size=1)
        self.reg_pred = nn.Conv2d(in_ch, 4, kernel_size=1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.reg_pred(self.reg_tower(x)), self.cls_pred(self.cls_tower(x))


class BaselineConvFPN(nn.Module):
    """
    Lightweight standard CNN-FPN detector outputting multi-scale strides (4, 8, 16)
    compatible with the exact same loss and IoU evaluation pipeline as YOLOv12-DualAttn.
    Exposes `fpn.p3_out` for EigenCAM activation extraction.
    """

    strides: Tuple[int, ...] = (4, 8, 16)

    def __init__(self, num_classes: int = 1, base_ch: int = 32) -> None:
        super().__init__()
        self.num_classes = num_classes
        # Backbone
        self.stem = nn.Sequential(
            BasicConvBlock(3, base_ch, 3, stride=2),
            BasicConvBlock(base_ch, base_ch, 3, stride=1),
        )
        self.stage2 = nn.Sequential(
            BasicConvBlock(base_ch, base_ch * 2, 3, stride=2),  # stride 4 (P2)
            BasicConvBlock(base_ch * 2, base_ch * 2, 3, stride=1),
        )
        self.stage3 = nn.Sequential(
            BasicConvBlock(base_ch * 2, base_ch * 4, 3, stride=2),  # stride 8 (P3)
            BasicConvBlock(base_ch * 4, base_ch * 4, 3, stride=1),
        )
        self.stage4 = nn.Sequential(
            BasicConvBlock(base_ch * 4, base_ch * 8, 3, stride=2),  # stride 16 (P4)
            BasicConvBlock(base_ch * 8, base_ch * 8, 3, stride=1),
        )

        # Standard top-down FPN
        fpn_ch = base_ch * 4
        self.lat4 = nn.Conv2d(base_ch * 8, fpn_ch, kernel_size=1)
        self.lat3 = nn.Conv2d(base_ch * 4, fpn_ch, kernel_size=1)
        self.lat2 = nn.Conv2d(base_ch * 2, fpn_ch, kernel_size=1)

        self.fpn = nn.ModuleDict(
            {
                "p4_out": BasicConvBlock(fpn_ch, fpn_ch, 3),
                "p3_out": BasicConvBlock(fpn_ch, fpn_ch, 3),
                "p2_out": BasicConvBlock(fpn_ch, fpn_ch, 3),
            }
        )

        self.heads = nn.ModuleList([BaselineHead(fpn_ch, num_classes) for _ in range(3)])

    def forward(self, x: torch.Tensor) -> Dict[str, List[torch.Tensor]]:
        s1 = self.stem(x)
        c2 = self.stage2(s1)
        c3 = self.stage3(c2)
        c4 = self.stage4(c3)

        p4_lat = self.lat4(c4)
        p3_lat = self.lat3(c3) + F.interpolate(p4_lat, size=c3.shape[-2:], mode="nearest")
        p2_lat = self.lat2(c2) + F.interpolate(p3_lat, size=c2.shape[-2:], mode="nearest")

        p2 = self.fpn["p2_out"](p2_lat)
        p3 = self.fpn["p3_out"](p3_lat)
        p4 = self.fpn["p4_out"](p4_lat)

        boxes_out: List[torch.Tensor] = []
        scores_out: List[torch.Tensor] = []
        for feat, head in zip((p2, p3, p4), self.heads):
            reg, cls = head(feat)
            boxes_out.append(reg)
            scores_out.append(cls)

        return {"boxes": boxes_out, "scores": scores_out}

    @torch.no_grad()
    def decode(
        self,
        outputs: Dict[str, List[torch.Tensor]],
        conf_threshold: float = 0.35,
    ) -> List[Dict[str, torch.Tensor]]:
        batch_size = outputs["scores"][0].shape[0]
        device = outputs["scores"][0].device
        decoded: List[Dict[str, torch.Tensor]] = []

        for b in range(batch_size):
            all_boxes: List[torch.Tensor] = []
            all_scores: List[torch.Tensor] = []
            for reg_map, cls_map, stride in zip(outputs["boxes"], outputs["scores"], self.strides):
                _, _, fh, fw = cls_map.shape
                probs = torch.sigmoid(cls_map[b, 0])
                ys, xs = torch.where(probs >= conf_threshold)
                if ys.numel() == 0:
                    continue
                sc = probs[ys, xs]
                dist = F.softplus(reg_map[b, :, ys, xs])  # [4, K]
                cx = (xs.float() + 0.5) * stride
                cy = (ys.float() + 0.5) * stride
                x1 = cx - dist[0] * stride
                y1 = cy - dist[1] * stride
                x2 = cx + dist[2] * stride
                y2 = cy + dist[3] * stride
                all_boxes.append(torch.stack([x1, y1, x2, y2], dim=-1))
                all_scores.append(sc)

            if all_boxes:
                cat_boxes = torch.cat(all_boxes, dim=0)
                cat_scores = torch.cat(all_scores, dim=0)
                cat_labels = torch.zeros((cat_scores.shape[0],), dtype=torch.long, device=device)
            else:
                cat_boxes = torch.zeros((0, 4), dtype=torch.float32, device=device)
                cat_scores = torch.zeros((0,), dtype=torch.float32, device=device)
                cat_labels = torch.zeros((0,), dtype=torch.long, device=device)
            decoded.append({"boxes": cat_boxes, "scores": cat_scores, "labels": cat_labels})
        return decoded
