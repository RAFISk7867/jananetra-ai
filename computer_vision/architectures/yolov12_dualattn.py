"""
YOLOv12-DualAttn: Area-Channel-Spatial Dual Attention Detector for Small Post-Larval Shrimp.

Implements:
- Stem + R-ELAN-inspired multi-branch feature blocks
- Dual Attention Module (Channel Squeeze-Excitation + Spatial Area Attention)
- Multi-Scale BiFPN/PANet Neck preserving high-resolution P2/P3 strides for tiny post-larvae
- Anchor-Free Decoupled Detection Head (objectness/class logits + bounding box regression)
- Explicit `neck.p3_out` hook target for EigenCAM SVD explainability
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBNSiLU(nn.Module):
    """Standard Convolution + BatchNorm2d + SiLU block."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int | None = None,
        groups: int = 1,
    ) -> None:
        super().__init__()
        if padding is None:
            padding = kernel_size // 2
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            groups=groups,
            bias=False,
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


class DualAttentionBlock(nn.Module):
    """
    Dual Spatial-Channel Area Attention block tailored for translucent shrimp larvae.
    Combines:
    1) Channel Attention (global avg + max pooling MLP) to weight discriminative water/body channels
    2) Spatial Area Attention (multi-region local self-weighting) to accentuate small translucent silhouettes
    """

    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        hidden = max(channels // reduction, 8)
        self.channel_mlp = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1, bias=False),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1, bias=False),
        )
        self.spatial_conv = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False),
            nn.BatchNorm2d(1),
            nn.Sigmoid(),
        )
        self.area_mix = nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False)
        self.proj = ConvBNSiLU(channels, channels, kernel_size=1, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_pool = F.adaptive_avg_pool2d(x, 1)
        max_pool = F.adaptive_max_pool2d(x, 1)
        channel_att = torch.sigmoid(self.channel_mlp(avg_pool) + self.channel_mlp(max_pool))
        xc = x * channel_att

        spatial_avg = torch.mean(xc, dim=1, keepdim=True)
        spatial_max, _ = torch.max(xc, dim=1, keepdim=True)
        spatial_att = self.spatial_conv(torch.cat([spatial_avg, spatial_max], dim=1))
        xs = xc * spatial_att

        return self.proj(x + self.area_mix(xs))


class RELANAttnStage(nn.Module):
    """Residual ELAN stage followed by DualAttentionBlock."""

    def __init__(self, in_channels: int, out_channels: int, num_blocks: int = 2) -> None:
        super().__init__()
        mid = out_channels // 2
        self.cv1 = ConvBNSiLU(in_channels, mid, kernel_size=1, padding=0)
        self.cv2 = ConvBNSiLU(in_channels, mid, kernel_size=1, padding=0)
        self.blocks = nn.ModuleList(
            [ConvBNSiLU(mid, mid, kernel_size=3) for _ in range(num_blocks)]
        )
        self.cv3 = ConvBNSiLU(mid * (2 + num_blocks), out_channels, kernel_size=1, padding=0)
        self.dual_attn = DualAttentionBlock(out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y1 = self.cv1(x)
        y2 = self.cv2(x)
        feats = [y1, y2]
        cur = y2
        for block in self.blocks:
            cur = block(cur)
            feats.append(cur)
        out = self.cv3(torch.cat(feats, dim=1))
        return self.dual_attn(out)


class YOLOv12DualAttnBackbone(nn.Module):
    """Hierarchical backbone outputting P2 (stride 4), P3 (stride 8), P4 (stride 16), P5 (stride 32)."""

    def __init__(self, base_ch: int = 32) -> None:
        super().__init__()
        self.stem = ConvBNSiLU(3, base_ch, kernel_size=3, stride=2)  # /2
        self.stage1 = nn.Sequential(
            ConvBNSiLU(base_ch, base_ch * 2, kernel_size=3, stride=2),  # /4 (P2)
            RELANAttnStage(base_ch * 2, base_ch * 2, num_blocks=1),
        )
        self.stage2 = nn.Sequential(
            ConvBNSiLU(base_ch * 2, base_ch * 4, kernel_size=3, stride=2),  # /8 (P3)
            RELANAttnStage(base_ch * 4, base_ch * 4, num_blocks=2),
        )
        self.stage3 = nn.Sequential(
            ConvBNSiLU(base_ch * 4, base_ch * 8, kernel_size=3, stride=2),  # /16 (P4)
            RELANAttnStage(base_ch * 8, base_ch * 8, num_blocks=2),
        )
        self.stage4 = nn.Sequential(
            ConvBNSiLU(base_ch * 8, base_ch * 12, kernel_size=3, stride=2),  # /32 (P5)
            RELANAttnStage(base_ch * 12, base_ch * 12, num_blocks=1),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.stem(x)
        p2 = self.stage1(x)
        p3 = self.stage2(p2)
        p4 = self.stage3(p3)
        p5 = self.stage4(p4)
        return p2, p3, p4, p5


class SmallObjectDualAttnNeck(nn.Module):
    """Top-down + bottom-up feature fusion preserving P2/P3 high resolution for post-larval shrimp."""

    def __init__(self, base_ch: int = 32) -> None:
        super().__init__()
        c2, c3, c4, c5 = base_ch * 2, base_ch * 4, base_ch * 8, base_ch * 12

        self.lat_p5 = ConvBNSiLU(c5, c4, kernel_size=1, padding=0)
        self.fuse_p4 = RELANAttnStage(c4 * 2, c4, num_blocks=1)

        self.lat_p4 = ConvBNSiLU(c4, c3, kernel_size=1, padding=0)
        self.fuse_p3 = RELANAttnStage(c3 * 2, c3, num_blocks=1)

        self.lat_p3 = ConvBNSiLU(c3, c2, kernel_size=1, padding=0)
        self.p2_out = RELANAttnStage(c2 * 2, c2, num_blocks=1)

        # Bottom-up refinement
        self.down_p2 = ConvBNSiLU(c2, c3, kernel_size=3, stride=2)
        self.p3_out = RELANAttnStage(c3 * 2, c3, num_blocks=1)

        self.down_p3 = ConvBNSiLU(c3, c4, kernel_size=3, stride=2)
        self.p4_out = RELANAttnStage(c4 * 2, c4, num_blocks=1)

    def forward(
        self, feats: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        p2, p3, p4, p5 = feats

        u5 = F.interpolate(self.lat_p5(p5), size=p4.shape[-2:], mode="nearest")
        n4 = self.fuse_p4(torch.cat([u5, p4], dim=1))

        u4 = F.interpolate(self.lat_p4(n4), size=p3.shape[-2:], mode="nearest")
        n3 = self.fuse_p3(torch.cat([u4, p3], dim=1))

        u3 = F.interpolate(self.lat_p3(n3), size=p2.shape[-2:], mode="nearest")
        out_p2 = self.p2_out(torch.cat([u3, p2], dim=1))

        out_p3 = self.p3_out(torch.cat([self.down_p2(out_p2), n3], dim=1))
        out_p4 = self.p4_out(torch.cat([self.down_p3(out_p3), n4], dim=1))
        return out_p2, out_p3, out_p4


class DecoupledDetectHead(nn.Module):
    """Anchor-free decoupled head predicting (cx_offset, cy_offset, w, h, class_logits) per grid cell."""

    def __init__(self, in_channels_list: Tuple[int, int, int], num_classes: int = 1) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.strides = (4, 8, 16)
        self.reg_branches = nn.ModuleList()
        self.cls_branches = nn.ModuleList()

        for ch in in_channels_list:
            self.reg_branches.append(
                nn.Sequential(
                    ConvBNSiLU(ch, ch, kernel_size=3),
                    ConvBNSiLU(ch, ch, kernel_size=3),
                    nn.Conv2d(ch, 4, kernel_size=1),
                )
            )
            self.cls_branches.append(
                nn.Sequential(
                    ConvBNSiLU(ch, ch, kernel_size=3),
                    ConvBNSiLU(ch, ch, kernel_size=3),
                    nn.Conv2d(ch, num_classes, kernel_size=1),
                )
            )

    def forward(
        self, feats: Tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    ) -> Dict[str, List[torch.Tensor]]:
        boxes_raw: List[torch.Tensor] = []
        cls_raw: List[torch.Tensor] = []
        for feat, reg_b, cls_b in zip(feats, self.reg_branches, self.cls_branches):
            boxes_raw.append(reg_b(feat))
            cls_raw.append(cls_b(feat))
        return {"boxes": boxes_raw, "scores": cls_raw}


class YOLOv12DualAttn(nn.Module):
    """Complete YOLOv12-DualAttn PyTorch network for post-larval shrimp detection."""

    def __init__(self, num_classes: int = 1, base_ch: int = 32) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.strides = (4, 8, 16)
        self.backbone = YOLOv12DualAttnBackbone(base_ch=base_ch)
        self.neck = SmallObjectDualAttnNeck(base_ch=base_ch)
        self.head = DecoupledDetectHead(
            in_channels_list=(base_ch * 2, base_ch * 4, base_ch * 8),
            num_classes=num_classes,
        )

    def forward(self, x: torch.Tensor) -> Dict[str, List[torch.Tensor]]:
        backbone_feats = self.backbone(x)
        neck_feats = self.neck(backbone_feats)
        return self.head(neck_feats)

    @torch.no_grad()
    def decode_predictions(
        self,
        outputs: Dict[str, List[torch.Tensor]],
        img_size: Tuple[int, int],
        conf_threshold: float = 0.35,
    ) -> List[Dict[str, torch.Tensor]]:
        """Decode multi-scale grid predictions into [x1, y1, x2, y2], scores, labels in input image coords."""
        batch_size = outputs["boxes"][0].shape[0]
        device = outputs["boxes"][0].device
        in_h, in_w = img_size

        batch_boxes: List[List[torch.Tensor]] = [[] for _ in range(batch_size)]
        batch_scores: List[List[torch.Tensor]] = [[] for _ in range(batch_size)]
        batch_labels: List[List[torch.Tensor]] = [[] for _ in range(batch_size)]

        for level_idx, (reg_map, cls_map, stride) in enumerate(
            zip(outputs["boxes"], outputs["scores"], self.strides)
        ):
            _, _, fh, fw = reg_map.shape
            grid_y, grid_x = torch.meshgrid(
                torch.arange(fh, device=device, dtype=reg_map.dtype),
                torch.arange(fw, device=device, dtype=reg_map.dtype),
                indexing="ij",
            )
            probs = torch.sigmoid(cls_map)  # [B, C, fh, fw]
            max_scores, labels = torch.max(probs, dim=1)  # [B, fh, fw]

            # Distance-based box decoding (l, t, r, b >= 0) relative to cell center
            dist = F.softplus(reg_map) * stride  # [B, 4, fh, fw]
            cx = (grid_x + 0.5) * stride
            cy = (grid_y + 0.5) * stride

            for b in range(batch_size):
                mask = max_scores[b] >= conf_threshold
                if not torch.any(mask):
                    continue
                sel_scores = max_scores[b][mask]
                sel_labels = labels[b][mask]
                sel_cx = cx[mask]
                sel_cy = cy[mask]
                l = dist[b, 0][mask]
                t = dist[b, 1][mask]
                r = dist[b, 2][mask]
                bt = dist[b, 3][mask]

                x1 = (sel_cx - l).clamp(0.0, float(in_w))
                y1 = (sel_cy - t).clamp(0.0, float(in_h))
                x2 = (sel_cx + r).clamp(0.0, float(in_w))
                y2 = (sel_cy + bt).clamp(0.0, float(in_h))
                valid = (x2 > x1 + 1.0) & (y2 > y1 + 1.0)
                if torch.any(valid):
                    batch_boxes[b].append(torch.stack([x1[valid], y1[valid], x2[valid], y2[valid]], dim=-1))
                    batch_scores[b].append(sel_scores[valid])
                    batch_labels[b].append(sel_labels[valid])

        results: List[Dict[str, torch.Tensor]] = []
        for b in range(batch_size):
            if batch_boxes[b]:
                results.append(
                    {
                        "boxes": torch.cat(batch_boxes[b], dim=0),
                        "scores": torch.cat(batch_scores[b], dim=0),
                        "labels": torch.cat(batch_labels[b], dim=0),
                    }
                )
            else:
                results.append(
                    {
                        "boxes": torch.zeros((0, 4), device=device),
                        "scores": torch.zeros((0,), device=device),
                        "labels": torch.zeros((0,), dtype=torch.long, device=device),
                    }
                )
        return results
