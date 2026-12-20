"""
RT-DETR-SwinDConv: Real-Time Detection Transformer with Swin Shifted-Window &
Depthwise-Separable Convolution Backbone for Post-Larval Shrimp Detection.

Implements:
- SwinDConv Backbone (Hierarchical Windowed Local Attention + Depthwise Separable Convs)
- Hybrid Encoder (AIFI Intra-Scale Transformer + CCFF Cross-Scale Fusion)
- Transformer Decoder with Learnable Object Queries (NMS-free set prediction)
- Explicit `encoder.ccff_p3` target layer for EigenCAM explainability
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class DepthwiseSeparableConv(nn.Module):
    """Depthwise + Pointwise separable convolution with BatchNorm and GELU."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, stride: int = 1) -> None:
        super().__init__()
        self.dw = nn.Conv2d(
            in_ch,
            in_ch,
            kernel_size=kernel_size,
            stride=stride,
            padding=kernel_size // 2,
            groups=in_ch,
            bias=False,
        )
        self.pw = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.pw(self.dw(x))))


class WindowSelfAttention(nn.Module):
    """Local Window Multi-Head Self-Attention (Swin-style with optional cyclic shift)."""

    def __init__(self, dim: int, num_heads: int = 4, window_size: int = 8, shift: bool = False) -> None:
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.shift_size = window_size // 2 if shift else 0
        self.norm = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(embed_dim=dim, num_heads=num_heads, batch_first=True)
        self.mlp = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Linear(dim * 2, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        ws = self.window_size
        pad_h = (ws - h % ws) % ws
        pad_w = (ws - w % ws) % ws
        x_pad = F.pad(x, (0, pad_w, 0, pad_h))
        _, _, hp, wp = x_pad.shape

        if self.shift_size > 0:
            x_pad = torch.roll(x_pad, shifts=(-self.shift_size, -self.shift_size), dims=(2, 3))

        # Partition into [B * nW, ws*ws, C]
        nh, nw = hp // ws, wp // ws
        windows = (
            x_pad.view(b, c, nh, ws, nw, ws)
            .permute(0, 2, 4, 3, 5, 1)
            .contiguous()
            .view(b * nh * nw, ws * ws, c)
        )

        normed = self.norm(windows)
        attn_out, _ = self.attn(normed, normed, normed, need_weights=False)
        windows = windows + attn_out
        windows = windows + self.mlp(windows)

        # Merge windows back to [B, C, hp, wp]
        merged = (
            windows.view(b, nh, nw, ws, ws, c)
            .permute(0, 5, 1, 3, 2, 4)
            .contiguous()
            .view(b, c, hp, wp)
        )
        if self.shift_size > 0:
            merged = torch.roll(merged, shifts=(self.shift_size, self.shift_size), dims=(2, 3))

        return merged[:, :, :h, :w]


class SwinDConvBlock(nn.Module):
    """Hybrid Swin Window Attention + Depthwise Separable Conv block."""

    def __init__(self, dim: int, num_heads: int = 4, window_size: int = 8) -> None:
        super().__init__()
        self.dconv = DepthwiseSeparableConv(dim, dim, kernel_size=3, stride=1)
        self.w_attn = WindowSelfAttention(dim, num_heads=num_heads, window_size=window_size, shift=False)
        self.sw_attn = WindowSelfAttention(dim, num_heads=num_heads, window_size=window_size, shift=True)
        self.proj = nn.Conv2d(dim, dim, kernel_size=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        local = x + self.dconv(x)
        w1 = self.w_attn(local)
        w2 = self.sw_attn(w1)
        return self.proj(w2) + x


class SwinDConvBackbone(nn.Module):
    """4-stage hierarchical backbone outputting S3 (/8), S4 (/16), S5 (/32)."""

    def __init__(self, embed_dim: int = 64) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            DepthwiseSeparableConv(3, embed_dim, kernel_size=3, stride=2),
            DepthwiseSeparableConv(embed_dim, embed_dim, kernel_size=3, stride=2),  # /4
        )
        self.stage3 = nn.Sequential(
            DepthwiseSeparableConv(embed_dim, embed_dim * 2, kernel_size=3, stride=2),  # /8
            SwinDConvBlock(embed_dim * 2, num_heads=4, window_size=8),
        )
        self.stage4 = nn.Sequential(
            DepthwiseSeparableConv(embed_dim * 2, embed_dim * 4, kernel_size=3, stride=2),  # /16
            SwinDConvBlock(embed_dim * 4, num_heads=4, window_size=8),
        )
        self.stage5 = nn.Sequential(
            DepthwiseSeparableConv(embed_dim * 4, embed_dim * 4, kernel_size=3, stride=2),  # /32
            SwinDConvBlock(embed_dim * 4, num_heads=8, window_size=8),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.stem(x)
        s3 = self.stage3(x)
        s4 = self.stage4(s3)
        s5 = self.stage5(s4)
        return s3, s4, s5


class HybridEncoder(nn.Module):
    """RT-DETR Hybrid Encoder: AIFI (intra-scale transformer on S5) + CCFF cross-scale fusion."""

    def __init__(self, in_dims: Tuple[int, int, int], hidden_dim: int = 192) -> None:
        super().__init__()
        self.proj_s3 = nn.Conv2d(in_dims[0], hidden_dim, kernel_size=1, bias=False)
        self.proj_s4 = nn.Conv2d(in_dims[1], hidden_dim, kernel_size=1, bias=False)
        self.proj_s5 = nn.Conv2d(in_dims[2], hidden_dim, kernel_size=1, bias=False)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=6,
            dim_feedforward=hidden_dim * 2,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
        )
        self.aifi = nn.TransformerEncoder(encoder_layer, num_layers=1)

        self.ccff_p4 = DepthwiseSeparableConv(hidden_dim * 2, hidden_dim, kernel_size=3)
        self.ccff_p3 = DepthwiseSeparableConv(hidden_dim * 2, hidden_dim, kernel_size=3)
        self.ccff_p5 = DepthwiseSeparableConv(hidden_dim * 2, hidden_dim, kernel_size=3)
        self.down_p3 = DepthwiseSeparableConv(hidden_dim, hidden_dim, kernel_size=3, stride=2)
        self.down_p4 = DepthwiseSeparableConv(hidden_dim, hidden_dim, kernel_size=3, stride=2)

    def forward(
        self, feats: Tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        s3, s4, s5 = feats
        p3 = self.proj_s3(s3)
        p4 = self.proj_s4(s4)
        p5 = self.proj_s5(s5)

        b, c, h5, w5 = p5.shape
        seq5 = p5.flatten(2).transpose(1, 2)  # [B, H5*W5, C]
        f5 = self.aifi(seq5).transpose(1, 2).view(b, c, h5, w5)

        u5 = F.interpolate(f5, size=p4.shape[-2:], mode="nearest")
        n4 = self.ccff_p4(torch.cat([p4, u5], dim=1))

        u4 = F.interpolate(n4, size=p3.shape[-2:], mode="nearest")
        out_p3 = self.ccff_p3(torch.cat([p3, u4], dim=1))

        out_p4 = self.down_p3(out_p3) + n4
        out_p5 = self.ccff_p5(torch.cat([self.down_p4(out_p4), f5], dim=1))
        return out_p3, out_p4, out_p5


class RTDETRSwinDConv(nn.Module):
    """Complete RT-DETR-SwinDConv model with NMS-free query decoding."""

    def __init__(
        self,
        num_classes: int = 1,
        embed_dim: int = 64,
        hidden_dim: int = 192,
        num_queries: int = 150,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.num_queries = num_queries
        self.hidden_dim = hidden_dim

        self.backbone = SwinDConvBackbone(embed_dim=embed_dim)
        self.encoder = HybridEncoder(
            in_dims=(embed_dim * 2, embed_dim * 4, embed_dim * 4),
            hidden_dim=hidden_dim,
        )

        self.query_embed = nn.Embedding(num_queries, hidden_dim)
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=hidden_dim,
            nhead=6,
            dim_feedforward=hidden_dim * 2,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=3)

        self.class_head = nn.Linear(hidden_dim, num_classes)
        self.bbox_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 4),
        )

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        feats = self.backbone(x)
        p3, p4, p5 = self.encoder(feats)

        # Flatten multi-scale memory tokens
        memories = [
            f.flatten(2).transpose(1, 2) for f in (p3, p4, p5)
        ]
        memory = torch.cat(memories, dim=1)  # [B, sum(HW), C]

        b = x.shape[0]
        queries = self.query_embed.weight.unsqueeze(0).expand(b, -1, -1)
        hs = self.decoder(queries, memory)

        pred_logits = self.class_head(hs)
        pred_boxes = torch.sigmoid(self.bbox_head(hs))  # normalized cx, cy, w, h in [0, 1]
        return {"pred_logits": pred_logits, "pred_boxes": pred_boxes}

    @torch.no_grad()
    def decode_predictions(
        self,
        outputs: Dict[str, torch.Tensor],
        img_size: Tuple[int, int],
        conf_threshold: float = 0.35,
    ) -> List[Dict[str, torch.Tensor]]:
        """Decode query predictions from normalized (cx, cy, w, h) to pixel [x1, y1, x2, y2]."""
        in_h, in_w = img_size
        probs = torch.sigmoid(outputs["pred_logits"])  # [B, Q, C]
        scores, labels = torch.max(probs, dim=-1)  # [B, Q]
        boxes_cxcywh = outputs["pred_boxes"]  # [B, Q, 4]

        results: List[Dict[str, torch.Tensor]] = []
        for b in range(scores.shape[0]):
            mask = scores[b] >= conf_threshold
            if not torch.any(mask):
                results.append(
                    {
                        "boxes": torch.zeros((0, 4), device=scores.device),
                        "scores": torch.zeros((0,), device=scores.device),
                        "labels": torch.zeros((0,), dtype=torch.long, device=scores.device),
                    }
                )
                continue

            sel_boxes = boxes_cxcywh[b][mask]
            cx = sel_boxes[:, 0] * float(in_w)
            cy = sel_boxes[:, 1] * float(in_h)
            bw = sel_boxes[:, 2] * float(in_w)
            bh = sel_boxes[:, 3] * float(in_h)
            x1 = (cx - 0.5 * bw).clamp(0.0, float(in_w))
            y1 = (cy - 0.5 * bh).clamp(0.0, float(in_h))
            x2 = (cx + 0.5 * bw).clamp(0.0, float(in_w))
            y2 = (cy + 0.5 * bh).clamp(0.0, float(in_h))
            valid = (x2 > x1 + 1.0) & (y2 > y1 + 1.0)

            results.append(
                {
                    "boxes": torch.stack([x1[valid], y1[valid], x2[valid], y2[valid]], dim=-1),
                    "scores": scores[b][mask][valid],
                    "labels": labels[b][mask][valid],
                }
            )
        return results
