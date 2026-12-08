"""Heatmap Focal Loss（CornerNet / CenterNet 风格）。"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class HeatmapFocalLoss(nn.Module):
    """对预测 logit 与高斯 GT：

    Y=1: (1-p)^α log p
    Y<1: (1-Y)^β p^α log(1-p)
    归一化除以 N_pos（≥1）。
    """

    def __init__(self, alpha: float = 2.0, beta: float = 4.0) -> None:
        super().__init__()
        self.alpha = alpha
        self.beta = beta

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # 对齐空间尺寸
        if logits.shape[2:] != target.shape[2:]:
            logits = F.interpolate(
                logits, size=target.shape[2:], mode="trilinear" if logits.ndim == 5 else "bilinear",
                align_corners=False,
            )
        pred = torch.sigmoid(logits)
        pred = pred.clamp(1e-6, 1 - 1e-6)
        pos_mask = target.eq(1)
        neg_mask = ~pos_mask
        pos_loss = -((1 - pred) ** self.alpha) * torch.log(pred) * pos_mask
        neg_weights = (1 - target) ** self.beta
        neg_loss = -(pred ** self.alpha) * torch.log(1 - pred) * neg_weights * neg_mask
        n_pos = pos_mask.sum().clamp(min=1.0)
        return (pos_loss.sum() + neg_loss.sum()) / n_pos
