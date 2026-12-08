"""分割 Dice + BCE。"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceBCELoss(nn.Module):
    def __init__(self, eps: float = 1.0, bce_weight: float = 1.0, dice_weight: float = 1.0) -> None:
        super().__init__()
        self.eps = eps
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if logits.shape[2:] != target.shape[2:]:
            mode = "trilinear" if logits.ndim == 5 else "bilinear"
            logits = F.interpolate(logits, size=target.shape[2:], mode=mode, align_corners=False)
        target = target.float()
        bce = F.binary_cross_entropy_with_logits(logits, target)
        prob = torch.sigmoid(logits)
        dims = tuple(range(1, prob.ndim))
        inter = (prob * target).sum(dim=dims)
        denom = prob.sum(dim=dims) + target.sum(dim=dims)
        dice = 1.0 - (2.0 * inter + self.eps) / (denom + self.eps)
        return self.bce_weight * bce + self.dice_weight * dice.mean()
