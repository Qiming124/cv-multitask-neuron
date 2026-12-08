"""分类 Cross-Entropy（可选类别权重 / Focal）。"""

from __future__ import annotations

from typing import Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


class ClassificationLoss(nn.Module):
    def __init__(
        self,
        weight: Optional[Sequence[float]] = None,
        label_smoothing: float = 0.0,
        focal_gamma: float = 0.0,
    ) -> None:
        super().__init__()
        self._weight = (
            torch.tensor(weight, dtype=torch.float32) if weight is not None else None
        )
        self.label_smoothing = label_smoothing
        self.focal_gamma = focal_gamma

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        weight = (
            self._weight.to(logits.device) if self._weight is not None else None
        )
        if self.focal_gamma > 0:
            log_p = F.log_softmax(logits, dim=1)
            p = log_p.exp()
            target = target.long()
            log_pt = log_p.gather(1, target.unsqueeze(1)).squeeze(1)
            pt = p.gather(1, target.unsqueeze(1)).squeeze(1)
            loss = -((1 - pt) ** self.focal_gamma) * log_pt
            if weight is not None:
                loss = loss * weight[target]
            return loss.mean()
        return F.cross_entropy(
            logits,
            target.long(),
            weight=weight,
            label_smoothing=self.label_smoothing,
        )
