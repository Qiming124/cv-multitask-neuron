"""Cls / Det / Seg 三头。"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ClsHead(nn.Module):
    """GAP(C5) → Linear(C→256) → ReLU → Dropout → Linear(256→K)。"""

    def __init__(self, in_channels: int, num_classes: int = 2, hidden: int = 256, dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.AdaptiveAvgPool3d(1),
            nn.Flatten(),
            nn.Linear(in_channels, hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        return self.net(feat)


class ClsHead2D(nn.Module):
    def __init__(self, in_channels: int, num_classes: int = 2, hidden: int = 256, dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(in_channels, hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        return self.net(feat)


class DetHead3D(nn.Module):
    """P3 → Conv3d(3³) → ReLU → Conv3d(1³, T)。"""

    def __init__(self, in_channels: int, out_channels: int = 1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv3d(in_channels, in_channels, 3, padding=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv3d(in_channels, out_channels, 1),
        )

    def forward(self, feat: torch.Tensor, target_size=None) -> torch.Tensor:
        x = self.net(feat)
        if target_size is not None and tuple(x.shape[2:]) != tuple(target_size):
            x = F.interpolate(x, size=target_size, mode="trilinear", align_corners=False)
        return x


class DetHead2D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int = 1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 3, padding=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, out_channels, 1),
        )

    def forward(self, feat: torch.Tensor, target_size=None) -> torch.Tensor:
        x = self.net(feat)
        if target_size is not None and tuple(x.shape[2:]) != tuple(target_size):
            x = F.interpolate(x, size=target_size, mode="bilinear", align_corners=False)
        return x


class SegHead3D(nn.Module):
    """全分辨率 decoder 特征 → 1×1×1 logit。"""

    def __init__(self, in_channels: int, out_channels: int = 1):
        super().__init__()
        self.proj = nn.Conv3d(in_channels, out_channels, 1)

    def forward(self, feat: torch.Tensor, target_size=None) -> torch.Tensor:
        x = self.proj(feat)
        if target_size is not None and tuple(x.shape[2:]) != tuple(target_size):
            x = F.interpolate(x, size=target_size, mode="trilinear", align_corners=False)
        return x


class SegHead2D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int = 1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, out_channels, 1),
        )

    def forward(self, feat: torch.Tensor, target_size=None) -> torch.Tensor:
        x = self.net(feat)
        if target_size is not None and tuple(x.shape[2:]) != tuple(target_size):
            x = F.interpolate(x, size=target_size, mode="bilinear", align_corners=False)
        return x
