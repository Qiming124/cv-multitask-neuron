"""Feature Fusion：U-Net skip（默认）或轻量 3D FPN。"""

from __future__ import annotations

from typing import Dict, List, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


class IdentityNeck(nn.Module):
    """直接透传 encoder 特征；fusion 由 decoder skip 完成。"""

    def forward(self, feats: Sequence[torch.Tensor]) -> Dict[str, torch.Tensor]:
        # feats: [C1..C5]
        out = {f"c{i+1}": f for i, f in enumerate(feats)}
        out["p5"] = feats[-1]
        # 中层约 1/4：index depth-1 或 depth-2
        mid = feats[max(0, len(feats) - 3)]
        out["p3"] = mid
        out["p2"] = feats[0]
        return out


class LightFPN3D(nn.Module):
    """对 C3–C5 做轻量 3D FPN（上采样相加 + 3×3×3）。"""

    def __init__(self, channels: Sequence[int], out_channels: int | None = None) -> None:
        super().__init__()
        # 使用最后三级
        c3, c4, c5 = channels[-3], channels[-2], channels[-1]
        out_ch = out_channels or c3
        self.l5 = nn.Conv3d(c5, out_ch, 1)
        self.l4 = nn.Conv3d(c4, out_ch, 1)
        self.l3 = nn.Conv3d(c3, out_ch, 1)
        self.s5 = nn.Conv3d(out_ch, out_ch, 3, padding=1)
        self.s4 = nn.Conv3d(out_ch, out_ch, 3, padding=1)
        self.s3 = nn.Conv3d(out_ch, out_ch, 3, padding=1)
        self.out_channels = out_ch

    def forward(self, feats: Sequence[torch.Tensor]) -> Dict[str, torch.Tensor]:
        c3, c4, c5 = feats[-3], feats[-2], feats[-1]
        p5 = self.l5(c5)
        p4 = self.l4(c4) + F.interpolate(p5, size=c4.shape[2:], mode="trilinear", align_corners=False)
        p3 = self.l3(c3) + F.interpolate(p4, size=c3.shape[2:], mode="trilinear", align_corners=False)
        return {
            "c1": feats[0],
            "p5": self.s5(p5),
            "p4": self.s4(p4),
            "p3": self.s3(p3),
            "p2": feats[0],
        }
