"""3D U-Net encoder：四级下采样，每级 Conv3d→GN→ReLU ×2 + Downsample。"""

from __future__ import annotations

from typing import List, Sequence, Tuple

import torch
import torch.nn as nn


def _norm(num_channels: int, kind: str = "groupnorm") -> nn.Module:
    if kind == "batchnorm":
        return nn.BatchNorm3d(num_channels)
    groups = min(8, num_channels)
    while num_channels % groups != 0 and groups > 1:
        groups -= 1
    return nn.GroupNorm(groups, num_channels)


class ConvBlock3d(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, norm: str = "groupnorm") -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv3d(in_ch, out_ch, 3, padding=1, bias=False),
            _norm(out_ch, norm),
            nn.ReLU(inplace=True),
            nn.Conv3d(out_ch, out_ch, 3, padding=1, bias=False),
            _norm(out_ch, norm),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class UNetEncoder3D(nn.Module):
    """返回多尺度特征列表 [C1..C5]，分辨率逐级 /2。"""

    def __init__(
        self,
        in_channels: int = 1,
        base_channels: int = 32,
        depth: int = 4,
        norm: str = "groupnorm",
    ) -> None:
        super().__init__()
        chs = [base_channels * (2**i) for i in range(depth + 1)]
        self.channels = chs
        self.stem = ConvBlock3d(in_channels, chs[0], norm)
        self.downs = nn.ModuleList()
        self.blocks = nn.ModuleList()
        for i in range(depth):
            self.downs.append(nn.Conv3d(chs[i], chs[i], 2, stride=2))
            self.blocks.append(ConvBlock3d(chs[i], chs[i + 1], norm))

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        feats: List[torch.Tensor] = []
        x = self.stem(x)
        feats.append(x)  # C1 / 高分辨率
        for down, block in zip(self.downs, self.blocks):
            x = block(down(x))
            feats.append(x)
        return feats


class UNetDecoder3D(nn.Module):
    """Skip concat + 1×1×1 压通道 + ConvBlock，上采样至输入分辨率。"""

    def __init__(
        self,
        encoder_channels: Sequence[int],
        norm: str = "groupnorm",
    ) -> None:
        super().__init__()
        chs = list(encoder_channels)
        self.ups = nn.ModuleList()
        self.reduces = nn.ModuleList()
        self.blocks = nn.ModuleList()
        for i in range(len(chs) - 1, 0, -1):
            self.ups.append(nn.ConvTranspose3d(chs[i], chs[i - 1], 2, stride=2))
            self.reduces.append(nn.Conv3d(chs[i - 1] * 2, chs[i - 1], 1, bias=False))
            self.blocks.append(ConvBlock3d(chs[i - 1], chs[i - 1], norm))

    def forward(self, feats: Sequence[torch.Tensor]) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        x = feats[-1]
        skips_out: List[torch.Tensor] = [x]
        for i, (up, red, block) in enumerate(zip(self.ups, self.reduces, self.blocks)):
            skip = feats[-(i + 2)]
            x = up(x)
            # 对齐尺寸（奇数边）
            if x.shape[2:] != skip.shape[2:]:
                x = torch.nn.functional.interpolate(
                    x, size=skip.shape[2:], mode="trilinear", align_corners=False
                )
            x = red(torch.cat([x, skip], dim=1))
            x = block(x)
            skips_out.append(x)
        return x, skips_out
