"""多任务网络组装：共享 Encoder → Neck → Cls/Det/Seg。"""

from __future__ import annotations

from typing import Any, Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .encoder_unet3d import UNetDecoder3D, UNetEncoder3D
from .heads import ClsHead, ClsHead2D, DetHead2D, DetHead3D, SegHead2D, SegHead3D
from .neck import IdentityNeck, LightFPN3D


class MultiTaskUNet3D(nn.Module):
    """方案 B：3D U-Net encoder + skip fusion + 三头。"""

    def __init__(
        self,
        in_channels: int = 1,
        base_channels: int = 32,
        depth: int = 4,
        num_classes: int = 2,
        det_channels: int = 1,
        det_stride: int = 4,
        norm: str = "groupnorm",
        use_fpn: bool = False,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.det_stride = det_stride
        self.encoder = UNetEncoder3D(in_channels, base_channels, depth, norm)
        chs = self.encoder.channels
        self.decoder = UNetDecoder3D(chs, norm)
        self.neck = LightFPN3D(chs) if use_fpn else IdentityNeck()
        self.cls_head = ClsHead(chs[-1], num_classes=num_classes, dropout=dropout)
        det_in = (self.neck.out_channels if use_fpn else chs[max(0, len(chs) - 3)])
        self.det_head = DetHead3D(det_in, det_channels)
        self.seg_head = SegHead3D(chs[0], 1)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        feats = self.encoder(x)
        fused = self.neck(feats)
        dec, _ = self.decoder(feats)
        cls_logits = self.cls_head(fused["p5"])
        # det 目标分辨率：输入 / det_stride
        dt = tuple(max(1, s // self.det_stride) for s in x.shape[2:])
        det_logits = self.det_head(fused["p3"], target_size=dt)
        seg_logits = self.seg_head(dec, target_size=x.shape[2:])
        return {"cls": cls_logits, "det": det_logits, "seg": seg_logits}


class MultiTaskResNet2D(nn.Module):
    """方案 A：简化 ResNet encoder + FPN 风格三头（无 timm 时用轻量 CNN）。"""

    def __init__(
        self,
        in_channels: int = 1,
        num_classes: int = 2,
        det_channels: int = 1,
        det_stride: int = 4,
        dropout: float = 0.3,
        backbone: str = "resnet34",
        pretrained: bool = False,
    ) -> None:
        super().__init__()
        self.det_stride = det_stride
        self.backbone_name = backbone
        self.use_torchvision = False
        try:
            from torchvision import models

            weights = "DEFAULT" if pretrained else None
            if backbone.startswith("resnet"):
                ctor = getattr(models, backbone)
                net = ctor(weights=weights)
                # 适配单通道
                if in_channels != 3:
                    old = net.conv1
                    net.conv1 = nn.Conv2d(
                        in_channels, old.out_channels, kernel_size=old.kernel_size,
                        stride=old.stride, padding=old.padding, bias=False,
                    )
                    if pretrained and in_channels == 1:
                        with torch.no_grad():
                            net.conv1.weight.copy_(old.weight.mean(dim=1, keepdim=True))
                self.stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool)
                self.layer1, self.layer2 = net.layer1, net.layer2
                self.layer3, self.layer4 = net.layer3, net.layer4
                c2, c3, c4, c5 = 64, 128, 256, 512
                if "50" in backbone or "101" in backbone:
                    c2, c3, c4, c5 = 256, 512, 1024, 2048
                self.use_torchvision = True
            else:
                raise AttributeError
        except Exception:
            # 轻量 fallback CNN
            def block(ic, oc, stride=1):
                return nn.Sequential(
                    nn.Conv2d(ic, oc, 3, stride=stride, padding=1, bias=False),
                    nn.BatchNorm2d(oc),
                    nn.ReLU(inplace=True),
                    nn.Conv2d(oc, oc, 3, padding=1, bias=False),
                    nn.BatchNorm2d(oc),
                    nn.ReLU(inplace=True),
                )

            self.stem = nn.Sequential(
                nn.Conv2d(in_channels, 64, 7, stride=2, padding=3, bias=False),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(3, stride=2, padding=1),
            )
            self.layer1 = block(64, 64)
            self.layer2 = block(64, 128, stride=2)
            self.layer3 = block(128, 256, stride=2)
            self.layer4 = block(256, 512, stride=2)
            c2, c3, c4, c5 = 64, 128, 256, 512

        self.lat5 = nn.Conv2d(c5, 256, 1)
        self.lat4 = nn.Conv2d(c4, 256, 1)
        self.lat3 = nn.Conv2d(c3, 256, 1)
        self.lat2 = nn.Conv2d(c2, 256, 1)
        self.smooth = nn.Conv2d(256, 256, 3, padding=1)
        self.cls_head = ClsHead2D(c5, num_classes=num_classes, dropout=dropout)
        self.det_head = DetHead2D(256, det_channels)
        self.seg_head = SegHead2D(256, 1)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        c1 = self.stem(x)
        c2 = self.layer1(c1)
        c3 = self.layer2(c2)
        c4 = self.layer3(c3)
        c5 = self.layer4(c4)
        p5 = self.lat5(c5)
        p4 = self.lat4(c4) + F.interpolate(p5, size=c4.shape[2:], mode="nearest")
        p3 = self.lat3(c3) + F.interpolate(p4, size=c3.shape[2:], mode="nearest")
        p2 = self.lat2(c2) + F.interpolate(p3, size=c2.shape[2:], mode="nearest")
        p2 = self.smooth(p2)
        cls_logits = self.cls_head(c5)
        dt = tuple(max(1, s // self.det_stride) for s in x.shape[2:])
        det_logits = self.det_head(p3, target_size=dt)
        seg_logits = self.seg_head(p2, target_size=x.shape[2:])
        return {"cls": cls_logits, "det": det_logits, "seg": seg_logits}


def build_model(cfg: Dict[str, Any]) -> nn.Module:
    """根据 YAML `model` / `data` 段构建网络。"""
    m = cfg.get("model", cfg)
    dim = int(m.get("dim", 3))
    if dim == 2:
        return MultiTaskResNet2D(
            in_channels=int(m.get("in_channels", cfg.get("data", {}).get("in_channels", 1))),
            num_classes=int(m.get("num_classes", 2)),
            det_channels=int(m.get("det_channels", 1)),
            det_stride=int(m.get("det_stride", 4)),
            dropout=float(m.get("dropout", 0.3)),
            backbone=str(m.get("backbone", "resnet34")),
            pretrained=bool(m.get("pretrained", False)),
        )
    return MultiTaskUNet3D(
        in_channels=int(m.get("in_channels", 1)),
        base_channels=int(m.get("base_channels", 32)),
        depth=int(m.get("depth", 4)),
        num_classes=int(m.get("num_classes", 2)),
        det_channels=int(m.get("det_channels", 1)),
        det_stride=int(m.get("det_stride", 4)),
        norm=str(m.get("norm", "groupnorm")),
        use_fpn=bool(m.get("use_fpn", False)),
        dropout=float(m.get("dropout", 0.3)),
    )
