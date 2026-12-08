"""全块滑窗推理（overlap 平均）。"""

from __future__ import annotations

from typing import Dict, Sequence, Tuple

import torch
import torch.nn as nn


def _windows(size: int, patch: int, stride: int):
    if size <= patch:
        yield 0
        return
    starts = list(range(0, size - patch + 1, stride))
    if starts[-1] != size - patch:
        starts.append(size - patch)
    for s in starts:
        yield s


@torch.no_grad()
def sliding_window_infer(
    model: nn.Module,
    volume: torch.Tensor,
    *,
    patch: Sequence[int] = (128, 128, 128),
    overlap: int = 16,
    device: torch.device | None = None,
) -> Dict[str, torch.Tensor]:
    """volume: (1,1,D,H,W) 或 (1,D,H,W)。返回全分辨率 seg / 对齐 det，以及 GAP 前的 cls 投票。"""
    model.eval()
    if volume.ndim == 4:
        volume = volume.unsqueeze(0)
    assert volume.ndim == 5
    device = device or next(model.parameters()).device
    volume = volume.to(device)
    _, _, D, H, W = volume.shape
    pd, ph, pw = patch
    stride = tuple(max(1, p - overlap) for p in patch)

    seg_acc = torch.zeros(1, 1, D, H, W, device=device)
    seg_w = torch.zeros(1, 1, D, H, W, device=device)
    cls_logits = []

    for z0 in _windows(D, pd, stride[0]):
        for y0 in _windows(H, ph, stride[1]):
            for x0 in _windows(W, pw, stride[2]):
                crop = volume[:, :, z0 : z0 + pd, y0 : y0 + ph, x0 : x0 + pw]
                # pad if needed
                cz, cy, cx = crop.shape[2:]
                if (cz, cy, cx) != (pd, ph, pw):
                    crop = torch.nn.functional.pad(
                        crop, (0, pw - cx, 0, ph - cy, 0, pd - cz)
                    )
                out = model(crop)
                seg = out["seg"][:, :, :cz, :cy, :cx]
                seg_acc[:, :, z0 : z0 + cz, y0 : y0 + cy, x0 : x0 + cx] += seg
                seg_w[:, :, z0 : z0 + cz, y0 : y0 + cy, x0 : x0 + cx] += 1
                cls_logits.append(out["cls"])

    seg_logits = seg_acc / seg_w.clamp(min=1.0)
    cls = torch.stack(cls_logits, dim=0).mean(dim=0)
    return {"seg": seg_logits, "cls": cls}
