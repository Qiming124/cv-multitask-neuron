"""多任务指标：Acc/F1、Peak F1、Dice/mIoU。"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F


def accuracy_f1(logits: torch.Tensor, target: torch.Tensor) -> Dict[str, float]:
    pred = logits.argmax(dim=1)
    target = target.long()
    acc = (pred == target).float().mean().item()
    # macro-F1
    f1s = []
    for c in range(logits.shape[1]):
        tp = ((pred == c) & (target == c)).sum().item()
        fp = ((pred == c) & (target != c)).sum().item()
        fn = ((pred != c) & (target == c)).sum().item()
        prec = tp / (tp + fp + 1e-8)
        rec = tp / (tp + fn + 1e-8)
        f1s.append(2 * prec * rec / (prec + rec + 1e-8))
    return {"acc": acc, "f1": float(np.mean(f1s))}


def dice_miou(
    logits: torch.Tensor, target: torch.Tensor, thresh: float = 0.5
) -> Dict[str, float]:
    if logits.shape[2:] != target.shape[2:]:
        mode = "trilinear" if logits.ndim == 5 else "bilinear"
        logits = F.interpolate(logits, size=target.shape[2:], mode=mode, align_corners=False)
    pred = (torch.sigmoid(logits) > thresh).float()
    target = target.float()
    dims = tuple(range(1, pred.ndim))
    inter = (pred * target).sum(dim=dims)
    union = pred.sum(dim=dims) + target.sum(dim=dims)
    dice = ((2 * inter + 1e-5) / (union + 1e-5)).mean().item()
    miou = ((inter + 1e-5) / (union - inter + 1e-5)).mean().item()
    return {"dice": dice, "miou": miou}


def _extract_peaks(
    hm: np.ndarray, kernel: int = 5, thresh: float = 0.3
) -> np.ndarray:
    """hm: (D,H,W) or (H,W) → peaks NxK coords。"""
    try:
        from scipy.ndimage import maximum_filter
    except ImportError:
        # fallback: threshold grid
        coords = np.argwhere(hm >= thresh)
        return coords.astype(np.float32)

    footprint = np.ones((kernel,) * hm.ndim, dtype=bool)
    mx = maximum_filter(hm, footprint=footprint, mode="constant")
    peaks = (hm >= thresh) & (hm == mx) & (hm > 0)
    return np.argwhere(peaks).astype(np.float32)


def peak_f1(
    logits: torch.Tensor,
    target: torch.Tensor,
    *,
    radius: float = 3.0,
    thresh: float = 0.3,
    nms_kernel: int = 5,
) -> Dict[str, float]:
    """预测峰 vs GT 峰贪心匹配，容差 radius 体素。"""
    if logits.shape[2:] != target.shape[2:]:
        mode = "trilinear" if logits.ndim == 5 else "bilinear"
        logits = F.interpolate(logits, size=target.shape[2:], mode=mode, align_corners=False)
    pred = torch.sigmoid(logits).detach().cpu().numpy()
    gt = target.detach().cpu().numpy()
    # 合并通道取 max
    if pred.ndim == 5:
        pred = pred.max(axis=1)
        gt = gt.max(axis=1)
    elif pred.ndim == 4:
        pred = pred.max(axis=1)
        gt = gt.max(axis=1)

    tps = fps = fns = 0
    for i in range(pred.shape[0]):
        pp = _extract_peaks(pred[i], nms_kernel, thresh)
        gp = _extract_peaks(gt[i], nms_kernel, max(thresh * 0.5, 0.1))
        # GT 峰也可用 target==1 附近
        if len(gp) == 0:
            gp = np.argwhere(gt[i] >= 0.9).astype(np.float32)
        matched_g = set()
        for p in pp:
            if len(gp) == 0:
                fps += 1
                continue
            dists = np.linalg.norm(gp - p[None], axis=1)
            j = int(dists.argmin())
            if dists[j] <= radius and j not in matched_g:
                tps += 1
                matched_g.add(j)
            else:
                fps += 1
        fns += max(0, len(gp) - len(matched_g))
    prec = tps / (tps + fps + 1e-8)
    rec = tps / (tps + fns + 1e-8)
    f1 = 2 * prec * rec / (prec + rec + 1e-8)
    return {"det_f1": float(f1), "det_precision": float(prec), "det_recall": float(rec)}


def compute_batch_metrics(
    outputs: Dict[str, torch.Tensor],
    batch: Dict[str, torch.Tensor],
    *,
    seg_thresh: float = 0.5,
    det_radius: float = 3.0,
    det_thresh: float = 0.3,
    det_nms_kernel: int = 5,
) -> Dict[str, float]:
    out = {}
    out.update(accuracy_f1(outputs["cls"], batch["cls"]))
    out.update(dice_miou(outputs["seg"], batch["mask"], thresh=seg_thresh))
    out.update(
        peak_f1(
            outputs["det"],
            batch["heatmap"],
            radius=det_radius,
            thresh=det_thresh,
            nms_kernel=det_nms_kernel,
        )
    )
    return out


def multitask_score(metrics: Dict[str, float], weights=(0.2, 0.3, 0.5)) -> float:
    return (
        weights[0] * metrics.get("acc", 0.0)
        + weights[1] * metrics.get("det_f1", 0.0)
        + weights[2] * metrics.get("dice", 0.0)
    )
