#!/usr/bin/env python3
"""课程可视化导出：MIP / 切片三联 / mask 对比（保存到 outputs/vis）。

无 GUI；纯 numpy + 可选 matplotlib。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def mip(vol: np.ndarray, axis: int = 0) -> np.ndarray:
    return vol.max(axis=axis)


def overlay_mask(img: np.ndarray, gt: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """RGB：原图灰底，FP 红，FN 蓝，TP 绿。"""
    img = (img - img.min()) / (img.max() - img.min() + 1e-8)
    rgb = np.stack([img, img, img], axis=-1)
    gt_b = gt > 0.5
    pr_b = pred > 0.5
    tp = gt_b & pr_b
    fp = pr_b & ~gt_b
    fn = gt_b & ~pr_b
    rgb[tp] = (0.2, 0.9, 0.2)
    rgb[fp] = (0.9, 0.2, 0.2)
    rgb[fn] = (0.2, 0.4, 0.9)
    return (np.clip(rgb, 0, 1) * 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", type=str, default=None, help=".npy 体积；缺省用合成样例")
    ap.add_argument("--mask", type=str, default=None)
    ap.add_argument("--pred", type=str, default=None)
    ap.add_argument("--heatmap", type=str, default=None)
    ap.add_argument("--out-dir", type=str, default="outputs/vis")
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    if args.image:
        vol = np.load(args.image).astype(np.float32)
    else:
        rng = np.random.default_rng(0)
        vol = rng.random((64, 64, 64), dtype=np.float32) * 0.2
        zz = np.linspace(10, 50, 30).astype(int)
        for z, y, x in zip(zz, zz, zz):
            vol[z - 1 : z + 2, y - 1 : y + 2, x - 1 : x + 2] = 1.0

    if args.mask:
        mask = np.load(args.mask).astype(np.float32)
    else:
        mask = (vol > 0.5).astype(np.float32)

    if args.pred:
        pred = np.load(args.pred).astype(np.float32)
    else:
        pred = mask.copy()
        pred[10:20, 10:20, 10:20] = 1  # 假 FP 便于看叠加

    xy = mip(vol, 0)
    gt_xy = mip(mask, 0)
    pr_xy = mip(pred, 0)
    ov = overlay_mask(xy, gt_xy, pr_xy)

    try:
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 4, figsize=(12, 3))
        axes[0].imshow(xy, cmap="gray")
        axes[0].set_title("MIP")
        axes[1].imshow(gt_xy, cmap="gray")
        axes[1].set_title("GT")
        axes[2].imshow(pr_xy, cmap="gray")
        axes[2].set_title("Pred")
        axes[3].imshow(ov)
        axes[3].set_title("Overlay")
        for ax in axes:
            ax.axis("off")
        fig.tight_layout()
        fig.savefig(out / "seg_mip_panel.png", dpi=120)
        plt.close(fig)
        print(f"写入 {out / 'seg_mip_panel.png'}")
    except ImportError:
        # 无 matplotlib 时存 npy
        np.save(out / "overlay_xy.npy", ov)
        print(f"matplotlib 不可用，写入 {out / 'overlay_xy.npy'}")

    # 中心切片三联
    cz, cy, cx = [s // 2 for s in vol.shape]
    panels = {
        "xy": vol[cz],
        "xz": vol[:, cy, :],
        "yz": vol[:, :, cx],
    }
    for name, sl in panels.items():
        np.save(out / f"slice_{name}.npy", sl)
    print(f"切片已写入 {out}")


if __name__ == "__main__":
    main()
