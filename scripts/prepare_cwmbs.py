#!/usr/bin/env python3
"""准备 CWMBS：扫描体积/SWC → mask/heatmap → manifest.csv。

默认根路径（Windows 本机）：F:\\sam3\\datasets\\cwmbs
用法：
  python scripts/prepare_cwmbs.py --root "F:/sam3/datasets/cwmbs"
  python scripts/prepare_cwmbs.py --root /path/to/cwmbs --dry-run
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.splits import make_cwmbs_splits, save_manifest
from data.swc_rasterize import rasterize_swc_file


def infer_quality(stem: str, path: Path) -> str:
    name = (stem + " " + str(path)).upper()
    if "SN" in name and "WS" not in name:
        return "SN"
    if "/SN" in name.replace("\\", "/") or "\\SN" in str(path).upper():
        return "SN"
    return "WS"


def find_pairs(root: Path):
    vol_dir = root / "volumes"
    swc_dir = root / "swc"
    vols = {}
    for p in list(vol_dir.glob("*")) if vol_dir.exists() else []:
        if p.suffix.lower() in {".tif", ".tiff", ".npy"} or p.name.endswith(".nii") or p.name.endswith(".nii.gz"):
            stem = p.name.replace(".nii.gz", "").replace(".nii", "")
            stem = Path(stem).stem
            vols[stem] = p
    # 也允许扁平布局
    if not vols:
        for p in root.rglob("*"):
            if p.suffix.lower() in {".tif", ".tiff"} and "mask" not in p.name.lower():
                vols[p.stem] = p

    swcs = {}
    search = swc_dir if swc_dir.exists() else root
    for p in search.rglob("*.swc"):
        swcs[p.stem] = p
    return vols, swcs


def main():
    ap = argparse.ArgumentParser(description="CWMBS 数据准备")
    ap.add_argument("--root", type=str, default="F:/sam3/datasets/cwmbs")
    ap.add_argument("--spacing", type=float, nargs=3, default=[0.2, 0.2, 1.0])
    ap.add_argument("--shape", type=int, nargs=3, default=[256, 256, 256])
    ap.add_argument("--val-ratio", type=float, default=0.13)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--separate-channels", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="仅处理前 N 个（调试）")
    args = ap.parse_args()

    root = Path(args.root)
    derived = root / "derived"
    mask_dir = derived / "masks"
    hm_dir = derived / "heatmaps"
    if not args.dry_run:
        mask_dir.mkdir(parents=True, exist_ok=True)
        hm_dir.mkdir(parents=True, exist_ok=True)

    vols, swcs = find_pairs(root)
    ids = sorted(set(vols) & set(swcs)) if swcs else sorted(vols)
    if args.limit > 0:
        ids = ids[: args.limit]
    print(f"根目录: {root}")
    print(f"找到体积 {len(vols)}，SWC {len(swcs)}，配对 {len(ids)}")

    quality_map = {i: infer_quality(i, vols.get(i, root)) for i in ids}
    split_map = make_cwmbs_splits(
        ids,
        quality_map,
        splits_dir=root / "splits",
        val_ratio=args.val_ratio,
        seed=args.seed,
    )

    rows = []
    shape = tuple(args.shape)
    for i, vid in enumerate(ids):
        vol_path = vols[vid]
        swc_path = swcs.get(vid)
        mask_path = mask_dir / f"{vid}_mask.npy"
        hm_path = hm_dir / f"{vid}_hm.npy"
        if swc_path and not args.dry_run:
            mask, hm = rasterize_swc_file(
                swc_path,
                shape,
                spacing=tuple(args.spacing),
                separate_channels=args.separate_channels,
            )
            np.save(mask_path, mask)
            np.save(hm_path, hm)
            print(f"[{i+1}/{len(ids)}] {vid}  mask%={mask.mean()*100:.3f}")
        rows.append(
            {
                "id": vid,
                "split": split_map.get(vid, "train"),
                "quality": quality_map[vid],
                "vol_path": str(vol_path),
                "mask_path": str(mask_path),
                "hm_path": str(hm_path),
                "swc_path": str(swc_path) if swc_path else "",
            }
        )

    man = derived / "manifest.csv"
    if not args.dry_run:
        save_manifest(rows, man)
        print(f"写入 {man}  共 {len(rows)} 行")
    else:
        print(f"[dry-run] 将写入 {man}  共 {len(rows)} 行")
    for sp in ("train", "val", "test"):
        n = sum(1 for r in rows if r["split"] == sp)
        print(f"  {sp}: {n}")


if __name__ == "__main__":
    main()
