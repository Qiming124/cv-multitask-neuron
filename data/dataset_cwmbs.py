"""CWMBS 3D Dataset 桩：读体积 / mask / heatmap，随机裁剪与增强。

真实数据位于用户本机 `F:\\sam3\\datasets\\`；本模块在缺文件时仍可构造
合成样例，便于无 GPU / 无数据时冒烟 import 与 batch 形状检查。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    import torch
    from torch.utils.data import Dataset
except ImportError:  # pragma: no cover
    torch = None
    Dataset = object  # type: ignore

from .splits import load_manifest, quality_to_label


def _load_volume(path: Path) -> np.ndarray:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    if path.suffix.lower() in {".npy"}:
        arr = np.load(path)
    elif path.suffix.lower() in {".tif", ".tiff"}:
        import tifffile

        arr = tifffile.imread(str(path))
    elif path.name.endswith(".nii") or path.name.endswith(".nii.gz"):
        try:
            import nibabel as nib
        except ImportError as e:
            raise ImportError("读取 NIfTI 需要 nibabel") from e
        arr = np.asanyarray(nib.load(str(path)).dataobj)
    else:
        raise ValueError(f"不支持的体积格式: {path}")
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 4 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim != 3:
        raise ValueError(f"期望 3D 体积，得到 shape={arr.shape}")
    return arr


def normalize_percentile(
    vol: np.ndarray, lo: float = 0.5, hi: float = 99.5
) -> np.ndarray:
    p_lo, p_hi = np.percentile(vol, [lo, hi])
    if p_hi <= p_lo:
        return np.zeros_like(vol, dtype=np.float32)
    out = (vol - p_lo) / (p_hi - p_lo)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def random_crop_3d(
    vol: np.ndarray,
    mask: np.ndarray,
    hm: np.ndarray,
    patch: Sequence[int],
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    d, h, w = vol.shape
    pd, ph, pw = patch
    if d < pd or h < ph or w < pw:
        # 不足则 pad
        pad = (
            (0, max(0, pd - d)),
            (0, max(0, ph - h)),
            (0, max(0, pw - w)),
        )
        vol = np.pad(vol, pad)
        mask = np.pad(mask, pad)
        hm = np.pad(hm, ((0, 0),) + pad)
        d, h, w = vol.shape
    z0 = int(rng.integers(0, d - pd + 1))
    y0 = int(rng.integers(0, h - ph + 1))
    x0 = int(rng.integers(0, w - pw + 1))
    vol_c = vol[z0 : z0 + pd, y0 : y0 + ph, x0 : x0 + pw]
    mask_c = mask[z0 : z0 + pd, y0 : y0 + ph, x0 : x0 + pw]
    hm_c = hm[:, z0 : z0 + pd, y0 : y0 + ph, x0 : x0 + pw]
    return vol_c, mask_c, hm_c


def augment_3d(
    vol: np.ndarray,
    mask: np.ndarray,
    hm: np.ndarray,
    rng: np.random.Generator,
    *,
    flip_prob: float = 0.5,
    intensity_gain: Tuple[float, float] = (0.8, 1.2),
    noise_sigma: Tuple[float, float] = (0.0, 0.05),
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """几何变换同步作用于 mask / heatmap；cls 不变。"""
    # 翻转
    for ax in (0, 1, 2):
        if rng.random() < flip_prob:
            vol = np.flip(vol, axis=ax)
            mask = np.flip(mask, axis=ax)
            hm = np.flip(hm, axis=ax + 1)
    # xy 平面 90° 旋转
    k = int(rng.integers(0, 4))
    if k:
        vol = np.rot90(vol, k, axes=(1, 2))
        mask = np.rot90(mask, k, axes=(1, 2))
        hm = np.rot90(hm, k, axes=(2, 3))
    # 强度
    gain = float(rng.uniform(*intensity_gain))
    vol = np.clip(vol * gain, 0.0, 1.0)
    sigma = float(rng.uniform(*noise_sigma))
    if sigma > 0:
        vol = np.clip(vol + rng.normal(0.0, sigma, size=vol.shape), 0.0, 1.0)
    return (
        np.ascontiguousarray(vol, dtype=np.float32),
        np.ascontiguousarray(mask),
        np.ascontiguousarray(hm, dtype=np.float32),
    )


class CWMBSDataset(Dataset):
    """CWMBS 多任务 Dataset。

    每样本返回 dict：
      image: (1,D,H,W) float32
      mask:  (1,D,H,W) float32
      heatmap: (T,D,H,W) float32
      cls:   LongTensor 标量
      id:    str
    """

    def __init__(
        self,
        root: str | Path,
        split: str = "train",
        *,
        manifest: Optional[str | Path] = None,
        patch: Sequence[int] = (128, 128, 128),
        augment: bool = True,
        synthetic_if_missing: bool = True,
        synthetic_n: int = 8,
        seed: int = 42,
    ) -> None:
        self.root = Path(root)
        self.split = split
        self.patch = tuple(int(x) for x in patch)
        self.augment = augment and split == "train"
        self.rng = np.random.default_rng(seed)
        self.rows: List[Dict[str, str]] = []

        man_path = Path(manifest) if manifest else self.root / "derived" / "manifest.csv"
        if man_path.exists():
            self.rows = [r for r in load_manifest(man_path) if r.get("split") == split]
        elif synthetic_if_missing:
            # 无数据时合成桩，保证管线可 import / 形状检查
            for i in range(synthetic_n):
                q = "WS" if i % 2 == 0 else "SN"
                self.rows.append(
                    {
                        "id": f"synth_{split}_{i:03d}",
                        "split": split,
                        "quality": q,
                        "vol_path": "",
                        "mask_path": "",
                        "hm_path": "",
                        "swc_path": "",
                    }
                )
        else:
            raise FileNotFoundError(f"找不到 manifest: {man_path}")

    def __len__(self) -> int:
        return len(self.rows)

    def _synthetic_sample(self, quality: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        d, h, w = 256, 256, 256
        vol = self.rng.random((d, h, w), dtype=np.float32) * 0.2
        # 一条对角细丝
        zz = np.linspace(40, 200, 80).astype(int)
        yy = np.linspace(40, 200, 80).astype(int)
        xx = np.linspace(40, 200, 80).astype(int)
        mask = np.zeros((d, h, w), dtype=np.uint8)
        for z, y, x in zip(zz, yy, xx):
            mask[z - 1 : z + 2, y - 1 : y + 2, x - 1 : x + 2] = 1
            vol[z - 1 : z + 2, y - 1 : y + 2, x - 1 : x + 2] += 0.8
        hm = np.zeros((1, d, h, w), dtype=np.float32)
        for z, y, x in [(zz[0], yy[0], xx[0]), (zz[40], yy[40], xx[40]), (zz[-1], yy[-1], xx[-1])]:
            z0, y0, x0 = max(0, z - 3), max(0, y - 3), max(0, x - 3)
            z1, y1, x1 = min(d, z + 4), min(h, y + 4), min(w, x + 4)
            zz_, yy_, xx_ = np.mgrid[z0:z1, y0:y1, x0:x1]
            g = np.exp(-(((zz_ - z) ** 2 + (yy_ - y) ** 2 + (xx_ - x) ** 2) / 8.0))
            hm[0, z0:z1, y0:y1, x0:x1] = np.maximum(hm[0, z0:z1, y0:y1, x0:x1], g)
        if quality == "SN":
            vol = np.clip(vol + self.rng.normal(0, 0.05, vol.shape).astype(np.float32), 0, 1)
        return vol.astype(np.float32), mask, hm

    def __getitem__(self, index: int) -> Dict[str, Any]:
        row = self.rows[index]
        quality = row.get("quality", "WS")
        cls_y = quality_to_label(quality)

        vol_path = row.get("vol_path") or ""
        mask_path = row.get("mask_path") or ""
        hm_path = row.get("hm_path") or ""

        try:
            if vol_path and Path(vol_path).exists():
                vol = normalize_percentile(_load_volume(Path(vol_path)))
            else:
                raise FileNotFoundError
            mask = (
                np.load(mask_path).astype(np.uint8)
                if mask_path and Path(mask_path).exists()
                else np.zeros(vol.shape, dtype=np.uint8)
            )
            if hm_path and Path(hm_path).exists():
                hm = np.load(hm_path).astype(np.float32)
                if hm.ndim == 3:
                    hm = hm[None]
            else:
                hm = np.zeros((1, *vol.shape), dtype=np.float32)
        except FileNotFoundError:
            vol, mask, hm = self._synthetic_sample(quality)

        vol, mask, hm = random_crop_3d(vol, mask, hm, self.patch, self.rng)
        if self.augment:
            vol, mask, hm = augment_3d(vol, mask, hm, self.rng)

        sample = {
            "image": vol[None],  # (1,D,H,W)
            "mask": mask.astype(np.float32)[None],
            "heatmap": hm.astype(np.float32),
            "cls": cls_y,
            "id": row.get("id", str(index)),
        }
        if torch is not None:
            sample["image"] = torch.from_numpy(sample["image"])
            sample["mask"] = torch.from_numpy(sample["mask"])
            sample["heatmap"] = torch.from_numpy(sample["heatmap"])
            sample["cls"] = torch.tensor(cls_y, dtype=torch.long)
        return sample
