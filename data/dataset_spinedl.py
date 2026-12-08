"""SpineDL 2D Dataset 桩（Neuron identification）。

期望布局：
  root/
    train/{raw,label}/
    validation/{raw,label}/
    test/{raw,label}/...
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


def _list_images(folder: Path) -> List[Path]:
    if not folder.exists():
        return []
    exts = {".tif", ".tiff", ".png", ".jpg", ".jpeg"}
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in exts)


def _read_image(path: Path) -> np.ndarray:
    import tifffile
    from PIL import Image

    if path.suffix.lower() in {".tif", ".tiff"}:
        arr = tifffile.imread(str(path))
    else:
        arr = np.asarray(Image.open(path))
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 3 and arr.shape[-1] in (3, 4):
        arr = arr[..., 0]
    if arr.ndim > 2:
        arr = arr.squeeze()
    return arr


def _normalize(img: np.ndarray) -> np.ndarray:
    lo, hi = np.percentile(img, [0.5, 99.5])
    if hi <= lo:
        return np.zeros_like(img, dtype=np.float32)
    return np.clip((img - lo) / (hi - lo), 0, 1).astype(np.float32)


def _centers_from_mask(mask: np.ndarray) -> np.ndarray:
    """实例/语义 mask → 粗糙中心点列表（连通域质心）。"""
    from scipy import ndimage as ndi

    labeled, n = ndi.label(mask > 0)
    centers = []
    for i in range(1, n + 1):
        ys, xs = np.where(labeled == i)
        if len(ys) == 0:
            continue
        centers.append((float(ys.mean()), float(xs.mean())))
    return np.asarray(centers, dtype=np.float32) if centers else np.zeros((0, 2), dtype=np.float32)


def _heatmap_2d(
    shape: Tuple[int, int],
    centers: np.ndarray,
    sigma: float = 3.0,
) -> np.ndarray:
    h, w = shape
    hm = np.zeros((1, h, w), dtype=np.float32)
    r = int(3 * sigma + 1)
    for cy, cx in centers:
        y0, y1 = max(0, int(cy) - r), min(h, int(cy) + r + 1)
        x0, x1 = max(0, int(cx) - r), min(w, int(cx) + r + 1)
        yy, xx = np.mgrid[y0:y1, x0:x1]
        g = np.exp(-(((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * sigma * sigma)))
        hm[0, y0:y1, x0:x1] = np.maximum(hm[0, y0:y1, x0:x1], g)
    return hm


def _random_crop_2d(
    img: np.ndarray,
    mask: np.ndarray,
    hm: np.ndarray,
    patch: Sequence[int],
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    h, w = img.shape
    ph, pw = patch
    if h < ph or w < pw:
        pad = ((0, max(0, ph - h)), (0, max(0, pw - w)))
        img = np.pad(img, pad)
        mask = np.pad(mask, pad)
        hm = np.pad(hm, ((0, 0),) + pad)
        h, w = img.shape
    y0 = int(rng.integers(0, h - ph + 1))
    x0 = int(rng.integers(0, w - pw + 1))
    return (
        img[y0 : y0 + ph, x0 : x0 + pw],
        mask[y0 : y0 + ph, x0 : x0 + pw],
        hm[:, y0 : y0 + ph, x0 : x0 + pw],
    )


class SpineDLDataset(Dataset):
    """2D SpineDL 多任务 Dataset 桩。"""

    SPLIT_DIRS = {
        "train": "train",
        "val": "validation",
        "validation": "validation",
        "test": "test",
    }

    def __init__(
        self,
        root: str | Path,
        split: str = "train",
        *,
        patch: Sequence[int] = (512, 512),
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

        split_name = self.SPLIT_DIRS.get(split, split)
        raw_dir = self.root / split_name / "raw"
        label_dir = self.root / split_name / "label"
        self.pairs: List[Tuple[Path, Optional[Path]]] = []

        raws = _list_images(raw_dir)
        for rp in raws:
            # 标签同名或 Manual_annotation_* 下同名
            lp = label_dir / rp.name
            if not lp.exists():
                candidates = list(label_dir.rglob(rp.name)) if label_dir.exists() else []
                lp = candidates[0] if candidates else None
            self.pairs.append((rp, lp))

        if not self.pairs and synthetic_if_missing:
            self.pairs = [(Path(f"__synth_{i}__"), None) for i in range(synthetic_n)]

    def __len__(self) -> int:
        return len(self.pairs)

    def _synthetic(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
        h = w = max(self.patch)
        img = self.rng.random((h, w), dtype=np.float32) * 0.15
        mask = np.zeros((h, w), dtype=np.uint8)
        for _ in range(5):
            cy, cx = self.rng.integers(40, h - 40), self.rng.integers(40, w - 40)
            yy, xx = np.ogrid[:h, :w]
            blob = (yy - cy) ** 2 + (xx - cx) ** 2 <= 12**2
            mask[blob] = 1
            img[blob] += 0.7
        centers = _centers_from_mask(mask)
        hm = _heatmap_2d(mask.shape, centers)
        cls = int(self.rng.integers(0, 2))
        return np.clip(img, 0, 1), mask, hm, cls

    def __getitem__(self, index: int) -> Dict[str, Any]:
        raw_path, label_path = self.pairs[index]
        if str(raw_path).startswith("__synth_"):
            img, mask, hm, cls_y = self._synthetic()
            sid = raw_path.name
        else:
            img = _normalize(_read_image(raw_path))
            if label_path is not None and label_path.exists():
                lab = _read_image(label_path)
                mask = (lab > 0).astype(np.uint8)
            else:
                mask = np.zeros_like(img, dtype=np.uint8)
            centers = _centers_from_mask(mask)
            hm = _heatmap_2d(mask.shape, centers)
            # 占位 cls：文件名含 UCF→1，ATF→0（可按元数据替换）
            name = raw_path.name.upper()
            cls_y = 1 if "UCF" in name else 0
            sid = raw_path.stem

        img, mask, hm = _random_crop_2d(img, mask, hm, self.patch, self.rng)
        if self.augment:
            if self.rng.random() < 0.5:
                img, mask, hm = np.flip(img, 1), np.flip(mask, 1), np.flip(hm, 2)
            if self.rng.random() < 0.5:
                img, mask, hm = np.flip(img, 0), np.flip(mask, 0), np.flip(hm, 1)
            k = int(self.rng.integers(0, 4))
            if k:
                img = np.rot90(img, k)
                mask = np.rot90(mask, k)
                hm = np.rot90(hm, k, axes=(1, 2))
            img = np.clip(img * float(self.rng.uniform(0.8, 1.2)), 0, 1)

        sample = {
            "image": np.ascontiguousarray(img[None], dtype=np.float32),
            "mask": np.ascontiguousarray(mask.astype(np.float32)[None]),
            "heatmap": np.ascontiguousarray(hm, dtype=np.float32),
            "cls": cls_y,
            "id": sid,
        }
        if torch is not None:
            sample["image"] = torch.from_numpy(sample["image"])
            sample["mask"] = torch.from_numpy(sample["mask"])
            sample["heatmap"] = torch.from_numpy(sample["heatmap"])
            sample["cls"] = torch.tensor(cls_y, dtype=torch.long)
        return sample
