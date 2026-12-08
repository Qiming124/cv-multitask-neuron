"""划分与 manifest 工具。"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


MANIFEST_FIELDS = [
    "id",
    "split",
    "quality",
    "vol_path",
    "mask_path",
    "hm_path",
    "swc_path",
]


def load_manifest(path: str | Path) -> List[Dict[str, str]]:
    path = Path(path)
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        return list(reader)


def save_manifest(rows: Sequence[Dict[str, str]], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in MANIFEST_FIELDS})


def _read_id_list(path: Optional[Path]) -> Optional[List[str]]:
    if path is None or not path.exists():
        return None
    ids = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            ids.append(line.split()[0])
    return ids


def make_cwmbs_splits(
    volume_ids: Sequence[str],
    quality_map: Dict[str, str],
    *,
    train_ids: Optional[Sequence[str]] = None,
    test_ids: Optional[Sequence[str]] = None,
    splits_dir: Optional[str | Path] = None,
    val_ratio: float = 0.13,
    seed: int = 42,
) -> Dict[str, str]:
    """生成 id → split 映射。

    优先使用官方 `splits/train.txt` / `test.txt`；否则按 quality 分层随机。
    再从 train 内划 `val_ratio` 作 val（按块 ID，勿泄漏）。
    """
    rng = np.random.default_rng(seed)
    split_map: Dict[str, str] = {}

    if splits_dir is not None:
        sd = Path(splits_dir)
        train_ids = train_ids or _read_id_list(sd / "train.txt")
        test_ids = test_ids or _read_id_list(sd / "test.txt")

    all_ids = list(volume_ids)
    if train_ids is not None and test_ids is not None:
        train_set = set(train_ids)
        test_set = set(test_ids)
        for vid in all_ids:
            if vid in test_set:
                split_map[vid] = "test"
            elif vid in train_set:
                split_map[vid] = "train"
            else:
                split_map[vid] = "train"
    else:
        # 无官方划分：按 WS/SN 分层 70/15/15
        by_q: Dict[str, List[str]] = {"WS": [], "SN": []}
        for vid in all_ids:
            q = quality_map.get(vid, "WS")
            by_q.setdefault(q, []).append(vid)
        for q, ids in by_q.items():
            ids = list(ids)
            rng.shuffle(ids)
            n = len(ids)
            n_test = max(1, int(round(n * 0.15))) if n >= 5 else max(0, n // 5)
            n_val = max(1, int(round(n * 0.15))) if n >= 5 else max(0, n // 5)
            for vid in ids[:n_test]:
                split_map[vid] = "test"
            for vid in ids[n_test : n_test + n_val]:
                split_map[vid] = "val"
            for vid in ids[n_test + n_val :]:
                split_map[vid] = "train"
        return split_map

    # 从 train 内划 val（分层）
    train_by_q: Dict[str, List[str]] = {}
    for vid, sp in split_map.items():
        if sp != "train":
            continue
        q = quality_map.get(vid, "WS")
        train_by_q.setdefault(q, []).append(vid)
    for q, ids in train_by_q.items():
        ids = list(ids)
        rng.shuffle(ids)
        n_val = max(1, int(round(len(ids) * val_ratio))) if len(ids) >= 4 else 0
        for vid in ids[:n_val]:
            split_map[vid] = "val"
    return split_map


def filter_manifest(
    rows: Sequence[Dict[str, str]], split: str
) -> List[Dict[str, str]]:
    return [r for r in rows if r.get("split") == split]


def quality_to_label(quality: str) -> int:
    """WS → 0, SN → 1。"""
    q = quality.strip().upper()
    if q in ("SN", "1"):
        return 1
    return 0
