#!/usr/bin/env python3
"""多任务训练入口（S0–S3）。

示例：
  python scripts/train.py --config configs/cwmbs_h100_baseline.yaml --stage s0
  python scripts/train.py --config configs/spinedl_2d.yaml --stage s2

默认不在云端开 GPU 训练；无真实数据时 Dataset 会回落合成样例做形状冒烟。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def load_cfg(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_loaders(cfg: dict, stage: str):
    from torch.utils.data import DataLoader

    data_cfg = cfg.get("data", {})
    train_cfg = cfg.get("train", {})
    ds_name = data_cfg.get("dataset", "cwmbs")
    patch = data_cfg.get("patch", [128, 128, 128])
    nw = int(data_cfg.get("num_workers", 0))
    bs = int(train_cfg.get("batch_size", 2))
    # S0：极小 batch、合成即可
    if stage == "s0":
        bs = min(bs, 1)
        nw = 0

    if ds_name == "spinedl":
        from data.dataset_spinedl import SpineDLDataset

        root = data_cfg.get("root", "./datasets/spinedl/Neuron identification")
        train_ds = SpineDLDataset(root, "train", patch=patch, augment=True)
        val_ds = SpineDLDataset(root, "val", patch=patch, augment=False)
    else:
        from data.dataset_cwmbs import CWMBSDataset

        root = data_cfg.get("root", "F:/sam3/datasets/cwmbs")
        n = 2 if stage == "s0" else 8
        train_ds = CWMBSDataset(
            root, "train", patch=patch, augment=stage != "s0", synthetic_n=n
        )
        val_ds = CWMBSDataset(
            root, "val", patch=patch, augment=False, synthetic_n=max(2, n // 2)
        )

    train_loader = DataLoader(
        train_ds,
        batch_size=bs,
        shuffle=True,
        num_workers=nw,
        pin_memory=bool(data_cfg.get("pin_memory", False)),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=bs,
        shuffle=False,
        num_workers=nw,
        pin_memory=bool(data_cfg.get("pin_memory", False)),
    )
    return train_loader, val_loader


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, required=True)
    ap.add_argument("--stage", type=str, default=None, help="覆盖 config.train.stage")
    ap.add_argument("--device", type=str, default=None)
    ap.add_argument("--epochs", type=int, default=None, help="覆盖当前阶段 epochs")
    ap.add_argument("--dry-run", action="store_true", help="只构建模型与一个 batch，不训练")
    args = ap.parse_args()

    cfg = load_cfg(Path(args.config))
    if args.stage:
        cfg.setdefault("train", {})["stage"] = args.stage
    stage = cfg["train"]["stage"]
    if args.epochs is not None:
        cfg["train"].setdefault("stages", {}).setdefault(stage, {})["epochs"] = args.epochs

    import torch
    from models.multitask_net import build_model
    from engine.trainer import Trainer

    model = build_model(cfg)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"模型参数量: {n_params/1e6:.2f} M  stage={stage}")

    train_loader, val_loader = build_loaders(cfg, stage)
    batch = next(iter(train_loader))
    print(
        f"batch image={tuple(batch['image'].shape)} "
        f"mask={tuple(batch['mask'].shape)} "
        f"hm={tuple(batch['heatmap'].shape)} cls={batch['cls'].shape}"
    )

    if args.dry_run:
        device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
        model = model.to(device)
        with torch.no_grad():
            out = model(batch["image"].to(device))
        print({k: tuple(v.shape) for k, v in out.items()})
        print("dry-run OK — 未启动训练")
        return

    device = torch.device(args.device) if args.device else None
    trainer = Trainer(model, cfg, device=device)
    result = trainer.fit(train_loader, val_loader)
    print("完成:", {k: result[k] for k in ("best_dice", "best_score")})


if __name__ == "__main__":
    main()
