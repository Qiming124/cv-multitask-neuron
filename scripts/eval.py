#!/usr/bin/env python3
"""评估脚本：加载 checkpoint，在 val/test 上算三任务指标。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, required=True)
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--split", type=str, default="val")
    ap.add_argument("--device", type=str, default=None)
    ap.add_argument("--out", type=str, default="outputs/eval_metrics.json")
    args = ap.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    import torch
    from torch.utils.data import DataLoader
    from models.multitask_net import build_model
    from engine.metrics import compute_batch_metrics, multitask_score
    from data.dataset_cwmbs import CWMBSDataset
    from data.dataset_spinedl import SpineDLDataset

    data_cfg = cfg.get("data", {})
    patch = data_cfg.get("patch", [128, 128, 128])
    if data_cfg.get("dataset") == "spinedl":
        ds = SpineDLDataset(data_cfg.get("root"), args.split, patch=patch, augment=False)
    else:
        ds = CWMBSDataset(data_cfg.get("root", "F:/sam3/datasets/cwmbs"), args.split, patch=patch, augment=False)

    loader = DataLoader(ds, batch_size=int(cfg.get("train", {}).get("batch_size", 2)), shuffle=False)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = build_model(cfg).to(device)
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    model.load_state_dict(ckpt.get("model", ckpt), strict=False)
    model.eval()

    mcfg = cfg.get("metrics", {})
    acc = {"acc": 0.0, "f1": 0.0, "dice": 0.0, "miou": 0.0, "det_f1": 0.0}
    n = 0
    with torch.no_grad():
        for batch in loader:
            batch_t = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
            out = model(batch_t["image"])
            m = compute_batch_metrics(
                out, batch_t,
                seg_thresh=float(mcfg.get("seg_thresh", 0.5)),
                det_radius=float(mcfg.get("det_peak_radius", 3)),
                det_thresh=float(mcfg.get("det_peak_thresh", 0.3)),
                det_nms_kernel=int(mcfg.get("det_nms_kernel", 5)),
            )
            bs = batch["image"].shape[0]
            n += bs
            for k in acc:
                acc[k] += m.get(k, 0.0) * bs
    metrics = {k: v / max(n, 1) for k, v in acc.items()}
    metrics["score"] = multitask_score(metrics, tuple(cfg.get("logging", {}).get("score_weights", [0.2, 0.3, 0.5])))
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
