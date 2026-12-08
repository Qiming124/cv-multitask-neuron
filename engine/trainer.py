"""训练器：阶段 S0–S3、AMP、梯度累积、checkpoint。

注意：本仓库脚手架默认不做 GPU 训练；调用方在有数据与算力时再开训。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from losses.multitask import MultiTaskLoss
from .metrics import compute_batch_metrics, multitask_score


def _amp_dtype(name: str):
    name = (name or "").lower()
    if name in ("bf16", "bfloat16"):
        return torch.bfloat16
    if name in ("fp16", "float16", "16"):
        return torch.float16
    return None


class Trainer:
    def __init__(
        self,
        model: nn.Module,
        cfg: Dict[str, Any],
        device: Optional[torch.device] = None,
    ) -> None:
        self.cfg = cfg
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device)
        train_cfg = cfg.get("train", {})
        loss_cfg = cfg.get("loss", {})
        stage_name = train_cfg.get("stage", "s1")
        stage = train_cfg.get("stages", {}).get(stage_name, {})
        lambdas = stage.get("lambdas", train_cfg.get("lambdas", [0.4, 0.8, 1.0]))
        self.criterion = MultiTaskLoss(
            lambdas=lambdas,
            use_uncertainty=bool(stage.get("use_uncertainty", False)),
            consistency_lambda=float(loss_cfg.get("consistency_lambda", 0.0)),
            det_alpha=float(loss_cfg.get("det", {}).get("alpha", 2.0)),
            det_beta=float(loss_cfg.get("det", {}).get("beta", 4.0)),
            dice_eps=float(loss_cfg.get("seg", {}).get("dice_eps", 1.0)),
        ).to(self.device)

        self._apply_freeze(stage)
        self.optimizer = self._build_optimizer(stage, train_cfg)
        self.scaler = None
        self.amp_dtype = _amp_dtype(train_cfg.get("amp", ""))
        if self.amp_dtype == torch.float16 and self.device.type == "cuda":
            self.scaler = torch.cuda.amp.GradScaler()

        self.accum = int(train_cfg.get("accum", 1))
        self.max_grad_norm = float(train_cfg.get("max_grad_norm", 1.0))
        log_cfg = cfg.get("logging", {})
        self.ckpt_dir = Path(log_cfg.get("ckpt_dir", "outputs"))
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.score_weights = tuple(log_cfg.get("score_weights", [0.2, 0.3, 0.5]))
        self.metric_cfg = cfg.get("metrics", {})
        self.history: list = []

    def _apply_freeze(self, stage: Dict[str, Any]) -> None:
        if stage.get("freeze_cls", False):
            for p in self.model.cls_head.parameters():
                p.requires_grad = False
        if stage.get("freeze_det", False):
            for p in self.model.det_head.parameters():
                p.requires_grad = False

    def _build_optimizer(self, stage: Dict[str, Any], train_cfg: Dict[str, Any]):
        lr_enc = float(stage.get("lr_encoder", train_cfg.get("lr_encoder", 3e-4)))
        lr_heads = float(stage.get("lr_heads", train_cfg.get("lr_heads", 3e-4)))
        wd = float(train_cfg.get("weight_decay", 1e-4))
        enc_params, head_params = [], []
        for name, p in self.model.named_parameters():
            if not p.requires_grad:
                continue
            if any(k in name for k in ("cls_head", "det_head", "seg_head")):
                head_params.append(p)
            else:
                enc_params.append(p)
        groups = [
            {"params": enc_params, "lr": lr_enc},
            {"params": head_params, "lr": lr_heads},
        ]
        if hasattr(self.criterion, "log_vars"):
            groups.append({"params": [self.criterion.log_vars], "lr": lr_heads, "weight_decay": 0.0})
        return torch.optim.AdamW(groups, weight_decay=wd, betas=tuple(train_cfg.get("betas", [0.9, 0.999])))

    def load_checkpoint(self, path: str | Path, strict: bool = False) -> None:
        path = Path(path)
        if not path.exists():
            print(f"[Trainer] checkpoint 不存在，跳过: {path}")
            return
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        state = ckpt.get("model", ckpt)
        self.model.load_state_dict(state, strict=strict)
        print(f"[Trainer] 已加载: {path}")

    def save_checkpoint(self, name: str, metrics: Optional[Dict[str, float]] = None) -> Path:
        path = self.ckpt_dir / name
        payload = {
            "model": self.model.state_dict(),
            "metrics": metrics or {},
            "cfg_experiment": self.cfg.get("experiment"),
        }
        torch.save(payload, path)
        return path

    def _forward_loss(self, batch: Dict[str, Any]):
        batch_t = {
            k: (v.to(self.device) if torch.is_tensor(v) else v)
            for k, v in batch.items()
        }
        x = batch_t["image"]
        if self.amp_dtype is not None and self.device.type == "cuda":
            with torch.autocast(device_type="cuda", dtype=self.amp_dtype):
                outputs = self.model(x)
                losses = self.criterion(outputs, batch_t)
        else:
            outputs = self.model(x)
            losses = self.criterion(outputs, batch_t)
        return outputs, losses, batch_t

    def train_one_epoch(self, loader: DataLoader) -> Dict[str, float]:
        self.model.train()
        # 解冻状态已在 init 处理；frozen heads 的 grad 为 False
        totals = {"loss": 0.0, "loss_cls": 0.0, "loss_det": 0.0, "loss_seg": 0.0}
        n = 0
        self.optimizer.zero_grad(set_to_none=True)
        pbar = tqdm(loader, desc="train", leave=False)
        for step, batch in enumerate(pbar, start=1):
            outputs, losses, _ = self._forward_loss(batch)
            loss = losses["loss"] / self.accum
            if self.scaler is not None:
                self.scaler.scale(loss).backward()
            else:
                loss.backward()
            if step % self.accum == 0:
                if self.scaler is not None:
                    self.scaler.unscale_(self.optimizer)
                nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                if self.scaler is not None:
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    self.optimizer.step()
                self.optimizer.zero_grad(set_to_none=True)
            bs = batch["image"].shape[0]
            n += bs
            for k in totals:
                totals[k] += float(losses[k].item()) * bs
            pbar.set_postfix(loss=float(losses["loss"]))
        return {k: v / max(n, 1) for k, v in totals.items()}

    @torch.no_grad()
    def validate(self, loader: DataLoader) -> Dict[str, float]:
        self.model.eval()
        totals = {"loss": 0.0, "loss_cls": 0.0, "loss_det": 0.0, "loss_seg": 0.0}
        metrics_acc = {"acc": 0.0, "f1": 0.0, "dice": 0.0, "miou": 0.0, "det_f1": 0.0}
        n = 0
        for batch in tqdm(loader, desc="val", leave=False):
            outputs, losses, batch_t = self._forward_loss(batch)
            bs = batch["image"].shape[0]
            n += bs
            for k in totals:
                totals[k] += float(losses[k].item()) * bs
            m = compute_batch_metrics(
                outputs,
                batch_t,
                seg_thresh=float(self.metric_cfg.get("seg_thresh", 0.5)),
                det_radius=float(self.metric_cfg.get("det_peak_radius", 3)),
                det_thresh=float(self.metric_cfg.get("det_peak_thresh", 0.3)),
                det_nms_kernel=int(self.metric_cfg.get("det_nms_kernel", 5)),
            )
            for k in metrics_acc:
                metrics_acc[k] += m.get(k, 0.0) * bs
        out = {k: v / max(n, 1) for k, v in totals.items()}
        out.update({k: v / max(n, 1) for k, v in metrics_acc.items()})
        out["score"] = multitask_score(out, self.score_weights)
        return out

    def fit(self, train_loader: DataLoader, val_loader: Optional[DataLoader] = None) -> Dict[str, Any]:
        train_cfg = self.cfg.get("train", {})
        stage_name = train_cfg.get("stage", "s1")
        stage = train_cfg.get("stages", {}).get(stage_name, {})
        epochs = int(stage.get("epochs", train_cfg.get("epochs", 1)))
        if stage.get("load_from"):
            self.load_checkpoint(stage["load_from"], strict=False)

        best_dice = -1.0
        best_score = -1.0
        patience = int(train_cfg.get("early_stop_patience", 25))
        bad = 0
        for epoch in range(1, epochs + 1):
            tr = self.train_one_epoch(train_loader)
            row = {"epoch": epoch, "train": tr}
            if val_loader is not None:
                va = self.validate(val_loader)
                row["val"] = va
                if va["dice"] > best_dice:
                    best_dice = va["dice"]
                    self.save_checkpoint("best_dice.pt", va)
                    if stage_name == "s1":
                        self.save_checkpoint("ckpt_seg_best.pt", va)
                    bad = 0
                else:
                    bad += 1
                if va["score"] > best_score:
                    best_score = va["score"]
                    self.save_checkpoint("best_score.pt", va)
                print(
                    f"[{stage_name}] epoch {epoch}/{epochs}  "
                    f"loss={tr['loss']:.4f}  val_dice={va['dice']:.4f}  "
                    f"acc={va['acc']:.3f}  det_f1={va['det_f1']:.3f}"
                )
                if bad >= patience:
                    print(f"[Trainer] early stop @ epoch {epoch}")
                    break
            else:
                print(f"[{stage_name}] epoch {epoch}/{epochs}  loss={tr['loss']:.4f}")
            self.history.append(row)
            self.save_checkpoint(f"ckpt_{stage_name}_last.pt", row.get("val"))

        hist_path = self.ckpt_dir / f"history_{stage_name}.json"
        hist_path.write_text(json.dumps(self.history, indent=2), encoding="utf-8")
        return {"best_dice": best_dice, "best_score": best_score, "history": self.history}
