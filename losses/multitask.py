"""总损失：λ_cls L_cls + λ_det L_det + λ_seg L_seg；可选 uncertainty / 一致性。"""

from __future__ import annotations

from typing import Dict, Optional, Sequence

import torch
import torch.nn as nn

from .cls_loss import ClassificationLoss
from .det_focal import HeatmapFocalLoss
from .seg_dice_bce import DiceBCELoss


class MultiTaskLoss(nn.Module):
    def __init__(
        self,
        lambdas: Sequence[float] = (0.4, 0.8, 1.0),
        *,
        use_uncertainty: bool = False,
        consistency_lambda: float = 0.0,
        det_alpha: float = 2.0,
        det_beta: float = 4.0,
        dice_eps: float = 1.0,
    ) -> None:
        super().__init__()
        self.cls_loss = ClassificationLoss()
        self.det_loss = HeatmapFocalLoss(alpha=det_alpha, beta=det_beta)
        self.seg_loss = DiceBCELoss(eps=dice_eps)
        self.register_buffer(
            "lambdas", torch.tensor(list(lambdas), dtype=torch.float32), persistent=False
        )
        self.use_uncertainty = use_uncertainty
        self.consistency_lambda = consistency_lambda
        if use_uncertainty:
            # Kendall: log σ_t
            self.log_vars = nn.Parameter(torch.zeros(3))

    def set_lambdas(self, lambdas: Sequence[float]) -> None:
        self.lambdas = torch.tensor(list(lambdas), dtype=torch.float32, device=self.lambdas.device)

    def forward(
        self,
        outputs: Dict[str, torch.Tensor],
        batch: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        l_cls = self.cls_loss(outputs["cls"], batch["cls"])
        l_det = self.det_loss(outputs["det"], batch["heatmap"])
        l_seg = self.seg_loss(outputs["seg"], batch["mask"])

        if self.use_uncertainty:
            # Σ 1/(2σ²) L + log σ
            precisions = torch.exp(-self.log_vars)
            total = (
                precisions[0] * l_cls + self.log_vars[0]
                + precisions[1] * l_det + self.log_vars[1]
                + precisions[2] * l_seg + self.log_vars[2]
            )
            lam = precisions.detach()
        else:
            lam = self.lambdas.to(l_cls.device)
            total = lam[0] * l_cls + lam[1] * l_det + lam[2] * l_seg

        if self.consistency_lambda > 0:
            # det 峰值处若 seg 概率 < 0.5 则惩罚
            with torch.no_grad():
                det_prob = torch.sigmoid(outputs["det"])
                # 简化：对高响应位置
                peak = det_prob > 0.5
            seg_prob = torch.sigmoid(outputs["seg"])
            if seg_prob.shape[2:] != det_prob.shape[2:]:
                import torch.nn.functional as F

                seg_prob = F.interpolate(
                    seg_prob, size=det_prob.shape[2:],
                    mode="trilinear" if det_prob.ndim == 5 else "bilinear",
                    align_corners=False,
                )
            if peak.any():
                cons = (det_prob * peak.float() * (seg_prob < 0.5).float()).mean()
                total = total + self.consistency_lambda * cons
            else:
                cons = l_cls.new_zeros(())
        else:
            cons = l_cls.new_zeros(())

        return {
            "loss": total,
            "loss_cls": l_cls.detach(),
            "loss_det": l_det.detach(),
            "loss_seg": l_seg.detach(),
            "loss_cons": cons.detach() if torch.is_tensor(cons) else cons,
            "lambda_cls": lam[0].detach() if torch.is_tensor(lam) else lam[0],
            "lambda_det": lam[1].detach() if torch.is_tensor(lam) else lam[1],
            "lambda_seg": lam[2].detach() if torch.is_tensor(lam) else lam[2],
        }
