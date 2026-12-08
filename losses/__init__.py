"""多任务损失。"""

from .cls_loss import ClassificationLoss
from .det_focal import HeatmapFocalLoss
from .seg_dice_bce import DiceBCELoss
from .multitask import MultiTaskLoss

__all__ = [
    "ClassificationLoss",
    "HeatmapFocalLoss",
    "DiceBCELoss",
    "MultiTaskLoss",
]
