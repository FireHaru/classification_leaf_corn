"""Hàm mất mát cho phân đoạn đa lớp (Cross-Entropy, Focal Loss + Soft Dice Loss)."""
from __future__ import annotations

from typing import Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


class SoftDiceLoss(nn.Module):
    """Multi-class Soft Dice Loss tính trên xác suất softmax (chỉ lấy trung bình các lớp có mặt trong batch)."""

    def __init__(
        self,
        smooth: float = 1e-5,
        ignore_background: bool = False,
        ignore_index: int = -100,
        present_only: bool = True,
    ):
        super().__init__()
        self.smooth = smooth
        self.ignore_background = ignore_background
        self.ignore_index = ignore_index
        self.present_only = present_only

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        num_classes = logits.shape[1]
        targets = targets.long()
        valid = targets != self.ignore_index
        if not torch.any(valid):
            return logits.sum() * 0.0

        probs = torch.softmax(logits, dim=1)
        safe_targets = torch.where(valid, targets, torch.zeros_like(targets))
        targets_one_hot = F.one_hot(safe_targets, num_classes=num_classes)
        targets_one_hot = targets_one_hot.permute(0, 3, 1, 2).float()

        valid_mask = valid.unsqueeze(1).float()
        probs = probs * valid_mask
        targets_one_hot = targets_one_hot * valid_mask

        start_c = 1 if self.ignore_background and num_classes > 1 else 0
        probs = probs[:, start_c:]
        targets_one_hot = targets_one_hot[:, start_c:]

        dims = (0, 2, 3)
        intersection = torch.sum(probs * targets_one_hot, dim=dims)
        target_sum = torch.sum(targets_one_hot, dim=dims)
        cardinality = torch.sum(probs, dim=dims) + target_sum
        dice_per_class = (2.0 * intersection + self.smooth) / (cardinality + self.smooth)
        if self.present_only:
            present = target_sum > 0
            if torch.any(present):
                return 1.0 - dice_per_class[present].mean()
        return 1.0 - dice_per_class.mean()


class MultiClassFocalLoss(nn.Module):
    """Multi-class Focal Loss giúp tập trung vào pixel ranh giới và đốm bệnh khó."""

    def __init__(
        self,
        class_weights: Optional[Sequence[float]] = None,
        gamma: float = 2.0,
        ignore_index: int = -100,
        label_smoothing: float = 0.0,
    ):
        super().__init__()
        self.gamma = gamma
        self.ignore_index = ignore_index
        self.label_smoothing = float(label_smoothing)
        if class_weights is not None:
            self.register_buffer("weight", torch.as_tensor(class_weights, dtype=torch.float32))
        else:
            self.weight: Optional[torch.Tensor] = None

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        targets = targets.long()
        ce = F.cross_entropy(
            logits,
            targets,
            weight=self.weight,
            ignore_index=self.ignore_index,
            reduction="none",
            label_smoothing=self.label_smoothing,
        )
        valid = targets != self.ignore_index
        if not torch.any(valid):
            return ce.sum() * 0.0

        ce_valid = ce[valid]
        log_probs = F.log_softmax(logits, dim=1)
        targets_clamped = torch.where(valid, targets, torch.zeros_like(targets))
        log_pt = log_probs.gather(1, targets_clamped.unsqueeze(1)).squeeze(1)[valid]
        pt = log_pt.exp()

        focal = ((1.0 - pt) ** self.gamma) * ce_valid
        return focal.mean()


class SafeCrossEntropyLoss(nn.Module):
    """CrossEntropyLoss an toàn khi toàn bộ batch đều mang nhãn ignore_index."""

    def __init__(
        self,
        class_weights: Optional[Sequence[float]] = None,
        ignore_index: int = -100,
        label_smoothing: float = 0.0,
    ):
        super().__init__()
        self.ignore_index = ignore_index
        self.label_smoothing = float(label_smoothing)
        if class_weights is not None:
            self.register_buffer("weight", torch.as_tensor(class_weights, dtype=torch.float32))
        else:
            self.weight: Optional[torch.Tensor] = None

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        targets = targets.long()
        if not torch.any(targets != self.ignore_index):
            return logits.sum() * 0.0
        return F.cross_entropy(
            logits,
            targets,
            weight=self.weight,
            ignore_index=self.ignore_index,
            label_smoothing=self.label_smoothing,
        )


class CEDiceLoss(nn.Module):
    """Tổ hợp Weighted Cross-Entropy và Soft Dice Loss."""

    def __init__(
        self,
        class_weights: Optional[Sequence[float]] = None,
        ce_weight: float = 0.5,
        dice_weight: float = 0.5,
        ignore_background: bool = False,
        ignore_index: int = -100,
        label_smoothing: float = 0.0,
    ):
        super().__init__()
        self.ce = SafeCrossEntropyLoss(
            class_weights=class_weights,
            ignore_index=ignore_index,
            label_smoothing=label_smoothing,
        )
        self.dice = SoftDiceLoss(smooth=1e-5, ignore_background=ignore_background, ignore_index=ignore_index)
        self.ce_weight = ce_weight
        self.dice_weight = dice_weight

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return self.ce_weight * self.ce(logits, targets) + self.dice_weight * self.dice(logits, targets)


class FocalDiceLoss(nn.Module):
    """Tổ hợp Multi-class Focal Loss và Soft Dice Loss (tập trung lớp lá và vùng bệnh)."""

    def __init__(
        self,
        class_weights: Optional[Sequence[float]] = None,
        gamma: float = 2.0,
        focal_weight: float = 0.5,
        dice_weight: float = 0.5,
        ignore_background: bool = True,
        ignore_index: int = -100,
        label_smoothing: float = 0.0,
    ):
        super().__init__()
        self.focal = MultiClassFocalLoss(
            class_weights=class_weights,
            gamma=gamma,
            ignore_index=ignore_index,
            label_smoothing=label_smoothing,
        )
        self.dice = SoftDiceLoss(smooth=1e-5, ignore_background=ignore_background, ignore_index=ignore_index)
        self.focal_weight = focal_weight
        self.dice_weight = dice_weight

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return self.focal_weight * self.focal(logits, targets) + self.dice_weight * self.dice(logits, targets)


def build_criterion(
    loss_name: str = "ce_dice",
    class_weights: Optional[Sequence[float]] = None,
    ce_weight: float = 0.5,
    dice_weight: float = 0.5,
    gamma: float = 2.0,
    ignore_background: Optional[bool] = None,
    ignore_index: int = -100,
    label_smoothing: float = 0.0,
) -> nn.Module:
    if loss_name == "ce":
        return SafeCrossEntropyLoss(
            class_weights=class_weights,
            ignore_index=ignore_index,
            label_smoothing=label_smoothing,
        )
    if loss_name == "ce_dice":
        return CEDiceLoss(
            class_weights=class_weights,
            ce_weight=ce_weight,
            dice_weight=dice_weight,
            ignore_background=False if ignore_background is None else ignore_background,
            ignore_index=ignore_index,
            label_smoothing=label_smoothing,
        )
    if loss_name == "focal":
        return MultiClassFocalLoss(
            class_weights=class_weights,
            gamma=gamma,
            ignore_index=ignore_index,
            label_smoothing=label_smoothing,
        )
    if loss_name == "focal_dice":
        return FocalDiceLoss(
            class_weights=class_weights,
            gamma=gamma,
            focal_weight=ce_weight,
            dice_weight=dice_weight,
            ignore_background=True if ignore_background is None else ignore_background,
            ignore_index=ignore_index,
            label_smoothing=label_smoothing,
        )
    raise ValueError(f"Unsupported loss_name: {loss_name}")