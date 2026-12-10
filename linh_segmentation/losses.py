"""Hàm mất mát cho phân đoạn đa lớp (Cross-Entropy, Focal Loss + Soft Dice Loss)."""
from __future__ import annotations

from typing import Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


class SoftDiceLoss(nn.Module):
    """Multi-class Soft Dice Loss tính trên xác suất softmax.

    Khi `present_only=True`, tính trên các lớp có mặt trong Ground Truth HOẶC bị mô hình
    dự đoán sai đáng kể (`pred_sum > fp_threshold`) để vẫn phạt lỗi tô nhầm lớp vắng mặt.
    """

    def __init__(
        self,
        smooth: float = 1e-5,
        ignore_background: bool = False,
        ignore_index: int = -100,
        present_only: bool = True,
        fp_threshold: float = 1.0,
    ):
        super().__init__()
        self.smooth = smooth
        self.ignore_background = ignore_background
        self.ignore_index = ignore_index
        self.present_only = present_only
        self.fp_threshold = float(fp_threshold)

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
        pred_sum = torch.sum(probs, dim=dims)
        target_sum = torch.sum(targets_one_hot, dim=dims)
        cardinality = pred_sum + target_sum
        dice_per_class = (2.0 * intersection + self.smooth) / (cardinality + self.smooth)

        if self.present_only:
            present = (target_sum > 0) | (pred_sum > self.fp_threshold)
            if torch.any(present):
                return 1.0 - dice_per_class[present].mean()
        return 1.0 - dice_per_class.mean()


class MultiClassFocalLoss(nn.Module):
    """Multi-class Focal Loss tính log_softmax một lần và chuẩn hóa đúng theo tổng trọng số lớp."""

    def __init__(
        self,
        class_weights: Optional[Sequence[float]] = None,
        gamma: float = 2.0,
        ignore_index: int = -100,
        label_smoothing: float = 0.0,
    ):
        super().__init__()
        if not (0.0 <= float(label_smoothing) < 1.0):
            raise ValueError(f"label_smoothing phải thuộc [0, 1), nhận {label_smoothing}")
        self.gamma = float(gamma)
        self.ignore_index = ignore_index
        self.label_smoothing = float(label_smoothing)
        if class_weights is not None:
            self.register_buffer("weight", torch.as_tensor(class_weights, dtype=torch.float32))
        else:
            self.weight: Optional[torch.Tensor] = None

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        targets = targets.long()
        valid = targets != self.ignore_index
        if not torch.any(valid):
            return logits.sum() * 0.0

        log_probs = F.log_softmax(logits, dim=1)
        safe_targets = torch.where(valid, targets, torch.zeros_like(targets))
        log_pt = log_probs.gather(1, safe_targets.unsqueeze(1)).squeeze(1)[valid]
        pt = log_pt.exp()

        nll = -log_pt
        if self.label_smoothing > 0.0:
            smooth_loss = -log_probs.mean(dim=1)[valid]
            ce_unweighted = (1.0 - self.label_smoothing) * nll + self.label_smoothing * smooth_loss
        else:
            ce_unweighted = nll

        focal_unweighted = ((1.0 - pt) ** self.gamma) * ce_unweighted

        if self.weight is not None:
            w = self.weight.to(device=logits.device, dtype=logits.dtype)
            w_valid = w[targets[valid]]
            return (focal_unweighted * w_valid).sum() / w_valid.sum().clamp_min(1e-6)
        return focal_unweighted.mean()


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
    """Tổ hợp Multi-class Focal Loss và Soft Dice Loss (tối ưu cả biên nền, lá khỏe và vùng bệnh)."""

    def __init__(
        self,
        class_weights: Optional[Sequence[float]] = None,
        gamma: float = 2.0,
        focal_weight: float = 0.5,
        dice_weight: float = 0.5,
        ignore_background: bool = False,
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
            ignore_background=False if ignore_background is None else ignore_background,
            ignore_index=ignore_index,
            label_smoothing=label_smoothing,
        )
    raise ValueError(f"Unsupported loss_name: {loss_name}")
