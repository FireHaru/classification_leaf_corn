"""Train U-Net/ResNet34 using the team's 0/1/2 segmentation masks."""
import argparse
import json
from pathlib import Path
import random

import numpy as np
import torch
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau

from data import make_loader, resolve_data_root
from models import build_model


def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def dice_loss(logits, target, eps=1e-6):
    probs = logits.softmax(dim=1)
    truth = nn.functional.one_hot(target, num_classes=logits.shape[1]).permute(0, 3, 1, 2).float()
    dims = (0, 2, 3)
    intersection = (probs * truth).sum(dims)
    denominator = probs.sum(dims) + truth.sum(dims)
    dice = (2 * intersection + eps) / (denominator + eps)
    return 1 - dice[1:].mean()


def segmentation_loss(logits, target, ce_weight=1.0, dice_weight=1.0):
    ce = nn.functional.cross_entropy(logits, target)
    dl = dice_loss(logits, target)
    return ce_weight * ce + dice_weight * dl, ce.detach(), dl.detach()


def batch_metrics(logits, target):
    pred = logits.argmax(dim=1)
    cm = torch.bincount((target.reshape(-1) * 3 + pred.reshape(-1)), minlength=9).reshape(3, 3).to(torch.float64)
    tp = cm.diag(); fp = cm.sum(0) - tp; fn = cm.sum(1) - tp
    dice = 2 * tp / (2 * tp + fp + fn).clamp_min(1)
    iou = tp / (tp + fp + fn).clamp_min(1)
    precision = tp / (tp + fp).clamp_min(1)
    recall = tp / (tp + fn).clamp_min(1)
    return cm, dice, iou, precision, recall


def run_epoch(model, loader, device, optimizer=None, scaler=None):
    training = optimizer is not None
    model.train(training)
    totals = {"loss": 0.0, "ce_loss": 0.0, "dice_loss": 0.0}
    cm_total = torch.zeros((3, 3), dtype=torch.float64)
    seen = 0
    context = torch.enable_grad if training else torch.inference_mode
    with context():
        for images, masks in loader:
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                logits = model(images)
                loss, ce, dl = segmentation_loss(logits, masks)
            if training:
                if scaler is not None and scaler.is_enabled():
                    scaler.scale(loss).backward(); scaler.step(optimizer); scaler.update()
                else:
                    loss.backward(); optimizer.step()
            n = images.shape[0]
            totals["loss"] += loss.item() * n
            totals["ce_loss"] += ce.item() * n
            totals["dice_loss"] += dl.item() * n
            cm, *_ = batch_metrics(logits.detach(), masks)
            cm_total += cm.cpu(); seen += n
    scores = metrics_from_confusion(cm_total)
    return {key: value / max(seen, 1) for key, value in totals.items()} | scores


def metrics_from_confusion(cm):
    tp = cm.diag(); fp = cm.sum(0) - tp; fn = cm.sum(1) - tp
    dice = 2 * tp / (2 * tp + fp + fn).clamp_min(1)
    iou = tp / (tp + fp + fn).clamp_min(1)
    precision = tp / (tp + fp).clamp_min(1)
    recall = tp / (tp + fn).clamp_min(1)
    return {
        "pixel_accuracy": float(tp.sum() / cm.sum().clamp_min(1)),
        "dice_by_class": dice.tolist(), "iou_by_class": iou.tolist(),
        "precision_by_class": precision.tolist(), "recall_by_class": recall.tolist(),
        "disease_dice": float(dice[2]), "disease_iou": float(iou[2]),
        "disease_precision": float(precision[2]), "disease_recall": float(recall[2]),
        "confusion_matrix": cm.to(torch.int64).tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "artifacts")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--pretrained", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--allow-pending-review", action="store_true",
                        help="Allow training on pending masks for a clearly labeled pilot run")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1: parser.error("epochs and batch size must be positive")
    root = resolve_data_root(args.data_root)
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    require_reviewed = not args.allow_pending_review
    train_loader = make_loader(root, "train", args.batch_size, args.seed, augment=True, require_reviewed=require_reviewed)
    val_loader = make_loader(root, "validation", args.batch_size, args.seed, require_reviewed=require_reviewed)
    model = build_model(pretrained=args.pretrained).to(device)
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=5)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    best_score = -1.0; history = []
    print(f"Device={device}; GPU={torch.cuda.get_device_name(0) if device.type == 'cuda' else 'none'}; "
          f"train={len(train_loader.dataset)}; validation={len(val_loader.dataset)}")
    for epoch in range(1, args.epochs + 1):
        train_stats = run_epoch(model, train_loader, device, optimizer, scaler)
        val_stats = run_epoch(model, val_loader, device)
        score = val_stats["disease_dice"]
        scheduler.step(score)
        row = {"epoch": epoch, "train": train_stats, "validation": val_stats,
               "learning_rate": optimizer.param_groups[0]["lr"]}
        history.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
        (args.output_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        if score > best_score:
            best_score = score
            torch.save({"model_name": "unet_resnet34", "state_dict": model.state_dict(),
                        "class_names": ["background", "target_leaf", "diseased_region"],
                        "input_size": 256, "epoch": epoch, "validation_disease_dice": score,
                        "pretrained_encoder": args.pretrained, "seed": args.seed,
                        "data_root_name": root.name,
                        "review_status_note": "Check manifest review_status before reporting results.",
                        "config": {"epochs": args.epochs, "batch_size": args.batch_size,
                                   "lr": args.lr, "require_reviewed": require_reviewed}},
                       args.output_dir / "best.pt")
    print(f"Best validation disease Dice={best_score:.4f}; checkpoint={args.output_dir / 'best.pt'}")


if __name__ == "__main__":
    main()
