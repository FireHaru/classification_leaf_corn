"""Train the CNN baseline or pretrained EfficientNet-B0."""
import argparse
import json
import random
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau

HERE = Path(__file__).resolve().parent
DATA_ROOT = HERE.parent / "Ban_Giao_Du_Lieu_Cuong_2026_11_21" / "Ban_Giao_Du_Lieu_Cuong_2026_11_21"
sys.path.insert(0, str(DATA_ROOT / "code"))
from datasets import CLASSES, make_loader  # noqa: E402
from models import build_model  # noqa: E402


def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def run_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0; correct = 0; count = 0
    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            if training: optimizer.zero_grad(set_to_none=True)
            logits = model(images); loss = criterion(logits, labels)
            if training:
                loss.backward(); optimizer.step()
            total_loss += loss.item() * labels.size(0)
            correct += (logits.argmax(1) == labels).sum().item(); count += labels.size(0)
    return {"loss": total_loss / count, "accuracy": correct / count}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("cnn", "efficientnet_b0"), default="efficientnet_b0")
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--output-dir", type=Path, default=HERE / "artifacts")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--no-pretrained", action="store_true", help="Do not load ImageNet weights")
    parser.add_argument("--class-weighting", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1: parser.error("--epochs must be positive")
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader = make_loader("classification", "train", args.batch_size, args.seed, args.data_root)
    val_loader = make_loader("classification", "validation", args.batch_size, args.seed, args.data_root)
    weights = None
    if args.class_weighting:
        counts = np.bincount([CLASSES.index(r["label"]) for r in train_loader.dataset.rows], minlength=len(CLASSES))
        weights = torch.tensor(len(train_loader.dataset) / (len(CLASSES) * counts), dtype=torch.float32, device=device)
    model = build_model(args.model, pretrained=not args.no_pretrained).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    best_f1 = -1.0; history = []
    for epoch in range(1, args.epochs + 1):
        tr = run_epoch(model, train_loader, criterion, device, optimizer)
        va = run_epoch(model, val_loader, criterion, device)
        # Macro F1 on validation, computed without a third-party metrics dependency.
        from evaluate import classification_metrics
        model.eval(); ys=[]; ps=[]
        with torch.inference_mode():
            for x, y in val_loader:
                ys.extend(y.tolist()); ps.extend(model(x.to(device)).argmax(1).cpu().tolist())
        val_f1 = classification_metrics(ys, ps, len(CLASSES))["macro_f1"]
        scheduler.step(va["loss"])
        record = {"epoch": epoch, "train": tr, "validation": va, "validation_macro_f1": val_f1,
                  "learning_rate": optimizer.param_groups[0]["lr"]}
        history.append(record); print(json.dumps(record), flush=True)
        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save({"model_name": args.model, "state_dict": model.state_dict(),
                        "class_names": list(CLASSES), "input_size": 224, "epoch": epoch,
                        "validation_macro_f1": val_f1, "seed": args.seed,
                        "pretrained": args.model == "efficientnet_b0" and not args.no_pretrained,
                        "config": vars_for_json(args)}, args.output_dir / "best.pt")
        (args.output_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"Best validation macro F1: {best_f1:.4f}; checkpoint: {args.output_dir / 'best.pt'}")


def vars_for_json(args):
    return {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}


if __name__ == "__main__": main()
