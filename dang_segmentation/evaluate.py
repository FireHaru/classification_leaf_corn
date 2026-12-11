"""Evaluate a segmentation checkpoint and save metric/visualization artifacts."""
import argparse
import csv
import json
from pathlib import Path

import torch
from PIL import Image

from data import make_loader, resolve_data_root
from models import build_model
from train import metrics_from_confusion
from inference import colorize_mask, make_overlay


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--split", choices=("validation", "test"), default="test")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--visualizations", type=int, default=8)
    parser.add_argument("--contrast", type=float, default=1.05,
                        help="PIL contrast factor on model input; default 1.05 is a mild increase")
    args = parser.parse_args()
    root = resolve_data_root(args.data_root)
    out = args.output_dir or args.checkpoint.parent / f"evaluation_{args.split}"
    out.mkdir(parents=True, exist_ok=True)
    vis_dir = out / "visualizations"; vis_dir.mkdir(exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    saved = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = build_model(pretrained=False).to(device)
    model.load_state_dict(saved["state_dict"]); model.eval()
    loader = make_loader(root, args.split, args.batch_size, augment=False, contrast=args.contrast)
    confusion = torch.zeros((3, 3), dtype=torch.int64)
    sample_index = 0
    with torch.inference_mode():
        for images, masks in loader:
            images = images.to(device, non_blocking=True)
            logits = model(images)
            predictions = logits.argmax(1).cpu()
            masks = masks.cpu()
            confusion += torch.bincount((masks.reshape(-1) * 3 + predictions.reshape(-1)), minlength=9).reshape(3, 3)
            for pred, truth in zip(predictions, masks):
                if sample_index < args.visualizations:
                    row = loader.dataset.rows[sample_index]
                    image_path = root / row["image_path"]
                    with Image.open(image_path) as f:
                        image = f.convert("RGB")
                    size = (image.width, image.height)
                    pred_img = Image.fromarray(pred.numpy().astype("uint8"), mode="L").resize(size, Image.Resampling.NEAREST)
                    truth_img = Image.fromarray(truth.numpy().astype("uint8"), mode="L").resize(size, Image.Resampling.NEAREST)
                    stem = row["image_id"]
                    image.save(vis_dir / f"{stem}_image.png")
                    truth_img.save(vis_dir / f"{stem}_ground_truth.png")
                    pred_img.save(vis_dir / f"{stem}_prediction.png")
                    colorize_mask(truth_img).save(vis_dir / f"{stem}_ground_truth_color.png")
                    colorize_mask(pred_img).save(vis_dir / f"{stem}_prediction_color.png")
                    make_overlay(image, pred_img).save(vis_dir / f"{stem}_overlay.png")
                sample_index += 1
    metrics = metrics_from_confusion(confusion.to(torch.float64))
    metrics.update({"split": args.split, "n_images": len(loader.dataset),
                    "class_names": ["background", "target_leaf", "diseased_region"],
                    "checkpoint_epoch": saved.get("epoch"), "input_contrast_factor": args.contrast,
                    "review_statuses": sorted({r.get("review_status", "missing") for r in loader.dataset.rows})})
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    with (out / "metrics_by_class.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f); writer.writerow(["class", "Dice", "IoU", "Precision", "Recall"])
        for i, name in enumerate(metrics["class_names"]):
            writer.writerow([name, metrics["dice_by_class"][i], metrics["iou_by_class"][i],
                             metrics["precision_by_class"][i], metrics["recall_by_class"][i]])
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__": main()
