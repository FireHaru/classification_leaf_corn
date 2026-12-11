"""Đánh giá độc lập checkpoint U-Net + ResNet34 trên tập val/test (so sánh trước & sau lọc nhiễu, theo từng lớp bệnh)."""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

try:
    from .config import CLASS_NAMES, IMAGENET_MEAN, IMAGENET_STD, Config, get_class_spec, resolve_data_root
    from .inference import SegImageTransform, _predict_batch_probs
    from .masks import disease_ratio, overlay, read_mask_array, remap_mask_for_num_classes
    from .models import build_model
    from .postprocess import postprocess_segmentation_mask
    from .train import build_splits
except ImportError:
    from config import CLASS_NAMES, IMAGENET_MEAN, IMAGENET_STD, Config, get_class_spec, resolve_data_root
    from inference import SegImageTransform, _predict_batch_probs
    from masks import disease_ratio, overlay, read_mask_array, remap_mask_for_num_classes
    from models import build_model
    from postprocess import postprocess_segmentation_mask
    from train import build_splits


def _nanmean_or_none(values: Sequence[float]) -> Optional[float]:
    arr = np.asarray(values, dtype=np.float64)
    valid = arr[~np.isnan(arr)]
    return float(np.mean(valid)) if valid.size > 0 else None


def _clean_float_list(values: Sequence[float]) -> List[Optional[float]]:
    return [None if np.isnan(v) else float(v) for v in values]


def _compute_metrics_from_counts(stats: Dict[str, object], class_names: Sequence[str]) -> Dict[str, object]:
    """Tính IoU/Dice/Precision/Recall; lớp vắng mặt hoàn toàn (union == 0) trả về None để không thổi phồng điểm."""
    inter = stats["inter"]
    union = stats["union"]
    pred_sum = stats["pred"]
    target_sum = stats["target"]
    num_classes = len(inter)

    iou = [(float(inter[c] / union[c]) if union[c] > 0 else np.nan) for c in range(num_classes)]
    dice = [
        (float(2.0 * inter[c] / (pred_sum[c] + target_sum[c])) if (pred_sum[c] + target_sum[c]) > 0 else np.nan)
        for c in range(num_classes)
    ]
    precision = [
        (float(inter[c] / pred_sum[c]) if pred_sum[c] > 0 else (np.nan if target_sum[c] == 0 else 0.0))
        for c in range(num_classes)
    ]
    recall = [
        (float(inter[c] / target_sum[c]) if target_sum[c] > 0 else (np.nan if pred_sum[c] == 0 else 0.0))
        for c in range(num_classes)
    ]

    dis_inter = float(stats["dis_inter"])
    dis_union = float(stats["dis_union"])
    dis_pred = float(stats["dis_pred"])
    dis_target = float(stats["dis_target"])

    diseased_iou = (dis_inter / dis_union) if dis_union > 0 else None
    diseased_dice = (2.0 * dis_inter / (dis_pred + dis_target)) if (dis_pred + dis_target) > 0 else None
    diseased_precision = (dis_inter / dis_pred) if dis_pred > 0 else (None if dis_target == 0 else 0.0)
    diseased_recall = (dis_inter / dis_target) if dis_target > 0 else (None if dis_pred == 0 else 0.0)

    clean_iou = _clean_float_list(iou)
    clean_dice = _clean_float_list(dice)
    clean_prec = _clean_float_list(precision)
    clean_rec = _clean_float_list(recall)

    return {
        "miou": _nanmean_or_none(iou),
        "mean_dice": _nanmean_or_none(dice),
        "mean_precision": _nanmean_or_none(precision),
        "mean_recall": _nanmean_or_none(recall),
        "bg_iou": clean_iou[0],
        "healthy_iou": clean_iou[1],
        "diseased_iou": diseased_iou,
        "diseased_dice": diseased_dice,
        "diseased_precision": diseased_precision,
        "diseased_recall": diseased_recall,
        "mean_disease_dice": _nanmean_or_none(dice[2:]),
        "mean_disease_precision": _nanmean_or_none(precision[2:]),
        "mean_disease_recall": _nanmean_or_none(recall[2:]),
        "per_class_dice": {class_names[c]: clean_dice[c] for c in range(2, num_classes)},
        "per_class_precision": {class_names[c]: clean_prec[c] for c in range(2, num_classes)},
        "per_class_recall": {class_names[c]: clean_rec[c] for c in range(2, num_classes)},
    }


def _resolve_sample_path(raw_path: str, rel_path: str, key: str, cls: str, base_dir: Path, kind: str) -> Path:
    """Tìm lại file ảnh/mask khi chuyển giữa Colab (/content/...) và Windows."""
    candidates: List[Path] = []
    if rel_path:
        candidates.append(base_dir / rel_path)
    if raw_path:
        p = Path(raw_path)
        candidates.append(p)
        if cls:
            candidates.append(base_dir / kind / cls / p.name)
        candidates.append(base_dir / kind / p.name)
    if key:
        for ext in (".png", ".jpg", ".jpeg", ".bmp", ".webp"):
            candidates.append(base_dir / kind / f"{key}{ext}")

    for cand in candidates:
        if cand.is_file():
            return cand
    raise FileNotFoundError(f"Không tìm thấy {kind} cho key='{key}' (thử tại {base_dir})")


def load_eval_samples(
    cfg: Config,
    split: str,
    splits_csv: Optional[Path] = None,
    seed: int = 42,
) -> List[Tuple[str, Path, Path, str]]:
    """Nạp danh sách mẫu (key, image_path, mask_path, class_folder) cho split chỉ định."""
    target_split = "val" if split == "validation" else split

    if splits_csv is not None and splits_csv.is_file():
        samples: List[Tuple[str, Path, Path, str]] = []
        with open(splits_csv, "r", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                sp = row.get("split", "").strip().lower()
                sp = "val" if sp == "validation" else sp
                if target_split != "all" and sp != target_split:
                    continue
                key = row.get("key", "").strip()
                cls = row.get("class_folder", "").strip() or "unknown"
                ip = _resolve_sample_path(
                    row.get("image_path", "").strip(),
                    row.get("rel_image_path", "").strip(),
                    key,
                    cls,
                    cfg.seg_dir,
                    "images",
                )
                mp = _resolve_sample_path(
                    row.get("mask_path", "").strip(),
                    row.get("rel_mask_path", "").strip(),
                    key,
                    cls,
                    cfg.seg_dir,
                    "masks",
                )
                samples.append((key or ip.stem, ip, mp, cls))
        if samples:
            return samples

    splits = build_splits(cfg, seed=seed)
    if target_split == "all":
        return splits["train"] + splits["val"] + splits["test"]
    return splits[target_split]


def _accumulate(
    stats: Dict[str, object],
    pred: np.ndarray,
    gt: np.ndarray,
    num_classes: int,
) -> None:
    for c in range(num_classes):
        p_c = pred == c
        g_c = gt == c
        stats["inter"][c] += float(np.sum(p_c & g_c))
        stats["union"][c] += float(np.sum(p_c | g_c))
        stats["pred"][c] += float(np.sum(p_c))
        stats["target"][c] += float(np.sum(g_c))
    p_dis = pred >= 2
    g_dis = gt >= 2
    stats["dis_inter"] += float(np.sum(p_dis & g_dis))
    stats["dis_union"] += float(np.sum(p_dis | g_dis))
    stats["dis_pred"] += float(np.sum(p_dis))
    stats["dis_target"] += float(np.sum(g_dis))


def _new_counter_dict(num_classes: int) -> Dict[str, object]:
    return {
        "inter": np.zeros(num_classes, dtype=np.float64),
        "union": np.zeros(num_classes, dtype=np.float64),
        "pred": np.zeros(num_classes, dtype=np.float64),
        "target": np.zeros(num_classes, dtype=np.float64),
        "dis_inter": 0.0,
        "dis_union": 0.0,
        "dis_pred": 0.0,
        "dis_target": 0.0,
    }


def _save_overlay_comparison(
    rgb_img: Image.Image,
    gt_full: np.ndarray,
    pred_raw_full: np.ndarray,
    pred_filt_full: np.ndarray,
    cls: str,
    colors: Sequence[Tuple[int, int, int]],
    out_path: Path,
) -> None:
    """Lưu ảnh đối chiếu 4 cột trên độ phân giải gốc (giữ nguyên nền gốc, không phủ màn đen)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rgb = np.asarray(rgb_img, dtype=np.uint8)
    dr_gt = disease_ratio(gt_full)
    dr_raw = disease_ratio(pred_raw_full)
    dr_filt = disease_ratio(pred_filt_full)

    fig, axes = plt.subplots(1, 4, figsize=(15, 4.0))
    panels = [
        (rgb, f"Ảnh gốc ({cls})"),
        (overlay(rgb, gt_full, colors=colors, alpha=0.42, ignore_background=True), f"Mask chuẩn ({f'{dr_gt:.1%}' if dr_gt is not None else 'N/A'})"),
        (overlay(rgb, pred_raw_full, colors=colors, alpha=0.42, ignore_background=True), f"Raw ({f'{dr_raw:.1%}' if dr_raw is not None else 'N/A'})"),
        (overlay(rgb, pred_filt_full, colors=colors, alpha=0.42, ignore_background=True), f"Filtered ({f'{dr_filt:.1%}' if dr_filt is not None else 'N/A'})"),
    ]
    for ax, (panel, title) in zip(axes, panels):
        ax.imshow(panel)
        ax.set_title(title, fontsize=10)
        ax.axis("off")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def evaluate_checkpoint(
    checkpoint_path: Path,
    samples: Sequence[Tuple[str, Path, Path, str]],
    device: Optional[torch.device] = None,
    batch_size: int = 8,
    overlay_dir: Optional[Path] = None,
    max_overlays: int = 0,
    use_tta: bool = False,
) -> Dict[str, object]:
    """Đánh giá checkpoint ở 2 chế độ raw và filtered dùng chung pipeline hậu xử lý chuẩn với CornLeafSegmenter."""
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    saved = torch.load(checkpoint_path, map_location=dev, weights_only=False)
    class_names = tuple(saved.get("class_names", CLASS_NAMES))
    expected_names, colors = get_class_spec(len(class_names))
    if class_names != expected_names:
        raise ValueError(f"Unexpected checkpoint class order: {class_names}")

    num_classes = len(class_names)
    image_size = tuple(saved.get("image_size", (256, 256)))
    decoder_channels = tuple(saved.get("decoder_channels", (256, 128, 64, 32, 16)))
    model = build_model(
        model_name=saved.get("model_name", "unet_resnet34"),
        num_classes=num_classes,
        decoder_channels=decoder_channels,
        pretrained=False,
    ).to(dev)
    model.load_state_dict(saved["state_dict"])
    model.eval()

    transform = SegImageTransform(image_size=image_size, mean=IMAGENET_MEAN, std=IMAGENET_STD)

    totals = {"raw": _new_counter_dict(num_classes), "filtered": _new_counter_dict(num_classes)}
    by_cls = {
        "raw": defaultdict(lambda: _new_counter_dict(num_classes)),
        "filtered": defaultdict(lambda: _new_counter_dict(num_classes)),
    }
    cls_counts: Dict[str, int] = defaultdict(int)
    healthy_fp = {"raw_images": 0, "filtered_images": 0, "total_healthy_images": 0, "raw_px": 0, "filtered_px": 0, "total_px": 0}
    n_overlays_saved = 0

    for start in range(0, len(samples), max(1, batch_size)):
        batch = samples[start : start + max(1, batch_size)]
        xs = []
        rgb_imgs: List[Image.Image] = []
        gt_fulls: List[np.ndarray] = []
        classes: List[str] = []
        img_paths: List[Path] = []

        # Mở mỗi ảnh duy nhất 1 lần cho toàn bộ batch
        for _, ip, mp, cls in batch:
            with Image.open(ip) as im:
                rgb_im = im.convert("RGB")
            rgb_imgs.append(rgb_im)
            xs.append(transform(rgb_im))
            remapped = remap_mask_for_num_classes(read_mask_array(mp), cls, num_classes).astype(np.uint8)
            gt_fulls.append(remapped)
            classes.append(cls)
            img_paths.append(ip)

        batch_tensor = torch.stack(xs, dim=0).to(dev)
        probs_batch = _predict_batch_probs(model, batch_tensor, use_tta=use_tta)

        for idx_in_batch, (rgb_im, gt_full, cls, ip) in enumerate(zip(rgb_imgs, gt_fulls, classes, img_paths)):
            orig_h, orig_w = gt_full.shape[:2]
            prob_t = probs_batch[idx_in_batch : idx_in_batch + 1]
            if prob_t.shape[-2:] != (orig_h, orig_w):
                prob_t = F.interpolate(prob_t, size=(orig_h, orig_w), mode="bilinear", align_corners=False)
            pred_raw_full = prob_t[0].argmax(dim=0).to(torch.uint8).cpu().numpy()

            # Dùng đúng chuỗi hậu xử lý chuẩn của CornLeafSegmenter
            pred_filt_full = postprocess_segmentation_mask(
                rgb=rgb_im,
                mask=pred_raw_full,
                isolate_main_leaf=True,
                filter_background_noise=True,
            )
            cls_counts[cls] += 1

            if overlay_dir is not None and (max_overlays <= 0 or n_overlays_saved < max_overlays):
                out_png = overlay_dir / f"{cls}__{ip.stem}.png"
                _save_overlay_comparison(rgb_im, gt_full, pred_raw_full, pred_filt_full, cls, colors, out_png)
                n_overlays_saved += 1

            _accumulate(totals["raw"], pred_raw_full, gt_full, num_classes)
            _accumulate(totals["filtered"], pred_filt_full, gt_full, num_classes)
            _accumulate(by_cls["raw"][cls], pred_raw_full, gt_full, num_classes)
            _accumulate(by_cls["filtered"][cls], pred_filt_full, gt_full, num_classes)

            if not np.any(gt_full >= 2):
                healthy_fp["total_healthy_images"] += 1
                healthy_fp["total_px"] += int(gt_full.size)
                raw_fp_px = int(np.sum(pred_raw_full >= 2))
                filt_fp_px = int(np.sum(pred_filt_full >= 2))
                healthy_fp["raw_px"] += raw_fp_px
                healthy_fp["filtered_px"] += filt_fp_px
                if raw_fp_px > 0:
                    healthy_fp["raw_images"] += 1
                if filt_fp_px > 0:
                    healthy_fp["filtered_images"] += 1

    per_class = {}
    for cls in sorted(cls_counts):
        per_class[cls] = {
            "n": cls_counts[cls],
            "raw": _compute_metrics_from_counts(by_cls["raw"][cls], class_names),
            "filtered": _compute_metrics_from_counts(by_cls["filtered"][cls], class_names),
        }

    return {
        "checkpoint": str(checkpoint_path),
        "num_classes": num_classes,
        "class_names": list(class_names),
        "image_size": list(image_size),
        "use_tta": bool(use_tta),
        "n_samples": len(samples),
        "n_overlays_saved": n_overlays_saved,
        "raw": _compute_metrics_from_counts(totals["raw"], class_names),
        "filtered": _compute_metrics_from_counts(totals["filtered"], class_names),
        "per_class": per_class,
        "healthy_false_positive": healthy_fp,
    }


def _fmt_metric(val: Optional[float]) -> str:
    return f"{val:.4f}" if val is not None else "N/A"


def _round_or_empty(val: Optional[float]) -> object:
    return round(val, 4) if val is not None else ""


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Đường dẫn tới checkpoint best.pt")
    parser.add_argument("--data-root", type=Path, default=None, help="Thư mục dữ liệu bàn giao của Cường")
    parser.add_argument("--splits-csv", type=Path, default=None, help="File used_splits.csv (mặc định tìm cạnh checkpoint)")
    parser.add_argument("--split", choices=("val", "validation", "test", "all"), default="test")
    parser.add_argument("--output-dir", type=Path, default=None, help="Thư mục xuất JSON/CSV (mặc định cạnh checkpoint)")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--tta", action="store_true", help="Bật Test-Time Augmentation (lật ngang + dọc) khi đánh giá")
    parser.add_argument("--save-overlays", action="store_true", help="Lưu ảnh đối chiếu vào <output_dir>/overlays/<split>/")
    parser.add_argument("--max-overlays", type=int, default=0, help="Giới hạn số ảnh overlay cần lưu (0 = lưu tất cả)")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = Config(data_root=resolve_data_root(args.data_root), seed=args.seed).validate()
    splits_csv = args.splits_csv or (args.checkpoint.parent / "used_splits.csv")
    split_tag = "val" if args.split == "validation" else args.split

    samples = load_eval_samples(cfg, split=split_tag, splits_csv=splits_csv, seed=args.seed)
    if not samples:
        raise RuntimeError(f"Không có mẫu nào trong split='{split_tag}'")

    out_dir = args.output_dir or args.checkpoint.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    overlay_dir = (out_dir / "overlays" / split_tag) if args.save_overlays else None

    report = evaluate_checkpoint(
        args.checkpoint,
        samples,
        batch_size=args.batch_size,
        overlay_dir=overlay_dir,
        max_overlays=args.max_overlays,
        use_tta=args.tta,
    )
    report["split"] = split_tag
    json_path = out_dir / f"{split_tag}_eval_metrics.json"
    csv_path = out_dir / f"{split_tag}_per_class_metrics.csv"

    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow([
            "class_folder", "mode", "n",
            "miou", "mean_dice", "bg_iou", "healthy_iou",
            "diseased_iou", "diseased_dice", "diseased_precision", "diseased_recall",
        ])
        for cls, entry in report["per_class"].items():
            for mode in ("raw", "filtered"):
                m = entry[mode]
                writer.writerow([
                    cls,
                    mode,
                    entry["n"],
                    _round_or_empty(m["miou"]),
                    _round_or_empty(m["mean_dice"]),
                    _round_or_empty(m["bg_iou"]),
                    _round_or_empty(m["healthy_iou"]),
                    _round_or_empty(m["diseased_iou"]),
                    _round_or_empty(m["diseased_dice"]),
                    _round_or_empty(m["diseased_precision"]),
                    _round_or_empty(m["diseased_recall"]),
                ])

    print(
        f"Đánh giá split='{split_tag}' (n={report['n_samples']}, num_classes={report['num_classes']}, "
        f"size={tuple(report['image_size'])}, TTA={report['use_tta']})"
    )
    for mode in ("raw", "filtered"):
        m = report[mode]
        print(
            f"  [{mode:8s}] mIoU={_fmt_metric(m['miou'])} | mean_Dice={_fmt_metric(m['mean_dice'])} | "
            f"diseased_IoU={_fmt_metric(m['diseased_iou'])} | diseased_Dice={_fmt_metric(m['diseased_dice'])} | "
            f"diseased_Prec={_fmt_metric(m['diseased_precision'])} | diseased_Rec={_fmt_metric(m['diseased_recall'])}"
        )
    if report["num_classes"] > 3:
        print("\nChỉ số theo từng loại bệnh (filtered):")
        for d_name in report["filtered"]["per_class_dice"]:
            d_val = _fmt_metric(report["filtered"]["per_class_dice"][d_name])
            p_val = _fmt_metric(report["filtered"]["per_class_precision"][d_name])
            r_val = _fmt_metric(report["filtered"]["per_class_recall"][d_name])
            print(f"  - {d_name:<15s}: Dice={d_val} | Prec={p_val} | Rec={r_val}")
    print("\nChi tiết theo thư mục lớp (filtered):")
    for cls, entry in report["per_class"].items():
        m = entry["filtered"]
        print(
            f"  - {cls:<15s} (n={entry['n']:2d}): mIoU={_fmt_metric(m['miou'])} | "
            f"diseased_Dice={_fmt_metric(m['diseased_dice'])} | "
            f"Prec={_fmt_metric(m['diseased_precision'])} | Rec={_fmt_metric(m['diseased_recall'])}"
        )
    fp = report["healthy_false_positive"]
    if fp["total_healthy_images"] > 0:
        print(
            f"\nBáo động giả trên ảnh không bệnh (n={fp['total_healthy_images']}): "
            f"raw={fp['raw_images']} ảnh ({fp['raw_px']} px) -> "
            f"filtered={fp['filtered_images']} ảnh ({fp['filtered_px']} px)"
        )
    print(f"\nĐã lưu báo cáo tại: {json_path} và {csv_path}")
    if overlay_dir is not None:
        print(f"Đã lưu {report['n_overlays_saved']} ảnh đối chiếu tại: {overlay_dir}")


if __name__ == "__main__":
    main()
