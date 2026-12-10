"""Huấn luyện mô hình U-Net + ResNet34 phân đoạn vùng bệnh lá ngô."""
from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision.transforms import ColorJitter, InterpolationMode

try:
    import cv2
except ImportError:
    cv2 = None

try:
    from .config import Config, IMAGENET_MEAN, IMAGENET_STD, get_class_spec, resolve_data_root, seed_everything
    from .losses import build_criterion
    from .masks import pair_files, read_mask_array, remap_mask_for_num_classes
    from .models import build_model
except ImportError:
    from config import Config, IMAGENET_MEAN, IMAGENET_STD, get_class_spec, resolve_data_root, seed_everything
    from losses import build_criterion
    from masks import pair_files, read_mask_array, remap_mask_for_num_classes
    from models import build_model


class CornLeafSegDataset(Dataset):
    """Dataset cặp ảnh RGB - mask (3 lớp 0..2 hoặc 5 lớp 0..4) có đồng bộ biến đổi hình học và màu sắc."""

    def __init__(
        self,
        samples: Sequence[Tuple[str, Path, Path, str]],
        image_size: Tuple[int, int] = (256, 256),
        augment: bool = False,
        num_classes: int = 3,
        copy_paste_prob: float = 0.25,
        green_bg_prob: float = 0.0,
        mean: Tuple[float, float, float] = IMAGENET_MEAN,
        std: Tuple[float, float, float] = IMAGENET_STD,
    ):
        self.samples = list(samples)
        self.image_size = tuple(image_size)
        self.augment = augment
        self.num_classes = int(num_classes)
        self.copy_paste_prob = float(copy_paste_prob) if augment else 0.0
        self.green_bg_prob = float(green_bg_prob) if augment else 0.0
        self.mean = torch.tensor(mean, dtype=torch.float32).view(3, 1, 1)
        self.std = torch.tensor(std, dtype=torch.float32).view(3, 1, 1)
        # Giảm hue xuống 0.02 để không làm đất nâu biến thành đỏ bệnh hoặc lá xanh ngả nâu
        self.color_jitter = ColorJitter(brightness=0.25, contrast=0.25, saturation=0.20, hue=0.02)

        # Lập chỉ mục các ảnh có chứa vùng bệnh (>= 2) để phục vụ Copy-Paste ghép đa bệnh
        self.diseased_indices: List[int] = []
        if self.augment and self.num_classes == 5 and self.copy_paste_prob > 0.0:
            for idx, (_, _, mp, cls) in enumerate(self.samples):
                remapped = remap_mask_for_num_classes(read_mask_array(mp), cls, self.num_classes)
                if np.any(remapped >= 2):
                    self.diseased_indices.append(idx)

    def __len__(self) -> int:
        return len(self.samples)

    def _load_raw_pil_pair(self, idx: int) -> Tuple[Image.Image, Image.Image]:
        _, img_path, mask_path, cls = self.samples[idx]
        with Image.open(img_path) as im:
            img = im.convert("RGB")
        remapped = remap_mask_for_num_classes(read_mask_array(mask_path), cls, self.num_classes)
        mask = Image.fromarray(remapped.astype(np.uint8), mode="L")
        return img, mask

    def _apply_lesion_copy_paste(
        self, img_a: Image.Image, mask_a: Image.Image
    ) -> Tuple[Image.Image, Image.Image]:
        """Cắt vùng bệnh từ ảnh train khác dán lên vùng lá khỏe (1) để tạo mẫu lá đa bệnh."""
        if not self.diseased_indices:
            return img_a, mask_a

        arr_a = np.asarray(img_a, dtype=np.uint8).copy()
        msk_a = np.asarray(mask_a, dtype=np.uint8).copy()
        healthy_coords = np.argwhere(msk_a == 1)
        if len(healthy_coords) < 150:
            return img_a, mask_a

        idx_b = random.choice(self.diseased_indices)
        img_b, mask_b = self._load_raw_pil_pair(idx_b)
        H, W = msk_a.shape
        if img_b.size != (W, H):
            img_b = img_b.resize((W, H), resample=Image.BILINEAR)
            mask_b = mask_b.resize((W, H), resample=Image.NEAREST)

        arr_b = np.asarray(img_b, dtype=np.uint8)
        msk_b = np.asarray(mask_b, dtype=np.uint8)

        # Ưu tiên chọn loại bệnh khác với loại bệnh đã có trên ảnh A
        classes_a = set(np.unique(msk_a).tolist()) & {2, 3, 4}
        classes_b = set(np.unique(msk_b).tolist()) & {2, 3, 4}
        candidates = list(classes_b - classes_a) or list(classes_b)
        if not candidates:
            return img_a, mask_a

        cls_b = random.choice(candidates)
        lesion_bin = (msk_b == cls_b).astype(np.uint8)
        ys, xs = np.where(lesion_bin == 1)
        if len(ys) < 25:
            return img_a, mask_a

        y1, y2 = int(ys.min()), int(ys.max()) + 1
        x1, x2 = int(xs.min()), int(xs.max()) + 1
        patch_img = arr_b[y1:y2, x1:x2]
        patch_bin = lesion_bin[y1:y2, x1:x2]

        # Thu nhỏ nhẹ nếu vùng vết bệnh quá lớn so với ảnh A
        scale = min(1.0, (0.45 * H) / max(1, patch_bin.shape[0]), (0.45 * W) / max(1, patch_bin.shape[1]))
        if scale < 1.0:
            nh = max(4, int(round(patch_bin.shape[0] * scale)))
            nw = max(4, int(round(patch_bin.shape[1] * scale)))
            patch_img = np.asarray(
                Image.fromarray(patch_img, mode="RGB").resize((nw, nh), resample=Image.BILINEAR),
                dtype=np.uint8,
            )
            patch_bin = np.asarray(
                Image.fromarray(patch_bin, mode="L").resize((nw, nh), resample=Image.NEAREST),
                dtype=np.uint8,
            )

        cy, cx = healthy_coords[random.randrange(len(healthy_coords))]
        ph, pw = patch_bin.shape
        top = max(0, min(H - ph, int(cy) - ph // 2))
        left = max(0, min(W - pw, int(cx) - pw // 2))

        # Chỉ dán đè lên pixel lá khỏe (mask_a == 1), không làm tràn ra nền (0)
        roi_mask = msk_a[top : top + ph, left : left + pw]
        paste_zone = (patch_bin == 1) & (roi_mask == 1)
        if int(paste_zone.sum()) < 15:
            return img_a, mask_a

        arr_a[top : top + ph, left : left + pw][paste_zone] = patch_img[paste_zone]
        msk_a[top : top + ph, left : left + pw][paste_zone] = np.uint8(cls_b)
        return Image.fromarray(arr_a, mode="RGB"), Image.fromarray(msk_a, mode="L")

    @staticmethod
    def _add_green_background_distractors(img: Image.Image, mask: Image.Image) -> Image.Image:
        """Thêm nhiễu xanh rêu và dải thân cây mờ vào vùng nền (mask == 0) để phá lối tắt màu xanh."""
        if cv2 is None:
            return img

        msk = np.asarray(mask, dtype=np.uint8)
        bg = msk == 0
        if int(bg.sum()) < 150:
            return img

        h, w = msk.shape
        img_rgb = np.asarray(img, dtype=np.uint8)
        canvas = img_rgb.copy()
        bg_ys, bg_xs = np.where(bg)

        # 1. Mô phỏng 1-3 mảng rêu / cỏ xanh loang trên nền đất
        for _ in range(random.randint(1, 3)):
            idx = random.randrange(len(bg_ys))
            cy, cx = int(bg_ys[idx]), int(bg_xs[idx])
            ax1 = random.randint(max(6, w // 25), max(12, w // 6))
            ax2 = random.randint(max(6, h // 25), max(12, h // 6))
            angle = random.randint(0, 179)
            moss_color = (
                random.randint(40, 95),
                random.randint(85, 155),
                random.randint(25, 75),
            )
            cv2.ellipse(canvas, (cx, cy), (ax1, ax2), angle, 0, 360, moss_color, -1)

        # 2. Mô phỏng 1-2 thân cây / cọng cỏ xanh chạy ngang hậu cảnh
        for _ in range(random.randint(1, 2)):
            x1, y1 = random.randint(0, w - 1), random.randint(0, h - 1)
            x2, y2 = random.randint(0, w - 1), random.randint(0, h - 1)
            thick = random.randint(max(4, min(h, w) // 40), max(10, min(h, w) // 12))
            stem_color = (
                random.randint(55, 120),
                random.randint(105, 185),
                random.randint(40, 95),
            )
            cv2.line(canvas, (x1, y1), (x2, y2), stem_color, thick)

        # Làm mờ nhẹ mô phỏng hậu cảnh ngoài vùng lấy nét
        blur_k = random.choice((5, 7, 9))
        canvas = cv2.GaussianBlur(canvas, (blur_k, blur_k), 0)

        # Chỉ trộn lên pixel nền (mask == 0), không chạm vào phiến lá thật
        alpha = random.uniform(0.55, 0.90)
        out = img_rgb.copy()
        out[bg] = (
            alpha * canvas[bg].astype(np.float32) + (1.0 - alpha) * img_rgb[bg].astype(np.float32)
        ).astype(np.uint8)
        return Image.fromarray(out, mode="RGB")

    @staticmethod
    def _random_bg_rgb() -> Tuple[int, int, int]:
        """Sinh màu nền trung tính/nâu đất ngẫu nhiên giúp mô hình không học vẹt nền đen [0,0,0]."""
        if random.random() < 0.35:
            return (0, 0, 0)
        base = random.randint(30, 105)
        r = min(255, max(0, base + random.randint(0, 28)))
        g = min(255, max(0, base + random.randint(-10, 12)))
        b = min(255, max(0, base - random.randint(5, 25)))
        return (r, g, b)

    def _augment_pair(self, img: Image.Image, mask: Image.Image) -> Tuple[Image.Image, Image.Image]:
        h, w = self.image_size

        # 0. Copy-Paste ghép 2 bệnh trên cùng 1 lá (khi train 5 lớp)
        if self.copy_paste_prob > 0.0 and random.random() < self.copy_paste_prob:
            img, mask = self._apply_lesion_copy_paste(img, mask)

        # 1. Lật ngang / dọc ngẫu nhiên
        if random.random() < 0.5:
            img = TF.hflip(img)
            mask = TF.hflip(mask)
        if random.random() < 0.3:
            img = TF.vflip(img)
            mask = TF.vflip(mask)

        # 2. Biến đổi Affine (xoay -25..+25 độ + nghiêng phối cảnh nhẹ -8..+8 độ), lấp nền thực tế
        if random.random() < 0.5:
            angle = random.uniform(-25.0, 25.0)
            shear = [random.uniform(-8.0, 8.0), random.uniform(-5.0, 5.0)]
            bg_fill = list(self._random_bg_rgb())
            img = TF.affine(
                img, angle=angle, translate=[0, 0], scale=1.0, shear=shear,
                interpolation=InterpolationMode.BILINEAR, fill=bg_fill,
            )
            mask = TF.affine(
                mask, angle=angle, translate=[0, 0], scale=1.0, shear=shear,
                interpolation=InterpolationMode.NEAREST, fill=0,
            )

        # 3. Đa tỉ lệ: Zoom-in bắt đốm nhỏ (45%) | Zoom-out + Pad thêm nền đất (25%) | Chuẩn (30%)
        orig_w, orig_h = img.size
        scale_mode = random.random()
        if scale_mode < 0.45 and orig_w > 16 and orig_h > 16:
            chosen_box = None
            for _ in range(4):
                scale = random.uniform(0.65, 0.95)
                crop_w = max(16, int(orig_w * scale))
                crop_h = max(16, int(orig_h * scale))
                left = random.randint(0, max(0, orig_w - crop_w))
                top = random.randint(0, max(0, orig_h - crop_h))
                chosen_box = (top, left, crop_h, crop_w)
                sub_msk = np.asarray(mask.crop((left, top, left + crop_w, top + crop_h)))
                if np.any(sub_msk >= 1):
                    break
            top, left, crop_h, crop_w = chosen_box
            img = TF.resized_crop(img, top, left, crop_h, crop_w, [h, w], interpolation=InterpolationMode.BILINEAR)
            mask = TF.resized_crop(mask, top, left, crop_h, crop_w, [h, w], interpolation=InterpolationMode.NEAREST)
        elif scale_mode < 0.70:
            shrink = random.uniform(0.72, 0.92)
            new_w = max(16, int(w * shrink))
            new_h = max(16, int(h * shrink))
            small_img = img.resize((new_w, new_h), resample=Image.BILINEAR)
            small_msk = mask.resize((new_w, new_h), resample=Image.NEAREST)
            bg_rgb = self._random_bg_rgb()
            canvas_arr = np.empty((h, w, 3), dtype=np.uint8)
            canvas_arr[:, :] = bg_rgb
            if bg_rgb != (0, 0, 0):
                jitter = np.random.randint(-12, 13, size=(h, w, 3), dtype=np.int16)
                canvas_arr = np.clip(canvas_arr.astype(np.int16) + jitter, 0, 255).astype(np.uint8)
            canvas_img = Image.fromarray(canvas_arr, mode="RGB")
            canvas_msk = Image.new("L", (w, h), color=0)
            off_x = random.randint(0, w - new_w)
            off_y = random.randint(0, h - new_h)
            canvas_img.paste(small_img, (off_x, off_y))
            canvas_msk.paste(small_msk, (off_x, off_y))
            img, mask = canvas_img, canvas_msk
        else:
            img = img.resize((w, h), resample=Image.BILINEAR)
            mask = mask.resize((w, h), resample=Image.NEAREST)

        # 4. Chèn nhiễu nền xanh (rêu / thân cây) vào vùng nền (mask == 0) để chống nhận nhầm lá
        if self.green_bg_prob > 0.0 and random.random() < self.green_bg_prob:
            img = self._add_green_background_distractors(img, mask)

        # 5. Biến đổi ánh sáng, màu sắc & làm mờ nhẹ chống nhiễu hạt đất/rung tay ngoài ruộng
        if random.random() < 0.7:
            img = self.color_jitter(img)
        if random.random() < 0.2:
            img = TF.gaussian_blur(img, kernel_size=[3, 3])

        return img, mask

    def __getitem__(self, idx: int):
        img, mask = self._load_raw_pil_pair(idx)

        h, w = self.image_size
        if self.augment:
            img, mask = self._augment_pair(img, mask)
        else:
            img = img.resize((w, h), resample=Image.BILINEAR)
            mask = mask.resize((w, h), resample=Image.NEAREST)

        arr = np.asarray(img, dtype=np.float32) / 255.0
        if self.augment and random.random() < 0.2:
            noise = np.random.normal(0.0, random.uniform(0.01, 0.03), size=arr.shape).astype(np.float32)
            arr = np.clip(arr + noise, 0.0, 1.0)
        img_t = (torch.from_numpy(arr).permute(2, 0, 1) - self.mean) / self.std
        mask_arr = np.asarray(mask, dtype=np.int64)
        mask_t = torch.from_numpy(mask_arr)
        return img_t, mask_t


def build_splits(
    cfg: Config,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> Dict[str, List[Tuple[str, Path, Path, str]]]:
    """Đọc file split có sẵn của Cường (nếu có) hoặc chia stratified theo lớp thư mục."""
    pairs, unmatched, extra = pair_files(cfg.image_dir, cfg.mask_dir)
    if not pairs:
        raise FileNotFoundError(
            f"Không tìm thấy cặp ảnh-mask hợp lệ trong {cfg.image_dir} và {cfg.mask_dir}"
        )
    if unmatched or extra:
        print(f"[Cảnh báo] Ảnh thiếu mask: {len(unmatched)} | Mask thừa: {len(extra)}")

    split_lookup: Dict[str, str] = {}
    for candidate in [
        cfg.seg_dir / "splits.csv",
        cfg.seg_dir / "manifest.csv",
        cfg.data_root / "splits.csv",
    ]:
        if candidate.exists():
            with open(candidate, "r", encoding="utf-8-sig") as f:
                reader = csv.DictReader(f)
                if reader.fieldnames and "split" in reader.fieldnames:
                    id_col = "image_id" if "image_id" in reader.fieldnames else reader.fieldnames[0]
                    for row in reader:
                        sp = row["split"].strip().lower()
                        if sp in {"train", "val", "validation", "test"}:
                            split_lookup[Path(row[id_col].strip()).stem] = (
                                "val" if sp == "validation" else sp
                            )
            if split_lookup:
                print(f"Đã nạp phân chia tập dữ liệu từ: {candidate}")
                break

    splits: Dict[str, List[Tuple[str, Path, Path, str]]] = {"train": [], "val": [], "test": []}
    if split_lookup:
        for key, (ip, mp) in sorted(pairs.items()):
            cls = ip.parent.name if ip.parent != cfg.image_dir else "unknown"
            sp = split_lookup.get(ip.stem, "train")
            splits[sp].append((key, ip, mp, cls))
        return splits

    rng = random.Random(seed)
    by_cls: Dict[str, List[Tuple[str, Path, Path, str]]] = defaultdict(list)
    for key, (ip, mp) in sorted(pairs.items()):
        cls = ip.parent.name if ip.parent != cfg.image_dir else "unknown"
        by_cls[cls].append((key, ip, mp, cls))

    for cls, items in sorted(by_cls.items()):
        rng.shuffle(items)
        n = len(items)
        n_test = max(1, round(n * test_ratio)) if n >= 5 else (1 if n >= 3 else 0)
        n_val = max(1, round(n * val_ratio)) if n >= 4 else (1 if n >= 2 else 0)
        if (n - n_test - n_val) <= 0:
            n_test = 0
            n_val = max(0, n - 1)
        splits["test"].extend(items[:n_test])
        splits["val"].extend(items[n_test : n_test + n_val])
        splits["train"].extend(items[n_test + n_val :])

    return splits


def compute_class_weights(
    train_samples: Sequence[Tuple[str, Path, Path, str]],
    num_classes: int = 3,
) -> List[float]:
    """Phạt cao hơn ở lớp nền (0) để ngăn mô hình tô tràn sang đất/ngón tay."""
    if num_classes == 3:
        return [1.3, 1.0, 1.4]
    return [1.3, 1.0, 1.4, 1.4, 1.4]


def evaluate_epoch(
    model,
    loader,
    criterion,
    device,
    num_classes: int = 3,
    use_amp: bool = False,
) -> Dict[str, float]:
    model.eval()
    total_loss = 0.0
    n_batches = 0
    inter = np.zeros(num_classes, dtype=np.float64)
    union = np.zeros(num_classes, dtype=np.float64)
    pred_sum = np.zeros(num_classes, dtype=np.float64)
    target_sum = np.zeros(num_classes, dtype=np.float64)
    dis_inter = 0.0
    dis_union = 0.0
    dis_pred_sum = 0.0
    dis_target_sum = 0.0

    amp_enabled = bool(use_amp and device.type == "cuda")
    with torch.inference_mode():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            with torch.amp.autocast("cuda", enabled=amp_enabled):
                logits = model(x)
                loss = criterion(logits, y)
            total_loss += float(loss.item())
            n_batches += 1

            preds = logits.argmax(dim=1)
            for c in range(num_classes):
                p_c = preds == c
                y_c = y == c
                inter[c] += float((p_c & y_c).sum().item())
                union[c] += float((p_c | y_c).sum().item())
                pred_sum[c] += float(p_c.sum().item())
                target_sum[c] += float(y_c.sum().item())
            p_dis = preds >= 2
            y_dis = y >= 2
            dis_inter += float((p_dis & y_dis).sum().item())
            dis_union += float((p_dis | y_dis).sum().item())
            dis_pred_sum += float(p_dis.sum().item())
            dis_target_sum += float(y_dis.sum().item())

    iou_per_class = [(inter[c] / union[c]) if union[c] > 0 else 1.0 for c in range(num_classes)]
    dice_per_class = [
        (2.0 * inter[c] / (pred_sum[c] + target_sum[c])) if (pred_sum[c] + target_sum[c]) > 0 else 1.0
        for c in range(num_classes)
    ]
    diseased_iou = (dis_inter / dis_union) if dis_union > 0 else 1.0
    diseased_dice = (2.0 * dis_inter / (dis_pred_sum + dis_target_sum)) if (dis_pred_sum + dis_target_sum) > 0 else 1.0
    out: Dict[str, float] = {
        "loss": total_loss / max(n_batches, 1),
        "miou": float(np.mean(iou_per_class)),
        "mean_dice": float(np.mean(dice_per_class)),
        "bg_iou": float(iou_per_class[0]),
        "healthy_iou": float(iou_per_class[1]),
        "diseased_iou": float(diseased_iou),
        "diseased_dice": float(diseased_dice),
        "mean_disease_dice": float(np.mean(dice_per_class[2:])),
    }
    if num_classes > 3:
        class_names, _ = get_class_spec(num_classes)
        for c in range(2, num_classes):
            out[f"{class_names[c].lower()}_dice"] = float(dice_per_class[c])
    return out


def parse_args():
    parser = argparse.ArgumentParser(description="Train U-Net + ResNet34 for corn leaf disease segmentation")
    parser.add_argument("--data-root", type=str, default=None, help="Đường dẫn thư mục dữ liệu bàn giao của Cường")
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(Path(__file__).resolve().parent / "artifacts" / "unet_resnet34"),
        help="Thư mục lưu checkpoint và log metrics",
    )
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-classes", type=int, choices=(3, 5), default=3, help="Số lớp phân đoạn: 3 (nền/lá khỏe/bệnh) hoặc 5 (tách 3 bệnh)")
    parser.add_argument("--image-size", type=int, default=256, help="Kích thước cạnh ảnh vuông đầu vào (chia hết cho 32)")
    parser.add_argument("--num-workers", type=int, default=0, help="Số worker nạp dữ liệu DataLoader")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--decoder-dropout", type=float, default=0.05, help="Dropout2d ở các tầng sâu của decoder")
    parser.add_argument("--freeze-encoder-epochs", type=int, default=3, help="Số epoch đầu đóng băng encoder pretrained (0 = tắt)")
    parser.add_argument("--grad-clip", type=float, default=1.0, help="Giới hạn chuẩn gradient (0 = tắt)")
    parser.add_argument("--label-smoothing", type=float, default=0.0, help="Label smoothing cho phần CE/Focal")
    parser.add_argument("--copy-paste-prob", type=float, default=0.25, help="Xác suất ghép thêm vết bệnh khác lên lá khỏe khi train 5 lớp")
    parser.add_argument("--green-bg-prob", type=float, default=0.0, help="Xác suất chèn nhiễu rêu/thân cây xanh vào vùng nền khi train")
    parser.add_argument(
        "--loss",
        type=str,
        default="focal_dice",
        choices=["ce", "ce_dice", "focal", "focal_dice"],
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-smooth-window", type=int, default=3, help="Số epoch trượt để làm mượt điểm chọn best.pt (1 = tắt)")
    parser.add_argument("--patience", type=int, default=12, help="Số epoch dừng sớm nếu điểm val mượt không tăng (0 = tắt)")
    parser.add_argument("--train-eval-interval", type=int, default=5, help="Chu kỳ epoch đo metric trên tập train gốc không augment để theo dõi quá khớp (0 = tắt)")
    parser.add_argument(
        "--balanced-sampler",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Cân bằng xác suất lấy mẫu giữa các thư mục bệnh trong mỗi epoch (mặc định bật)",
    )
    parser.add_argument("--amp", action="store_true", help="Bật Mixed Precision (AMP) khi huấn luyện trên GPU")
    parser.add_argument("--skip-test", action="store_true", help="Bỏ qua bước đánh giá tập test tự động sau khi train")
    parser.add_argument("--no-pretrained", action="store_true", help="Không tải trọng số ImageNet (dùng khi test offline)")
    return parser.parse_args()


def _rel_path(path: Path, base: Path) -> str:
    try:
        return str(path.resolve().relative_to(base.resolve())).replace("\\", "/")
    except ValueError:
        return str(path).replace("\\", "/")


def main():
    args = parse_args()
    seed_everything(args.seed)

    cfg = Config.for_num_classes(
        num_classes=args.num_classes,
        data_root=resolve_data_root(args.data_root),
        out_dir=Path(args.output_dir),
        image_size=(args.image_size, args.image_size),
        pretrained=not args.no_pretrained,
        seed=args.seed,
    ).validate()
    cfg.summary()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    splits = build_splits(cfg, seed=args.seed)
    print(f"Splits: train={len(splits['train'])}, val={len(splits['val'])}, test={len(splits['test'])}")

    with open(out_dir / "used_splits.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["split", "key", "class_folder", "image_path", "mask_path", "rel_image_path", "rel_mask_path"])
        for sp_name, items in splits.items():
            for key, ip, mp, cls in items:
                writer.writerow([
                    sp_name,
                    key,
                    cls,
                    str(ip),
                    str(mp),
                    _rel_path(ip, cfg.seg_dir),
                    _rel_path(mp, cfg.seg_dir),
                ])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(args.amp and device.type == "cuda")
    pin_memory = device.type == "cuda"
    print(f"Device: {device} | AMP: {use_amp} | image_size: {cfg.image_size}")

    train_ds = CornLeafSegDataset(
        splits["train"],
        image_size=cfg.image_size,
        augment=True,
        num_classes=cfg.num_classes,
        copy_paste_prob=args.copy_paste_prob,
        green_bg_prob=args.green_bg_prob,
    )
    train_clean_ds = CornLeafSegDataset(splits["train"], image_size=cfg.image_size, augment=False, num_classes=cfg.num_classes)
    val_ds = CornLeafSegDataset(splits["val"] or splits["train"], image_size=cfg.image_size, augment=False, num_classes=cfg.num_classes)
    test_ds = CornLeafSegDataset(splits["test"] or val_ds.samples, image_size=cfg.image_size, augment=False, num_classes=cfg.num_classes)

    train_sampler = None
    if args.balanced_sampler and len(splits["train"]) > 0:
        folder_counts = Counter(cls for _, _, _, cls in splits["train"])
        sample_weights = [1.0 / max(folder_counts[cls], 1) for _, _, _, cls in splits["train"]]
        gen = torch.Generator()
        gen.manual_seed(args.seed)
        train_sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True, generator=gen)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
    )
    train_clean_loader = DataLoader(train_clean_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=pin_memory)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=pin_memory)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=pin_memory)

    class_weights = compute_class_weights(splits["train"], num_classes=cfg.num_classes)
    print(f"Class weights {cfg.class_names}: {class_weights}")

    model = build_model(
        model_name="unet_resnet34",
        num_classes=cfg.num_classes,
        decoder_channels=cfg.decoder_channels,
        pretrained=cfg.pretrained,
        dropout=args.decoder_dropout,
    ).to(device)
    criterion = build_criterion(
        loss_name=args.loss,
        class_weights=class_weights,
        label_smoothing=args.label_smoothing,
    ).to(device)

    # Tách Learning Rate: encoder dùng 0.3x lr để giữ đặc trưng ImageNet, decoder dùng 1.0x lr
    if hasattr(model, "encoder"):
        encoder_params = list(model.encoder.parameters())
        encoder_ids = {id(p) for p in encoder_params}
        decoder_params = [p for p in model.parameters() if id(p) not in encoder_ids]
        param_groups = [
            {"params": encoder_params, "lr": args.lr * 0.3},
            {"params": decoder_params, "lr": args.lr},
        ]
    else:
        param_groups = [{"params": model.parameters(), "lr": args.lr}]

    optimizer = torch.optim.AdamW(param_groups, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(args.epochs, 1), eta_min=1e-6
    )

    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    best_score = -1.0
    best_epoch = 0
    epochs_without_improvement = 0
    smooth_window = max(1, int(args.val_smooth_window))
    raw_val_scores: List[float] = []
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        freeze_enc = bool(hasattr(model, "encoder") and epoch <= args.freeze_encoder_epochs)
        if hasattr(model, "encoder"):
            for p in model.encoder.parameters():
                p.requires_grad = not freeze_enc
            if freeze_enc:
                model.encoder.eval()

        running_loss = 0.0
        steps = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(x)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            if args.grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            running_loss += float(loss.item())
            steps += 1

        scheduler.step()
        train_loss = running_loss / max(steps, 1)
        val_metrics = evaluate_epoch(model, val_loader, criterion, device, num_classes=cfg.num_classes, use_amp=use_amp)

        # Điểm chọn model kết hợp cả Dice vùng bệnh (70%) và mIoU tổng thể gồm nền + lá khỏe (30%),
        # kèm trung bình trượt để tránh chọn nhầm epoch nhiễu trên tập val nhỏ.
        raw_score = 0.7 * val_metrics["mean_disease_dice"] + 0.3 * val_metrics["miou"]
        raw_val_scores.append(raw_score)
        smooth_score = float(np.mean(raw_val_scores[-smooth_window:]))

        row: Dict[str, float] = {
            "epoch": epoch,
            "train_loss": round(train_loss, 5),
            **{k: round(v, 5) for k, v in val_metrics.items()},
            "val_raw_score": round(raw_score, 5),
            "val_smooth_score": round(smooth_score, 5),
        }

        gap_msg = ""
        if args.train_eval_interval > 0 and (epoch == 1 or epoch % args.train_eval_interval == 0 or epoch == args.epochs):
            tr_clean = evaluate_epoch(model, train_clean_loader, criterion, device, num_classes=cfg.num_classes, use_amp=use_amp)
            overfit_gap = tr_clean["mean_disease_dice"] - val_metrics["mean_disease_dice"]
            row["train_clean_miou"] = round(tr_clean["miou"], 5)
            row["train_clean_dice"] = round(tr_clean["mean_disease_dice"], 5)
            row["overfit_gap_dice"] = round(overfit_gap, 5)
            gap_msg = f" | train_Dice={tr_clean['mean_disease_dice']:.4f} (gap={overfit_gap:+.4f})"

        history.append(row)
        print(
            f"Epoch {epoch:02d}/{args.epochs:02d} | "
            f"train_loss={train_loss:.4f} | val_loss={val_metrics['loss']:.4f} | "
            f"val_mIoU={val_metrics['miou']:.4f} | disease_Dice={val_metrics['mean_disease_dice']:.4f} | "
            f"smooth={smooth_score:.4f}{gap_msg}"
        )

        ckpt_payload = {
            "model_name": "unet_resnet34",
            "num_classes": cfg.num_classes,
            "class_names": cfg.class_names,
            "image_size": cfg.image_size,
            "decoder_channels": cfg.decoder_channels,
            "best_epoch": epoch,
            "val_metrics": val_metrics,
            "val_smooth_score": smooth_score,
            "state_dict": model.state_dict(),
        }
        torch.save(ckpt_payload, out_dir / "last.pt")
        if smooth_score > best_score + 1e-5:
            best_score = smooth_score
            best_epoch = epoch
            epochs_without_improvement = 0
            torch.save(ckpt_payload, out_dir / "best.pt")
        else:
            epochs_without_improvement += 1
            if args.patience > 0 and epochs_without_improvement >= args.patience:
                print(
                    f"Early stopping tại epoch {epoch} (không cải thiện smooth_score trong {args.patience} epoch; "
                    f"best_epoch={best_epoch}, best_smooth={best_score:.4f})."
                )
                break

    best_ckpt = torch.load(out_dir / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["state_dict"])
    test_metrics = None
    if not args.skip_test:
        test_metrics = evaluate_epoch(model, test_loader, criterion, device, num_classes=cfg.num_classes, use_amp=use_amp)

    summary = {
        "best_epoch": best_epoch,
        "num_classes": cfg.num_classes,
        "class_names": list(cfg.class_names),
        "image_size": list(cfg.image_size),
        "loss_name": args.loss,
        "copy_paste_prob": args.copy_paste_prob,
        "green_bg_prob": args.green_bg_prob,
        "class_weights": class_weights,
        "val_best": best_ckpt["val_metrics"],
        "test_metrics": test_metrics,
        "history": history,
    }
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    if test_metrics is not None:
        print(
            f"Hoàn tất! Best epoch={best_epoch} | "
            f"Test mIoU={test_metrics['miou']:.4f} | Test diseased_Dice={test_metrics['diseased_dice']:.4f}"
        )
    else:
        print(f"Hoàn tất huấn luyện! Best epoch={best_epoch} (đã bỏ qua test; chạy evaluate.py khi chốt mô hình).")


if __name__ == "__main__":
    main()