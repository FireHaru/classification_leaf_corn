"""Single-image segmentation interface matching dang_classification/inference.py."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

try:
    from .config import CLASS_NAMES, IMAGENET_MEAN, IMAGENET_STD, get_class_spec
    from .masks import (
        HIGH_CONTRAST_COLORS_5,
        annotate_disease_contours,
        extract_disease_boxes,
    )
    from .models import build_model
    from .postprocess import (
        DEFAULT_ALPHA_THRESH,
        _filter_lesions_numpy,
        _should_keep_component,
        apply_foreground_filter,
        compute_adaptive_box_config,
        extract_foreground_mask,
        filter_lesions_on_leaf,
        filter_main_leaf,
        postprocess_segmentation_mask,
        prune_and_cap_boxes,
        remove_rim_only_lesion_halo,
    )
except ImportError:
    from config import CLASS_NAMES, IMAGENET_MEAN, IMAGENET_STD, get_class_spec
    from masks import (
        HIGH_CONTRAST_COLORS_5,
        annotate_disease_contours,
        extract_disease_boxes,
    )
    from models import build_model
    from postprocess import (
        DEFAULT_ALPHA_THRESH,
        _filter_lesions_numpy,
        _should_keep_component,
        apply_foreground_filter,
        compute_adaptive_box_config,
        extract_foreground_mask,
        filter_lesions_on_leaf,
        filter_main_leaf,
        postprocess_segmentation_mask,
        prune_and_cap_boxes,
        remove_rim_only_lesion_halo,
    )

__all__ = [
    "CornLeafSegmenter",
    "DEFAULT_ALPHA_THRESH",
    "SegImageTransform",
    "apply_foreground_filter",
    "compute_adaptive_box_config",
    "extract_foreground_mask",
    "filter_lesions_on_leaf",
    "filter_main_leaf",
    "postprocess_segmentation_mask",
    "predict_batch_masks",
    "prune_and_cap_boxes",
    "remove_rim_only_lesion_halo",
]


class SegImageTransform:
    """Resize ảnh RGB về kích thước mô hình và chuẩn hóa theo thống kê ImageNet."""

    def __init__(
        self,
        image_size: Tuple[int, int] = (256, 256),
        mean: Tuple[float, float, float] = IMAGENET_MEAN,
        std: Tuple[float, float, float] = IMAGENET_STD,
    ):
        self.image_size = tuple(image_size)
        self.mean = torch.tensor(mean, dtype=torch.float32).view(3, 1, 1)
        self.std = torch.tensor(std, dtype=torch.float32).view(3, 1, 1)

    def __call__(self, image: Image.Image) -> torch.Tensor:
        h, w = self.image_size
        resized = image.resize((w, h), resample=Image.BILINEAR)
        arr = np.asarray(resized, dtype=np.float32) / 255.0
        tensor = torch.from_numpy(arr).permute(2, 0, 1)
        return (tensor - self.mean) / self.std


def _predict_batch_probs(model: torch.nn.Module, x: torch.Tensor, use_tta: bool = False) -> torch.Tensor:
    """Suy luận batch tensor [B, 3, H, W] ra bản đồ xác suất [B, C, H, W]."""
    with torch.inference_mode():
        if not use_tta:
            return torch.softmax(model(x), dim=1)
        probs = torch.softmax(model(x), dim=1)
        probs_h = torch.flip(torch.softmax(model(torch.flip(x, dims=[-1])), dim=1), dims=[-1])
        probs_v = torch.flip(torch.softmax(model(torch.flip(x, dims=[-2])), dim=1), dims=[-2])
        return (probs + probs_h + probs_v) / 3.0


def predict_batch_masks(model: torch.nn.Module, x: torch.Tensor, use_tta: bool = False) -> np.ndarray:
    """Suy luận batch tensor [B, 3, H, W] ra mảng nhãn [B, H, W] uint8 (hỗ trợ TTA lật ngang/dọc)."""
    probs = _predict_batch_probs(model, x, use_tta=use_tta)
    return probs.argmax(dim=1).to(torch.uint8).cpu().numpy()


class CornLeafSegmenter:
    """Bộ suy luận phân vùng bệnh lá ngô tương thích trực tiếp với `integrated_predict`.

    Hỗ trợ gọi cả hai kiểu:
        mask = segmenter(pil_image)          # callable truyền vào integrated_predict()
        mask = segmenter.predict(pil_image)  # phương thức tường minh giống CornLeafClassifier
    """

    def __init__(
        self,
        checkpoint: Union[str, Path],
        device: Optional[str] = None,
        filter_background_noise: bool = True,
        isolate_main_leaf: bool = True,
        merge_diseases_on_call: bool = False,
        use_tta: bool = False,
        disease_threshold: Optional[float] = None,
        alpha_thresh: int = DEFAULT_ALPHA_THRESH,
    ):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.filter_background_noise = filter_background_noise
        self.isolate_main_leaf = isolate_main_leaf
        self.merge_diseases_on_call = merge_diseases_on_call
        self.use_tta = use_tta
        self.disease_threshold = None if disease_threshold is None else float(disease_threshold)
        self.alpha_thresh = int(alpha_thresh)
        saved = torch.load(checkpoint, map_location=self.device, weights_only=False)

        saved_classes = tuple(saved.get("class_names", CLASS_NAMES))
        expected_classes, expected_colors = get_class_spec(len(saved_classes))
        if saved_classes != expected_classes:
            raise ValueError(f"Unexpected checkpoint class order: {saved_classes}")
        self.class_names = saved_classes
        self.class_colors = expected_colors
        self.num_classes = len(saved_classes)

        model_name = saved.get("model_name", "unet_resnet34")
        decoder_channels = tuple(saved.get("decoder_channels", (256, 128, 64, 32, 16)))
        self.image_size = tuple(saved.get("image_size", (256, 256)))

        self.model = build_model(
            model_name=model_name,
            num_classes=self.num_classes,
            decoder_channels=decoder_channels,
            pretrained=False,
        ).to(self.device)
        self.model.load_state_dict(saved["state_dict"])
        self.model.eval()
        self.transform = SegImageTransform(image_size=self.image_size)

    @staticmethod
    def _load_rgb(image: Union[str, Path, Image.Image]) -> Image.Image:
        if isinstance(image, (str, Path)):
            with Image.open(image) as im:
                return im.convert("RGB")
        return image.convert("RGB")

    def _predict_internal(
        self,
        rgb: Image.Image,
        merge_diseases: bool = False,
        use_tta: Optional[bool] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Nội suy bilinear bản đồ xác suất lên kích thước gốc trước khi argmax, rồi hậu xử lý 1 lần."""
        orig_w, orig_h = rgb.size
        x = self.transform(rgb).unsqueeze(0).to(self.device)
        tta_flag = self.use_tta if use_tta is None else bool(use_tta)

        probs_t = _predict_batch_probs(self.model, x, use_tta=tta_flag)

        if merge_diseases and self.num_classes > 3:
            # Phép cộng xác suất biên chính xác P(bệnh) = P(Rust) + P(GLS) + P(Blight)
            # (giữ nguyên các pixel bệnh dù mô hình 5 lớp chia xác suất giữa nhiều loại bệnh)
            disease_prob = probs_t[:, 2:].sum(dim=1, keepdim=True)
            probs_t = torch.cat([probs_t[:, :2], disease_prob], dim=1)

        if probs_t.shape[-2:] != (orig_h, orig_w):
            probs_t = F.interpolate(
                probs_t, size=(orig_h, orig_w), mode="bilinear", align_corners=False
            )

        probs_full = probs_t[0].cpu().numpy()
        mask_full = probs_full.argmax(axis=0).astype(np.uint8)

        if self.disease_threshold is not None:
            dis_pixels = mask_full >= 2
            if np.any(dis_pixels):
                win_prob = np.take_along_axis(probs_full, mask_full[None, :, :], axis=0)[0]
                weak_dis = dis_pixels & (win_prob < self.disease_threshold)
                if np.any(weak_dis):
                    fallback = np.where(probs_full[1] >= probs_full[0], 1, 0).astype(np.uint8)
                    mask_full[weak_dis] = fallback[weak_dis]

        mask_full = postprocess_segmentation_mask(
            rgb=rgb,
            mask=mask_full,
            isolate_main_leaf=self.isolate_main_leaf,
            filter_background_noise=self.filter_background_noise,
            alpha_thresh=self.alpha_thresh,
        )
        return mask_full, probs_full

    def predict(
        self,
        image: Union[str, Path, Image.Image],
        merge_diseases: bool = False,
        use_tta: Optional[bool] = None,
    ) -> np.ndarray:
        """Nhận đường dẫn hoặc ảnh PIL RGB; trả về mask 2D uint8 (H, W) theo 3 hoặc 5 lớp."""
        rgb = self._load_rgb(image)
        mask, _ = self._predict_internal(rgb, merge_diseases=merge_diseases, use_tta=use_tta)
        return mask

    def __call__(self, image: Union[str, Path, Image.Image]) -> np.ndarray:
        """Cho phép truyền trực tiếp instance `CornLeafSegmenter` làm `segmenter` trong `integrated_predict`."""
        return self.predict(image, merge_diseases=self.merge_diseases_on_call)

    def predict_with_details(
        self,
        image: Union[str, Path, Image.Image],
        use_tta: Optional[bool] = None,
        overlay_alpha: float = 0.25,
        min_box_area: Optional[int] = None,
        merge_kernel_size: Optional[int] = None,
        adaptive: bool = True,
    ) -> Dict[str, object]:
        """Trả về mask, tỷ lệ bệnh, danh sách vùng bệnh và ảnh khoanh viền tương phản cao."""
        rgb = self._load_rgb(image)
        rgb_np = np.asarray(rgb, dtype=np.uint8)
        mask, probs = self._predict_internal(rgb, merge_diseases=False, use_tta=use_tta)
        total_px = mask.size

        # Chỉ xóa nhiễu viền mảnh nằm hoàn toàn trên rìa lá; giữ trọn vẹn 100% bệnh cháy đầu/mép lá ăn từ trong ra
        eval_mask = remove_rim_only_lesion_halo(mask)

        # 1. Tính tham số thích nghi (tách riêng min_contour_area nhỏ để không bỏ sót đốm bệnh rời rạc)
        cfg = compute_adaptive_box_config(eval_mask) if adaptive else {
            "level": "manual",
            "min_contour_area": min_box_area or 16,
            "min_box_area": min_box_area or 40,
            "merge_kernel_size": merge_kernel_size or 9,
            "min_class_leaf_ratio": 0.0,
            "min_disease_share": 0.0,
            "max_boxes": 20,
        }
        eff_contour_area = min_box_area if min_box_area is not None else cfg["min_contour_area"]
        eff_box_area = min_box_area if min_box_area is not None else cfg["min_box_area"]
        eff_merge_k = merge_kernel_size if merge_kernel_size is not None else cfg["merge_kernel_size"]

        # 2. Tính tỷ lệ diện tích bệnh & lọc bệnh hợp lệ theo tỷ trọng kép
        leaf_px = int((eval_mask >= 1).sum())
        total_dis_px = int((eval_mask >= 2).sum())
        has_leaf = leaf_px > 0
        total_ratio = (total_dis_px / float(leaf_px)) if has_leaf else None

        breakdown: Dict[str, Optional[float]] = {}
        valid_labels: set[str] = set()
        for cls_idx in range(2, len(self.class_names)):
            name = self.class_names[cls_idx]
            c_px = int((eval_mask == cls_idx).sum())
            ratio_on_leaf = (c_px / float(leaf_px)) if has_leaf else 0.0
            breakdown[name] = ratio_on_leaf if has_leaf else None
            if has_leaf and total_dis_px > 0:
                share_of_disease = c_px / float(total_dis_px)
                if (
                    ratio_on_leaf >= cfg["min_class_leaf_ratio"]
                    and share_of_disease >= cfg["min_disease_share"]
                ):
                    valid_labels.add(name)

        # 3. Vẽ viền contour đầy đủ cho mọi ổ bệnh >= eff_contour_area của các lớp hợp lệ
        allowed_set = valid_labels if adaptive else set(self.class_names[2:])
        allowed_class_ids = [
            i for i in range(2, len(self.class_names))
            if self.class_names[i] in allowed_set
        ]
        contour_colors = (
            HIGH_CONTRAST_COLORS_5
            if self.num_classes >= 5
            else dict(enumerate(self.class_colors))
        )
        annotated, drawn_class_ids, num_drawn_regions = annotate_disease_contours(
            rgb_np=rgb_np,
            mask=eval_mask,
            allowed_class_ids=allowed_class_ids,
            class_names=dict(enumerate(self.class_names)),
            class_colors=contour_colors,
            overlay_alpha=overlay_alpha,
            min_contour_area=eff_contour_area,
            max_tags_per_class=1,
            erode_border=False,
        )

        # 4. Đồng bộ danh sách bệnh & trích khung tổng hợp theo đúng các lớp đã vẽ
        drawn_set = set(drawn_class_ids)
        detected_diseases = [
            self.class_names[i]
            for i in range(2, len(self.class_names))
            if i in drawn_set
        ]
        raw_boxes = extract_disease_boxes(
            mask=eval_mask,
            probs=probs,
            class_names=self.class_names,
            min_area=eff_box_area,
            merge_kernel_size=eff_merge_k,
        )
        boxes = prune_and_cap_boxes(
            raw_boxes,
            allowed_labels=set(detected_diseases),
            max_boxes=cfg["max_boxes"],
        )

        severity_level = cfg["level"]
        if has_leaf and not detected_diseases and adaptive:
            severity_level = "healthy"

        return {
            "segmentation_mask": eval_mask,
            "class_names": self.class_names,
            "has_leaf": has_leaf,
            "severity_level": severity_level,
            "diseased_area_ratio": total_ratio,
            "disease_breakdown": breakdown,
            "detected_diseases": detected_diseases,
            "num_drawn_regions": num_drawn_regions,
            "boxes": boxes,
            "annotated_image": annotated,
            "pixel_fractions": {
                name: float((eval_mask == idx).sum() / total_px)
                for idx, name in enumerate(self.class_names)
            },
        }
