"""Single-image segmentation interface matching dang_classification/inference.py."""
from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Dict, Optional, Tuple, Union

import numpy as np
import torch
from PIL import Image

try:
    import cv2
except ImportError:
    cv2 = None

try:
    from .config import CLASS_NAMES, IMAGENET_MEAN, IMAGENET_STD, get_class_spec
    from .masks import disease_ratio, disease_ratios_by_class
    from .models import build_model
except ImportError:
    from config import CLASS_NAMES, IMAGENET_MEAN, IMAGENET_STD, get_class_spec
    from masks import disease_ratio, disease_ratios_by_class
    from models import build_model


def _should_keep_component(
    area: int,
    leaf_hits: int,
    border_pixels: int,
    has_healthy_leaf: bool,
    min_leaf_contact: float,
    min_area: int,
    large_lesion_area: int,
    min_standalone_area: int,
) -> bool:
    """Quyết định giữ hay loại một cụm liên thông lớp bệnh (2)."""
    if area < min_area:
        return False
    if not has_healthy_leaf:
        # Ảnh lá bệnh nặng toàn phần (không còn lá khỏe): giữ mảng bệnh lớn, chỉ lọc nhiễu nhỏ.
        return area >= min_standalone_area
    if border_pixels == 0:
        return True
    if area >= large_lesion_area and leaf_hits > 0:
        # Vết bệnh lớn ở đầu/mép lá có thể tiếp giáp nền nhiều hơn lá khỏe: chỉ cần chạm lá khỏe là giữ.
        return True
    return (leaf_hits / border_pixels) >= min_leaf_contact


def filter_lesions_on_leaf(
    mask: np.ndarray,
    min_leaf_contact: float = 0.35,
    min_area: int = 3,
    large_lesion_area: int = 150,
    min_standalone_area: int = 64,
) -> np.ndarray:
    """Loại bỏ các cụm dự đoán vùng bệnh (>= 2) trôi nổi ngoài nền mà không bám phiến lá khỏe (1)."""
    cleaned = mask.copy()
    healthy = cleaned == 1
    diseased = cleaned >= 2

    if not np.any(diseased):
        return cleaned

    has_healthy = bool(np.any(healthy))

    if cv2 is not None:
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            diseased.astype(np.uint8), connectivity=8
        )
        kernel = np.ones((3, 3), np.uint8)
        for comp_id in range(1, num_labels):
            area = int(stats[comp_id, cv2.CC_STAT_AREA])
            comp_mask = labels == comp_id
            if not has_healthy:
                if not _should_keep_component(
                    area, 0, 0, False, min_leaf_contact, min_area, large_lesion_area, min_standalone_area
                ):
                    cleaned[comp_mask] = 0
                continue
            dilated = cv2.dilate(comp_mask.astype(np.uint8), kernel, iterations=1) == 1
            border = dilated & (~comp_mask)
            border_pixels = int(border.sum())
            leaf_hits = int(healthy[border].sum()) if border_pixels > 0 else 0
            if not _should_keep_component(
                area, leaf_hits, border_pixels, True, min_leaf_contact, min_area, large_lesion_area, min_standalone_area
            ):
                cleaned[comp_mask] = 0
        return cleaned

    return _filter_lesions_numpy(
        cleaned,
        healthy,
        diseased,
        has_healthy,
        min_leaf_contact,
        min_area,
        large_lesion_area,
        min_standalone_area,
    )


def _filter_lesions_numpy(
    cleaned: np.ndarray,
    healthy: np.ndarray,
    diseased: np.ndarray,
    has_healthy: bool,
    min_leaf_contact: float,
    min_area: int,
    large_lesion_area: int,
    min_standalone_area: int,
) -> np.ndarray:
    """Nhánh fallback thuần NumPy (8-liên thông) dùng chung quy tắc với nhánh OpenCV."""
    h, w = diseased.shape
    visited = np.zeros((h, w), dtype=bool)
    ys, xs = np.nonzero(diseased)
    for sy, sx in zip(ys.tolist(), xs.tolist()):
        if visited[sy, sx]:
            continue
        comp = []
        border_set = set()
        q = deque([(sy, sx)])
        visited[sy, sx] = True
        while q:
            cy, cx = q.popleft()
            comp.append((cy, cx))
            for dy in (-1, 0, 1):
                ny = cy + dy
                if ny < 0 or ny >= h:
                    continue
                for dx in (-1, 0, 1):
                    if dy == 0 and dx == 0:
                        continue
                    nx = cx + dx
                    if nx < 0 or nx >= w:
                        continue
                    if diseased[ny, nx]:
                        if not visited[ny, nx]:
                            visited[ny, nx] = True
                            q.append((ny, nx))
                    else:
                        border_set.add((ny, nx))

        border_pixels = len(border_set)
        leaf_hits = sum(1 for by, bx in border_set if healthy[by, bx]) if (has_healthy and border_pixels) else 0
        if not _should_keep_component(
            len(comp), leaf_hits, border_pixels, has_healthy, min_leaf_contact, min_area, large_lesion_area, min_standalone_area
        ):
            for py, px in comp:
                cleaned[py, px] = 0

    return cleaned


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


def predict_batch_masks(model: torch.nn.Module, x: torch.Tensor, use_tta: bool = False) -> np.ndarray:
    """Suy luận batch tensor [B, 3, H, W] ra mảng nhãn [B, H, W] uint8 (hỗ trợ TTA lật ngang/dọc)."""
    with torch.inference_mode():
        if not use_tta:
            preds = model(x).argmax(dim=1)
        else:
            probs = torch.softmax(model(x), dim=1)
            probs_h = torch.flip(torch.softmax(model(torch.flip(x, dims=[-1])), dim=1), dims=[-1])
            probs_v = torch.flip(torch.softmax(model(torch.flip(x, dims=[-2])), dim=1), dims=[-2])
            preds = ((probs + probs_h + probs_v) / 3.0).argmax(dim=1)
        return preds.to(torch.uint8).cpu().numpy()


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
        merge_diseases_on_call: bool = False,
        use_tta: bool = False,
    ):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.filter_background_noise = filter_background_noise
        self.merge_diseases_on_call = merge_diseases_on_call
        self.use_tta = use_tta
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

    def predict(
        self,
        image: Union[str, Path, Image.Image],
        merge_diseases: bool = False,
        use_tta: Optional[bool] = None,
    ) -> np.ndarray:
        """Nhận đường dẫn hoặc ảnh PIL RGB; trả về mask 2D uint8 (H, W) theo 3 hoặc 5 lớp."""
        rgb = self._load_rgb(image)
        orig_w, orig_h = rgb.size
        x = self.transform(rgb).unsqueeze(0).to(self.device)
        tta_flag = self.use_tta if use_tta is None else bool(use_tta)
        pred_small = predict_batch_masks(self.model, x, use_tta=tta_flag)[0]

        if self.filter_background_noise:
            pred_small = filter_lesions_on_leaf(pred_small)

        if merge_diseases and self.num_classes > 3:
            pred_small = np.where(pred_small >= 2, np.uint8(2), pred_small)

        if pred_small.shape != (orig_h, orig_w):
            pred_pil = Image.fromarray(pred_small, mode="L").resize(
                (orig_w, orig_h), resample=Image.NEAREST
            )
            return np.asarray(pred_pil, dtype=np.uint8)
        return pred_small

    def __call__(self, image: Union[str, Path, Image.Image]) -> np.ndarray:
        """Cho phép truyền trực tiếp instance `CornLeafSegmenter` làm `segmenter` trong `integrated_predict`."""
        return self.predict(image, merge_diseases=self.merge_diseases_on_call)

    def predict_with_details(
        self,
        image: Union[str, Path, Image.Image],
        use_tta: Optional[bool] = None,
    ) -> Dict[str, object]:
        """Trả về mask kèm tỷ lệ vùng bệnh tổng và theo từng loại bệnh phục vụ kiểm thử và UI."""
        mask = self.predict(image, use_tta=use_tta)
        total_px = mask.size
        return {
            "segmentation_mask": mask,
            "class_names": self.class_names,
            "diseased_area_ratio": disease_ratio(mask),
            "disease_breakdown": disease_ratios_by_class(mask, self.class_names),
            "pixel_fractions": {
                name: float((mask == idx).sum() / total_px)
                for idx, name in enumerate(self.class_names)
            },
        }