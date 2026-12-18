"""Pure presentation helpers; no model preprocessing or inference."""
from dataclasses import dataclass
from io import BytesIO
import math

import numpy as np
from PIL import Image

from images import HEALTHY_COLOR, DISEASE_COLOR, validate_mask
from inference import AnalysisResult, CLASS_NAMES, DISEASE_MASK_LABELS, DetectedDisease

BACKGROUND_COLOR = (30, 39, 35)
LESION_COLOR = (235, 112, 44)
DISEASE_COLORS = {
    "Common_Rust": LESION_COLOR,
    "Gray_Leaf_Spot": (68, 131, 237),
    "Blight": (220, 67, 148),
}


@dataclass
class ResultView:
    label: str
    confidence: float
    diseases: tuple[DetectedDisease, ...]
    has_disease_mask: bool
    area_pct: float | None
    area_note: str
    output_png: bytes | None

    @property
    def no_detection(self):
        return self.label == "Healthy" and not self.diseases


def prepare_result(image: Image.Image, result: AnalysisResult) -> ResultView:
    if (result.disease_label not in CLASS_NAMES or not math.isfinite(result.confidence)
            or not 0 <= result.confidence <= 1):
        raise ValueError("Kết quả phân loại không hợp lệ.")
    validate_probabilities(result.probabilities, result.disease_label, result.confidence)

    disease_mask = result.disease_mask
    mask = result.segmentation_mask
    area_pct = None
    overlay = None
    area_note = "Chưa có mặt nạ phân đoạn."
    if result.disease_label == "Healthy" and not result.diseases:
        if disease_mask is not None:
            validate_mask(disease_mask, image, (0, 1))
        elif mask is not None:
            validate_mask(mask, image)
        area_note = "Chỉ tính diện tích cho bệnh được phát hiện."
    elif disease_mask is not None:
        colors = {
            DISEASE_MASK_LABELS[disease.label]: DISEASE_COLORS[disease.label]
            for disease in result.diseases
        }
        overlay = lesion_overlay(image, disease_mask, colors)
        area_pct = sum(disease.area_pct for disease in result.diseases)
        area_note = "Tổng diện tích các bệnh phát hiện trên lá"
    elif mask is not None:
        overlay = lesion_overlay(image, mask)
        ratio = pixel_statistics(mask, image)["diseased_area_ratio"]
        if ratio is None:
            area_note = "Chưa xác định được phần lá."
        else:
            area_pct = ratio * 100
            area_note = "Diện tích vùng bệnh trên toàn lá"

    output_png = None
    if overlay is not None:
        with BytesIO() as buffer:
            overlay.save(buffer, format="PNG", compress_level=3)
            output_png = buffer.getvalue()
    return ResultView(result.disease_label, result.confidence, result.diseases,
                      disease_mask is not None, area_pct, area_note, output_png)


def lesion_overlay(image, mask, colors=None):
    """Blend the color of each lesion class over the original image."""
    if colors is None:
        colors = {2: LESION_COLOR}
    mask = validate_mask(mask, image, (0, 1, *colors))
    pixels = np.asarray(image.convert("RGB")).copy()
    for label, color in colors.items():
        lesions = mask == label
        pixels[lesions] = np.rint(.35 * pixels[lesions] + .65 * np.array(color)).astype(np.uint8)
    return Image.fromarray(pixels)


def validate_probabilities(probabilities, label, confidence):
    """Accept the real classifier's four-class softmax output, if provided."""
    if probabilities is None:
        return None
    if set(probabilities) != set(CLASS_NAMES):
        raise ValueError("Phân bố dự đoán phải có đúng bốn nhãn phân loại.")
    try:
        values = {name: float(probabilities[name]) for name in CLASS_NAMES}
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError("Phân bố dự đoán không hợp lệ.") from exc
    if (any(not math.isfinite(v) or not 0 <= v <= 1 for v in values.values())
            or not math.isclose(sum(values.values()), 1.0, abs_tol=1e-5)
            or not math.isclose(values[label], confidence, abs_tol=1e-5)
            or values[label] < max(values.values()) - 1e-5):
        raise ValueError("Phân bố dự đoán không nhất quán với nhãn và độ tin cậy.")
    return values


def mask_image(mask, image):
    mask = validate_mask(mask, image)
    palette = np.array([BACKGROUND_COLOR, HEALTHY_COLOR, DISEASE_COLOR], dtype=np.uint8)
    return Image.fromarray(palette[mask])


def pixel_statistics(mask, image):
    """Count the final 3-class mask; denominators are explicit."""
    mask = validate_mask(mask, image)
    background, healthy, diseased = (int(n) for n in np.bincount(mask.ravel(), minlength=3))
    total = background + healthy + diseased
    leaf = healthy + diseased
    return {"background": background, "healthy": healthy, "diseased": diseased,
            "total": total, "leaf": leaf,
            "diseased_area_ratio": diseased / leaf if leaf else None}
