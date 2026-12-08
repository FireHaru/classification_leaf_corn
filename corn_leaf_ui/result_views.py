"""Pure presentation helpers; no model preprocessing or inference."""
import math

import numpy as np
from PIL import Image

from images import HEALTHY_COLOR, DISEASE_COLOR, validate_mask
from inference import CLASS_NAMES

BACKGROUND_COLOR = (30, 39, 35)
LESION_COLOR = (235, 112, 44)


def lesion_overlay(image, mask):
    """Highlight only lesions; preserve the healthy leaf and background exactly."""
    mask = validate_mask(mask, image)
    pixels = np.asarray(image.convert("RGB")).copy()
    lesions = mask == 2
    pixels[lesions] = np.rint(.35 * pixels[lesions] + .65 * np.array(LESION_COLOR)).astype(np.uint8)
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
