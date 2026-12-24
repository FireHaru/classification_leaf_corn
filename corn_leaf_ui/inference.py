"""Client for the corn leaf prediction API."""
from base64 import b64decode
from dataclasses import dataclass
from io import BytesIO
from math import isfinite
from os import getenv

import numpy as np
import requests
from PIL import Image

CLASS_NAMES = ("Healthy", "Common_Rust", "Gray_Leaf_Spot", "Blight")
DISEASE_MASK_LABELS = {"Common_Rust": 2, "Gray_Leaf_Spot": 3, "Blight": 4}
DISPLAY_NAMES = {
    "Healthy": "Chưa phát hiện bệnh",
    "Common_Rust": "Bệnh gỉ sắt thường",
    "Gray_Leaf_Spot": "Bệnh đốm lá xám",
    "Blight": "Bệnh cháy lá",
}


NO_RESULT_MESSAGES = {
    "not_corn": "Ảnh này không phải lá ngô nên ứng dụng không phân tích bệnh. Hãy chọn ảnh lá ngô.",
    "unsure": "Chưa chắc đây là lá ngô nên ứng dụng không kết luận bệnh. "
              "Hãy chụp lại gần hơn, rõ nét và đủ sáng.",
    "no_leaf": "Chưa xác định được lá ngô trong ảnh. Hãy chọn ảnh chụp lá ngô rõ nét.",
}


class NoLeafDetectedError(ValueError):
    """The image was not confirmed as a corn leaf or has no main leaf."""

    def __init__(self, message, status="no_leaf"):
        if status not in NO_RESULT_MESSAGES:
            raise ValueError("Trạng thái ảnh không hợp lệ.")
        super().__init__(message)
        self.status = status


@dataclass
class AnalysisInput:
    image: Image.Image
    name: str


@dataclass
class DetectedDisease:
    label: str
    score_pct: float
    area_pct: float


@dataclass
class AnalysisResult:
    disease_label: str
    confidence: float
    segmentation_mask: np.ndarray | None
    pathogen: str = "Unknown / chưa xác minh"  # retained for compatibility; not rendered
    probabilities: dict[str, float] | None = None
    diseases: tuple[DetectedDisease, ...] = ()
    disease_mask: np.ndarray | None = None


def decode_mask(encoded):
    with Image.open(BytesIO(b64decode(encoded, validate=True))) as mask_image:
        return np.array(mask_image)


def analyze(source: AnalysisInput) -> AnalysisResult:
    with BytesIO() as image_buffer:
        source.image.save(image_buffer, format="PNG")
        response = requests.post(
            getenv("CORN_PREDICTION_URL", "http://127.0.0.1:8000/predict"),
            files={"image": ("leaf.png", image_buffer.getvalue(), "image/png")},
            timeout=(5, 180),
        )

    response.raise_for_status()
    payload = response.json()
    if payload["status"] in NO_RESULT_MESSAGES:
        status = payload["status"]
        raise NoLeafDetectedError(NO_RESULT_MESSAGES[status], status)

    diseases = []
    for label in payload.get("active_diseases", []):
        if label not in DISEASE_MASK_LABELS:
            raise ValueError("Mã bệnh trong kết quả không hợp lệ.")
        stats = payload["disease_stats"][label]
        score_pct = float(stats["multi_prob_pct"])
        area_pct = float(stats["area_pct"])
        if any(not isfinite(value) or not 0 <= value <= 100 for value in (score_pct, area_pct)):
            raise ValueError("Điểm dự đoán hoặc diện tích vùng bệnh không hợp lệ.")
        diseases.append(DetectedDisease(label, score_pct, area_pct))

    disease_mask = payload.get("disease_mask_png_base64")

    return AnalysisResult(
        disease_label=payload["disease_label"],
        confidence=float(payload["confidence"]),
        segmentation_mask=decode_mask(payload["mask_png_base64"]),
        diseases=tuple(diseases),
        disease_mask=decode_mask(disease_mask) if disease_mask is not None else None,
    )
