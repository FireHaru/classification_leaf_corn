"""Client for the corn leaf prediction API."""
from base64 import b64decode
from dataclasses import dataclass
from io import BytesIO
from os import getenv

import numpy as np
import requests
from PIL import Image

CLASS_NAMES = ("Healthy", "Common_Rust", "Gray_Leaf_Spot", "Blight")
DISPLAY_NAMES = {
    "Healthy": "Lá khỏe",
    "Common_Rust": "Bệnh gỉ sắt thường",
    "Gray_Leaf_Spot": "Bệnh đốm lá xám",
    "Blight": "Bệnh cháy lá",
}


class NoLeafDetectedError(ValueError):
    """The model found no main leaf in the uploaded image."""


@dataclass
class AnalysisInput:
    image: Image.Image
    name: str


@dataclass
class AnalysisResult:
    disease_label: str
    confidence: float
    segmentation_mask: np.ndarray | None
    pathogen: str = "Unknown / chưa xác minh"  # retained for compatibility; not rendered
    probabilities: dict[str, float] | None = None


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
    if payload["status"] == "no_leaf":
        raise NoLeafDetectedError("Chưa xác định được vùng lá. Hãy thử ảnh rõ hơn.")

    mask_bytes = b64decode(payload["mask_png_base64"], validate=True)
    with Image.open(BytesIO(mask_bytes)) as mask_image:
        mask = np.array(mask_image)

    return AnalysisResult(
        disease_label=payload["disease_label"],
        confidence=float(payload["confidence"]),
        segmentation_mask=mask,
    )
