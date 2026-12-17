"""Image validation and visualisation; no model preprocessing or training."""
from io import BytesIO
from pathlib import Path
import warnings

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError


# Prototype defaults, to be confirmed by the team before final integration.
MAX_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 16_000_000
HEALTHY_COLOR = (69, 145, 100)
DISEASE_COLOR = (197, 88, 59)


def decode_upload(data: bytes, name: str) -> Image.Image:
    if Path(name).suffix.lower() not in {".jpg", ".jpeg", ".png"}:
        raise ValueError("Chỉ hỗ trợ ảnh JPG, JPEG hoặc PNG.")
    if not data:
        raise ValueError("Tệp rỗng. Hãy chọn một ảnh khác.")
    if len(data) > MAX_BYTES:
        raise ValueError("Ảnh vượt quá giới hạn tạm thời 10 MB. Hãy chọn ảnh nhỏ hơn.")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(BytesIO(data)) as opened:
                if opened.format not in {"JPEG", "PNG"}:
                    raise ValueError("Nội dung tệp không phải ảnh JPEG/PNG hợp lệ.")
                if opened.width * opened.height > MAX_PIXELS:
                    raise ValueError("Ảnh vượt quá giới hạn tạm thời 16 triệu pixel.")
                opened.load()
                # Match the visible orientation of phone photos before inference.
                oriented = ImageOps.exif_transpose(opened)
                if "A" in oriented.getbands() or "transparency" in oriented.info:
                    rgba = oriented.convert("RGBA")
                    canvas = Image.new("RGBA", rgba.size, "white")
                    canvas.alpha_composite(rgba)
                    return canvas.convert("RGB")
                return oriented.convert("RGB")
    except (UnidentifiedImageError, OSError, SyntaxError, Image.DecompressionBombWarning,
            Image.DecompressionBombError) as exc:
        raise ValueError("Không đọc được ảnh. Tệp có thể bị hỏng hoặc quá lớn.") from exc


def validate_mask(mask: np.ndarray, image: Image.Image, labels=(0, 1, 2)) -> np.ndarray:
    mask = np.asarray(mask)
    if mask.ndim != 2 or mask.shape != (image.height, image.width):
        raise ValueError("Mặt nạ chưa cùng kích thước với ảnh gốc; không thể tô vùng bệnh chính xác.")
    if not np.isin(mask, labels).all():
        raise ValueError("Mặt nạ chứa nhãn phân đoạn không hợp lệ.")
    return mask.astype(np.uint8, copy=False)


def diseased_ratio(mask: np.ndarray) -> float | None:
    leaf = int(np.count_nonzero((mask == 1) | (mask == 2)))
    return int(np.count_nonzero(mask == 2)) / leaf if leaf else None


def make_overlay(image: Image.Image, mask: np.ndarray) -> Image.Image:
    mask = validate_mask(mask, image)
    pixels = np.asarray(image.convert("RGB")).astype(float).copy()
    for label, color in ((1, HEALTHY_COLOR), (2, DISEASE_COLOR)):
        pixels[mask == label] = .55 * pixels[mask == label] + .45 * np.array(color)
    return Image.fromarray(np.rint(pixels).astype(np.uint8))
