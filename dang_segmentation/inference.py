"""Inference API for Linh's U-Net segmentation model."""
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageEnhance
from torchvision.transforms import functional as TF

from data import IMAGE_SIZE, MEAN, STD
from models import build_model


class SegmentationPredictor:
    """Load a checkpoint and return a 0/1/2 class map at source image size."""
    def __init__(self, checkpoint, device=None, contrast=1.05):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        if contrast <= 0:
            raise ValueError("contrast must be positive")
        self.contrast = float(contrast)
        saved = torch.load(checkpoint, map_location=self.device, weights_only=False)
        expected = ("background", "target_leaf", "diseased_region")
        if tuple(saved.get("class_names", ())) != expected:
            raise ValueError("Checkpoint must use classes 0=background, 1=target_leaf, 2=diseased_region")
        self.model = build_model(pretrained=False).to(self.device)
        self.model.load_state_dict(saved["state_dict"])
        self.model.eval()

    def predict_mask(self, image):
        """Accept a path or PIL image and return an H×W uint8 NumPy class map."""
        if isinstance(image, (str, Path)):
            with Image.open(image) as f:
                image = f.convert("RGB")
        else:
            image = image.convert("RGB")
        original_size = image.size
        if self.contrast != 1.0:
            image = ImageEnhance.Contrast(image).enhance(self.contrast)
        resized = image.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)
        tensor = TF.normalize(TF.to_tensor(resized), MEAN, STD).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            mask = self.model(tensor).argmax(1)[0].to(torch.uint8).cpu().numpy()
        mask = Image.fromarray(mask, mode="L").resize(original_size, Image.Resampling.NEAREST)
        return np.asarray(mask, dtype=np.uint8)

    __call__ = predict_mask


def make_overlay(image, mask, alpha=0.45):
    """Overlay target leaf in green and disease in red on a source RGB image."""
    image = image.convert("RGB")
    mask = np.asarray(mask, dtype=np.uint8)
    if mask.shape != (image.height, image.width):
        raise ValueError("Mask and image dimensions differ")
    base = np.asarray(image, dtype=np.float32)
    colors = np.zeros((*mask.shape, 3), dtype=np.float32)
    colors[mask == 1] = (40, 190, 70)
    colors[mask == 2] = (240, 45, 35)
    selected = mask > 0
    base[selected] = (1 - alpha) * base[selected] + alpha * colors[selected]
    return Image.fromarray(np.clip(base, 0, 255).astype(np.uint8), mode="RGB")


def colorize_mask(mask):
    """Render class IDs as visible colors: background black, leaf green, disease red."""
    mask = np.asarray(mask, dtype=np.uint8)
    if not np.isin(np.unique(mask), (0, 1, 2)).all():
        raise ValueError("Mask values must be 0, 1, or 2")
    palette = np.asarray(((20, 20, 20), (50, 205, 80), (245, 55, 45)), dtype=np.uint8)
    return Image.fromarray(palette[mask], mode="RGB")
