"""UI data contract and a labelled, deterministic demo. No model inference yet."""
from dataclasses import dataclass

import numpy as np
from PIL import Image


CLASS_NAMES = ("Healthy", "Common_Rust", "Gray_Leaf_Spot", "Blight")
DISPLAY_NAMES = {name: name.replace("_", " ") for name in CLASS_NAMES}


class InferenceNotConnectedError(RuntimeError):
    """An uploaded image has no real prediction in this UI-only milestone."""


@dataclass
class AnalysisInput:
    image: Image.Image
    name: str
    sample_class: str | None = None


@dataclass
class AnalysisResult:
    # Names follow the existing integrated_predict output where possible.
    disease_label: str
    confidence: float
    segmentation_mask: np.ndarray | None
    simulated: bool
    pathogen: str = "Unknown / chưa xác minh"


def make_sample(class_name: str) -> AnalysisInput:
    """Generate a schematic leaf fixture, not a dataset image or disease example."""
    if class_name not in CLASS_NAMES:
        raise ValueError("Unknown sample class")
    width, height = 640, 480
    yy, xx = np.mgrid[:height, :width]
    u = (xx - width / 2) * .88 + (yy - height / 2) * .48
    v = -(xx - width / 2) * .48 + (yy - height / 2) * .88
    leaf = (u / 276) ** 2 + (v / 83) ** 2 < 1
    array = np.empty((height, width, 3), dtype=np.uint8)
    array[:] = (235, 232, 218)
    tone = np.clip(1 - np.abs(v) / 125, .3, 1)
    for channel, base in enumerate((63, 126, 72)):
        array[:, :, channel][leaf] = (base * tone[leaf] + 18).astype(np.uint8)
    veins = (np.abs(v) < 2) | (np.abs((u + 1.3 * v) % 32 - 16) < 1)
    array[leaf & veins] = (120, 157, 91)
    disease = _sample_mask(class_name) == 2
    array[disease] = (156, 86, 49)
    return AnalysisInput(Image.fromarray(array), f"minh-hoa-{class_name.lower()}.png", class_name)


def _sample_mask(class_name: str) -> np.ndarray:
    yy, xx = np.mgrid[:480, :640]
    u = (xx - 320) * .88 + (yy - 240) * .48
    v = -(xx - 320) * .48 + (yy - 240) * .88
    leaf = (u / 276) ** 2 + (v / 83) ** 2 < 1
    disease = np.zeros_like(leaf)
    # Geometric fixtures exercise labels, overlay and zero/nonzero ratio states.
    # Their shapes are deliberately schematic, not pathology annotations.
    if class_name == "Common_Rust":
        disease = ((u + 270) % 57 - 28) ** 2 / 8**2 + ((v + 90) % 35 - 17) ** 2 / 5**2 < 1
    elif class_name == "Gray_Leaf_Spot":
        disease = (np.abs((u + 280) % 100 - 50) < 24) & (np.abs((v + 85) % 48 - 24) < 7)
    elif class_name == "Blight":
        disease = ((u - 35) / 135) ** 2 + ((v + 5) / 37) ** 2 < 1
    mask = leaf.astype(np.uint8)
    mask[leaf & disease] = 2
    return mask


def analyze(source: AnalysisInput) -> AnalysisResult:
    """Single replaceable entry point. Never invent a result for an upload.

    Future adapter: call the team's integrated_predict with the original RGB
    image and validate its output here. A real result must use simulated=False.
    Mask must be mapped back to the original frame before UI rendering.
    """
    if source.sample_class is None:
        raise InferenceNotConnectedError("Pipeline chưa được kết nối.")
    confidence = dict(zip(CLASS_NAMES, (.96, .912, .887, .934)))[source.sample_class]
    return AnalysisResult(source.sample_class, confidence, _sample_mask(source.sample_class), True)
