"""Module phân đoạn vùng bệnh trên lá ngô (U-Net + ResNet34)."""
from .config import CLASS_COLORS, CLASS_COLORS_5, CLASS_NAMES, CLASS_NAMES_5, Config, get_class_spec, resolve_data_root, seed_everything
from .inference import CornLeafSegmenter
from .masks import disease_ratio, disease_ratios_by_class
from .models import UNetResNet34, build_model

__all__ = [
    "CLASS_COLORS",
    "CLASS_COLORS_5",
    "CLASS_NAMES",
    "CLASS_NAMES_5",
    "Config",
    "CornLeafSegmenter",
    "UNetResNet34",
    "build_model",
    "disease_ratio",
    "disease_ratios_by_class",
    "get_class_spec",
    "resolve_data_root",
    "seed_everything",
]
