"""Cấu hình toàn module segmentation: hằng số kiến trúc, seed, phân giải --data-root."""
from __future__ import annotations

import os
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional, Tuple, Union

import numpy as np
import torch

# ResNet34: bước giảm mẫu tích lũy và số kênh của 5 feature map (stem, f1, f2, f3, f4)
ENCODER_STRIDES: Tuple[int, ...] = (2, 4, 8, 16, 32)
ENCODER_CHANNELS: Tuple[int, ...] = (64, 64, 128, 256, 512)

# Chuẩn hóa ImageNet: bắt buộc khi dùng trọng số pretrained
IMAGENET_MEAN: Tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: Tuple[float, float, float] = (0.229, 0.224, 0.225)

# Quy ước nhãn thống nhất toàn nhóm: 0 = nền, 1 = lá khỏe, 2 = vùng bị bệnh
CLASS_NAMES: Tuple[str, ...] = ("background", "healthy_leaf", "diseased_region")
CLASS_COLORS: Tuple[Tuple[int, int, int], ...] = ((0, 0, 0), (0, 210, 90), (255, 30, 30))

# Chế độ 5 lớp — Bảng màu tương phản tối đa với nền lá xanh và đốm vàng/nâu:
# 0=nền, 1=lá khỏe (Xanh lá), 2=Common_Rust (Đỏ tươi), 3=Gray_Leaf_Spot (Xanh dương điện), 4=Blight (Tím hồng rực)
CLASS_NAMES_5: Tuple[str, ...] = ("background", "healthy_leaf", "Common_Rust", "Gray_Leaf_Spot", "Blight")
CLASS_COLORS_5: Tuple[Tuple[int, int, int], ...] = (
    (0, 0, 0),
    (0, 210, 90),
    (255, 30, 30),
    (0, 115, 255),
    (235, 0, 255),
)
DISEASE_FOLDER_TO_CLASS_5: Dict[str, int] = {
    "Common_Rust": 2,
    "Gray_Leaf_Spot": 3,
    "Blight": 4,
}


def get_class_spec(num_classes: int = 3) -> Tuple[Tuple[str, ...], Tuple[Tuple[int, int, int], ...]]:
    """Trả về (class_names, class_colors) theo chế độ 3 lớp hoặc 5 lớp."""
    if num_classes == 3:
        return CLASS_NAMES, CLASS_COLORS
    if num_classes == 5:
        return CLASS_NAMES_5, CLASS_COLORS_5
    raise ValueError(f"Chỉ hỗ trợ num_classes=3 hoặc 5, nhận {num_classes}")


MODULE_DIR = Path(__file__).resolve().parent
REPO_ROOT = MODULE_DIR.parent
DEFAULT_ARTIFACTS_DIR = MODULE_DIR / "artifacts"


def seed_everything(seed: int = 42, deterministic: bool = True) -> None:
    """Cố định seed cho Python, NumPy và PyTorch để tái lập thí nghiệm."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic


def resolve_data_root(data_root: Optional[Union[str, Path]] = None) -> Path:
    """Xác định thư mục dữ liệu bàn giao của Cường (nằm ngoài repository)."""
    if data_root is not None and str(data_root).strip():
        return Path(data_root).expanduser().resolve()

    env_root = os.environ.get("CORN_DATA_ROOT", "").strip()
    if env_root:
        return Path(env_root).expanduser().resolve()

    parent = REPO_ROOT.parent
    if parent.exists():
        for candidate in sorted(parent.iterdir()):
            if candidate.is_dir() and candidate != REPO_ROOT:
                if (candidate / "segmentation").is_dir():
                    return candidate.resolve()
                if (candidate / "images").is_dir() and (candidate / "masks").is_dir():
                    return candidate.resolve()

    return (parent / "data").resolve()


@dataclass(frozen=True)
class Config:
    data_root: Path = field(default_factory=resolve_data_root)
    out_dir: Path = DEFAULT_ARTIFACTS_DIR

    image_size: Tuple[int, int] = (256, 256)
    in_channels: int = 3
    class_names: Tuple[str, ...] = CLASS_NAMES
    class_colors: Tuple[Tuple[int, int, int], ...] = CLASS_COLORS

    pretrained: bool = True
    imagenet_mean: Tuple[float, float, float] = IMAGENET_MEAN
    imagenet_std: Tuple[float, float, float] = IMAGENET_STD
    decoder_channels: Tuple[int, ...] = (256, 128, 64, 32, 16)

    seed: int = 42

    @property
    def num_classes(self) -> int:
        return len(self.class_names)

    @classmethod
    def for_num_classes(cls, num_classes: int = 3, **kwargs) -> "Config":
        names, colors = get_class_spec(num_classes)
        return cls(class_names=names, class_colors=colors, **kwargs)

    @property
    def seg_dir(self) -> Path:
        sub = self.data_root / "segmentation"
        return sub if sub.is_dir() else self.data_root

    @property
    def image_dir(self) -> Path:
        return self.seg_dir / "images"

    @property
    def mask_dir(self) -> Path:
        return self.seg_dir / "masks"

    @property
    def code_dir(self) -> Path:
        return self.data_root / "code"

    def validate(self) -> "Config":
        if self.in_channels != 3:
            raise ValueError("ResNet34 pretrained yêu cầu 3 kênh đầu vào")
        if len(self.class_colors) != self.num_classes:
            raise ValueError("class_colors phải khớp class_names")
        if len(self.decoder_channels) != len(ENCODER_STRIDES):
            raise ValueError("Số khối decoder phải bằng số feature map của encoder")
        total_stride = ENCODER_STRIDES[-1]
        if not all(s % total_stride == 0 for s in self.image_size):
            raise ValueError(f"image_size {self.image_size} phải chia hết cho {total_stride}")
        return self

    def summary(self) -> None:
        h, w = self.image_size
        print(f"Data root    : {self.data_root}")
        print(f"Seg dir      : {self.seg_dir} (images={self.image_dir.exists()}, masks={self.mask_dir.exists()})")
        print(f"Output dir   : {self.out_dir}")
        print(f"Input        : {self.in_channels}x{h}x{w}")
        print(f"Classes      : {dict(enumerate(self.class_names))}")
        print(f"Pretrained   : {self.pretrained} (ImageNet)")
        print(f"Feature maps : {[(h // s, w // s) for s in ENCODER_STRIDES]}")
        print(f"Decoder      : {self.decoder_channels}")
