"""Dataset reader for the segmentation handoff manifest."""
import csv
from pathlib import Path
import random

import numpy as np
import torch
from PIL import Image, ImageEnhance
from torch.utils.data import Dataset, DataLoader
from torchvision.transforms import functional as TF

IMAGE_SIZE = 256
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
CLASS_NAMES = ("background", "target_leaf", "diseased_region")


def resolve_data_root(root=None):
    if root is not None:
        candidate = Path(root).expanduser().resolve()
        if not (candidate / "segmentation" / "manifest.csv").is_file():
            raise FileNotFoundError(f"Expected segmentation/manifest.csv under {candidate}")
        return candidate
    here = Path(__file__).resolve().parent
    project = here.parent
    candidates = [
        project / "Ban_Giao_Du_Lieu_Cuong_2026_11_21" / "Ban_Giao_Du_Lieu_Cuong_2026_11_21",
        project / "Ban_Giao_Du_Lieu_Cuong_2026_11_21",
    ]
    for candidate in candidates:
        if (candidate / "segmentation" / "manifest.csv").is_file():
            return candidate
    raise FileNotFoundError("Could not locate handoff data. Pass --data-root containing segmentation/manifest.csv")


class SegmentationDataset(Dataset):
    def __init__(self, root, split, image_size=IMAGE_SIZE, augment=False, require_reviewed=False, contrast=1.0):
        if split not in {"train", "validation", "test"}:
            raise ValueError(f"Invalid split: {split}")
        self.root = Path(root)
        self.split = split
        self.image_size = image_size
        self.augment = augment and split == "train"
        self.contrast = float(contrast)
        if self.contrast <= 0:
            raise ValueError("contrast must be positive")
        with (self.root / "segmentation" / "manifest.csv").open(encoding="utf-8-sig", newline="") as f:
            all_rows = [row for row in csv.DictReader(f) if row["split"] == split]
        rows = all_rows
        if require_reviewed:
            rows = [row for row in rows if row.get("review_status", "").lower() in {"approved", "reviewed", "đã duyệt"}]
        if not rows:
            if require_reviewed:
                statuses = sorted({row.get("review_status", "missing") or "missing" for row in all_rows})
                raise ValueError(
                    f"No reviewed segmentation samples in split={split}. "
                    f"Found {len(all_rows)} rows with review_status={statuses}. "
                    "Review/fix masks using the primary-leaf rule, then mark approved in segmentation/manifest.csv. "
                    "Use allow-pending only for a technical pilot, not for final metrics."
                )
            raise ValueError(f"No segmentation samples in split={split} under {self.root}")
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        image_path = self.root / row["image_path"]
        mask_path = self.root / row["mask_path"]
        with Image.open(image_path) as f:
            image = f.convert("RGB")
        if self.contrast != 1.0:
            image = ImageEnhance.Contrast(image).enhance(self.contrast)
        with Image.open(mask_path) as f:
            if f.mode != "L" or f.size != image.size:
                raise ValueError(f"Mask must be grayscale and match image size: {mask_path}")
            mask = f.copy()
        labels = np.unique(np.asarray(mask))
        if not np.isin(labels, (0, 1, 2)).all():
            raise ValueError(f"Mask has labels outside 0/1/2 at {mask_path}: {labels.tolist()}")

        image = image.resize((self.image_size, self.image_size), Image.Resampling.BILINEAR)
        mask = mask.resize((self.image_size, self.image_size), Image.Resampling.NEAREST)
        if self.augment:
            if random.random() < 0.5:
                image, mask = TF.hflip(image), TF.hflip(mask)
            if random.random() < 0.5:
                image, mask = TF.vflip(image), TF.vflip(mask)
        image = TF.normalize(TF.to_tensor(image), MEAN, STD)
        mask = torch.from_numpy(np.array(mask, dtype=np.int64, copy=True))
        return image, mask


def make_loader(root, split, batch_size=4, seed=2026, image_size=IMAGE_SIZE,
                augment=False, require_reviewed=False, contrast=1.0):
    dataset = SegmentationDataset(root, split, image_size, augment, require_reviewed, contrast)
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=(split == "train"),
                      num_workers=0, generator=generator, pin_memory=torch.cuda.is_available())
