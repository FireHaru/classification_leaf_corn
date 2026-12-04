"""Kiểm định mask phân vùng (0/1/2), tính tỷ lệ vùng bệnh, nạp code Cường và hiển thị overlay."""
from __future__ import annotations

import hashlib
import importlib.util
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

try:
    from .config import CLASS_COLORS, CLASS_COLORS_5, CLASS_NAMES, DISEASE_FOLDER_TO_CLASS_5, get_class_spec
except ImportError:
    from config import CLASS_COLORS, CLASS_COLORS_5, CLASS_NAMES, DISEASE_FOLDER_TO_CLASS_5, get_class_spec

IMG_EXT = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}
MASK_SUFFIXES = ("_mask", "_gt", "_label")
ALLOWED_VALUES = {0, 1, 2}
TINY_DISEASE_FRACTION = 0.002
MIN_BACKGROUND_FRACTION = 0.01
STATUS_ORDER = {"FAIL": 0, "WARN": 1, "OK": 2}


def read_mask_array(mask_path: Path) -> np.ndarray:
    """Đọc mask từ file và giữ nguyên giá trị chỉ số lớp (an toàn cho cả PNG mode 'L' và 'P')."""
    with Image.open(mask_path) as m:
        arr = np.asarray(m)
    if arr.ndim != 2:
        raise ValueError(f"Mask phải là ảnh 1 kênh 2D, nhận shape {arr.shape} tại {mask_path}")
    return arr.astype(np.int64, copy=False)


def load_mask_pil(mask_path: Path) -> Image.Image:
    """Nạp mask thành PIL Image mode 'L' giữ nguyên đúng chỉ số {0, 1, 2} (không chuyển đổi màu palette)."""
    with Image.open(mask_path) as m:
        if m.mode == "L":
            return m.copy()
        arr = np.asarray(m)
    if arr.ndim != 2:
        raise ValueError(f"Mask phải là ảnh 1 kênh 2D, nhận shape {arr.shape} tại {mask_path}")
    return Image.fromarray(arr.astype(np.uint8), mode="L")


def remap_mask_for_num_classes(
    mask: np.ndarray,
    class_folder: str = "",
    num_classes: int = 3,
) -> np.ndarray:
    """Chuẩn hóa mảng nhãn mask theo chế độ 3 lớp (0/1/2) hoặc 5 lớp (0..4).

    - Với 3 lớp: gộp mọi lớp bệnh (>= 2) thành 2.
    - Với 5 lớp: giữ nguyên nếu mask đã có nhãn 3/4 (ảnh đa bệnh từ labeler);
      nếu mask chỉ có {0, 1, 2}, tự map nhãn 2 theo thư mục bệnh (2/3/4).
    """
    arr = np.asarray(mask, dtype=np.int64).copy()
    if num_classes == 3:
        arr[arr >= 2] = 2
        return arr
    if num_classes == 5:
        if np.any(arr >= 3):
            return arr
        if class_folder in DISEASE_FOLDER_TO_CLASS_5:
            arr[arr == 2] = DISEASE_FOLDER_TO_CLASS_5[class_folder]
            return arr
        if class_folder == "Healthy":
            arr[arr >= 2] = 1
            return arr
        if np.any(arr == 2):
            raise ValueError(
                f"Mask có nhãn 2 nhưng class_folder={class_folder!r} không thuộc {list(DISEASE_FOLDER_TO_CLASS_5)}"
            )
        return arr
    raise ValueError(f"Chỉ hỗ trợ num_classes=3 hoặc 5, nhận {num_classes}")


def disease_ratio(mask: np.ndarray) -> Optional[float]:
    """Tỷ lệ vùng bệnh = tổng pixel vùng bệnh (>= 2) / tổng pixel lá (>= 1).

    Hỗ trợ cả mask 3 lớp {0, 1, 2} và 5 lớp {0..4}. Không tính nền (0) vào mẫu số.
    """
    arr = np.asarray(mask)
    if arr.ndim != 2:
        raise ValueError(f"Mask phải là mảng 2D, nhận shape {arr.shape}")
    leaf = int((arr >= 1).sum())
    diseased = int((arr >= 2).sum())
    return float(diseased / leaf) if leaf > 0 else None


def disease_ratios_by_class(
    mask: np.ndarray,
    class_names: Sequence[str] = CLASS_NAMES,
) -> Dict[str, Optional[float]]:
    """Tính tỷ lệ diện tích trên phiến lá cho từng loại bệnh (chỉ số >= 2)."""
    arr = np.asarray(mask)
    if arr.ndim != 2:
        raise ValueError(f"Mask phải là mảng 2D, nhận shape {arr.shape}")
    leaf = int((arr >= 1).sum())
    if leaf == 0:
        return {name: None for name in class_names[2:]}
    return {
        name: float((arr == idx).sum() / leaf)
        for idx, name in enumerate(class_names)
        if idx >= 2
    }


def load_module_from_path(name: str, path: Path):
    path = Path(path)
    assert path.exists(), f"Không thấy {path}"
    parent_str = str(path.parent)
    if parent_str not in sys.path:
        sys.path.insert(0, parent_str)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_cuong_datasets(code_dir: Path):
    """Trả về module chứa make_loader, CLASSES từ gói bàn giao của Cường."""
    return load_module_from_path("cuong_datasets", Path(code_dir) / "datasets.py")


def key_of(path: Path, root: Path) -> str:
    s = str(Path(path).relative_to(root).with_suffix("")).replace("\\", "/")
    for suf in MASK_SUFFIXES:
        s = s.removesuffix(suf)
    return s


def index_files(root: Path) -> Dict[str, Path]:
    root = Path(root)
    return {
        key_of(p, root): p
        for p in sorted(root.rglob("*"))
        if p.is_file() and p.suffix.lower() in IMG_EXT
    }


def pair_files(image_dir: Path, mask_dir: Path):
    """Trả về (pairs, images_without_mask, masks_without_image)."""
    imgs, masks = index_files(image_dir), index_files(mask_dir)
    stem_count = Counter(Path(k).name for k in imgs)
    mask_by_stem = {Path(k).name: p for k, p in masks.items()}
    pairs: Dict[str, Tuple[Path, Path]] = {}
    unmatched: List[str] = []
    for k, ip in imgs.items():
        name = Path(k).name
        if k in masks:
            pairs[k] = (ip, masks[k])
        elif stem_count[name] == 1 and name in mask_by_stem:
            pairs[k] = (ip, mask_by_stem[name])
        else:
            unmatched.append(k)
    used = {mp for _, mp in pairs.values()}
    extra = sorted(k for k, p in masks.items() if p not in used)
    return pairs, unmatched, extra


def check_pair(
    image_path: Path,
    mask_path: Path,
    class_folder: str = "",
    healthy_folder: str = "Healthy",
) -> dict:
    issues: List[str] = []
    warns: List[str] = []

    with Image.open(mask_path) as m:
        fmt, mode, msize = m.format, m.mode, m.size
        arr = np.array(m)
    with Image.open(image_path) as im:
        isize = im.size

    vals = set(np.unique(arr).tolist())
    if fmt != "PNG":
        issues.append(f"định dạng {fmt}, cần PNG")
    if mode not in ("L", "P") or arr.ndim != 2:
        issues.append(f"chế độ {mode}, cần 1 kênh (L/P)")
    if 255 in vals and vals <= {0, 255}:
        issues.append("mask kiểu 0/255, cần 0/1/2")
    elif not vals <= ALLOWED_VALUES:
        issues.append(f"giá trị ngoài {{0,1,2}}: {sorted(vals - ALLOWED_VALUES)}")
    if msize != isize:
        issues.append(f"kích thước mask {msize} != ảnh {isize}")

    frac = {c: float((arr == c).sum()) / arr.size for c in (0, 1, 2)}
    if 1 not in vals:
        warns.append("không có lá khỏe")
    if class_folder:
        if class_folder == healthy_folder:
            if 2 in vals:
                warns.append(f"ảnh Healthy nhưng có nhãn 2 ({frac[2]:.2%})")
        elif 2 not in vals:
            warns.append("ảnh bệnh nhưng không có nhãn 2")
        elif frac[2] < TINY_DISEASE_FRACTION:
            warns.append(f"vùng bệnh rất nhỏ ({frac[2]:.3%})")
    if frac[0] < MIN_BACKGROUND_FRACTION:
        warns.append("gần như không có nền")

    status = "FAIL" if issues else ("WARN" if warns else "OK")
    return {
        "status": status,
        "issues": "; ".join(issues),
        "warn": "; ".join(warns),
        "values": sorted(vals),
        "bg": round(frac[0], 3),
        "healthy": round(frac[1], 3),
        "disease": round(frac[2], 3),
    }


def check_masks(image_dir: Path, mask_dir: Path, healthy_folder: str = "Healthy"):
    import pandas as pd

    image_dir, mask_dir = Path(image_dir), Path(mask_dir)
    pairs, _, _ = pair_files(image_dir, mask_dir)
    rows = []
    for key, (ip, mp) in pairs.items():
        cls = ip.parent.name if ip.parent != image_dir else ""
        row = {
            "key": key,
            "class_folder": cls,
            "image": str(ip.relative_to(image_dir)).replace("\\", "/"),
            "mask": str(mp.relative_to(mask_dir)).replace("\\", "/"),
        }
        row.update(check_pair(ip, mp, cls, healthy_folder))
        rows.append(row)
    cols = [
        "key", "class_folder", "image", "mask", "status",
        "issues", "warn", "values", "bg", "healthy", "disease",
    ]
    return pd.DataFrame(rows, columns=cols)


def select_pilot(df, n: int = 30, seed: int = 42) -> List[str]:
    rng = random.Random(seed)
    by_cls: Dict[str, List[str]] = {}
    for cls, g in df.groupby("class_folder", sort=True):
        names = g["image"].tolist()
        rng.shuffle(names)
        status = dict(zip(g["image"], g["status"]))
        by_cls[cls] = sorted(names, key=lambda x: STATUS_ORDER[status[x]])

    k = max(len(by_cls), 1)
    quota = {c: n // k for c in by_cls}
    for c in list(by_cls)[: n - sum(quota.values())]:
        quota[c] += 1
    chosen = [x for c, names in by_cls.items() for x in names[: quota[c]]]

    if len(chosen) < n:
        status = dict(zip(df["image"], df["status"]))
        rest = sorted(
            (x for x in df["image"] if x not in set(chosen)),
            key=lambda x: STATUS_ORDER[status[x]],
        )
        chosen += rest[: n - len(chosen)]
    return sorted(chosen)


def lesion_areas(mask: np.ndarray, label: int = 2) -> np.ndarray:
    from scipy import ndimage as ndi

    lab, n = ndi.label(np.asarray(mask) == label, structure=np.ones((3, 3), dtype=int))
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    return np.bincount(lab.ravel())[1:]


def lesion_stats(mask_path: Path, thresholds: Sequence[int] = (5, 10, 30)) -> dict:
    arr = read_mask_array(mask_path)
    areas = lesion_areas(arr)
    total = int(areas.sum())
    out = {"img_px": int(arr.size), "n_lesion": int(len(areas)), "n_single": int((areas == 1).sum())}
    for t in thresholds:
        small = areas[areas < t]
        out[f"n<{t}"] = int(len(small))
        out[f"%px<{t}"] = round(100 * small.sum() / total, 2) if total else 0.0
    return out


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def parse_checksums(checksum_file: Path) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for line in Path(checksum_file).read_text(encoding="utf-8", errors="replace").splitlines():
        parts = line.strip().split(None, 1)
        if len(parts) == 2:
            out[parts[1].lstrip("*").replace("\\", "/")] = parts[0].lower()
    return out


def verify_checksums(pkg_root: Path, files: Iterable[Path], checksum_file: Optional[Path] = None) -> dict:
    pkg_root = Path(pkg_root)
    expected = parse_checksums(checksum_file or pkg_root / "checksums.sha256")
    ok, bad, unlisted, total = 0, [], [], 0
    for p in files:
        total += 1
        rel = str(Path(p).relative_to(pkg_root)).replace("\\", "/")
        exp = expected.get(rel) or next((v for k, v in expected.items() if k.endswith(rel)), None)
        if exp is None:
            unlisted.append(rel)
        elif sha256_file(p) == exp:
            ok += 1
        else:
            bad.append(rel)
    return {"total": total, "ok": ok, "bad": bad, "unlisted": unlisted}


def check_manifest(manifest_csv: Path, pkg_root: Path) -> dict:
    import pandas as pd

    pkg_root = Path(pkg_root)
    man = pd.read_csv(manifest_csv)
    problems: List[str] = []
    good = 0
    for _, r in man.iterrows():
        ip, mp = pkg_root / r["image_path"], pkg_root / r["mask_path"]
        errs = []
        if not ip.exists():
            errs.append("thiếu ảnh")
        if not mp.exists():
            errs.append("thiếu mask")
        if ip.stem != str(r["image_id"]) or mp.stem != str(r["image_id"]):
            errs.append("image_id != tên file")
        if ip.parent.name != str(r["label"]):
            errs.append("label != thư mục lớp")
        if errs:
            problems.append(f"{r['image_id']}: {', '.join(errs)}")
        else:
            good += 1
    dup = int(man["image_id"].duplicated().sum())
    if dup:
        problems.append(f"{dup} image_id trùng")
    return {"rows": len(man), "ok": good, "problems": problems}


def colorize_mask(
    mask: np.ndarray,
    colors: Optional[Sequence[Tuple[int, int, int]]] = None,
) -> np.ndarray:
    arr = np.asarray(mask, dtype=np.int64)
    if colors is None:
        max_val = int(arr.max()) if arr.size else 0
        colors = CLASS_COLORS_5 if max_val >= len(CLASS_COLORS) else CLASS_COLORS
    palette = np.asarray(colors, dtype=np.uint8)
    return palette[arr]


def overlay(
    image: np.ndarray,
    mask: np.ndarray,
    colors: Optional[Sequence[Tuple[int, int, int]]] = None,
    alpha: float = 0.45,
) -> np.ndarray:
    color = colorize_mask(mask, colors).astype(np.float32)
    return (image.astype(np.float32) * (1.0 - alpha) + color * alpha).astype(np.uint8)


def show_side(items, colors=None, per_row: int = 2, alpha: float = 0.45, title_fn=None):
    import matplotlib.pyplot as plt

    n = len(items)
    rows = (n + per_row - 1) // per_row
    fig, axes = plt.subplots(rows, per_row * 2, figsize=(4.2 * per_row * 2, 4.2 * rows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for i, (title, img_path, mask_path) in enumerate(items):
        r, c = divmod(i, per_row)
        img = np.array(Image.open(Path(img_path)).convert("RGB"))
        msk = read_mask_array(Path(mask_path))
        axes[r, 2 * c].imshow(img)
        axes[r, 2 * c].set_title(title, fontsize=7)
        axes[r, 2 * c + 1].imshow(overlay(img, msk, colors, alpha))
        dr = disease_ratio(msk)
        dr_str = f"{dr:.1%}" if dr is not None else "N/A"
        axes[r, 2 * c + 1].set_title(
            title_fn(msk) if title_fn else f"tỷ lệ bệnh/lá: {dr_str}",
            fontsize=7,
        )
    fig.tight_layout()
    return fig
