"""Kiểm định mask phân vùng (0/1/2 hoặc 0..4), tính tỷ lệ vùng bệnh, nạp code Cường và hiển thị sắc nét."""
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
    from .config import CLASS_COLORS, CLASS_COLORS_5, CLASS_NAMES, CLASS_NAMES_5, DISEASE_FOLDER_TO_CLASS_5, get_class_spec
except ImportError:
    from config import CLASS_COLORS, CLASS_COLORS_5, CLASS_NAMES, CLASS_NAMES_5, DISEASE_FOLDER_TO_CLASS_5, get_class_spec

IMG_EXT = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}
MASK_SUFFIXES = ("_mask", "_gt", "_label")
ALLOWED_VALUES = {0, 1, 2}
TINY_DISEASE_FRACTION = 0.002
MIN_BACKGROUND_FRACTION = 0.01
STATUS_ORDER = {"FAIL": 0, "WARN": 1, "OK": 2}

# Alias dẫn xuất trực tiếp từ CLASS_COLORS_5 (nguồn màu 5 lớp duy nhất trong config.py)
HIGH_CONTRAST_COLORS_5: Dict[int, Tuple[int, int, int]] = dict(enumerate(CLASS_COLORS_5))

# Tên viết tắt thống nhất dùng cho nhãn hiển thị trên ảnh
SHORT_LABELS: Dict[str, str] = {
    "Common_Rust": "Rust",
    "Common Rust": "Rust",
    "Gray_Leaf_Spot": "GLS",
    "Gray Leaf Spot": "GLS",
    "Blight": "Blight",
}


def read_mask_array(mask_path: Path) -> np.ndarray:
    """Đọc mask từ file và giữ nguyên giá trị chỉ số lớp (an toàn cho cả PNG mode 'L' và 'P')."""
    with Image.open(mask_path) as m:
        arr = np.asarray(m)
    if arr.ndim != 2:
        raise ValueError(f"Mask phải là ảnh 1 kênh 2D, nhận shape {arr.shape} tại {mask_path}")
    return arr.astype(np.int64, copy=False)


def load_mask_pil(mask_path: Path) -> Image.Image:
    """Nạp mask thành PIL Image mode 'L' giữ nguyên đúng chỉ số {0, 1, 2, ...} (không chuyển đổi màu palette)."""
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
    if not path.exists():
        raise FileNotFoundError(f"Không thấy {path}")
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
    num_classes: int = 3,
) -> dict:
    if num_classes not in (3, 5):
        raise ValueError(f"Chỉ hỗ trợ num_classes=3 hoặc 5, nhận {num_classes}")

    allowed_values = set(range(num_classes))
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
        expected_str = "0/1/2" if num_classes == 3 else "0..4"
        issues.append(f"mask kiểu 0/255, cần {expected_str}")
    elif not vals <= allowed_values:
        issues.append(f"giá trị ngoài {sorted(allowed_values)}: {sorted(vals - allowed_values)}")
    if msize != isize:
        issues.append(f"kích thước mask {msize} != ảnh {isize}")

    bg_frac = float((arr == 0).sum()) / arr.size
    healthy_frac = float((arr == 1).sum()) / arr.size
    disease_frac = float((arr >= 2).sum()) / arr.size
    has_disease = any(v >= 2 for v in vals)

    if 1 not in vals:
        warns.append("không có lá khỏe")
    if class_folder:
        if class_folder == healthy_folder:
            if has_disease:
                warns.append(f"ảnh Healthy nhưng có nhãn bệnh ({disease_frac:.2%})")
        elif not has_disease:
            warns.append("ảnh bệnh nhưng không có nhãn bệnh")
        elif disease_frac < TINY_DISEASE_FRACTION:
            warns.append(f"vùng bệnh rất nhỏ ({disease_frac:.3%})")
    if bg_frac < MIN_BACKGROUND_FRACTION:
        warns.append("gần như không có nền")

    status = "FAIL" if issues else ("WARN" if warns else "OK")
    return {
        "status": status,
        "issues": "; ".join(issues),
        "warn": "; ".join(warns),
        "values": sorted(vals),
        "bg": round(bg_frac, 3),
        "healthy": round(healthy_frac, 3),
        "disease": round(disease_frac, 3),
    }


def check_masks(
    image_dir: Path,
    mask_dir: Path,
    healthy_folder: str = "Healthy",
    num_classes: int = 3,
):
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
        row.update(check_pair(ip, mp, cls, healthy_folder, num_classes=num_classes))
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
    if arr.size and (int(arr.min()) < 0 or int(arr.max()) >= len(palette)):
        raise ValueError(
            f"Giá trị mask nằm ngoài phạm vi bảng màu [0, {len(palette) - 1}]: "
            f"min={int(arr.min())}, max={int(arr.max())}"
        )
    return palette[arr]


def overlay(
    image: np.ndarray,
    mask: np.ndarray,
    colors: Optional[Sequence[Tuple[int, int, int]]] = None,
    alpha: float = 0.45,
    ignore_background: bool = True,
    disease_alpha: Optional[float] = None,
) -> np.ndarray:
    """Trộn màu lớp lên ảnh; giữ nguyên nền (mask == 0) và làm nổi bật rõ vùng bệnh (mask >= 2)."""
    out = np.asarray(image, dtype=np.uint8).copy()
    arr = np.asarray(mask)
    fg = (arr >= 1) if ignore_background else np.ones(arr.shape, dtype=bool)
    if not np.any(fg):
        return out

    color = colorize_mask(arr, colors).astype(np.float32)
    healthy_fg = fg & (arr < 2)
    disease_fg = fg & (arr >= 2)

    # Lá khỏe trộn dịu hơn (alpha * 0.7) còn vùng bệnh trộn đậm rõ hơn để tách bạch hoàn toàn khỏi màu lá
    eff_healthy_alpha = alpha * 0.65 if ignore_background else alpha
    eff_disease_alpha = min(0.75, alpha + 0.15) if disease_alpha is None else float(disease_alpha)

    if np.any(healthy_fg):
        out[healthy_fg] = np.clip(
            out[healthy_fg].astype(np.float32) * (1.0 - eff_healthy_alpha) + color[healthy_fg] * eff_healthy_alpha,
            0,
            255,
        ).astype(np.uint8)
    if np.any(disease_fg):
        out[disease_fg] = np.clip(
            out[disease_fg].astype(np.float32) * (1.0 - eff_disease_alpha) + color[disease_fg] * eff_disease_alpha,
            0,
            255,
        ).astype(np.uint8)
    return out


def show_side(items, colors=None, per_row: int = 2, alpha: float = 0.45, title_fn=None):
    import matplotlib.pyplot as plt

    n = len(items)
    rows = (n + per_row - 1) // per_row
    fig, axes = plt.subplots(rows, per_row * 2, figsize=(4.2 * per_row * 2, 4.2 * rows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for i, (title, img_path, mask_path) in enumerate(items):
        r, c = divmod(i, per_row)
        with Image.open(Path(img_path)) as im:
            img = np.array(im.convert("RGB"))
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


def extract_disease_boxes(
    mask: np.ndarray,
    probs: Optional[np.ndarray] = None,
    class_names: Optional[Sequence[str]] = None,
    min_area: Optional[int] = None,
    merge_kernel_size: Optional[int] = None,
) -> List[Dict[str, object]]:
    """Trích xuất bounding box cho từng cụm vùng bệnh (chỉ số >= 2) từ mask 3 lớp hoặc 5 lớp."""
    import cv2

    arr = np.asarray(mask, dtype=np.uint8)
    if arr.ndim != 2:
        raise ValueError(f"Mask phải là mảng 2D, nhận shape {arr.shape}")

    h, w = arr.shape
    min_dim = min(h, w)
    inferred_classes = (
        int(probs.shape[0])
        if (probs is not None and probs.ndim == 3)
        else (5 if (arr.size and int(arr.max()) >= 3) else 3)
    )
    if class_names is None:
        class_names = CLASS_NAMES_5 if inferred_classes >= 5 else CLASS_NAMES

    if min_area is None:
        min_area = max(25, int(round(0.0005 * h * w)))
    if merge_kernel_size is None:
        k = max(7, int(round(0.045 * min_dim)))
        merge_kernel_size = k if k % 2 == 1 else k + 1

    has_valid_probs = (
        probs is not None
        and probs.ndim == 3
        and probs.shape[1:] == (h, w)
    )

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (merge_kernel_size, merge_kernel_size)
    )
    boxes: List[Dict[str, object]] = []

    for cls_id in range(2, len(class_names)):
        binary = (arr == cls_id).astype(np.uint8)
        if int(binary.sum()) < min_area:
            continue

        open_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        cls_clean = cv2.morphologyEx(binary, cv2.MORPH_OPEN, open_k)

        merged = cv2.dilate(cls_clean, kernel, iterations=1)
        merged = merged & (arr >= 1).astype(np.uint8)
        num_labels, comp_map, stats, _ = cv2.connectedComponentsWithStats(
            merged, connectivity=8
        )
        raw_name = str(class_names[cls_id])
        display_label = "Diseased" if raw_name == "diseased_region" else raw_name.replace("_", " ")

        for comp_idx in range(1, num_labels):
            x, y, bw, bh, _ = stats[comp_idx]
            region_mask = (comp_map == comp_idx) & (binary == 1)
            true_area = int(region_mask.sum())
            if true_area < min_area:
                continue

            conf = float(probs[cls_id][region_mask].mean()) if has_valid_probs else None
            boxes.append({
                "class_id": int(cls_id),
                "label": display_label,
                "raw_class": raw_name,
                "bbox": (int(x), int(y), int(x + bw), int(y + bh)),
                "area_px": true_area,
                "confidence": conf,
            })

    boxes.sort(key=lambda item: (item["bbox"][1], item["bbox"][0]))
    return boxes


def _place_non_overlapping_tag(
    tx1: int,
    ty1: int,
    tag_w: int,
    tag_h: int,
    w_img: int,
    h_img: int,
    used_rects: List[Tuple[int, int, int, int]],
) -> Tuple[int, int]:
    """Đặt thẻ nhãn chữ không chồng đè lên các thẻ đã vẽ và luôn nằm gọn trong biên ảnh."""
    tx1 = max(2, min(tx1, max(2, w_img - tag_w - 2)))
    ty1 = max(2, min(ty1, max(2, h_img - tag_h - 2)))

    def _overlaps(x: int, y: int) -> bool:
        for ox1, oy1, ox2, oy2 in used_rects:
            if not (x + tag_w + 2 <= ox1 or x >= ox2 + 2 or y + tag_h + 2 <= oy1 or y >= oy2 + 2):
                return True
        return False

    if not _overlaps(tx1, ty1):
        return tx1, ty1

    step = tag_h + 4
    # Thử dịch xuống dưới trước, sau đó dịch lên trên
    for dy in range(step, h_img, step):
        cand_y = ty1 + dy
        if cand_y + tag_h <= h_img - 2 and not _overlaps(tx1, cand_y):
            return tx1, cand_y
        cand_y_up = ty1 - dy
        if cand_y_up >= 2 and not _overlaps(tx1, cand_y_up):
            return tx1, cand_y_up

    return tx1, ty1


def annotate_disease_contours(
    rgb_np: np.ndarray,
    mask: np.ndarray,
    allowed_class_ids: Sequence[int],
    class_names: Dict[int, str],
    class_colors: Dict[int, Tuple[int, int, int]],
    overlay_alpha: float = 0.25,
    min_contour_area: int = 16,
    max_tags_per_class: int = 1,
    erode_border: bool = False,
) -> Tuple[np.ndarray, List[int], int]:
    """Vẽ tô mờ nhẹ riêng vùng bệnh + viền contour sắc nét theo 2 vòng (không bỏ sót đốm nhỏ, không đè chữ).

    - Không bao giờ tô mờ lên vùng lá khỏe (`mask == 1`) hay nền (`mask == 0`).
    - Không dùng `MORPH_OPEN` làm biến mất các chấm gỉ sắt hoặc vệt mảnh; chỉ lọc nhiễu li ti qua `min_contour_area`.
    - Tự động chuyển sang nét mảnh (bỏ viền đen dày) khi có mật độ đốm nhỏ dày đặc để tránh làm tối mặt lá.
    - Nếu ổ bệnh nhỏ hơn kích thước thẻ chữ, tự đẩy thẻ chữ ra cạnh trên ổ để không che khuất vết bệnh.
    """
    import cv2

    canvas = np.asarray(rgb_np, dtype=np.uint8).copy()
    h_img, w_img = canvas.shape[:2]

    leaf = (mask >= 1).astype(np.uint8)
    if erode_border:
        erode_r = max(1, min(2, int(round(0.004 * min(h_img, w_img)))))
        erode_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erode_r * 2 + 1, erode_r * 2 + 1))
        inner_leaf = cv2.erode(leaf, erode_k, iterations=1)
        if inner_leaf.sum() == 0:
            inner_leaf = leaf
    else:
        inner_leaf = leaf

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = max(0.38, min(0.55, w_img / 1150.0))
    base_thick = max(2, min(3, w_img // 380))
    leaf_area = max(1, int(leaf.sum()))

    # Thu thập toàn bộ contour hợp lệ cho từng lớp bệnh (không chạy MORPH_OPEN ăn mòn vết mảnh)
    class_contours: Dict[int, List[np.ndarray]] = {}
    class_areas: Dict[int, List[float]] = {}
    for cid in allowed_class_ids:
        if cid < 2:
            continue
        cls_bin = ((mask == cid) & (inner_leaf > 0)).astype(np.uint8)
        if not np.any(cls_bin):
            continue

        contours, _ = cv2.findContours(cls_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        pairs: List[Tuple[float, np.ndarray]] = []
        for cnt in contours:
            area = float(cv2.contourArea(cnt))
            # contourArea của đốm 3x3 đôi khi nhỏ hơn số pixel thực -> dùng thêm bounding pixel fallback
            if area < min_contour_area:
                if len(cnt) < min_contour_area:
                    continue
                area = max(area, float(len(cnt)))
            eps = 0.0015 * cv2.arcLength(cnt, True)
            pairs.append((area, cv2.approxPolyDP(cnt, eps, True)))

        pairs.sort(key=lambda item: item[0], reverse=True)
        if pairs:
            class_areas[int(cid)] = [a for a, _ in pairs]
            class_contours[int(cid)] = [c for _, c in pairs]

    # Phủ màu tương phản cao (chỉ lên đúng pixel của các vùng bệnh được khoanh, giữ nguyên 100% độ nét lá khỏe)
    if overlay_alpha > 0.0:
        for cid in allowed_class_ids:
            cnts = class_contours.get(int(cid))
            if not cnts:
                continue
            region_mask = np.zeros((h_img, w_img), dtype=np.uint8)
            cv2.drawContours(region_mask, cnts, -1, 1, thickness=-1)
            region = (region_mask > 0) & (mask == cid)
            if np.any(region):
                color = np.array(class_colors[cid], dtype=np.float32)
                canvas[region] = np.clip(
                    canvas[region].astype(np.float32) * (1.0 - overlay_alpha) + color * overlay_alpha,
                    0,
                    255,
                ).astype(np.uint8)

    # VÒNG 1: Vẽ toàn bộ đường viền contour của mọi lớp bệnh
    drawn_class_ids: List[int] = []
    num_drawn_regions = 0
    for cid in allowed_class_ids:
        cnts = class_contours.get(int(cid))
        if not cnts:
            continue
        color = tuple(int(c) for c in class_colors[cid])
        areas = class_areas[int(cid)]
        median_area = float(np.median(areas))
        is_dense_tiny = len(cnts) > 25 and median_area < max(250.0, 0.001 * leaf_area)

        if is_dense_tiny:
            # Nhiều chấm nhỏ rải dày: vẽ nét màu mảnh sắc nét, tránh viền đen dày làm đen lá
            cv2.drawContours(canvas, cnts, -1, color, 1, cv2.LINE_AA)
        else:
            # Viền đen mảnh đệm ngoài + viền màu rực bên trong để nổi bật tuyệt đối
            cv2.drawContours(canvas, cnts, -1, (0, 0, 0), base_thick + 2, cv2.LINE_AA)
            cv2.drawContours(canvas, cnts, -1, color, base_thick, cv2.LINE_AA)

        drawn_class_ids.append(int(cid))
        num_drawn_regions += len(cnts)

    # VÒNG 2: Vẽ toàn bộ thẻ chữ lên lớp trên cùng (đẩy né ra ngoài nếu đốm nhỏ hơn thẻ chữ)
    used_tag_rects: List[Tuple[int, int, int, int]] = []
    for cid in drawn_class_ids:
        cnts = class_contours[cid]
        color = tuple(int(c) for c in class_colors[cid])
        short_name = SHORT_LABELS.get(class_names[cid], class_names[cid])
        cls_pct = (int(((mask == cid) & (inner_leaf > 0)).sum()) / leaf_area) * 100.0
        text = f"{short_name} ({cls_pct:.1f}%)"

        (tw, th), _ = cv2.getTextSize(text, font, font_scale, 1)
        tag_w, tag_h = tw + 10, th + 8

        for cnt in cnts[:max(1, max_tags_per_class)]:
            bx, by, bw, bh = cv2.boundingRect(cnt)
            if bw < tag_w * 1.2 or bh < tag_h * 1.5:
                # Ổ bệnh nhỏ -> đặt thẻ phía trên cạnh ngoài để không che chính vết bệnh
                raw_tx = bx + (bw - tag_w) // 2
                raw_ty = by - tag_h - 4 if (by - tag_h - 4) >= 2 else by + bh + 4
            else:
                m = cv2.moments(cnt)
                if m["m00"] > 0:
                    cx, cy = int(m["m10"] / m["m00"]), int(m["m01"] / m["m00"])
                else:
                    cx, cy = bx + bw // 2, by + bh // 2
                raw_tx, raw_ty = cx - tag_w // 2, cy - tag_h // 2

            tx1, ty1 = _place_non_overlapping_tag(
                raw_tx,
                raw_ty,
                tag_w,
                tag_h,
                w_img,
                h_img,
                used_tag_rects,
            )
            used_tag_rects.append((tx1, ty1, tx1 + tag_w, ty1 + tag_h))

            cv2.rectangle(canvas, (tx1, ty1), (tx1 + tag_w, ty1 + tag_h), color, -1)
            cv2.rectangle(canvas, (tx1, ty1), (tx1 + tag_w, ty1 + tag_h), (0, 0, 0), 1)
            lum = 0.299 * color[0] + 0.587 * color[1] + 0.114 * color[2]
            txt_color = (0, 0, 0) if lum > 155 else (255, 255, 255)
            cv2.putText(
                canvas,
                text,
                (tx1 + 5, ty1 + tag_h - 5),
                font,
                font_scale,
                txt_color,
                1,
                cv2.LINE_AA,
            )

    return canvas, drawn_class_ids, num_drawn_regions
