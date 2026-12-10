"""Hậu xử lý mask phân vùng lá ngô: tách tiền cảnh rembg, lọc phiến lá chính, lọc đốm bệnh và hộp thích nghi."""
from __future__ import annotations

import threading
from collections import deque
from typing import Dict, List, Optional, Set

import numpy as np
from PIL import Image

try:
    import cv2
except ImportError:
    cv2 = None

DEFAULT_ALPHA_THRESH: int = 80
_REMBG_SESSIONS: Dict[str, object] = {}
_REMBG_LOCK = threading.Lock()


def _get_rembg_session(model_name: str):
    """Lấy hoặc khởi tạo session rembg theo từng model_name (an toàn đa luồng)."""
    from rembg import new_session

    with _REMBG_LOCK:
        session = _REMBG_SESSIONS.get(model_name)
        if session is None:
            session = new_session(model_name)
            _REMBG_SESSIONS[model_name] = session
        return session


def extract_foreground_mask(
    rgb: Image.Image,
    model_name: str = "isnet-general-use",
    alpha_thresh: int = DEFAULT_ALPHA_THRESH,
    dilate_px: Optional[int] = None,
    min_fg_fraction: float = 0.03,
) -> Optional[np.ndarray]:
    """Tách chủ thể tiền cảnh bằng rembg."""
    try:
        from rembg import remove
    except ImportError:
        return None

    session = _get_rembg_session(model_name)
    alpha = np.asarray(remove(rgb, session=session, only_mask=True), dtype=np.uint8)
    fg = (alpha >= alpha_thresh).astype(np.uint8)
    if float(fg.mean()) < min_fg_fraction:
        return None

    h, w = fg.shape[:2]
    eff_dilate = (
        max(3, min(8, int(round(0.01 * min(h, w)))))
        if dilate_px is None
        else int(dilate_px)
    )
    if cv2 is not None and eff_dilate > 0:
        k = eff_dilate * 2 + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        fg = cv2.dilate(fg, kernel, iterations=1)
    return fg > 0


def apply_foreground_filter(
    rgb: Image.Image,
    mask: np.ndarray,
    model_name: str = "isnet-general-use",
    alpha_thresh: int = DEFAULT_ALPHA_THRESH,
    dilate_px: Optional[int] = None,
    min_keep_leaf_ratio: float = 0.35,
) -> np.ndarray:
    """Áp rembg cho ảnh ngoài đồng; bỏ qua ảnh nền đen và ảnh chụp cận cảnh kín khung."""
    leaf = mask >= 1
    leaf_pixels = int(leaf.sum())
    if leaf_pixels == 0:
        return mask

    arr = np.asarray(rgb, dtype=np.uint8)

    # Khóa 1: Ảnh đã tách nền đen sẵn (PlantVillage) -> bỏ qua rembg
    is_black = np.all(arr <= 15, axis=-1)
    border_black = np.concatenate([
        is_black[0, :], is_black[-1, :], is_black[:, 0], is_black[:, -1]
    ])
    if float(is_black.mean()) >= 0.08 and float(border_black.mean()) >= 0.20:
        return mask

    # Khóa 2: Ảnh chụp cận cảnh kín lá -> bỏ qua rembg
    # Yêu cầu healthy_ratio >= 0.45 đi kèm border_green_ratio >= 0.75 để tránh tắt oan rembg khi nền là bokeh xanh
    healthy_ratio = float((mask == 1).mean())
    border_rgb = np.concatenate([
        arr[0, :, :], arr[-1, :, :], arr[:, 0, :], arr[:, -1, :]
    ], axis=0)
    r = border_rgb[:, 0].astype(int)
    g = border_rgb[:, 1].astype(int)
    b = border_rgb[:, 2].astype(int)
    border_green_ratio = float(((g >= r) & (g > b) & (g >= 40)).mean())
    if healthy_ratio >= 0.70 or (border_green_ratio >= 0.75 and healthy_ratio >= 0.45):
        return mask

    fg_mask = extract_foreground_mask(
        rgb, model_name=model_name, alpha_thresh=alpha_thresh, dilate_px=dilate_px
    )
    if fg_mask is None:
        return mask

    if fg_mask.shape != mask.shape:
        fg_mask = np.asarray(
            Image.fromarray((fg_mask.astype(np.uint8) * 255), mode="L").resize(
                (mask.shape[1], mask.shape[0]), resample=Image.NEAREST
            ),
            dtype=np.uint8,
        ) > 0

    # Khóa 3: Nếu rembg cắt mất quá 65% vùng lá U-Net nhận ra -> hủy rembg
    if int((leaf & fg_mask).sum()) < int(min_keep_leaf_ratio * leaf_pixels):
        return mask

    out = mask.copy()
    out[~fg_mask] = 0
    return out


def filter_main_leaf(
    mask: np.ndarray,
    min_leaf_fraction: float = 0.02,
    keep_secondary_ratio: float = 0.20,
    open_kernel_ratio: float = 0.015,
) -> np.ndarray:
    """Giữ lại phiến lá chính và loại bỏ các mảng rêu/cỏ/thân cây xanh rời rạc ở nền."""
    arr = np.asarray(mask, dtype=np.uint8)
    leaf_bin = (arr >= 1).astype(np.uint8)
    if int(leaf_bin.sum()) == 0 or cv2 is None:
        return arr.copy()

    h, w = arr.shape
    k = max(3, int(round(min(h, w) * open_kernel_ratio)))
    k = k if k % 2 == 1 else k + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))

    # Cắt cầu nối mảnh giữa mép lá với rêu/cỏ nền
    opened = cv2.morphologyEx(leaf_bin, cv2.MORPH_OPEN, kernel, iterations=1)
    num_labels, comp_map, stats, centroids = cv2.connectedComponentsWithStats(
        opened, connectivity=8
    )
    if num_labels <= 1:
        return np.zeros_like(arr)

    cx_img, cy_img = w / 2.0, h / 2.0
    max_dist = float(np.hypot(cx_img, cy_img)) + 1e-6
    max_area = int(stats[1:, cv2.CC_STAT_AREA].max())
    if max_area < int(min_leaf_fraction * h * w):
        return np.zeros_like(arr)

    # Ưu tiên mảng lá lớn và nằm gần vùng trung tâm khung hình
    best_idx = 1
    best_score = -1.0
    for i in range(1, num_labels):
        area = float(stats[i, cv2.CC_STAT_AREA])
        dist = float(np.hypot(centroids[i][0] - cx_img, centroids[i][1] - cy_img)) / max_dist
        score = area * (1.2 - 0.5 * dist)
        if score > best_score:
            best_score = score
            best_idx = i

    best_area = float(stats[best_idx, cv2.CC_STAT_AREA])
    keep_opened = np.zeros_like(leaf_bin)
    for i in range(1, num_labels):
        area = float(stats[i, cv2.CC_STAT_AREA])
        if i == best_idx or area >= keep_secondary_ratio * best_area:
            keep_opened[comp_map == i] = 1

    # Khôi phục đường biên gốc của riêng phiến lá được giữ
    restored_leaf = (cv2.dilate(keep_opened, kernel, iterations=1) & leaf_bin) > 0

    out = arr.copy()
    out[~restored_leaf] = 0
    return out


def _should_keep_component(
    area: int,
    leaf_hits: int,
    border_pixels: int,
    has_healthy_leaf: bool,
    min_leaf_contact: float,
    min_area: int,
    large_lesion_area: int,
    min_standalone_area: int,
) -> bool:
    """Quyết định giữ hay loại một cụm liên thông lớp bệnh (>= 2)."""
    if area < min_area:
        return False
    if not has_healthy_leaf:
        # Ảnh lá bệnh nặng toàn phần (không còn lá khỏe): giữ mảng bệnh lớn, chỉ lọc nhiễu nhỏ.
        return area >= min_standalone_area
    if border_pixels == 0:
        return True
    if area >= large_lesion_area and leaf_hits > 0:
        # Vết bệnh lớn ở đầu/mép lá có thể tiếp giáp nền nhiều hơn lá khỏe: chỉ cần chạm lá khỏe là giữ.
        return True
    return (leaf_hits / border_pixels) >= min_leaf_contact


def filter_lesions_on_leaf(
    mask: np.ndarray,
    min_leaf_contact: float = 0.35,
    min_area: int = 3,
    large_lesion_area: int = 150,
    min_standalone_area: int = 64,
    scale_by_resolution: bool = True,
) -> np.ndarray:
    """Loại bỏ các cụm dự đoán vùng bệnh (>= 2) trôi nổi ngoài nền mà không bám phiến lá khỏe (1).

    Tối ưu hiệu năng bằng cách cắt ROI theo bbox của từng component trước khi gọi `cv2.dilate`,
    đồng thời tự động co giãn ngưỡng diện tích khi ảnh lớn hơn 384x384.
    """
    cleaned = mask.copy()
    healthy = cleaned == 1
    diseased = cleaned >= 2

    if not np.any(diseased):
        return cleaned

    h, w = diseased.shape
    res_scale = max(1.0, (h * w) / (384.0 * 384.0)) if scale_by_resolution else 1.0
    eff_min_area = max(1, int(round(min_area * res_scale)))
    eff_large_area = max(1, int(round(large_lesion_area * res_scale)))
    eff_standalone_area = max(1, int(round(min_standalone_area * res_scale)))

    has_healthy = bool(np.any(healthy))

    if cv2 is not None:
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            diseased.astype(np.uint8), connectivity=8
        )
        kernel = np.ones((3, 3), np.uint8)
        for comp_id in range(1, num_labels):
            area = int(stats[comp_id, cv2.CC_STAT_AREA])
            x = int(stats[comp_id, cv2.CC_STAT_LEFT])
            y = int(stats[comp_id, cv2.CC_STAT_TOP])
            bw = int(stats[comp_id, cv2.CC_STAT_WIDTH])
            bh = int(stats[comp_id, cv2.CC_STAT_HEIGHT])

            x0 = max(0, x - 1)
            y0 = max(0, y - 1)
            x1 = min(w, x + bw + 1)
            y1 = min(h, y + bh + 1)

            roi_labels = labels[y0:y1, x0:x1]
            comp_roi = roi_labels == comp_id
            if not has_healthy:
                if not _should_keep_component(
                    area, 0, 0, False, min_leaf_contact, eff_min_area, eff_large_area, eff_standalone_area
                ):
                    cleaned[y0:y1, x0:x1][comp_roi] = 0
                continue

            dilated_roi = cv2.dilate(comp_roi.astype(np.uint8), kernel, iterations=1) == 1
            border_roi = dilated_roi & (~comp_roi)
            border_pixels = int(border_roi.sum())
            healthy_roi = healthy[y0:y1, x0:x1]
            leaf_hits = int(healthy_roi[border_roi].sum()) if border_pixels > 0 else 0
            if not _should_keep_component(
                area, leaf_hits, border_pixels, True, min_leaf_contact, eff_min_area, eff_large_area, eff_standalone_area
            ):
                cleaned[y0:y1, x0:x1][comp_roi] = 0
        return cleaned

    return _filter_lesions_numpy(
        cleaned,
        healthy,
        diseased,
        has_healthy,
        min_leaf_contact,
        eff_min_area,
        eff_large_area,
        eff_standalone_area,
    )


def _filter_lesions_numpy(
    cleaned: np.ndarray,
    healthy: np.ndarray,
    diseased: np.ndarray,
    has_healthy: bool,
    min_leaf_contact: float,
    min_area: int,
    large_lesion_area: int,
    min_standalone_area: int,
) -> np.ndarray:
    """Nhánh fallback thuần NumPy (8-liên thông) dùng chung quy tắc với nhánh OpenCV."""
    h, w = diseased.shape
    visited = np.zeros((h, w), dtype=bool)
    ys, xs = np.nonzero(diseased)
    for sy, sx in zip(ys.tolist(), xs.tolist()):
        if visited[sy, sx]:
            continue
        comp = []
        border_set = set()
        q = deque([(sy, sx)])
        visited[sy, sx] = True
        while q:
            cy, cx = q.popleft()
            comp.append((cy, cx))
            for dy in (-1, 0, 1):
                ny = cy + dy
                if ny < 0 or ny >= h:
                    continue
                for dx in (-1, 0, 1):
                    if dy == 0 and dx == 0:
                        continue
                    nx = cx + dx
                    if nx < 0 or nx >= w:
                        continue
                    if diseased[ny, nx]:
                        if not visited[ny, nx]:
                            visited[ny, nx] = True
                            q.append((ny, nx))
                    else:
                        border_set.add((ny, nx))

        border_pixels = len(border_set)
        leaf_hits = sum(1 for by, bx in border_set if healthy[by, bx]) if (has_healthy and border_pixels) else 0
        if not _should_keep_component(
            len(comp), leaf_hits, border_pixels, has_healthy, min_leaf_contact, min_area, large_lesion_area, min_standalone_area
        ):
            for py, px in comp:
                cleaned[py, px] = 0

    return cleaned


def postprocess_segmentation_mask(
    rgb: Image.Image,
    mask: np.ndarray,
    isolate_main_leaf: bool = True,
    filter_background_noise: bool = True,
    alpha_thresh: int = DEFAULT_ALPHA_THRESH,
) -> np.ndarray:
    """Chuỗi hậu xử lý chuẩn dùng chung cho inference & evaluate:
    apply_foreground_filter (rembg) -> filter_main_leaf -> filter_lesions_on_leaf.
    """
    out = np.asarray(mask, dtype=np.uint8).copy()
    if isolate_main_leaf:
        out = apply_foreground_filter(rgb, out, alpha_thresh=alpha_thresh)
        out = filter_main_leaf(out)
    if filter_background_noise:
        out = filter_lesions_on_leaf(out)
    return out


def compute_adaptive_box_config(mask: np.ndarray) -> dict:
    """Tự động tính ngưỡng gom khung và lọc bệnh phụ dựa trên diện tích phiến lá."""
    leaf = mask >= 1
    leaf_area = int(leaf.sum())
    if leaf_area == 0:
        return {
            "level": "none",
            "min_box_area": 50,
            "merge_kernel_size": 9,
            "min_class_leaf_ratio": 0.01,
            "min_disease_share": 0.10,
            "max_boxes": 0,
        }

    disease_area = int((mask >= 2).sum())
    severity = disease_area / float(leaf_area)

    ys, xs = np.where(leaf)
    leaf_short = max(1, min(int(ys.max() - ys.min() + 1), int(xs.max() - xs.min() + 1)))

    if severity < 0.08:
        return {
            "level": "light",
            "min_box_area": max(25, int(0.0015 * leaf_area)),
            "merge_kernel_size": max(3, int(0.015 * leaf_short) | 1),
            "min_class_leaf_ratio": 0.005,
            "min_disease_share": 0.12,
            "max_boxes": 6,
        }
    if severity < 0.30:
        return {
            "level": "moderate",
            "min_box_area": max(80, int(0.005 * leaf_area)),
            "merge_kernel_size": max(7, int(0.025 * leaf_short) | 1),
            "min_class_leaf_ratio": 0.015,
            "min_disease_share": 0.10,
            "max_boxes": 5,
        }
    return {
        "level": "severe",
        "min_box_area": max(200, int(0.015 * leaf_area)),
        "merge_kernel_size": max(11, int(0.04 * leaf_short) | 1),
        "min_class_leaf_ratio": 0.03,
        "min_disease_share": 0.08,
        "max_boxes": 4,
    }


def prune_and_cap_boxes(
    boxes: List[dict],
    allowed_labels: Set[str],
    max_boxes: int = 5,
    containment_thresh: float = 0.60,
    iou_thresh: float = 0.45,
) -> List[dict]:
    """Lọc theo danh sách bệnh hợp lệ, bỏ khung trùng/lọt lòng cùng lớp (containment hoặc IoU) và giới hạn Top-K."""
    kept = [
        b for b in boxes
        if b.get("raw_class", b["label"]) in allowed_labels or b["label"] in allowed_labels
    ]
    kept.sort(key=lambda b: b["area_px"], reverse=True)

    deduped: List[dict] = []
    for cand in kept:
        x1, y1, x2, y2 = cand["bbox"]
        c_area = max(1, (x2 - x1) * (y2 - y1))
        is_duplicate = False
        for big in deduped:
            if big["label"] != cand["label"]:
                continue
            bx1, by1, bx2, by2 = big["bbox"]
            b_area = max(1, (bx2 - bx1) * (by2 - by1))
            inter = max(0, min(x2, bx2) - max(x1, bx1)) * max(0, min(y2, by2) - max(y1, by1))
            union = c_area + b_area - inter
            iou = (inter / union) if union > 0 else 0.0
            if (inter / c_area) >= containment_thresh or iou >= iou_thresh:
                is_duplicate = True
                break
        if not is_duplicate:
            deduped.append(cand)

    if len(deduped) <= max_boxes:
        return deduped

    # Ưu tiên giữ 1 khung lớn nhất cho mỗi loại bệnh hợp lệ (bảo vệ ca đa bệnh)
    selected: List[dict] = []
    selected_indices: Set[int] = set()
    seen_labels: Set[str] = set()
    for idx, b in enumerate(deduped):
        if b["label"] not in seen_labels and len(selected) < max_boxes:
            selected.append(b)
            selected_indices.add(idx)
            seen_labels.add(b["label"])
    for idx, b in enumerate(deduped):
        if len(selected) >= max_boxes:
            break
        if idx not in selected_indices:
            selected.append(b)
            selected_indices.add(idx)
    return selected
