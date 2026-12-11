"""Tích hợp end-to-end giữa dang_classification (phân loại bệnh) và linh_segmentation (phân vùng 3 lớp).

Thiết kế:
- Không chỉnh sửa bất kỳ file nào bên trong `dang_classification/` (tránh xung đột Git với Đăng).
- Nạp `dang_classification/models.py` và `dang_classification/inference.py` cô lập bằng `importlib`
  để tránh trùng tên module `models.py` với `linh_segmentation/models.py`.
- Ép đầu ra segmentation về đúng chuẩn 3 lớp {0=nền, 1=lá khỏe, 2=vùng bệnh} (tự động gộp kênh nếu
  dùng checkpoint 5 lớp) và gọi thẳng `integrated_predict()` của Đăng để đảm bảo tương thích 100%.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
from PIL import Image

try:
    from .config import CLASS_COLORS_5, DISEASE_FOLDER_TO_CLASS_5, REPO_ROOT
    from .inference import CornLeafSegmenter
    from .masks import (
        HIGH_CONTRAST_COLORS_5,
        SHORT_LABELS,
        annotate_disease_contours,
        extract_disease_boxes,
        overlay,
    )
    from .postprocess import (
        DEFAULT_ALPHA_THRESH,
        compute_adaptive_box_config,
        prune_and_cap_boxes,
        remove_rim_only_lesion_halo,
    )
except ImportError:
    from config import CLASS_COLORS_5, DISEASE_FOLDER_TO_CLASS_5, REPO_ROOT
    from inference import CornLeafSegmenter
    from masks import (
        HIGH_CONTRAST_COLORS_5,
        SHORT_LABELS,
        annotate_disease_contours,
        extract_disease_boxes,
        overlay,
    )
    from postprocess import (
        DEFAULT_ALPHA_THRESH,
        compute_adaptive_box_config,
        prune_and_cap_boxes,
        remove_rim_only_lesion_halo,
    )

# Màu và tên hiển thị thống nhất cho 3 loại bệnh (khớp CLASS_COLORS_5) + vùng bất thường khi lệch nhãn
INTEGRATED_CLASS_NAMES: Dict[int, str] = {
    0: "background",
    1: "healthy_leaf",
    2: "Common_Rust",
    3: "Gray_Leaf_Spot",
    4: "Blight",
    5: "Abnormal_Region",
}
INTEGRATED_CLASS_COLORS: Dict[int, Tuple[int, int, int]] = {
    **HIGH_CONTRAST_COLORS_5,
    5: (255, 140, 0),  # Cam nổi bật khi Đăng báo Healthy nhưng segmentation phát hiện mảng bất thường lớn
}
DEFAULT_PATHOGEN_MAP: Dict[str, str] = {
    "Healthy": "Không phát hiện tác nhân gây bệnh",
    "Common_Rust": "Nấm Puccinia sorghi (Gỉ sắt thường)",
    "Gray_Leaf_Spot": "Nấm Cercospora zeae-maydis (Đốm lá xám)",
    "Blight": "Nấm Exserohilum turcicum (Cháy lá lớn)",
}

_DANG_MODULE_CACHE: Dict[Path, Tuple[object, object]] = {}


def resolve_dang_dir(dang_dir: Optional[Union[str, Path]] = None) -> Path:
    """Tìm thư mục `dang_classification/` ngang hàng với `linh_segmentation/`."""
    if dang_dir is not None and str(dang_dir).strip():
        p = Path(dang_dir).expanduser().resolve()
        if (p / "inference.py").is_file():
            return p
        raise FileNotFoundError(f"Không tìm thấy inference.py trong {p}")

    candidates = [
        REPO_ROOT / "dang_classification",
        Path.cwd().resolve() / "dang_classification",
        Path.cwd().resolve().parent / "dang_classification",
    ]
    for cand in candidates:
        if (cand / "inference.py").is_file() and (cand / "models.py").is_file():
            return cand.resolve()
    raise FileNotFoundError(
        "Không tìm thấy thư mục dang_classification/ (cần chứa inference.py và models.py)."
    )


def load_dang_modules(dang_dir: Optional[Union[str, Path]] = None) -> Tuple[object, object]:
    """Nạp cô lập `(dang_models, dang_inference)` mà không đụng độ `linh_segmentation/models.py`."""
    resolved = resolve_dang_dir(dang_dir)
    if resolved in _DANG_MODULE_CACHE:
        return _DANG_MODULE_CACHE[resolved]

    models_path = resolved / "models.py"
    inf_path = resolved / "inference.py"

    prev_models = sys.modules.get("models")
    try:
        m_spec = importlib.util.spec_from_file_location("_dang_classification_models", models_path)
        if m_spec is None or m_spec.loader is None:
            raise ImportError(f"Không thể tạo spec cho {models_path}")
        dang_models = importlib.util.module_from_spec(m_spec)
        sys.modules["_dang_classification_models"] = dang_models
        m_spec.loader.exec_module(dang_models)

        # Gắn tạm `models` để `from models import build_model, CLASS_NAMES` trong inference.py của Đăng nạp đúng file
        sys.modules["models"] = dang_models

        i_spec = importlib.util.spec_from_file_location("_dang_classification_inference", inf_path)
        if i_spec is None or i_spec.loader is None:
            raise ImportError(f"Không thể tạo spec cho {inf_path}")
        dang_inference = importlib.util.module_from_spec(i_spec)
        sys.modules["_dang_classification_inference"] = dang_inference
        i_spec.loader.exec_module(dang_inference)
    finally:
        if prev_models is None:
            sys.modules.pop("models", None)
        else:
            sys.modules["models"] = prev_models

    _DANG_MODULE_CACHE[resolved] = (dang_models, dang_inference)
    return dang_models, dang_inference


def load_dang_classifier(
    checkpoint: Union[str, Path],
    dang_dir: Optional[Union[str, Path]] = None,
    device: Optional[str] = None,
):
    """Khởi tạo `CornLeafClassifier` từ checkpoint của Đăng an toàn không xung đột import."""
    _, dang_inf = load_dang_modules(dang_dir)
    return dang_inf.CornLeafClassifier(checkpoint=checkpoint, device=device)


def _draw_boxes_overlay(
    canvas: np.ndarray,
    boxes: List[dict],
    color: Tuple[int, int, int],
    display_text: str,
) -> np.ndarray:
    """Vẽ khung chữ nhật rõ nét kèm thẻ nhãn (chỉ dùng khi draw_mode là 'box' hoặc 'both')."""
    import cv2

    out = canvas.copy()
    h_img, w_img = out.shape[:2]
    thick = max(2, min(3, w_img // 380))
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = max(0.42, min(0.60, w_img / 1050.0))

    for idx, box in enumerate(boxes):
        x1, y1, x2, y2 = box["bbox"]
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 0, 0), thick + 2, cv2.LINE_AA)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, thick, cv2.LINE_AA)
        if idx == 0 and display_text:
            (tw, th), _ = cv2.getTextSize(display_text, font, font_scale, 1)
            tag_w, tag_h = tw + 10, th + 8
            tx1 = max(2, min(x1, w_img - tag_w - 2))
            ty1 = y1 - tag_h - 4 if (y1 - tag_h - 4) >= 2 else min(h_img - tag_h - 2, y1 + 4)
            cv2.rectangle(out, (tx1, ty1), (tx1 + tag_w, ty1 + tag_h), color, -1)
            cv2.rectangle(out, (tx1, ty1), (tx1 + tag_w, ty1 + tag_h), (0, 0, 0), 1)
            lum = 0.299 * color[0] + 0.587 * color[1] + 0.114 * color[2]
            txt_color = (0, 0, 0) if lum > 155 else (255, 255, 255)
            cv2.putText(out, display_text, (tx1 + 5, ty1 + tag_h - 5), font, font_scale, txt_color, 1, cv2.LINE_AA)
    return out


class CornLeafIntegratedPipeline:
    """Pipeline kết hợp chuẩn 3 lớp: Đăng phân loại tên bệnh + Linh khoanh vùng & tính % diện tích.

    Hoạt động liền mạch với CẢ checkpoint phân vùng 3 lớp lẫn 5 lớp (tự gộp 3 kênh bệnh thành lớp 2).
    """

    def __init__(
        self,
        classifier_ckpt: Union[str, Path],
        segmenter_ckpt: Union[str, Path],
        dang_dir: Optional[Union[str, Path]] = None,
        device: Optional[str] = None,
        use_tta: bool = True,
        isolate_main_leaf: bool = True,
        filter_background_noise: bool = True,
        pathogen_map: Optional[Dict[str, str]] = None,
        healthy_suppress_conf: float = 0.75,
        healthy_suppress_max_ratio: float = 0.05,
        disease_threshold: Optional[float] = None,
        alpha_thresh: int = DEFAULT_ALPHA_THRESH,
    ):
        _, self._dang_inf = load_dang_modules(dang_dir)
        self.classifier = self._dang_inf.CornLeafClassifier(checkpoint=classifier_ckpt, device=device)
        # Luôn bật merge_diseases_on_call=True để đầu ra callable luôn là {0, 1, 2} đúng hợp đồng integrated_predict
        self.segmenter = CornLeafSegmenter(
            checkpoint=segmenter_ckpt,
            device=device,
            filter_background_noise=filter_background_noise,
            isolate_main_leaf=isolate_main_leaf,
            merge_diseases_on_call=True,
            use_tta=use_tta,
            disease_threshold=disease_threshold,
            alpha_thresh=alpha_thresh,
        )
        self.pathogen_map = dict(DEFAULT_PATHOGEN_MAP if pathogen_map is None else pathogen_map)
        self.healthy_suppress_conf = float(healthy_suppress_conf)
        self.healthy_suppress_max_ratio = float(healthy_suppress_max_ratio)

    def predict(
        self,
        image: Union[str, Path, Image.Image],
        overlay_alpha: float = 0.25,
        draw_mode: str = "contour",
        adaptive: bool = True,
    ) -> Dict[str, object]:
        """Chẩn đoán tích hợp 1 ảnh lá ngô và xuất kết quả đầy đủ cho CLI / Colab / Streamlit.

        Args:
            image: Đường dẫn ảnh hoặc PIL.Image.
            overlay_alpha: Độ đậm phủ màu lên riêng vùng bệnh (0.0 chỉ vẽ viền; mặc định 0.25).
            draw_mode: Kiểu đánh dấu vùng bệnh: `'contour'` (mặc định), `'box'`, hoặc `'both'`.
            adaptive: Tự động điều chỉnh ngưỡng lọc đốm theo kích thước phiến lá.
        """
        if draw_mode not in ("contour", "box", "both"):
            raise ValueError(f"draw_mode phải thuộc ('contour', 'box', 'both'), nhận {draw_mode!r}")

        if isinstance(image, (str, Path)):
            with Image.open(image) as im:
                rgb = im.convert("RGB")
        else:
            rgb = image.convert("RGB")
        rgb_np = np.asarray(rgb, dtype=np.uint8)

        # 1. Gọi đúng hàm integrated_predict gốc của Đăng (khóa chặt hợp đồng mask 3 lớp 0/1/2)
        base = self._dang_inf.integrated_predict(
            rgb,
            self.classifier,
            segmenter=self.segmenter,
            pathogen_map=self.pathogen_map,
        )

        raw_mask = np.asarray(base["segmentation_mask"], dtype=np.uint8)
        # Chỉ xóa vệt nhiễu mảnh nằm hoàn toàn trên rìa lá; giữ trọn vẹn 100% vết bệnh cháy mép
        clean_mask = remove_rim_only_lesion_halo(raw_mask)

        leaf_px = int((clean_mask >= 1).sum())
        raw_disease_px = int((clean_mask == 2).sum())
        has_leaf = leaf_px > 0
        raw_ratio = (raw_disease_px / float(leaf_px)) if has_leaf else None

        disease_label = str(base["disease_label"])
        confidence = float(base["confidence"])

        # 2. Xử lý đồng bộ & giải quyết xung đột giữa Phân loại (Đăng) và Phân vùng 3 lớp (Linh)
        display_mask_3 = clean_mask.copy()
        agreement = "agree"
        conflict_note = ""

        if disease_label == "Healthy":
            if not has_leaf or raw_disease_px == 0:
                agreement = "agree"
            elif (
                confidence >= self.healthy_suppress_conf
                and raw_ratio is not None
                and raw_ratio < self.healthy_suppress_max_ratio
            ):
                # Đăng rất chắc chắn lá khỏe và vùng bệnh phân đoạn rất nhỏ -> dọn nhiễu báo động giả
                display_mask_3[display_mask_3 == 2] = 1
                agreement = "suppressed_noise"
                conflict_note = (
                    f"Phân loại Healthy ({confidence:.1%}); đã lọc bỏ {raw_ratio:.1%} nhiễu nhỏ trên phân vùng."
                )
            else:
                agreement = "mismatch"
                conflict_note = (
                    f"Cảnh báo lệch nhãn: phân loại báo Healthy ({confidence:.1%}) "
                    f"nhưng phân vùng phát hiện {raw_ratio:.1%} vùng bất thường trên lá."
                )
        else:
            if not has_leaf or raw_disease_px == 0:
                agreement = "no_lesion_segmented"
                conflict_note = (
                    f"Phân loại báo {disease_label} ({confidence:.1%}) "
                    "nhưng phân vùng chưa khoanh được vết bệnh rõ trên ảnh."
                )

        final_disease_px = int((display_mask_3 == 2).sum())
        final_ratio = (final_disease_px / float(leaf_px)) if has_leaf else None
        cfg = compute_adaptive_box_config(display_mask_3) if adaptive else {
            "level": "manual",
            "min_contour_area": 16,
            "min_box_area": 40,
            "merge_kernel_size": 9,
            "max_boxes": 20,
        }

        # 3. Ánh xạ mask 3 lớp -> mã màu & tên bệnh của Đăng để vẽ ảnh sắc nét
        mapped_cls_id = DISEASE_FOLDER_TO_CLASS_5.get(disease_label, 5)
        labeled_mask = display_mask_3.copy()
        if final_disease_px > 0:
            labeled_mask[display_mask_3 == 2] = mapped_cls_id

        # Ảnh overlay mask (cột giữa): giữ nguyên nền gốc, làm nổi bật màu bệnh theo đúng tên bệnh của Đăng
        overlay_palette = [INTEGRATED_CLASS_COLORS[i] for i in range(6)]
        mask_overlay_image = overlay(
            rgb_np,
            labeled_mask,
            colors=overlay_palette,
            alpha=0.42,
            ignore_background=True,
        )

        # 4. Vẽ khoanh vùng (contour / box / both) + trích danh sách khung có gắn nhãn & confidence của Đăng
        annotated = rgb_np.copy()
        num_drawn_regions = 0
        boxes: List[dict] = []

        if final_disease_px > 0:
            raw_boxes = extract_disease_boxes(
                mask=labeled_mask,
                probs=None,
                class_names=tuple(INTEGRATED_CLASS_NAMES[i] for i in range(6)),
                min_area=cfg["min_box_area"],
                merge_kernel_size=cfg["merge_kernel_size"],
            )
            target_raw_name = INTEGRATED_CLASS_NAMES[mapped_cls_id]
            boxes = prune_and_cap_boxes(
                raw_boxes,
                allowed_labels={target_raw_name},
                max_boxes=cfg["max_boxes"],
            )
            for b in boxes:
                b["confidence"] = confidence
                b["source"] = "dang_classification + linh_segmentation"

            if draw_mode in ("contour", "both"):
                annotated, _, num_drawn_regions = annotate_disease_contours(
                    rgb_np=rgb_np,
                    mask=labeled_mask,
                    allowed_class_ids=[mapped_cls_id],
                    class_names=INTEGRATED_CLASS_NAMES,
                    class_colors=INTEGRATED_CLASS_COLORS,
                    overlay_alpha=overlay_alpha,
                    min_contour_area=cfg["min_contour_area"],
                    max_tags_per_class=1,
                    erode_border=False,
                )

            if draw_mode in ("box", "both") and boxes:
                short_name = SHORT_LABELS.get(disease_label, "Abnormal" if mapped_cls_id == 5 else disease_label)
                pct_str = f"{(final_ratio or 0.0) * 100:.1f}%"
                box_tag = f"{short_name} {confidence * 100:.0f}% | {pct_str}" if draw_mode == "box" else ""
                annotated = _draw_boxes_overlay(
                    annotated,
                    boxes,
                    color=INTEGRATED_CLASS_COLORS[mapped_cls_id],
                    display_text=box_tag,
                )
                if draw_mode == "box":
                    num_drawn_regions = len(boxes)

        severity_level = cfg["level"]
        if not has_leaf:
            severity_level = "none"
        elif disease_label == "Healthy" and final_disease_px == 0:
            severity_level = "healthy"
        elif final_disease_px == 0:
            severity_level = "none"

        return {
            # Các trường chuẩn từ integrated_predict của Đăng
            "disease_label": disease_label,
            "confidence": confidence,
            "probabilities": base["probabilities"],
            "pathogen": base["pathogen"],
            "segmentation_mask": display_mask_3,
            "diseased_area_ratio": final_ratio,
            # Các trường bổ sung từ linh_segmentation cho báo cáo & Streamlit
            "labeled_mask": labeled_mask,
            "has_leaf": has_leaf,
            "severity_level": severity_level,
            "agreement": agreement,
            "conflict_note": conflict_note,
            "raw_diseased_area_ratio": raw_ratio,
            "num_drawn_regions": num_drawn_regions,
            "boxes": boxes,
            "annotated_image": annotated,
            "mask_overlay_image": mask_overlay_image,
            "segmenter_num_classes": self.segmenter.num_classes,
            "draw_mode": draw_mode,
        }


def discover_default_checkpoints(repo_root: Optional[Path] = None) -> Tuple[Optional[Path], Optional[Path]]:
    """Tự động tìm checkpoint tốt nhất hiện có của Đăng và Linh trong thư mục `artifacts/`."""
    root = Path(repo_root or REPO_ROOT).resolve()

    clf_candidates = [
        root / "dang_classification" / "artifacts" / "efficientnet_b0" / "best.pt",
        root / "dang_classification" / "artifacts" / "cnn" / "best.pt",
    ]
    clf_ckpt = next((p for p in clf_candidates if p.is_file()), None)
    if clf_ckpt is None and (root / "dang_classification" / "artifacts").is_dir():
        found = sorted((root / "dang_classification" / "artifacts").rglob("best.pt"))
        clf_ckpt = found[0] if found else None

    seg_candidates = [
        root / "linh_segmentation" / "artifacts" / "unet_resnet34_3cls_384" / "best.pt",
        root / "linh_segmentation" / "artifacts" / "unet_resnet34_v2" / "best.pt",
        root / "linh_segmentation" / "artifacts" / "unet_resnet_cl" / "best.pt",
        root / "linh_segmentation" / "artifacts" / "unet_resnet34_5cls_384" / "best.pt",
    ]
    seg_ckpt = next((p for p in seg_candidates if p.is_file()), None)
    if seg_ckpt is None and (root / "linh_segmentation" / "artifacts").is_dir():
        found = sorted((root / "linh_segmentation" / "artifacts").rglob("best.pt"))
        seg_ckpt = found[0] if found else None

    return clf_ckpt, seg_ckpt
