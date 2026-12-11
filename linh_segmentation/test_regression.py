"""Bộ kiểm thử hồi quy (Regression Tests) chạy nhanh trên CPU cho pipeline linh_segmentation."""
from __future__ import annotations

import json
import os
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

try:
    from .config import CLASS_COLORS_5, Config
    from .evaluate import _compute_metrics_from_counts
    from .losses import FocalDiceLoss, MultiClassFocalLoss, SoftDiceLoss, build_criterion
    from .masks import (
        HIGH_CONTRAST_COLORS_5,
        annotate_disease_contours,
        check_pair,
        colorize_mask,
        overlay,
    )
    from .models import UNetResNet34
    from .postprocess import (
        compute_adaptive_box_config,
        filter_lesions_on_leaf,
        postprocess_segmentation_mask,
        prune_and_cap_boxes,
        remove_rim_only_lesion_halo,
    )
except ImportError:
    from config import CLASS_COLORS_5, Config
    from evaluate import _compute_metrics_from_counts
    from losses import FocalDiceLoss, MultiClassFocalLoss, SoftDiceLoss, build_criterion
    from masks import (
        HIGH_CONTRAST_COLORS_5,
        annotate_disease_contours,
        check_pair,
        colorize_mask,
        overlay,
    )
    from models import UNetResNet34
    from postprocess import (
        compute_adaptive_box_config,
        filter_lesions_on_leaf,
        postprocess_segmentation_mask,
        prune_and_cap_boxes,
        remove_rim_only_lesion_halo,
    )


def test_config_and_qc_5_classes() -> None:
    prev = os.environ.get("CORN_DATA_ROOT")
    try:
        os.environ["CORN_DATA_ROOT"] = "/tmp/dummy_corn_root_regtest"
        cfg = Config()
        assert str(cfg.data_root).endswith("dummy_corn_root_regtest")
    finally:
        if prev is None:
            os.environ.pop("CORN_DATA_ROOT", None)
        else:
            os.environ["CORN_DATA_ROOT"] = prev

    try:
        Config(image_size=(250, 250)).validate()
        raise AssertionError("Config.validate() phải ném ValueError khi không chia hết cho 32")
    except ValueError:
        pass

    assert HIGH_CONTRAST_COLORS_5 == dict(enumerate(CLASS_COLORS_5))

    with tempfile.TemporaryDirectory() as td:
        img_p = Path(td) / "sample.png"
        msk_p = Path(td) / "sample_mask.png"
        Image.fromarray(np.zeros((64, 64, 3), dtype=np.uint8)).save(img_p)
        arr = np.zeros((64, 64), dtype=np.uint8)
        arr[8:56, 8:56] = 1
        arr[16:28, 16:28] = 3
        arr[32:44, 32:44] = 4
        Image.fromarray(arr, mode="L").save(msk_p)
        res5 = check_pair(img_p, msk_p, class_folder="Gray_Leaf_Spot", num_classes=5)
        assert res5["status"] == "OK", f"check_pair 5 lớp lỗi: {res5}"
        res3 = check_pair(img_p, msk_p, class_folder="Gray_Leaf_Spot", num_classes=3)
        assert res3["status"] == "FAIL", "check_pair 3 lớp phải báo FAIL với nhãn 3, 4"

    try:
        colorize_mask(np.array([[0, 1, 9]], dtype=np.uint8))
        raise AssertionError("colorize_mask phải ném ValueError khi giá trị mask vượt bảng màu")
    except ValueError:
        pass


def test_postprocess_locks_and_roi_speed() -> None:
    # 1. Khóa 1 (Ảnh nền đen PlantVillage giữ nguyên vùng bệnh)
    black_arr = np.zeros((128, 128, 3), dtype=np.uint8)
    black_arr[20:108, 20:108] = [55, 145, 55]
    black_mask = np.zeros((128, 128), dtype=np.uint8)
    black_mask[20:108, 20:108] = 1
    black_mask[44:68, 44:68] = 2
    out_black = postprocess_segmentation_mask(Image.fromarray(black_arr), black_mask)
    assert int((out_black == 2).sum()) == 24 * 24

    # 2. Khóa 2 (Ảnh lá khỏe chụp cận cảnh giữ trọn 100%)
    closeup = Image.fromarray(np.full((128, 128, 3), [45, 145, 45], dtype=np.uint8))
    out_close = postprocess_segmentation_mask(closeup, np.ones((128, 128), dtype=np.uint8))
    assert int((out_close == 1).sum()) == 128 * 128

    # 3. Tốc độ lọc đốm theo ROI trên ảnh lớn 1600x1200 (150 đốm)
    big_mask = np.ones((1200, 1600), dtype=np.uint8)
    for r in range(15):
        for c in range(10):
            big_mask[r * 70 + 10 : r * 70 + 30, c * 100 + 10 : c * 100 + 30] = 2
    t0 = time.perf_counter()
    _ = filter_lesions_on_leaf(big_mask)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 500.0, f"filter_lesions_on_leaf quá chậm: {elapsed_ms:.1f} ms"

    # 4. Lọc trùng IoU/containment trong prune_and_cap_boxes
    boxes = [
        {"label": "Common Rust", "raw_class": "Common_Rust", "bbox": (10, 10, 110, 110), "area_px": 5000},
        {"label": "Common Rust", "raw_class": "Common_Rust", "bbox": (20, 20, 120, 120), "area_px": 4500},
        {"label": "Gray Leaf Spot", "raw_class": "Gray_Leaf_Spot", "bbox": (20, 20, 120, 120), "area_px": 4000},
    ]
    pruned = prune_and_cap_boxes(boxes, {"Common_Rust", "Gray_Leaf_Spot"}, max_boxes=5)
    assert len(pruned) == 2


def test_overlay_and_contours_sync() -> None:
    rgb = np.full((96, 96, 3), 210, dtype=np.uint8)
    mask = np.zeros((96, 96), dtype=np.uint8)
    mask[12:84, 12:84] = 1
    mask[24:44, 24:44] = 2

    # Nền (mask == 0) giữ nguyên độ sáng gốc, không bị phủ màn đen
    ov = overlay(rgb, mask, alpha=0.5, ignore_background=True)
    assert np.all(ov[0, 0] == [210, 210, 210])

    # Chỉ lớp thực sự có contour mới được trả về trong drawn_class_ids
    _, drawn_ids, n_regions = annotate_disease_contours(
        rgb_np=rgb,
        mask=mask,
        allowed_class_ids=[2, 3, 4],
        class_names={0: "bg", 1: "healthy", 2: "Common_Rust", 3: "Gray_Leaf_Spot", 4: "Blight"},
        class_colors=HIGH_CONTRAST_COLORS_5,
        overlay_alpha=0.0,
        min_contour_area=30,
    )
    assert drawn_ids == [2] and n_regions == 1


def test_evaluate_absent_classes_not_inflated() -> None:
    stats = {
        "inter": np.array([100.0, 200.0, 0.0, 0.0, 0.0]),
        "union": np.array([100.0, 200.0, 0.0, 0.0, 0.0]),
        "pred": np.array([100.0, 200.0, 0.0, 0.0, 0.0]),
        "target": np.array([100.0, 200.0, 0.0, 0.0, 0.0]),
        "dis_inter": 0.0,
        "dis_union": 0.0,
        "dis_pred": 0.0,
        "dis_target": 0.0,
    }
    m = _compute_metrics_from_counts(
        stats, ("background", "healthy_leaf", "Common_Rust", "Gray_Leaf_Spot", "Blight")
    )
    assert m["mean_disease_dice"] is None
    assert m["per_class_dice"]["Common_Rust"] is None
    assert json.loads(json.dumps(m, allow_nan=False))["miou"] == 1.0


def test_losses_fp_penalty_and_weight_normalization() -> None:
    # 1. SoftDiceLoss phải phạt false positive khi mô hình tô nhầm lớp Blight (4) trên batch không có Blight
    logits = torch.full((1, 5, 16, 16), -5.0, requires_grad=True)
    logits_fp = logits.clone().detach().requires_grad_(True)
    with torch.no_grad():
        logits_fp[:, 1, :, :] = 4.0
        logits_fp[:, 4, :8, :8] = 8.0  # Tô nhầm Blight trên 64 pixel
    targets = torch.ones((1, 16, 16), dtype=torch.long)  # Toàn lá khỏe (1)

    dice_loss = SoftDiceLoss(ignore_background=False, present_only=True)
    loss_val = dice_loss(logits_fp, targets)
    assert float(loss_val) > 0.4, f"SoftDiceLoss không phạt false positive lớp vắng mặt: {float(loss_val)}"
    loss_val.backward()
    assert torch.isfinite(logits_fp.grad).all()

    # 2. FocalDiceLoss mặc định ignore_background=False
    fd = build_criterion("focal_dice")
    assert isinstance(fd, FocalDiceLoss) and fd.dice.ignore_background is False

    # 3. MultiClassFocalLoss khớp chuẩn hóa trọng số với F.cross_entropy khi gamma=0 và bất biến theo hệ số nhân
    torch.manual_seed(0)
    lg = torch.randn(2, 5, 8, 8, requires_grad=True)
    tg = torch.randint(0, 5, (2, 8, 8))
    w1 = [1.0, 1.2, 2.0, 2.0, 2.5]
    w10 = [x * 10.0 for x in w1]
    f0 = MultiClassFocalLoss(class_weights=w1, gamma=0.0)(lg, tg)
    ce_ref = F.cross_entropy(lg, tg, weight=torch.tensor(w1))
    assert torch.allclose(f0, ce_ref, atol=1e-5), f"Lệch chuẩn hóa Focal vs CE: {f0} vs {ce_ref}"

    f_w1 = MultiClassFocalLoss(class_weights=w1, gamma=2.0)(lg, tg)
    f_w10 = MultiClassFocalLoss(class_weights=w10, gamma=2.0)(lg, tg)
    assert torch.allclose(f_w1, f_w10, atol=1e-5), "FocalLoss không bất biến khi nhân đều class_weights"

    # 4. An toàn khi batch toàn ignore_index
    all_ign = torch.full((1, 8, 8), -100, dtype=torch.long)
    zero_loss = fd(lg[:1], all_ign)
    assert float(zero_loss) == 0.0 and torch.isfinite(zero_loss)


def test_models_value_error_validation() -> None:
    model = UNetResNet34(num_classes=5, pretrained=False, dropout=0.1)
    try:
        model(torch.randn(1, 3, 30, 30))
        raise AssertionError("Phải ném ValueError khi H, W không chia hết cho 32")
    except ValueError:
        pass



def test_high_contrast_colors_and_small_spots_recall() -> None:
    # 1. Màu bệnh không bị tệp xanh lá (Rust đỏ R>>G, GLS xanh dương B>>G, Blight tím hồng R,B>>G)
    rust_r, rust_g, rust_b = CLASS_COLORS_5[2]
    gls_r, gls_g, gls_b = CLASS_COLORS_5[3]
    blight_r, blight_g, blight_b = CLASS_COLORS_5[4]
    assert rust_r >= 220 and rust_g <= 60, f"Màu Common_Rust chưa tách biệt khỏi lá xanh: {CLASS_COLORS_5[2]}"
    assert gls_b >= 220 and gls_b > gls_g + 100, f"Màu Gray_Leaf_Spot chưa tách biệt: {CLASS_COLORS_5[3]}"
    assert blight_r >= 200 and blight_b >= 200 and blight_g <= 50, f"Màu Blight chưa tách biệt: {CLASS_COLORS_5[4]}"

    # 2. 25 đốm bệnh nhỏ (mỗi đốm 10x10 = 100 px) trên lá lớn 600x600 phải được đánh dấu ĐỦ cả 25 đốm
    rgb = np.full((600, 600, 3), [50, 140, 50], dtype=np.uint8)
    mask = np.zeros((600, 600), dtype=np.uint8)
    mask[50:550, 50:550] = 1
    for r in range(5):
        for c in range(5):
            y0, x0 = 90 + r * 85, 90 + c * 85
            mask[y0 : y0 + 10, x0 : x0 + 10] = 2
    cfg = compute_adaptive_box_config(mask)
    _, drawn_ids, n_regions = annotate_disease_contours(
        rgb_np=rgb,
        mask=mask,
        allowed_class_ids=[2],
        class_names={0: "bg", 1: "healthy", 2: "Common_Rust"},
        class_colors=dict(enumerate(CLASS_COLORS_5)),
        overlay_alpha=0.25,
        min_contour_area=cfg["min_contour_area"],
    )
    assert drawn_ids == [2] and n_regions == 25, f"Bị sót đốm bệnh! Chỉ vẽ {n_regions}/25 đốm"

    # 3. Bệnh ăn từ trong ra sát mép lá phải được giữ trọn vẹn, còn nhiễu rìa 1px tách biệt phải bị xóa
    edge_mask = np.zeros((128, 128), dtype=np.uint8)
    edge_mask[20:108, 20:108] = 1
    edge_mask[20:45, 20:45] = 4   # Bệnh thật ăn ra sát mép trên-trái
    edge_mask[107:108, 60:90] = 2  # Nhiễu rìa 1px tách biệt ở mép dưới
    cleaned = remove_rim_only_lesion_halo(edge_mask, rim_px=2)
    assert int((cleaned == 4).sum()) == 25 * 25, "Đã cắt nhầm bệnh thật ở mép lá!"
    assert int((cleaned == 2).sum()) == 0, "Chưa xóa được nhiễu rìa 1px!"

    # 4. Lá khỏe hoàn toàn trả về severity_level = 'healthy'
    healthy_mask = np.zeros((100, 100), dtype=np.uint8)
    healthy_mask[10:90, 10:90] = 1
    assert compute_adaptive_box_config(healthy_mask)["level"] == "healthy"


def run_regression_tests() -> None:
    test_config_and_qc_5_classes()
    test_postprocess_locks_and_roi_speed()
    test_overlay_and_contours_sync()
    test_evaluate_absent_classes_not_inflated()
    test_losses_fp_penalty_and_weight_normalization()
    test_models_value_error_validation()
    test_high_contrast_colors_and_small_spots_recall()
    print("ALL REGRESSION TESTS PASSED (config, QC 5-cls, rembg locks, ROI speed, crisp contours, metrics, losses, models).")


if __name__ == "__main__":
    run_regression_tests()
