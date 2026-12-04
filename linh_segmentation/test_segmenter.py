"""Kiểm thử module segmentation và suy luận thử trên một ảnh (tương tự test_classifier.py)."""
from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image

try:
    from .config import CLASS_COLORS, CLASS_NAMES, CLASS_NAMES_5, Config
    from .inference import CornLeafSegmenter, _filter_lesions_numpy, filter_lesions_on_leaf
    from .losses import build_criterion
    from .masks import check_pair, disease_ratio, disease_ratios_by_class, lesion_areas, load_mask_pil, overlay, remap_mask_for_num_classes
    from .models import UNetResNet34, build_model
except ImportError:
    from config import CLASS_COLORS, CLASS_NAMES, CLASS_NAMES_5, Config
    from inference import CornLeafSegmenter, _filter_lesions_numpy, filter_lesions_on_leaf
    from losses import build_criterion
    from masks import check_pair, disease_ratio, disease_ratios_by_class, lesion_areas, load_mask_pil, overlay, remap_mask_for_num_classes
    from models import UNetResNet34, build_model


def run_self_tests() -> None:
    """Bộ kiểm thử tự động xác nhận kiến trúc, mask, disease_ratio và tích hợp API."""
    cfg = Config(pretrained=False).validate()
    model = UNetResNet34.from_config(cfg).eval()

    # 1. Kiểm tra số tham số kiến trúc chuẩn (24.436.275)
    counts = model.parameter_counts()
    assert counts["encoder"] == 21_284_672, f"Sai số tham số encoder: {counts}"
    assert counts["decoder_head"] == 3_151_603, f"Sai số tham số decoder: {counts}"
    assert counts["total"] == 24_436_275, f"Sai tổng tham số: {counts}"

    # 2. Kiểm tra forward/backward với các hàm loss và ignore_index
    x = torch.randn(2, 3, 256, 256)
    y = torch.randint(0, 3, (2, 256, 256))
    y_ign = y.clone()
    y_ign[:, :8, :8] = -100
    logits = model(x)
    assert logits.shape == (2, 3, 256, 256), f"Sai output shape: {logits.shape}"
    for loss_name in ("ce", "ce_dice", "focal", "focal_dice"):
        model.zero_grad()
        loss = build_criterion(loss_name, class_weights=[1.0, 0.8, 1.2], ignore_index=-100)(logits, y_ign)
        assert torch.isfinite(loss), f"Loss {loss_name} không hữu hạn"
        loss.backward(retain_graph=(loss_name != "focal_dice"))

    # 3. Kiểm tra công thức disease_ratio (không tính nền)
    m = np.array([[0, 0, 1, 1], [1, 2, 2, 0]], dtype=np.uint8)
    assert abs(disease_ratio(m) - 0.4) < 1e-6
    assert disease_ratio(np.zeros((4, 4), dtype=np.uint8)) is None

    # 4. Kiểm tra 8-liên thông mảng bệnh nhỏ và lọc nhiễu hậu xử lý (OpenCV + NumPy fallback)
    diag = np.array([[2, 0], [0, 2]], dtype=np.uint8)
    assert len(lesion_areas(diag)) == 1

    syn = np.zeros((32, 32), dtype=np.uint8)
    syn[2:6, 2:6] = 2        # cụm nhiễu 4x4 ngoài nền (không chạm lá khỏe) -> phải xóa
    syn[12:24, 12:24] = 1    # lá khỏe
    syn[15:19, 15:19] = 2    # vết bệnh nằm trong lá khỏe -> phải giữ
    filtered_cv = filter_lesions_on_leaf(syn)
    filtered_np = _filter_lesions_numpy(syn.copy(), syn == 1, syn == 2, True, 0.35, 3, 150, 64)
    assert np.array_equal(filtered_cv, filtered_np), "Kết quả OpenCV và NumPy fallback không khớp"
    assert np.all(filtered_cv[2:6, 2:6] == 0), "Nhiễu ngoài nền phải bị xóa"
    assert np.all(filtered_cv[15:19, 15:19] == 2), "Vết bệnh trên lá phải được giữ"

    # Ca lá bệnh nặng (không có pixel healthy): mảng lớn giữ lại, chấm nhỏ bị xóa
    severe = np.zeros((32, 32), dtype=np.uint8)
    severe[0:2, 0:2] = 2      # 4 px nhiễu
    severe[10:22, 10:22] = 2  # 144 px bệnh nặng (>= 64 px)
    severe_out = filter_lesions_on_leaf(severe)
    assert np.all(severe_out[0:2, 0:2] == 0)
    assert np.all(severe_out[10:22, 10:22] == 2)
    assert abs(disease_ratio(severe_out) - 1.0) < 1e-6

    # Ca vết bệnh lớn ở mép lá (chạm lá khỏe ít nhưng area >= large_lesion_area)
    edge_lesion = np.zeros((32, 32), dtype=np.uint8)
    edge_lesion[20:24, 10:25] = 1   # lá khỏe phía dưới
    edge_lesion[5:20, 10:22] = 2    # vết bệnh 15x12=180 px ở mép trên lá
    edge_out = filter_lesions_on_leaf(edge_lesion)
    assert np.all(edge_out[5:20, 10:22] == 2), "Vết bệnh lớn ở mép lá phải được giữ"

    # 5. Kiểm tra đọc mask mode 'P' (palette), CornLeafSegmenter callable và lưu/nạp checkpoint
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        pal_path = tmp_path / "pal_mask.png"
        pal_arr = np.array([[0, 1, 2], [2, 1, 0]], dtype=np.uint8)
        pal_img = Image.fromarray(pal_arr, mode="P")
        pal_img.putpalette([0, 0, 0, 0, 200, 0, 220, 0, 0] + [0] * (256 * 3 - 9))
        pal_img.save(pal_path)
        assert np.array_equal(np.asarray(load_mask_pil(pal_path)), pal_arr)

        ckpt_path = tmp_path / "dummy_best.pt"
        torch.save(
            {
                "model_name": "unet_resnet34",
                "class_names": CLASS_NAMES,
                "image_size": (256, 256),
                "decoder_channels": cfg.decoder_channels,
                "state_dict": model.state_dict(),
            },
            ckpt_path,
        )
        segmenter = CornLeafSegmenter(ckpt_path, device="cpu")
        sample_img = Image.fromarray(np.random.randint(0, 255, (320, 480, 3), dtype=np.uint8), mode="RGB")

        pred_mask = segmenter(sample_img)
        assert isinstance(pred_mask, np.ndarray)
        assert pred_mask.ndim == 2
        assert pred_mask.shape == (320, 480)
        assert set(np.unique(pred_mask).tolist()).issubset({0, 1, 2})

        img_file = tmp_path / "leaf.png"
        msk_file = tmp_path / "leaf_mask.png"
        sample_img.save(img_file)
        Image.fromarray(pred_mask, mode="L").save(msk_file)
        res = check_pair(img_file, msk_file)
        assert res["status"] in {"OK", "WARN"}

        # 6. Kiểm tra chế độ 5 lớp (tách từng loại bệnh trên cùng 1 lá)
        m_bin = np.array([[0, 1, 2], [2, 1, 0]], dtype=np.uint8)
        assert np.array_equal(remap_mask_for_num_classes(m_bin, "Blight", 5), [[0, 1, 4], [4, 1, 0]])
        assert np.array_equal(remap_mask_for_num_classes(m_bin, "Healthy", 5), [[0, 1, 1], [1, 1, 0]])

        syn5 = np.zeros((32, 32), dtype=np.uint8)
        syn5[2:5, 2:5] = 4          # nhiễu ngoài nền -> phải xóa
        syn5[10:25, 10:25] = 1      # lá khỏe
        syn5[13:17, 13:17] = 3      # Gray_Leaf_Spot trên lá
        syn5[17:21, 13:17] = 4      # Blight chạm Gray_Leaf_Spot trên cùng 1 lá
        f5_cv = filter_lesions_on_leaf(syn5)
        f5_np = _filter_lesions_numpy(syn5.copy(), syn5 == 1, syn5 >= 2, True, 0.35, 3, 150, 64)
        assert np.array_equal(f5_cv, f5_np)
        assert np.all(f5_cv[2:5, 2:5] == 0)
        assert np.all(f5_cv[13:17, 13:17] == 3)
        assert np.all(f5_cv[17:21, 13:17] == 4)
        bd = disease_ratios_by_class(f5_cv, CLASS_NAMES_5)
        assert bd["Gray_Leaf_Spot"] > 0 and bd["Blight"] > 0 and bd["Common_Rust"] == 0.0

        cfg5 = Config.for_num_classes(5, pretrained=False).validate()
        m5 = UNetResNet34(num_classes=5, decoder_channels=cfg5.decoder_channels, pretrained=False, dropout=0.2).eval()
        logits5 = m5(torch.randn(1, 3, 256, 256))
        assert logits5.shape == (1, 5, 256, 256)
        # Kiểm tra SoftDiceLoss không phạt nổ ~1.0 khi batch thiếu hẳn lớp bệnh 2 và 3 (chỉ có 0, 1, 4)
        sparse_target5 = torch.zeros((1, 256, 256), dtype=torch.long)
        sparse_target5[:, 30:150, 30:150] = 1
        sparse_target5[:, 60:100, 60:100] = 4
        loss5 = build_criterion("focal_dice", label_smoothing=0.05)(logits5, sparse_target5)
        assert torch.isfinite(loss5)
        loss5.backward()

        ckpt5_path = tmp_path / "dummy_5cls.pt"
        torch.save(
            {
                "model_name": "unet_resnet34",
                "num_classes": 5,
                "class_names": CLASS_NAMES_5,
                "image_size": (256, 256),
                "decoder_channels": cfg5.decoder_channels,
                "state_dict": m5.state_dict(),
            },
            ckpt5_path,
        )
        seg5 = CornLeafSegmenter(ckpt5_path, device="cpu", use_tta=True)
        details5 = seg5.predict_with_details(sample_img)
        assert details5["segmentation_mask"].shape == (320, 480)
        assert set(details5["disease_breakdown"].keys()) == {"Common_Rust", "Gray_Leaf_Spot", "Blight"}
        assert set(np.unique(seg5.predict(sample_img, merge_diseases=True)).tolist()).issubset({0, 1, 2})

    print("ALL SELF-TESTS PASSED (3-class & 5-class architecture, losses, masks, post-processing, CornLeafSegmenter).")


def main():
    parser = argparse.ArgumentParser(description="Kiểm thử segmentation trên một ảnh hoặc chạy self-test")
    parser.add_argument("--self-test", action="store_true", help="Chạy bộ kiểm thử tự động không cần checkpoint")
    parser.add_argument("--checkpoint", type=str, default=None, help="Đường dẫn tới checkpoint best.pt")
    parser.add_argument("--image", type=str, default=None, help="Đường dẫn ảnh đầu vào để suy luận")
    parser.add_argument("--save-overlay", type=str, default=None, help="Đường dẫn lưu ảnh overlay kết quả")
    parser.add_argument(
        "--classifier-checkpoint",
        type=str,
        default=None,
        help="(Tùy chọn) Checkpoint của Đăng để test tích hợp integrated_predict",
    )
    args = parser.parse_args()

    if args.self_test or (args.checkpoint is None and args.image is None):
        run_self_tests()
        return

    if not args.checkpoint or not args.image:
        parser.error("Cần truyền đồng thời --checkpoint và --image (hoặc dùng --self-test).")

    segmenter = CornLeafSegmenter(args.checkpoint)
    details = segmenter.predict_with_details(args.image)
    mask = details["segmentation_mask"]
    dr = details["diseased_area_ratio"]
    print(f"Mask shape          : {mask.shape}, unique={np.unique(mask).tolist()}")
    print(f"Diseased area ratio : {f'{dr:.2%}' if dr is not None else 'None (no leaf detected)'}")
    if len(details["class_names"]) > 3:
        print(f"Disease breakdown   : {details['disease_breakdown']}")
    print(f"Pixel fractions     : {details['pixel_fractions']}")

    if args.save_overlay:
        with Image.open(args.image) as im:
            rgb = np.asarray(im.convert("RGB"))
        ov = overlay(rgb, mask, segmenter.class_colors, alpha=0.45)
        Image.fromarray(ov).save(args.save_overlay)
        print(f"Đã lưu ảnh overlay tại: {args.save_overlay}")

    if args.classifier_checkpoint:
        repo_root = Path(__file__).resolve().parent.parent
        dang_dir = repo_root / "dang_classification"
        if str(dang_dir) not in sys.path:
            sys.path.insert(0, str(dang_dir))
        from inference import CornLeafClassifier, integrated_predict

        classifier = CornLeafClassifier(args.classifier_checkpoint)
        merged = integrated_predict(args.image, classifier, segmenter=segmenter)
        print(
            f"Integrated result   : label={merged['disease_label']}, "
            f"conf={merged['confidence']:.4f}, diseased_ratio={merged['diseased_area_ratio']}"
        )


if __name__ == "__main__":
    main()
