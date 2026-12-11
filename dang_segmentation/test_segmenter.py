"""Run the trained segmentation model on a real image and save mask/overlay."""
import argparse
from pathlib import Path
import sys

from PIL import Image

from inference import SegmentationPredictor, colorize_mask, make_overlay


HERE = Path(__file__).resolve().parent
DEFAULT_CHECKPOINT = HERE / "artifacts" / "best.pt"


def choose_image():
    import tkinter as tk
    from tkinter import filedialog

    root = tk.Tk(); root.withdraw(); root.attributes("-topmost", True)
    selected = filedialog.askopenfilename(
        title="Chọn ảnh lá ngô để phân đoạn",
        filetypes=[("Ảnh", "*.jpg *.jpeg *.png *.bmp *.webp"), ("Tất cả file", "*.*")],
    )
    root.destroy()
    return Path(selected) if selected else None


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, help="Ảnh cần phân đoạn; bỏ trống để mở hộp thoại")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    image_path = args.image or choose_image()
    if image_path is None:
        print("Chưa chọn ảnh."); return
    if not image_path.is_file(): parser.error(f"Không tìm thấy ảnh: {image_path}")
    if not args.checkpoint.is_file():
        parser.error(f"Chưa có checkpoint: {args.checkpoint}. Duyệt mask rồi chạy notebook huấn luyện trước.")

    predictor = SegmentationPredictor(args.checkpoint)
    with Image.open(image_path) as source:
        image = source.convert("RGB")
    mask = predictor.predict_mask(image)
    mask_image = Image.fromarray(mask, mode="L")
    color_mask = colorize_mask(mask)
    overlay = make_overlay(image, mask)
    output = args.output_dir or args.checkpoint.parent / "real_image_predictions"
    output.mkdir(parents=True, exist_ok=True)
    stem = image_path.stem
    mask_path = output / f"{stem}_mask.png"
    color_mask_path = output / f"{stem}_mask_color.png"
    overlay_path = output / f"{stem}_overlay.png"
    preview_path = output / f"{stem}_comparison.png"
    mask_image.save(mask_path)
    color_mask.save(color_mask_path)
    overlay.save(overlay_path)
    comparison = Image.new("RGB", (image.width * 3, image.height), "white")
    comparison.paste(image, (0, 0)); comparison.paste(overlay, (image.width, 0))
    comparison.paste(color_mask, (image.width * 2, 0))
    comparison.save(preview_path)

    leaf_pixels = int(((mask == 1) | (mask == 2)).sum())
    disease_pixels = int((mask == 2).sum())
    ratio = disease_pixels / leaf_pixels if leaf_pixels else 0.0
    print(f"Thiết bị: {predictor.device}")
    print(f"Ảnh: {image_path}")
    print(f"Tỷ lệ pixel dự đoán vùng bệnh trên lá chính: {ratio:.2%}")
    print(f"Mask (0 nền, 1 lá chính, 2 vùng bệnh): {mask_path}")
    print(f"Mask màu (đen=nền, xanh=lá chính, đỏ=vùng bệnh): {color_mask_path}")
    print(f"Overlay: {overlay_path}")
    print(f"Ảnh so sánh (gốc | overlay | mask): {preview_path}")
    print("Tỷ lệ pixel không đồng nghĩa với mức độ nghiêm trọng sinh học; hãy kiểm tra overlay.")


if __name__ == "__main__":
    main()
