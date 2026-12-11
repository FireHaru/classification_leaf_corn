"""Run the trained segmentation model on a real image and save mask/overlay."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageTk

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


def select_primary_leaf_polygon(image):
    """Let the user outline the one target leaf to clip background predictions."""
    import tkinter as tk

    scale = min(1.0, 1100 / image.width, 760 / image.height)
    display_size = (max(1, round(image.width * scale)), max(1, round(image.height * scale)))
    display_image = image.resize(display_size, Image.Resampling.LANCZOS)
    root = tk.Tk()
    root.title("Khoanh lá chính để lọc nền")
    root.attributes("-topmost", True)
    message = tk.Label(root, text="Bấm lần lượt quanh viền lá chính. Enter để áp dụng, Backspace lùi điểm, Esc bỏ qua.")
    message.pack()
    canvas = tk.Canvas(root, width=display_size[0], height=display_size[1], cursor="crosshair")
    canvas.pack()
    photo = ImageTk.PhotoImage(display_image)
    canvas.create_image(0, 0, anchor="nw", image=photo)
    points = []
    result = {"polygon": None}

    def repaint():
        canvas.delete("selection")
        for x, y in points:
            canvas.create_oval(x-3, y-3, x+3, y+3, fill="#00ffff", outline="black", tags="selection")
        if len(points) >= 2:
            canvas.create_line(*[coord for point in points for coord in point], fill="#00ffff", width=2, tags="selection")

    def add_point(event):
        points.append((event.x, event.y)); repaint()

    def undo(_event=None):
        if points: points.pop()
        repaint()

    def accept(_event=None):
        if len(points) >= 3:
            sx, sy = image.width / display_size[0], image.height / display_size[1]
            result["polygon"] = [(round(x*sx), round(y*sy)) for x, y in points]
            root.quit()

    def cancel(_event=None):
        root.quit()

    canvas.bind("<Button-1>", add_point)
    root.bind("<Return>", accept)
    root.bind("<BackSpace>", undo)
    root.bind("<Escape>", cancel)
    root.mainloop()
    root.destroy()
    return result["polygon"]


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, help="Ảnh cần phân đoạn; bỏ trống để mở hộp thoại")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--polygon-json", type=Path,
                        help="JSON containing main-leaf polygon points [[x,y], ...] in source-image pixels")
    parser.add_argument("--no-primary-leaf-selection", action="store_true",
                        help="Save raw automatic predictions without manually clipping to the main leaf")
    parser.add_argument("--contrast", type=float, default=1.05,
                        help="Input contrast factor (default 1.05; use 1.0 for original contrast)")
    parser.add_argument("--disease-threshold", type=float, default=0.40,
                        help="Disease probability cutoff inside the selected main-leaf polygon (lower catches more, may add false positives)")
    args = parser.parse_args()
    image_path = args.image or choose_image()
    if image_path is None:
        print("Chưa chọn ảnh."); return
    if not image_path.is_file(): parser.error(f"Không tìm thấy ảnh: {image_path}")
    if not args.checkpoint.is_file():
        parser.error(f"Chưa có checkpoint: {args.checkpoint}. Duyệt mask rồi chạy notebook huấn luyện trước.")

    predictor = SegmentationPredictor(args.checkpoint, contrast=args.contrast)
    with Image.open(image_path) as source:
        image = source.convert("RGB")
    if args.polygon_json:
        polygon = json.loads(args.polygon_json.read_text(encoding="utf-8"))
        if len(polygon) < 3 or any(len(point) != 2 for point in polygon):
            parser.error("--polygon-json must contain at least three [x,y] points")
    else:
        polygon = None if args.no_primary_leaf_selection else select_primary_leaf_polygon(image)
    if polygon:
        raw_mask = predictor.predict_mask(image)
        mask = predictor.predict_mask(image, main_leaf_polygon=polygon,
                                      disease_threshold=args.disease_threshold)
    else:
        raw_mask = predictor.predict_mask(image)
        mask = raw_mask.copy()
    mask_image = Image.fromarray(mask, mode="L")
    color_mask = colorize_mask(mask)
    overlay = make_overlay(image, mask)
    output = args.output_dir or args.checkpoint.parent / "real_image_predictions"
    output.mkdir(parents=True, exist_ok=True)
    stem = image_path.stem
    mask_path = output / f"{stem}_mask.png"
    raw_mask_path = output / f"{stem}_mask_raw.png"
    color_mask_path = output / f"{stem}_mask_color.png"
    overlay_path = output / f"{stem}_overlay.png"
    preview_path = output / f"{stem}_comparison.png"
    mask_image.save(mask_path)
    Image.fromarray(raw_mask, mode="L").save(raw_mask_path)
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
    print(f"Tương phản đầu vào: {predictor.contrast:.2f}x | ngưỡng bệnh: {args.disease_threshold:.2f}")
    print(f"Ảnh: {image_path}")
    print(f"Tỷ lệ pixel dự đoán vùng bệnh trên lá chính: {ratio:.2%}")
    print(f"Mask (0 nền, 1 lá chính, 2 vùng bệnh): {mask_path}")
    print(f"Mask tự động chưa lọc: {raw_mask_path}")
    print(f"Mask màu (đỏ=vùng bệnh, đen=các vùng còn lại): {color_mask_path}")
    print(f"Overlay: {overlay_path}")
    print(f"Ảnh so sánh (gốc | overlay | mask): {preview_path}")
    print("Tỷ lệ pixel không đồng nghĩa với mức độ nghiêm trọng sinh học; hãy kiểm tra overlay.")


if __name__ == "__main__":
    main()
