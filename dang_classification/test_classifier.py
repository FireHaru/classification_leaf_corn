"""Try the trained corn-leaf classifier on one image."""
import argparse
from pathlib import Path
import sys

from inference import CornLeafClassifier

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


HERE = Path(__file__).resolve().parent
DEFAULT_CHECKPOINT = HERE / "artifacts" / "efficientnet_b0" / "best.pt"


def choose_image():
    """Open a Windows file picker when no image path was provided."""
    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        path = filedialog.askopenfilename(
            title="Chọn ảnh lá ngô để phân loại",
            filetypes=[("Ảnh", "*.jpg *.jpeg *.png *.bmp *.webp"), ("Tất cả file", "*.*")],
        )
        root.destroy()
        return Path(path) if path else None
    except Exception as exc:
        raise RuntimeError("Không mở được hộp thoại chọn ảnh. Hãy chạy lại với --image <đường_dẫn_ảnh>.") from exc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, help="Ảnh JPG/PNG cần phân loại; bỏ trống để mở hộp chọn file")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    args = parser.parse_args()

    image_path = args.image or choose_image()
    if image_path is None:
        print("Bạn chưa chọn ảnh.")
        return
    if not image_path.is_file():
        parser.error(f"Không tìm thấy ảnh: {image_path}")
    if not args.checkpoint.is_file():
        parser.error(f"Không tìm thấy checkpoint: {args.checkpoint}")

    classifier = CornLeafClassifier(args.checkpoint)
    result = classifier.predict(image_path)
    print(f"Thiết bị: {classifier.device}")
    print(f"Ảnh: {image_path}")
    print(f"Dự đoán: {result['disease_label']}")
    print(f"Confidence: {result['confidence']:.2%}")
    print("Xác suất theo lớp:")
    for label, probability in sorted(result["probabilities"].items(), key=lambda item: item[1], reverse=True):
        print(f"  {label:<18} {probability:.2%}")
    print("Lưu ý: confidence là độ tự tin của nhãn ảnh, không xác nhận tác nhân gây bệnh.")


if __name__ == "__main__":
    main()
