"""Chạy thử pipeline tích hợp Đăng (phân loại) + Linh (phân vùng 3 lớp) trên 1 ảnh hoặc cả thư mục."""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

try:
    from .integration import CornLeafIntegratedPipeline, discover_default_checkpoints
    from .postprocess import DEFAULT_ALPHA_THRESH, is_rembg_available
except ImportError:
    from integration import CornLeafIntegratedPipeline, discover_default_checkpoints
    from postprocess import DEFAULT_ALPHA_THRESH, is_rembg_available

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _pick_image_dialog() -> Path | None:
    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        path = filedialog.askopenfilename(
            title="Chọn ảnh lá ngô để chạy tích hợp (Đăng + Linh)",
            filetypes=[("Ảnh", "*.jpg *.jpeg *.png *.bmp *.webp"), ("Tất cả file", "*.*")],
        )
        root.destroy()
        return Path(path) if path else None
    except Exception as exc:
        raise RuntimeError(
            "Không mở được hộp thoại chọn ảnh. Hãy truyền --image <ảnh> hoặc --input-dir <thư mục>."
        ) from exc


def _collect_images(image: Path | None, input_dir: Path | None) -> List[Path]:
    if image is not None:
        if not image.is_file():
            raise FileNotFoundError(f"Không tìm thấy ảnh: {image}")
        return [image]
    if input_dir is not None:
        if not input_dir.is_dir():
            raise FileNotFoundError(f"Không tìm thấy thư mục ảnh: {input_dir}")
        imgs = sorted(p for p in input_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS)
        if not imgs:
            raise FileNotFoundError(f"Không có ảnh hợp lệ nào trong {input_dir}")
        return imgs
    picked = _pick_image_dialog()
    return [picked] if picked is not None else []


def _save_triptych(rgb: np.ndarray, res: dict, img_path: Path, out_png: Path) -> None:
    label = res["disease_label"]
    conf = res["confidence"] * 100.0
    ratio = res["diseased_area_ratio"]
    pct_str = f"{ratio * 100:.1f}%" if ratio is not None else "N/A"
    sev = res["severity_level"]
    n_reg = res["num_drawn_regions"]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    axes[0].imshow(rgb)
    axes[0].set_title(f"Ảnh gốc: {img_path.name}", fontsize=9)
    axes[1].imshow(res["mask_overlay_image"])
    axes[1].set_title(f"Phân vùng 3 lớp | Tổn thương: {pct_str} ({sev})", fontsize=9)
    axes[2].imshow(res["annotated_image"])
    axes[2].set_title(f"Tích hợp: {label} ({conf:.1f}%) | {n_reg} vùng", fontsize=9)
    for ax in axes:
        ax.axis("off")

    if res.get("conflict_note"):
        fig.suptitle(res["conflict_note"], fontsize=9, color="#b34700", y=0.02)

    plt.tight_layout()
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    default_clf, default_seg = discover_default_checkpoints()

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, help="Đường dẫn 1 ảnh cần kiểm tra")
    parser.add_argument("--input-dir", type=Path, help="Đường dẫn thư mục chứa nhiều ảnh cần chạy hàng loạt")
    parser.add_argument("--clf-ckpt", type=Path, default=default_clf, help="Checkpoint best.pt của Đăng")
    parser.add_argument("--seg-ckpt", type=Path, default=default_seg, help="Checkpoint best.pt của Linh (3 hoặc 5 lớp)")
    parser.add_argument("--dang-dir", type=Path, default=None, help="Đường dẫn thư mục dang_classification (mặc định tự tìm)")
    parser.add_argument("--out-dir", type=Path, default=Path("linh_segmentation/integrated_results"))
    parser.add_argument("--draw-mode", choices=["contour", "box", "both"], default="contour")
    parser.add_argument("--overlay-alpha", type=float, default=0.25)
    parser.add_argument(
        "--disease-thresh",
        type=float,
        default=None,
        help="Ngưỡng xác suất tối thiểu cho pixel bệnh (mặc định None = argmax chuẩn; đặt 0.55-0.65 nếu muốn cắt bớt khe xanh)",
    )
    parser.add_argument(
        "--alpha-thresh",
        type=int,
        default=DEFAULT_ALPHA_THRESH,
        help="Ngưỡng alpha rembg (0-255; mặc định 140, tăng lên 170-190 nếu dính nền lá mờ)",
    )
    parser.add_argument("--no-tta", action="store_true", help="Tắt TTA để chạy nhanh hơn trên CPU")
    parser.add_argument("--no-rembg", action="store_true", help="Tắt rembg tách tiền cảnh")
    args = parser.parse_args()

    if args.clf_ckpt is None or not args.clf_ckpt.is_file():
        parser.error(
            f"Không tìm thấy checkpoint của Đăng ({args.clf_ckpt}). "
            "Hãy truyền rõ --clf-ckpt dang_classification/artifacts/.../best.pt"
        )
    if args.seg_ckpt is None or not args.seg_ckpt.is_file():
        parser.error(
            f"Không tìm thấy checkpoint của Linh ({args.seg_ckpt}). "
            "Hãy truyền rõ --seg-ckpt linh_segmentation/artifacts/.../best.pt"
        )

    images = _collect_images(args.image, args.input_dir)
    if not images:
        print("Bạn chưa chọn ảnh nào.")
        return

    use_rembg = not args.no_rembg
    rembg_ready = is_rembg_available() if use_rembg else False
    rembg_status = "OFF (--no-rembg)" if not use_rembg else ("ON" if rembg_ready else "KHÔNG KHẢ DỤNG (chưa cài rembg)")

    print(f"Classifier (Đăng) : {args.clf_ckpt}")
    print(f"Segmenter  (Linh) : {args.seg_ckpt}")
    thresh_str = "auto (argmax)" if args.disease_thresh is None else f"{args.disease_thresh:.2f}"
    print(
        f"Chế độ vẽ         : {args.draw_mode} | TTA={not args.no_tta} | "
        f"rembg={rembg_status} (alpha>={args.alpha_thresh}) | disease_thresh={thresh_str}"
    )
    if use_rembg and not rembg_ready:
        print(
            "[CẢNH BÁO] Môi trường .venv hiện chưa cài `rembg` và `onnxruntime`!\n"
            "           Ảnh chụp ngoài đồng sẽ bị dính nền ruộng/cỏ phía sau vào mask.\n"
            "           Hãy cài ngay bằng lệnh: .\\.venv\\Scripts\\python.exe -m pip install rembg onnxruntime"
        )

    pipeline = CornLeafIntegratedPipeline(
        classifier_ckpt=args.clf_ckpt,
        segmenter_ckpt=args.seg_ckpt,
        dang_dir=args.dang_dir,
        use_tta=not args.no_tta,
        isolate_main_leaf=not args.no_rembg,
        disease_threshold=args.disease_thresh,
        alpha_thresh=args.alpha_thresh,
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows = []

    for idx, img_path in enumerate(images, start=1):
        with Image.open(img_path) as im:
            pil_img = im.convert("RGB")
        rgb = np.asarray(pil_img, dtype=np.uint8)

        res = pipeline.predict(
            pil_img,
            overlay_alpha=args.overlay_alpha,
            draw_mode=args.draw_mode,
        )

        ratio = res["diseased_area_ratio"]
        pct = round(ratio * 100.0, 2) if ratio is not None else 0.0
        rel_name = (
            str(img_path.relative_to(args.input_dir)).replace("\\", "/")
            if args.input_dir is not None
            else img_path.name
        )
        safe_stem = rel_name.replace("/", "__").rsplit(".", 1)[0]
        out_png = args.out_dir / f"{idx:03d}_{safe_stem}.png"
        _save_triptych(rgb, res, img_path, out_png)

        rows.append({
            "file": rel_name,
            "disease_label": res["disease_label"],
            "confidence_pct": round(res["confidence"] * 100.0, 2),
            "diseased_area_pct": pct,
            "severity_level": res["severity_level"],
            "num_regions": res["num_drawn_regions"],
            "agreement": res["agreement"],
            "pathogen": res["pathogen"],
            "conflict_note": res["conflict_note"],
            "output_image": out_png.name,
        })
        print(
            f"[{idx}/{len(images)}] {rel_name} -> "
            f"Đăng: {res['disease_label']} ({res['confidence']*100:.1f}%) | "
            f"Linh: {pct:.1f}% ({res['severity_level']}, {res['num_drawn_regions']} vùng) | "
            f"{res['agreement']}"
        )

    csv_path = args.out_dir / "integrated_summary.csv"
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nHoàn tất! Đã lưu {len(rows)} ảnh đối chiếu và bảng tổng hợp tại: {args.out_dir.resolve()}")


if __name__ == "__main__":
    main()
