```

Các file checkpoint (`.pt`) và dữ liệu ảnh/mask **không** đưa lên GitHub. File trọng số `best.pt` mới nhất được lưu tại Google Drive chung của nhóm: **`Trí tuệ nhân tạo - OptiVision > Linh`**. Sau khi tải về, đặt vào:

```text
linh_segmentation/artifacts/unet_resnet_256/best.pt
```

## Cài đặt môi trường (Windows & GPU)

Cài đặt trước Python 3.12 cùng `torch==2.5.1` và `torchvision==0.20.1` (CUDA 12.1) trong `.venv` theo hướng dẫn tại `README.md` ở thư mục gốc, sau đó cài bổ sung thư viện của module segmentation và bộ tách nền `rembg`:

```powershell
.venv\Scripts\python.exe -m pip install -r linh_segmentation\requirements.txt
.venv\Scripts\python.exe -m pip install rembg onnxruntime
```

> Lưu ý: `requirements.txt` cố tình tách riêng `torch` và `torchvision` để tránh `pip` ghi đè bản CUDA sang bản CPU.

## API tích hợp với `dang_classification` & Streamlit

`CornLeafSegmenter` nhận trực tiếp đối tượng `PIL.Image` (RGB) hoặc đường dẫn file ảnh, nội suy song tuyến (`bilinear`) xác suất về đúng độ phân giải ảnh gốc trước khi `argmax`, sau đó chạy chuỗi hậu xử lý thống nhất (`rembg` -> `filter_main_leaf` -> `filter_lesions_on_leaf`).

```python
from dang_classification.inference import CornLeafClassifier
from linh_segmentation.inference import CornLeafSegmenter
from linh_segmentation.integration import CornLeafIntegratedPipeline

classifier = CornLeafClassifier("dang_classification/artifacts/efficientnet_b0/best.pt")
segmenter = CornLeafSegmenter(
    "linh_segmentation/artifacts/unet_resnet_256/best.pt",
    use_tta=True,
)

# Cách 1: Chạy pipeline tích hợp đầy đủ (Phân loại Đăng + Phân vùng Linh)
pipeline = CornLeafIntegratedPipeline(classifier=classifier, segmenter=segmenter)
integrated = pipeline.predict("leaf.jpg")

# Cách 2: Gọi suy luận phân đoạn riêng lẻ cho Streamlit / báo cáo
mask = segmenter.predict("leaf.jpg")
details = segmenter.predict_with_details("leaf.jpg", overlay_alpha=0.0, adaptive=True)
```

Các trường chính trong `details`:
- `segmentation_mask`: mảng 2D `uint8` đồng bộ với số liệu thống kê (đã lọc nhiễu viền mép lá).
- `has_leaf`, `severity_level` (`none` / `light` / `moderate` / `severe`).
- `diseased_area_ratio`: tổng pixel bệnh (`>= 2`) / tổng pixel lá (`>= 1`).
- `disease_breakdown`: tỷ lệ diện tích từng loại bệnh trên phiến lá (khi chạy mô hình 5 lớp).
- `detected_diseases` & `num_drawn_regions`: danh sách bệnh và số ổ bệnh thực sự được khoanh viền trên ảnh (khớp 100% với `annotated_image`).
- `boxes`, `annotated_image` (viền contour sắc nét không đè chữ), `pixel_fractions`.

## Huấn luyện và chạy kiểm thử nhanh

- **Chạy chẩn đoán tích hợp (tự mở hộp thoại chọn ảnh):**
  ```powershell
  .venv\Scripts\python.exe linh_segmentation\run_integrated.py
  ```
  Hoặc chỉ định rõ checkpoint và ảnh:
  ```powershell
  .venv\Scripts\python.exe linh_segmentation\run_integrated.py `
    --clf-ckpt "dang_classification\artifacts\efficientnet_b0\best.pt" `
    --seg-ckpt "linh_segmentation\artifacts\unet_resnet_256\best.pt" `
    --image "D:\duong-dan\anh-la-ngo.jpg"
  ```
- **Huấn luyện qua Notebook (Google Colab GPU):** Mở `linh_segmentation/Segmentation_Training.ipynb`, chỉnh `MODEL_NAME`, `NUM_CLASSES` (`3` hoặc `5`), `EPOCHS`, `IMAGE_SIZE`, `LOSS_NAME`, `USE_AMP` tại **Ô 4** và chạy tuần tự các ô.
- **Huấn luyện qua dòng lệnh (CLI):**
  ```powershell
  .venv\Scripts\python.exe linh_segmentation\train.py --data-root "<duong-dan-segmentation>" --output-dir linh_segmentation\artifacts\unet_resnet_256 --num-classes 3 --loss focal_dice --epochs 55 --batch-size 8 --image-size 256 --amp
  ```
- **Đánh giá độc lập (`raw` vs `filtered`, TTA & xuất ảnh đối chiếu):**
  ```powershell
  .venv\Scripts\python.exe linh_segmentation\evaluate.py --checkpoint linh_segmentation\artifacts\unet_resnet_256\best.pt --data-root "<duong-dan-segmentation>" --split test --tta --save-overlays
  ```
- **Kiểm thử nhanh (`self-test` & `regression tests` trên CPU):**
  ```powershell
  .venv\Scripts\python.exe linh_segmentation\test_segmenter.py --self-test
  .venv\Scripts\python.exe linh_segmentation\test_regression.py
  ```
- **Đồng bộ mã nguồn sang Google Drive (bỏ qua `artifacts/` và `.pt`):**
  ```powershell
  powershell -ExecutionPolicy Bypass -File linh_segmentation\sync_to_drive.ps1 -DryRun
  powershell -ExecutionPolicy Bypass -File linh_segmentation\sync_to_drive.ps1
  ```

## Kết quả thực nghiệm

### 1. So sánh các mốc huấn luyện trên bộ dữ liệu segmentation

### 1. Kết quả huấn luyện trên bộ dữ liệu segmentation

| Phiên bản | Cấu hình chính | Best Epoch | Val mIoU | Val Diseased Dice | Test mIoU | Test Mean Dice | Test Diseased Dice |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`unet_resnet_256` (3 lớp — chính)** | **3 lớp (`0=bg`, `1=healthy`, `2=diseased`), 256×256, tích hợp hậu xử lý** | **36** | **0.7531** | **0.7136** | **0.6817** | **0.8009** | **0.6447** |
| `unet_resnet34_5cls` (5 lớp — tham khảo) | 5 lớp tách riêng 3 bệnh (`mean_disease_dice`: Val `0.4218`, Test `0.5080`) | 35 | 0.5025 | 0.6246 | 0.4618 | — | 0.5414 |

> Lưu ý: Từ phiên bản hậu xử lý & đánh giá mới (`evaluate.py`), các lớp vắng mặt hoàn toàn trong từng thư mục `per_class` trả về `null`/`N/A` thay vì `1.0` để tránh thổi phồng điểm trung bình ở chế độ 5 lớp.

### 2. Kiểm thử tích hợp trên 5 ảnh thực địa (`efficientnet_b0` + `unet_resnet_256`)

Cấu hình chạy: `contour` | `TTA=True` | `rembg=ON (alpha>=100)` | `disease_thresh=auto (argmax)`.

| Ảnh | Phân loại (Đăng) | Phân vùng 3 lớp (Linh) | Số vùng | Trạng thái | Ghi chú |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `1.jpg` | `Common_Rust` (100.0%) | 25.4% (`severe`) | 21 | `agree` | Tách sạch nền đất, viền ôm sát cụm gỉ sắt |
| `2.jpg` | `Common_Rust` (68.1%) | 44.0% (`severe`) | 14 | `agree` | Tách nền tốt; còn sót vệt sáng nhạt nửa trái (ca khó góc nghiêng) |
| `3.jpg` | `Common_Rust` (100.0%) | 80.1% (`severe`) | 8 | `agree` | Bắt sát mật độ bệnh dày trên hai lá xếp chồng; sót vài chấm nhỏ mép dưới |
| `4.jpg` | `Common_Rust` (100.0%) | 59.5% (`severe`) | 7 | `agree` | Loại sạch nền ruộng và bàn tay cầm lá; gom vùng liền mạch |
| `5.jpg` | `Common_Rust` (98.3%) | 33.4% (`severe`) | 26 | `agree` | Bám sát cả vệt bệnh dọc lẫn các cụm đốm hai bên gân lá |

### 3. Minh họa trực quan kết quả tích hợp

![Tích hợp 1.jpg](assets/001_1.png)
![Tích hợp 2.jpg](assets/001_2.png)
![Tích hợp 3.jpg](assets/001_3.png)
![Tích hợp 4.jpg](assets/001_4.png)
![Tích hợp 5.jpg](assets/001_5.png)