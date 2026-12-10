# Module phân đoạn vùng bệnh lá ngô (`linh_segmentation`)

Module phân đoạn ngữ nghĩa (Semantic Segmentation) sử dụng kiến trúc **U-Net với encoder ResNet34** (pretrained ImageNet) hỗ trợ cả hai chế độ **3 lớp** và **5 lớp**:

- **Chế độ 3 lớp:** `0=background`, `1=healthy_leaf`, `2=diseased_region`.
- **Chế độ 5 lớp (mặc định triển khai mới nhất ở `384×384`):**
  - `0`: `background` (nền, đất, hậu cảnh)
  - `1`: `healthy_leaf` (vùng lá khỏe — xanh lá)
  - `2`: `Common_Rust` (bệnh gỉ sắt — xanh lơ Cyan)
  - `3`: `Gray_Leaf_Spot` (bệnh đốm lá xám — vàng chanh)
  - `4`: `Blight` (bệnh cháy lá — hồng tím)

Module được thiết kế độc lập để tích hợp trực tiếp với `integrated_predict` của `dang_classification` và giao diện Streamlit của nhóm.

## Cấu trúc thư mục

```text
linh_segmentation/
├── __init__.py
├── config.py
├── models.py
├── losses.py
├── masks.py
├── postprocess.py
├── inference.py
├── train.py
├── evaluate.py
├── test_segmenter.py
├── test_regression.py
├── Segmentation_Training.ipynb
├── sync_to_drive.ps1
├── requirements.txt
└── README.md
```

Các file checkpoint (`.pt`) và dữ liệu ảnh/mask **không** đưa lên GitHub. File trọng số `best.pt` mới nhất được lưu tại Google Drive chung của nhóm: **`Trí tuệ nhân tạo - OptiVision > Linh`**. Sau khi tải về, đặt vào:

```text
linh_segmentation/artifacts/<MODEL_NAME>/best.pt
```

## Cài đặt môi trường (Windows & GPU)

Cài đặt trước Python 3.12 cùng `torch==2.5.1` và `torchvision==0.20.1` (CUDA 12.1) trong `.venv` theo hướng dẫn tại `README.md` ở thư mục gốc, sau đó cài bổ sung thư viện của module segmentation và bộ tách nền `rembg`:

```powershell
.venv\Scripts\python.exe -m pip install -r linh_segmentation\requirements.txt
.venv\Scripts\python.exe -m pip install rembg onnxruntime
```

> Lưu ý: `requirements.txt` cố tình tách riêng `torch` và `torchvision` để tránh `pip` ghi đè bản CUDA sang bản CPU.

## API tích hợp với `dang_classification` & Streamlit

`CornLeafSegmenter` nhận trực tiếp đối tượng `PIL.Image` (RGB) hoặc đường dẫn file ảnh, nội suy song tuyến (`bilinear`) xác suất về đúng độ phân giải ảnh gốc trước khi `argmax`, sau đó chạy chuỗi hậu xử lý thống nhất (`rembg` 3 khóa an toàn $\rightarrow$ `filter_main_leaf` $\rightarrow$ `filter_lesions_on_leaf`).

```python
from dang_classification.inference import CornLeafClassifier, integrated_predict
from linh_segmentation.inference import CornLeafSegmenter

classifier = CornLeafClassifier("dang_classification/artifacts/efficientnet_b0/best.pt")
segmenter = CornLeafSegmenter(
    "linh_segmentation/artifacts/unet_resnet_cl/best.pt",
    merge_diseases_on_call=True,  # Gộp 5 lớp -> 3 lớp khi truyền vào integrated_predict bản cũ
    use_tta=True,
)

# Cách 1: Truyền trực tiếp segmenter (callable) vào integrated_predict
result = integrated_predict("leaf.jpg", classifier, segmenter=segmenter)

# Cách 2: Gọi suy luận phân đoạn & khoanh viền sắc nét cho Streamlit / báo cáo
mask = segmenter.predict("leaf.jpg")
details = segmenter.predict_with_details("leaf.jpg", overlay_alpha=0.0, adaptive=True)
```

Các trường chính trong `details`:
- `segmentation_mask`: mảng 2D `uint8` đồng bộ với số liệu thống kê (đã gọt nhiễu viền mép lá).
- `has_leaf`, `severity_level` (`none` / `light` / `moderate` / `severe`).
- `diseased_area_ratio`: tổng pixel bệnh (`>= 2`) / tổng pixel lá (`>= 1`).
- `disease_breakdown`: tỷ lệ diện tích từng loại bệnh trên phiến lá.
- `detected_diseases` & `num_drawn_regions`: danh sách bệnh và số ổ bệnh thực sự được khoanh viền trên ảnh (khớp 100% với `annotated_image`).
- `boxes`, `annotated_image` (viền contour kép sắc nét vẽ 2 vòng không đè chữ), `pixel_fractions`.

## Huấn luyện và kiểm thử nhanh

- **Huấn luyện qua Notebook (Google Colab GPU):** Mở `linh_segmentation/Segmentation_Training.ipynb`, chỉnh `MODEL_NAME`, `NUM_CLASSES` (`3` hoặc `5`), `EPOCHS`, `IMAGE_SIZE`, `LOSS_NAME`, `USE_AMP` tại **Ô 4** (mục 2) và chạy tuần tự các ô.
- **Huấn luyện qua dòng lệnh (CLI):**
  ```powershell
  .venv\Scripts\python.exe linh_segmentation\train.py --data-root "<duong-dan-segmentation>" --output-dir linh_segmentation\artifacts\unet_resnet_cl --num-classes 5 --loss focal_dice --epochs 55 --batch-size 4 --image-size 384 --amp
  ```
- **Đánh giá độc lập (so sánh `raw` vs `filtered`, TTA, theo từng lớp bệnh & xuất ảnh đối chiếu không phủ đen nền):**
  ```powershell
  .venv\Scripts\python.exe linh_segmentation\evaluate.py --checkpoint linh_segmentation\artifacts\unet_resnet_cl\best.pt --data-root "<duong-dan-segmentation>" --split val --tta --save-overlays
  # Chỉ chạy --split test một lần cuối khi đã chốt cấu hình trên validation
  ```
- **Kiểm thử nhanh (`self-test` & `regression tests` trên CPU):**
  ```powershell
  .venv\Scripts\python.exe linh_segmentation\test_segmenter.py --self-test
  .venv\Scripts\python.exe linh_segmentation\test_regression.py
  .venv\Scripts\python.exe linh_segmentation\test_segmenter.py --checkpoint linh_segmentation\artifacts\unet_resnet_cl\best.pt --image "D:\duong-dan\anh-la-ngo.jpg"
  ```
- **Đồng bộ mã nguồn sang Google Drive (bỏ qua `artifacts/` và `.pt`):**
  ```powershell
  powershell -ExecutionPolicy Bypass -File linh_segmentation\sync_to_drive.ps1 -DryRun
  powershell -ExecutionPolicy Bypass -File linh_segmentation\sync_to_drive.ps1
  ```

## Kết quả mốc Pilot và trạng thái hiện tại

Các kết quả dưới đây được huấn luyện trên **bộ pilot 40 cặp ảnh-mask** của Cường (chia `28 train / 4 val / 8 test`). Trọng số tốt nhất được chọn theo chỉ số `diseased_Dice` trên tập validation.

| Phiên bản | Cấu hình chính | Best Epoch | Val mIoU | Val Diseased Dice | Test mIoU | Test Diseased Dice |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `unet_resnet34` (v1) | `ce_dice`, 30 epochs, 256×256 | 28 | 0.6902 | 0.6491 | 0.6159 | 0.5877 |
| `unet_resnet34_v2` (v2) | `focal_dice`, Augmentation, tách LR encoder/decoder, CosineAnnealingLR, 40 epochs | 32 | 0.7202 | 0.6730 | **0.6275** | **0.6363** |
| `unet_resnet34_v3` (v3) | Chống quá khớp (`weight_decay=1e-2`, `Dropout2d`, `freeze_encoder=3`, `label_smoothing`, `val_smooth`) + TTA | — | **0.7261** | **0.6853** | *(chưa chạy test)* | *(chưa chạy test)* |
| `unet_resnet34_5cls` | Thử nghiệm 5 lớp tách riêng 3 bệnh (`mean_disease_dice`: Val `0.4218`, Test `0.5080`) | 35 | 0.5025 | 0.6246 | 0.4618 | 0.5414 |

> Lưu ý: Từ phiên bản hậu xử lý & đánh giá mới (`evaluate.py`), các lớp vắng mặt hoàn toàn trong từng thư mục `per_class` trả về `null`/`N/A` thay vì `1.0` để tránh thổi phồng điểm trung bình ở chế độ 5 lớp.
