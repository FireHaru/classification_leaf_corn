# Module phân đoạn vùng bệnh lá ngô (`linh_segmentation`)

Module phân đoạn ngữ nghĩa (Semantic Segmentation) sử dụng kiến trúc **U-Net với encoder ResNet34** (pretrained ImageNet) để tách ảnh lá ngô thành 3 lớp pixel:

- `0`: `background` (nền, đất, hậu cảnh)
- `1`: `healthy_leaf` (vùng lá khỏe)
- `2`: `diseased_region` (vùng tổn thương / bệnh trên lá)

Module được thiết kế độc lập để tích hợp trực tiếp với `integrated_predict` của `dang_classification` và giao diện Streamlit của nhóm.

## Cấu trúc thư mục

```text
linh_segmentation/
├── __init__.py
├── config.py
├── models.py
├── losses.py
├── masks.py
├── inference.py
├── train.py
├── evaluate.py
├── test_segmenter.py
├── Segmentation_Training.ipynb
├── sync_to_drive.ps1
├── requirements.txt
└── README.md
```

Các file checkpoint (`.pt`) và dữ liệu ảnh/mask **không** đưa lên GitHub. File trọng số `best.pt` của bản mới nhất (`unet_resnet34_v2`) được lưu tại Google Drive chung của nhóm: **`Trí tuệ nhân tạo - OptiVision > Linh`**. Sau khi tải về, đặt vào đường dẫn:

```text
linh_segmentation/artifacts/unet_resnet34_v2/best.pt
```

## Cài đặt môi trường (Windows & GPU)

Cài đặt trước Python 3.12 cùng `torch==2.5.1` và `torchvision==0.20.1` (CUDA 12.1) trong `.venv` theo hướng dẫn tại `README.md` ở thư mục gốc, sau đó cài bổ sung các thư viện của module segmentation:

```powershell
.venv\Scripts\python.exe -m pip install -r linh_segmentation\requirements.txt
```

> Lưu ý: `requirements.txt` cố tình tách riêng `torch` và `torchvision` để tránh `pip` ghi đè bản CUDA sang bản CPU.

## API tích hợp với `dang_classification`

`CornLeafSegmenter` hỗ trợ nhận trực tiếp đối tượng `PIL.Image` (RGB) hoặc đường dẫn file ảnh, và trả về mask 2D kiểu `np.ndarray` (`uint8`) đúng kích thước gốc `(H, W)` gồm các nhãn `{0, 1, 2}`.

```python
from dang_classification.inference import CornLeafClassifier, integrated_predict
from linh_segmentation.inference import CornLeafSegmenter

classifier = CornLeafClassifier("dang_classification/artifacts/efficientnet_b0/best.pt")
segmenter = CornLeafSegmenter("linh_segmentation/artifacts/unet_resnet34_v2/best.pt")

# Cách 1: Truyền trực tiếp segmenter (callable) vào integrated_predict
result = integrated_predict("leaf.jpg", classifier, segmenter=segmenter)

# Cách 2: Gọi suy luận phân đoạn độc lập
mask = segmenter.predict("leaf.jpg")              # Mảng 2D uint8 gồm {0, 1, 2}
details = segmenter.predict_with_details("leaf.jpg")
# details gồm: segmentation_mask, diseased_area_ratio, pixel_fractions
```

- **Công thức tỷ lệ vùng bệnh:**
  $$\text{diseased\_area\_ratio} = \frac{\text{số pixel lớp } 2}{\text{số pixel lớp } 1 + \text{số pixel lớp } 2}$$
- **Hậu xử lý lọc nhiễu nền:** Mặc định `filter_background_noise=True` kích hoạt hàm `filter_lesions_on_leaf` nhằm loại bỏ các cụm dự đoán bệnh trôi nổi ngoài vùng đất/nền mà không tiếp xúc trực tiếp với phiến lá khỏe (hỗ trợ OpenCV và có nhánh dự phòng thuần NumPy).

## Huấn luyện và kiểm thử nhanh

- **Huấn luyện qua Notebook (Google Colab GPU):** Mở `linh_segmentation/Segmentation_Training.ipynb`, chỉnh `MODEL_NAME`, `NUM_CLASSES` (`3` hoặc `5`), `EPOCHS`, `IMAGE_SIZE`, `LOSS_NAME`, `USE_AMP` tại **Ô 4** (mục 2) và chạy tuần tự các ô.
- **Huấn luyện qua dòng lệnh (CLI):**
  ```powershell
  .venv\Scripts\python.exe linh_segmentation\train.py --data-root "<duong-dan-segmentation>" --output-dir linh_segmentation\artifacts\unet_resnet34_v3 --loss focal_dice --epochs 45 --image-size 256 --amp --skip-test
  ```
  (Mặc định đã bật chống quá khớp: `weight_decay=1e-2`, `decoder_dropout=0.15`, `freeze_encoder_epochs=3`, `grad_clip=1.0`, `label_smoothing=0.05`, `val_smooth_window=3`, `patience=12`, `balanced_sampler`. Hỗ trợ `--image-size 384` hoặc `512`.)
- **Thử nghiệm tách riêng 3 loại bệnh (chế độ 5 lớp: `0=nền, 1=lá khỏe, 2=Common_Rust, 3=Gray_Leaf_Spot, 4=Blight`):**
  ```powershell
  .venv\Scripts\python.exe linh_segmentation\train.py --data-root "<duong-dan-segmentation>" --output-dir linh_segmentation\artifacts\unet_resnet34_5cls --num-classes 5 --loss focal_dice --epochs 45 --amp --skip-test
  ```
  Khi nạp mask 3 lớp `0/1/2`, bộ huấn luyện tự quy đổi nhãn `2` sang `2/3/4` theo thư mục bệnh (và giữ nguyên nếu mask đã có nhãn `0..4`). Khi cần gọi `integrated_predict` bản 3 lớp cũ, truyền `CornLeafSegmenter(ckpt, merge_diseases_on_call=True)` hoặc `segmenter.predict(img, merge_diseases=True)`.
- **Đánh giá độc lập (so sánh trước/sau hậu xử lý, TTA, theo lớp bệnh & xuất ảnh đối chiếu):**
  ```powershell
  .venv\Scripts\python.exe linh_segmentation\evaluate.py --checkpoint linh_segmentation\artifacts\unet_resnet34_v3\best.pt --data-root "<duong-dan-segmentation>" --split val --tta --save-overlays
  # Chỉ chạy --split test một lần cuối khi đã chốt cấu hình trên validation
  ```
- **Kiểm thử nhanh & self-test:**
  ```powershell
  .venv\Scripts\python.exe linh_segmentation\test_segmenter.py --self-test
  .venv\Scripts\python.exe linh_segmentation\test_segmenter.py --checkpoint linh_segmentation\artifacts\unet_resnet34_v2\best.pt --image "D:\duong-dan\anh-la-ngo.jpg"
  ```
- **Đồng bộ mã nguồn sang Google Drive (để train trên Colab, bỏ qua `artifacts/` và `.pt`):**
  ```powershell
  powershell -ExecutionPolicy Bypass -File linh_segmentation\sync_to_drive.ps1 -DryRun
  powershell -ExecutionPolicy Bypass -File linh_segmentation\sync_to_drive.ps1
  ```

## Kết quả mốc Pilot và trạng thái hiện tại

Các kết quả dưới đây được huấn luyện trên **bộ pilot 40 cặp ảnh-mask** của Cường (chia `28 train / 4 val / 8 test`, kích thước đầu vào 256x256). Trọng số tốt nhất được chọn theo chỉ số `diseased_Dice` trên tập validation.

| Phiên bản | Cấu hình chính | Best Epoch | Val mIoU | Val Diseased Dice | Test mIoU | Test Diseased Dice |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `unet_resnet34` (v1) | `ce_dice`, 30 epochs | 28 | 0.6902 | 0.6491 | 0.6159 | 0.5877 |
| `unet_resnet34_v2` (v2) | `focal_dice`, Augmentation, tách LR encoder/decoder, CosineAnnealingLR, 40 epochs | 32 | 0.7202 | 0.6730 | **0.6275** | **0.6363** |
| `unet_resnet34_v3` (v3) | Chống quá khớp (`weight_decay=1e-2`, `Dropout2d`, `freeze_encoder=3`, `label_smoothing`, `val_smooth`) + TTA | — | **0.7261** | **0.6853** | *(chưa chạy test)* | *(chưa chạy test)* |
| `unet_resnet34_5cls` | Thử nghiệm 5 lớp tách riêng 3 bệnh (`mean_disease_dice`: Val `0.4218`, Test `0.5080`) | 35 | 0.5025 | 0.6246 | 0.4618 | 0.5414 |

### Ghi chú & hướng cải thiện cho bản chính thức

- **Kết quả:** Bộ 40 mask pilot còn chờ rà soát/duyệt chuẩn hóa nhãn cuối cùng với Cường, do đó kết quả `unet_resnet34_v2` là **mốc tích hợp (pilot baseline)** để Đăng và Ánh nối pipeline và dựng giao diện, chưa phải kết quả đánh giá cuối cùng.
- **Hạn chế đã ghi nhận trên tập pilot (28 ảnh train):**
  1. Một số ảnh chụp ngoài ruộng có hậu cảnh đất nâu/cỏ phức tạp vẫn có thể phát sinh nhận nhầm vùng nền nếu mảng nền tiếp giáp sát mép lá.
  2. Các chấm bệnh nhỏ li ti (đặc biệt ở lớp `Common_Rust`) dễ bị bỏ sót khi ảnh đầu vào bị thu nhỏ về độ phân giải 256x256.
- **Kế hoạch vòng huấn luyện chính thức (sau khi Cường bổ sung thêm mask):**
  1. Bổ sung đa dạng mẫu `Common_Rust` và ảnh ngoài ruộng có nền đất/cỏ/ngón tay cầm lá theo guideline đã thống nhất.
  2. Nâng độ phân giải đầu vào lên 384x384 (hoặc 512x512) để giữ chi tiết các đốm bệnh nhỏ.
  3. Giữ nghiêm tắc tách độc lập tập đánh giá tích hợp (không trùng dữ liệu huấn luyện của cả classification lẫn segmentation) và chỉ dùng tập test để báo cáo một lần cuối cùng.