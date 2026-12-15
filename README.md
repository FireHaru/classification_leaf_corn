# Corn Leaf Disease Classification & Multi-Disease Segmentation Pipeline

Hệ thống nhận diện và phân đoạn bệnh lá ngô gồm 3 bước trong [Corn_Leaf_Disease_Pipeline.ipynb](Corn_Leaf_Disease_Pipeline.ipynb):

1. **Bước 1 — Phân loại 4 nhóm bệnh (`EfficientNet-B0`, `224×224`)**:
   - Phân loại ảnh lá ngô thành 4 nhóm: `Healthy`, `Common_Rust` (Bệnh gỉ sắt), `Gray_Leaf_Spot` (Bệnh đốm lá xám), `Blight` (Bệnh cháy lá).
   - **Test Accuracy (628 ảnh)**: **97.61%** | **Macro F1**: **0.9693**.
2. **Bước 2 — Xác định vùng lá chính (`ResNet34-UNet 512×512` + lọc độ nét cục bộ)**:
   - Hỗ trợ **nhiều lá chính** trong cùng khung hình, tự động loại bỏ nền, tay người và các lá phụ quá mờ ngoài vùng lấy nét.
   - **Test Main-Leaf IoU**: **0.9886** (IoU trên ảnh kiểm chứng gán tay `18e28174dd18`: **0.9566**).
3. **Bước 3 — Phát hiện đa bệnh, tô mask, tính `%` & khoanh vùng ghi tên từng bệnh**:
   - Mô hình phân đoạn 5 lớp (`Background`, `Healthy_Leaf`, `Common_Rust`, `Gray_Leaf_Spot`, `Blight`) phát hiện đồng thời nhiều loại bệnh trên cùng một lá, tính xác suất từng loại bệnh và tỷ lệ `%` diện tích vùng bệnh trên lá chính, đồng thời khoanh vùng và gắn nhãn tên từng bệnh trực tiếp lên ảnh.

## Cấu trúc chính

- `Corn_Leaf_Disease_Pipeline.ipynb`: Notebook huấn luyện, đánh giá và suy luận end-to-end (cell cuối có thể chạy độc lập để dự đoán trên ảnh mới).
- `outputs/checkpoints/`:
  - `step1_classifier_effnet_b0.pt`: Trọng số Bước 1.
  - `step23_multidisease_resnet34_unet_512.pt`: Trọng số Bước 2 & 3 (`512×512`).
- `outputs/eval/`: Biểu đồ huấn luyện và ma trận nhầm lẫn.
- `outputs/predictions/`: Ảnh kết quả minh họa.
- `requirements.txt`: Danh sách thư viện cần thiết.

## Hướng dẫn chạy nhanh

1. Cài đặt thư viện:
   ```bash
   pip install -r requirements.txt
   ```
2. Mở `Corn_Leaf_Disease_Pipeline.ipynb` bằng VS Code hoặc Jupyter.
3. Để dự đoán trên ảnh bất kỳ mà không cần train lại, sửa đường dẫn ảnh ở biến `custom_image_path` trong **cell cuối cùng** rồi chạy trực tiếp cell đó.
