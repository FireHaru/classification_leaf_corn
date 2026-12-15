# Corn Leaf Disease Classification & Multi-Disease Segmentation Pipeline

Hệ thống nhận diện, phân đoạn lá chính và khoanh vùng đa bệnh trên lá ngô gồm 3 bước trong [Corn_Leaf_Disease_Pipeline.ipynb](Corn_Leaf_Disease_Pipeline.ipynb):

1. **Bước 1 — Phân loại 4 nhóm bệnh (`EfficientNet-B0`, `224×224`)**: Phân loại ảnh thành `Healthy`, `Common_Rust` (Gỉ sắt), `Gray_Leaf_Spot` (Đốm lá xám), `Blight` (Cháy lá).
2. **Bước 2 — Xác định vùng lá chính (`ResNet34-UNet 512×512` + lọc độ nét cục bộ)**: Hỗ trợ **nhiều lá chính** trong cùng khung hình, tự động loại bỏ nền đất, tay người và các lá phụ quá mờ ngoài vùng lấy nét.
3. **Bước 3 — Phát hiện đa bệnh, tô mask, tính `%` & khoanh vùng ghi tên từng bệnh**: Mô hình phân đoạn 5 lớp (`Background`, `Healthy_Leaf`, `Common_Rust`, `Gray_Leaf_Spot`, `Blight`) phát hiện đồng thời nhiều loại bệnh trên cùng một lá, tính xác suất từng bệnh và tỷ lệ `%` diện tích vùng bệnh trên lá chính, đồng thời khoanh vùng và gắn nhãn tên từng bệnh trực tiếp lên ảnh.

---

## Đánh giá hiệu năng

### Bước 1 — Phân loại 4 nhóm (`EfficientNet-B0`, tập Test = 628 ảnh)
- **Accuracy**: **97.61%** | **Macro F1**: **0.9693**

| Lớp bệnh | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| `Healthy` | 1.0000 | 1.0000 | 1.0000 | 175 |
| `Common_Rust` | 0.9948 | 0.9847 | 0.9897 | 196 |
| `Gray_Leaf_Spot` | 0.9101 | 0.9419 | 0.9257 | 86 |
| `Blight` | 0.9647 | 0.9591 | 0.9619 | 171 |

![Kết quả Bước 1](outputs/eval/step1_results.png)

### Bước 2 & Bước 3 — Phân đoạn lá chính & đa bệnh (`ResNet34-UNet 512×512`)
- **Trên tập Test (628 ảnh nhãn v2)**:
  - **Pixel Accuracy**: **95.44%** | **Main-Leaf Foreground IoU**: **0.9886**
  - **Any-Lesion IoU**: **0.7580** | **Mean Disease IoU (3 bệnh)**: **0.6851** | **Lesion % MAE**: **2.37%**
  - Theo từng lớp bệnh: `Common_Rust` IoU `0.7354` (Dice `0.8476`), `Gray_Leaf_Spot` IoU `0.6209` (Dice `0.7661`), `Blight` IoU `0.6991` (Dice `0.8229`).
- **Trên 30 ảnh bệnh gán tay trong Validation (`manual_val`)**:
  - **Main-Leaf IoU**: **0.9860** | **Any-Lesion IoU**: **0.6239** | **Lesion % MAE**: **5.92%**.

![Kết quả Bước 2 và 3](outputs/eval/step23_results.png)

---

## Ảnh minh họa kết quả

| Ảnh thực tế nhiều lá (loại tay & nền) | Phát hiện đồng thời 2 loại bệnh | Loại bỏ lá mờ hai bên viền |
| :---: | :---: | :---: |
| ![Nhiều lá chính](outputs/predictions/18e28174dd18_512.png) | ![Đa bệnh](outputs/predictions/multidisease_sample_1_078ba09b6cd4.png) | ![Loại lá mờ](outputs/predictions/user_upload_512.png) |

---

## Hạn chế hiện tại

1. **Chưa có tập kiểm thử đa bệnh gán nhãn tay độc lập**: Bộ dữ liệu gốc chỉ gán 1 nhãn bệnh cho mỗi ảnh (`4.144/4.184` mask là nhãn giả lập v2), nên khả năng phân tách nhiều bệnh trên cùng 1 lá được học thông qua kỹ thuật trộn vùng (`CutMix` / `Leaf-Guided Lesion Mix`).
2. **Mảnh lá phụ có độ tương phản cạnh cao dính sát mép lá chính**: Các mảnh lá khô/vàng có viền nét nằm chạm trực tiếp vào mép lá chính vẫn có thể bị giữ lại một phần nhỏ nếu không có thêm dữ liệu thực tế tương tự được gán nhãn nền trong tập train.
3. **Bóng râm sâu hoặc điểm cháy nắng trắng sát mép ảnh**: Vùng mép lá bị lá khác đổ bóng quá tối hoặc cháy sáng trắng sát viền ảnh có thể làm xác suất thô của mô hình tụt xuống dưới ngưỡng ở vài pixel biên.

---

## Cấu trúc & Hướng dẫn chạy nhanh

- `Corn_Leaf_Disease_Pipeline.ipynb`: Notebook huấn luyện, đánh giá và suy luận end-to-end.
- `outputs/checkpoints/`: `step1_classifier_effnet_b0.pt` và `step23_multidisease_resnet34_unet_512.pt`.
- `requirements.txt`: Danh sách thư viện cần thiết.

```bash
pip install -r requirements.txt
```
Mở `Corn_Leaf_Disease_Pipeline.ipynb` bằng VS Code hoặc Jupyter, sửa đường dẫn ảnh ở biến `custom_image_path` trong **cell cuối cùng** rồi chạy trực tiếp cell đó để dự đoán trên ảnh mới.
