# Corn Leaf Disease Classification & Multi-Disease Segmentation Pipeline

Hệ thống nhận diện, phân đoạn lá chính và khoanh vùng đa bệnh trên lá ngô gồm bước xác nhận lá ngô và 3 bước phân tích trong [Corn_Leaf_Disease_Pipeline.ipynb](Corn_Leaf_Disease_Pipeline.ipynb):

0. **Bước 0 — Xác nhận lá ngô (`EfficientNet-B0`, `224×224`)**: Chạy trước Bước 1 và trả về một trong ba trạng thái.
   - `Lá ngô`: chạy tiếp Bước 1 đến Bước 3.
   - `Không chắc`: dừng, yêu cầu chụp lại, không kết luận bệnh.
   - `Không phải lá ngô`: dừng, không phân loại bệnh, không tô mask.
1. **Bước 1 — Phân loại 4 nhóm bệnh (`EfficientNet-B0`, `224×224`)**: Phân loại ảnh thành `Healthy`, `Common_Rust` (Gỉ sắt), `Gray_Leaf_Spot` (Đốm lá xám), `Blight` (Cháy lá).
2. **Bước 2 — Xác định vùng lá chính (`ResNet34-UNet 512×512` + lọc độ nét cục bộ)**: Hỗ trợ **nhiều lá chính** trong cùng khung hình, tự động loại bỏ nền đất, tay người và các lá phụ quá mờ ngoài vùng lấy nét.
3. **Bước 3 — Phát hiện đa bệnh, tô mask, tính `%` & khoanh vùng ghi tên từng bệnh**: Mô hình phân đoạn 5 lớp (`Background`, `Healthy_Leaf`, `Common_Rust`, `Gray_Leaf_Spot`, `Blight`) phát hiện đồng thời nhiều loại bệnh trên cùng một lá, tính xác suất từng bệnh và tỷ lệ `%` diện tích vùng bệnh trên lá chính, đồng thời khoanh vùng và gắn nhãn tên từng bệnh trực tiếp lên ảnh.

---

## Đánh giá hiệu năng

### Bước 0 — Xác nhận lá ngô (`EfficientNet-B0`, tập Test = 828 ảnh lá ngô + 915 ảnh khác)

Bộ dữ liệu có 10.782 ảnh: Train 7.447, Validation 1.592, Test 1.743. Ngưỡng được chọn trên Validation: xác suất từ `0.50` là `Lá ngô`, dưới `0.25` là `Không phải lá ngô`, ở giữa là `Không chắc`.

| Nhãn thật (Test) | Lá ngô | Không chắc | Không phải lá ngô |
|---|---:|---:|---:|
| Lá ngô (828) | 827 | 1 | 0 |
| Ảnh khác (915) | 5 | 2 | 908 |

| Chỉ số | Validation (678 + 914 ảnh) | Test (828 + 915 ảnh) |
|---|---:|---:|
| Precision của `Lá ngô` | 99.56% (676/679) | 99.40% (827/832) |
| Recall của `Lá ngô` (`Không chắc` tính là không giữ) | 99.71% (676/678) | 99.88% (827/828) |
| Lá ngô bị loại hẳn | 0% (0/678) | 0% (0/828) |
| Ảnh khác lọt qua thành `Lá ngô` | 0.33% (3/914) | 0.55% (5/915) |

Kết quả trên Test theo từng nguồn ảnh:

| Nguồn ảnh | Số ảnh | Lá ngô | Không chắc | Không phải lá ngô |
|---|---:|---:|---:|---:|
| Lá ngô, bộ dữ liệu của dự án | 628 | 627 | 1 | 0 |
| Lá ngô chụp ngoài ruộng | 200 | 200 | 0 | 0 |
| Ảnh đời thường (COCO) | 300 | 1 | 1 | 298 |
| Lá cây khác (PlantDoc) | 150 | 1 | 0 | 149 |
| Lá cây khác, nền trơn (PlantVillage) | 75 | 0 | 0 | 75 |
| Lá lúa | 75 | 3 | 0 | 72 |
| Lá mía | 75 | 0 | 0 | 75 |
| Lá cao lương | 75 | 0 | 1 | 74 |
| Cỏ | 60 | 0 | 0 | 60 |
| Bàn tay | 45 | 0 | 0 | 45 |
| Đất | 30 | 0 | 0 | 30 |
| Cảnh không có lá | 30 | 0 | 0 | 30 |

Bản trước của Bước 0 chỉ giữ được 155/200 ảnh lá ngô ngoài ruộng trên cùng tập Test này.

Báo cáo đầy đủ: [step0_report_v2.md](outputs/eval/step0_report_v2.md).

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

- **Bước 0 chưa được thử trên ảnh điện thoại của người dùng**: Kết quả với ảnh điện thoại có thể thấp hơn số liệu ở trên.
- **Ảnh lá ngô ngoài ruộng còn ít nguồn**: Tất cả đến từ một dự án nghiên cứu và một mùa vụ. Validation chỉ có 50 ảnh loại này, chụp trong một ngày.
- **Kết quả 200/200 trên ảnh ngoài ruộng có thể cao hơn thực tế**: Các ngày chụp dùng để test có vẻ dễ hơn các ngày còn lại. Bản trước đạt 77.5% trên 200 ảnh test này, nhưng chỉ đạt 58.2% trên cả 753 ảnh đã tải.
- **Lá lúa vẫn có thể bị nhận nhầm là lá ngô**: Mô hình nhận nhầm 3/75 ảnh lá lúa trong Test, còn bản trước nhận nhầm 0/75.
- **Ảnh lá cao lương chưa đa dạng**: Gần như toàn bộ là lá bệnh và nhiều ảnh chụp lặp lại cùng một lá. Vì vậy chưa biết mô hình xử lý lá cao lương khỏe ra sao.
- **Nền ảnh hai lớp chưa cân bằng hoàn toàn**: Nhiều ảnh lá ngô có nền đen hoặc xám trơn, còn phần lớn ảnh khác có nền tự nhiên. Lúc train có đổi nền ngẫu nhiên để giảm ảnh hưởng này.

1. **Chưa có tập kiểm thử đa bệnh gán nhãn tay độc lập**: Bộ dữ liệu gốc chỉ gán 1 nhãn bệnh cho mỗi ảnh (`4.144/4.184` mask là nhãn giả lập v2), nên khả năng phân tách nhiều bệnh trên cùng 1 lá được học thông qua kỹ thuật trộn vùng (`CutMix` / `Leaf-Guided Lesion Mix`).
2. **Mảnh lá phụ có độ tương phản cạnh cao dính sát mép lá chính**: Các mảnh lá khô/vàng có viền nét nằm chạm trực tiếp vào mép lá chính vẫn có thể bị giữ lại một phần nhỏ nếu không có thêm dữ liệu thực tế tương tự được gán nhãn nền trong tập train.
3. **Bóng râm sâu hoặc điểm cháy nắng trắng sát mép ảnh**: Vùng mép lá bị lá khác đổ bóng quá tối hoặc cháy sáng trắng sát viền ảnh có thể làm xác suất thô của mô hình tụt xuống dưới ngưỡng ở vài pixel biên.
4. **Ảnh ngoài tập huấn luyện**: Bộ phân loại luôn chọn một trong 4 lớp, và mô hình phân đoạn cũng có thể cùng nhầm một ảnh; điểm softmax không đảm bảo đúng. Ảnh có diện tích lá chính dưới `3.5%` khung hình được trả về là `Non_Leaf`, nhưng đây chỉ là ngưỡng từ mask phân đoạn, không phải bộ phát hiện mọi ảnh ngoài miền. Để sửa nhầm lẫn giữa `Common_Rust` và `Gray_Leaf_Spot`, cần bổ sung ảnh tương tự đã xác minh nhãn rồi huấn luyện/đánh giá lại; không nên ép đổi nhãn bằng một quy tắc xác suất.

---

## Nguồn ảnh bổ sung cho Bước 0

| Nhóm ảnh | Nguồn | Giấy phép |
|---|---|---|
| Lá cao lương | [Mendeley Data fgb3cmfrg2](https://data.mendeley.com/datasets/fgb3cmfrg2/1) | CC BY 4.0 |
| Cỏ và cói | [WeedVision-14](https://data.mendeley.com/datasets/9yhd5b8kc3/1) | CC BY 4.0 |
| Lá cây khác trên nền trơn, cảnh không có lá | [Mendeley Data tywbtsjrjv](https://data.mendeley.com/datasets/tywbtsjrjv/1) | CC0 1.0 |
| Đất | [SoilClass](https://data.mendeley.com/datasets/6mx34nshm4/1) | CC BY 4.0 |
| Bàn tay | [Open Images V7](https://storage.googleapis.com/openimages/web/index.html) | Từng ảnh ghi CC BY 2.0, Google không bảo đảm |
| Lá ngô ngoài ruộng | [Wiesner-Hanks và cộng sự, 2018](https://osf.io/arwmy/) | CC0 theo [bài báo](https://pmc.ncbi.nlm.nih.gov/articles/PMC6030791/), trang OSF không ghi giấy phép |

---

## Cấu trúc & Hướng dẫn chạy nhanh

- `Corn_Leaf_Disease_Pipeline.ipynb`: Notebook huấn luyện, đánh giá và suy luận end-to-end.
- `prepare_gate_data.py`, `add_extra_data.py`, `train_gate.py`: Chuẩn bị dữ liệu, thêm ảnh bổ sung, huấn luyện và đánh giá Bước 0.
- `outputs/checkpoints/`: `step0_corn_gate_effnet_b0_v2.pt`, `step1_classifier_effnet_b0.pt` và `step23_multidisease_resnet34_unet_512.pt`.
- `requirements.txt`: Danh sách thư viện cần thiết.

```bash
pip install -r requirements.txt
```
Mở `Corn_Leaf_Disease_Pipeline.ipynb` bằng VS Code hoặc Jupyter, sửa đường dẫn ảnh ở biến `custom_image_path` trong **cell cuối cùng** rồi chạy trực tiếp cell đó để dự đoán trên ảnh mới.
