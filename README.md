# Nhận diện bệnh trên lá ngô

Project đồ án dùng Deep Learning để phân loại ảnh lá ngô thành bốn lớp và phân đoạn vùng tổn thương nhằm định lượng mức độ bệnh. README này là hướng dẫn chung cho các thành viên Đăng, Linh, Ánh và Cường.

## Trạng thái hiện tại

- **Cường:** Đã bàn giao 4.184 ảnh classification, các file split và DataLoader. Thư mục dữ liệu không nằm trong repository; cần nhận riêng và đặt cạnh thư mục project hoặc truyền đường dẫn bằng `--data-root`.
- **Đăng:** Đã huấn luyện CNN baseline và EfficientNet-B0. EfficientNet-B0 đang có kết quả tốt hơn trên split test: Accuracy 97,61%, Macro F1 97,14%. Hai checkpoint và báo cáo metric đang được lưu tại máy chạy; Git chỉ quản lý mã nguồn.
- **Linh:** Đã xây dựng và huấn luyện mô hình phân đoạn U-Net ResNet34 3 lớp (`0=background`, `1=healthy_leaf`, `2=diseased_region`) ở độ phân giải `256×256` (Test: mIoU `0.6817`, Mean Dice `0.8009`, Diseased Dice `0.6447`), đồng thời hoàn thiện hậu xử lý tách nền/lọc vùng và pipeline tích hợp với mô hình phân loại của Đăng. Các file trọng số (`*.pt`) không đẩy lên GitHub mà lưu riêng trên máy/Drive.
- **Ánh:** Chưa bàn giao giao diện Streamlit.

## Cấu trúc mã nguồn

```text
.
├── README.md
├── dang_classification/
│   ├── Classification_Training.ipynb
│   ├── train.py
│   ├── evaluate.py
│   ├── models.py
│   ├── inference.py
│   ├── test_classifier.py
│   └── requirements.txt
└── linh_segmentation/
    ├── Segmentation_Training.ipynb
    ├── config.py
    ├── dataset.py
    ├── models.py
    ├── losses.py
    ├── inference.py
    ├── postprocess.py
    ├── masks.py
    ├── integration.py
    ├── run_integrated.py
    ├── test_segmenter.py
    ├── test_regression.py
    └── sync_to_drive.ps1