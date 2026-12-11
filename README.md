# Nhận diện bệnh trên lá ngô

Project đồ án dùng Deep Learning để phân loại ảnh lá ngô thành bốn lớp và hướng tới phân đoạn vùng bệnh. README này là hướng dẫn chung cho các thành viên Đăng, Linh, Ánh và Cường.

## Trạng thái hiện tại

- Cường đã bàn giao 4.184 ảnh classification, các file split và DataLoader. Thư mục dữ liệu không nằm trong repository; cần nhận riêng và đặt cạnh thư mục project hoặc truyền đường dẫn bằng `--data-root`.
- Đăng đã huấn luyện CNN baseline và EfficientNet-B0. EfficientNet-B0 đang có kết quả tốt hơn trên split test: Accuracy 97,61%, Macro F1 97,14%. Hai checkpoint và báo cáo metric đang được lưu tại máy chạy; Git chỉ quản lý mã nguồn.
- Linh đã có module U-Net/ResNet34 và notebook huấn luyện. Người dùng xác nhận mask pilot ổn; trong workspace này 40 hàng manifest đã được đánh dấu `approved` theo quy tắc lá chính.
- Ánh chưa bàn giao giao diện Streamlit.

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
└── dang_segmentation/
    ├── Segmentation_Training.ipynb
    ├── models.py
    ├── data.py
    ├── train.py
    ├── evaluate.py
    ├── inference.py
    ├── test_segmenter.py
    └── ANNOTATION_GUIDELINE_LINH.md
```

Các file checkpoint được tạo trong `dang_classification/artifacts/` sau khi huấn luyện. Dataset và `.venv` không đưa lên GitHub.

Segmentation đã train 40 epoch, chọn checkpoint epoch 18 theo validation disease Dice 0,718 với đầu vào tương phản 1,05x. Trên test pilot 8 ảnh: disease Dice 0,678, IoU 0,513, Precision 0,611, Recall 0,762. Do test chỉ có 8 ảnh, đây là kết quả pilot với độ dao động cao. Checkpoint và ảnh dự đoán nằm cục bộ trong `dang_segmentation/artifacts/`, không được commit lên GitHub.

## Môi trường Windows và GPU

Project hiện dùng Python 3.12, PyTorch 2.5.1 CUDA 12.1 và torchvision 0.20.1. Cặp phiên bản này đã được xác nhận chạy trên RTX 3050.

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
.venv\Scripts\python.exe -m pip install -r dang_classification\requirements.txt
.venv\Scripts\python.exe -m ipykernel install --user --name corn-leaf-disease-cuda --display-name "Python (.venv CUDA)"
```

Trong Jupyter, mở `dang_classification/Classification_Training.ipynb`, chọn kernel **Python (.venv CUDA)**, restart kernel và chạy các ô theo thứ tự. Ô kiểm tra môi trường phải báo CUDA `True` và tên GPU.

Các phiên bản CUDA/PyTorch được ghép theo [bảng cài đặt chính thức của PyTorch](https://pytorch.org/get-started/previous-versions/).

## Huấn luyện và đánh giá classification

Đặt thư mục bàn giao Cường cạnh project, giữ tên thư mục bàn giao mặc định, hoặc truyền `--data-root` trỏ tới thư mục có `classification/` và `code/`.

```powershell
.venv\Scripts\python.exe dang_classification\train.py --model cnn --output-dir dang_classification\artifacts\cnn
.venv\Scripts\python.exe dang_classification\train.py --model efficientnet_b0 --class-weighting --output-dir dang_classification\artifacts\efficientnet_b0
.venv\Scripts\python.exe dang_classification\evaluate.py --checkpoint dang_classification\artifacts\efficientnet_b0\best.pt --split test
```

Checkpoint tốt nhất được chọn theo Macro F1 trên validation. Test set chỉ dùng để báo cáo đánh giá cuối, không dùng để tinh chỉnh cấu hình. Nếu chạy notebook, đổi `MODEL_NAME` thành `cnn` hoặc `efficientnet_b0`; thư mục output tự tách theo tên mô hình.

## Thử dự đoán một ảnh

Sau khi có checkpoint EfficientNet-B0 tại `dang_classification/artifacts/efficientnet_b0/best.pt`:

```powershell
.venv\Scripts\python.exe dang_classification\test_classifier.py
```

Script mở hộp thoại chọn ảnh. Có thể truyền đường dẫn trực tiếp:

```powershell
.venv\Scripts\python.exe dang_classification\test_classifier.py --image "D:\duong-dan\anh-la-ngo.jpg"
```

Kết quả trả về nhãn bệnh, confidence và xác suất theo lớp. Thứ tự lớp là `Healthy`, `Common_Rust`, `Gray_Leaf_Spot`, `Blight`. Ảnh được chuyển RGB, resize 224×224 và chuẩn hóa ImageNet. Confidence thể hiện độ tự tin của nhãn ảnh, không xác nhận tác nhân gây bệnh.

## API để tích hợp

```python
from dang_classification.inference import CornLeafClassifier

classifier = CornLeafClassifier("dang_classification/artifacts/efficientnet_b0/best.pt")
result = classifier.predict("leaf.jpg")
# result gồm disease_label, confidence và probabilities
```

`integrated_predict(image, classifier, segmenter=...)` trong `inference.py` là điểm nối cho module Linh. Segmenter nhận ảnh PIL RGB và trả mask 2D có nhãn `0=background`, `1=healthy leaf`, `2=diseased region`. Tỷ lệ vùng bệnh bằng số pixel lớp 2 chia tổng pixel lớp 1 và 2. Bảng pathogen chỉ được tra khi truyền mapping đã kiểm chứng; mặc định là `Unknown / chưa xác minh`.

## Việc tiếp theo của nhóm

1. **Linh:** cùng Cường duyệt/sửa mask theo quy tắc lá chính, cập nhật trạng thái trong manifest, sau đó train U-Net và bàn giao Dice/IoU cùng hàm inference trả mask 0/1/2.
2. **Ánh:** dựng Streamlit để tải ảnh, hiển thị nhãn/confidence và kết quả segmentation sau khi API hai mô hình ổn định.
3. **Đăng:** nối hai hàm inference, kiểm thử luồng tích hợp và cập nhật báo cáo/slide.
4. **Cường:** cung cấp dataset qua kênh lưu trữ phù hợp, hoàn thiện duyệt mask và guideline annotation.

Module U-Net, notebook Jupyter, đánh giá, inference, file thử ảnh thật và quy tắc chỉ lấy lá chính nằm trong `dang_segmentation/`; xem [hướng dẫn segmentation](dang_segmentation/README.md). Nếu dùng bản manifest gốc của Cường, cần rà mask và chuyển các hàng đã duyệt sang `approved` trước khi train.

Một số ảnh segmentation bệnh thuộc validation của classification. Khi đánh giá pipeline tích hợp cần dùng tập đánh giá độc lập với dữ liệu huấn luyện của cả hai mô hình. Mask pilot còn chờ duyệt nên kết quả segmentation chưa được xem là kết quả cuối.
