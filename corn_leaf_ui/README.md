# Giao diện phân tích bệnh trên lá ngô

Ứng dụng Streamlit cho đồ án phân loại và phân đoạn bệnh trên lá ngô. Giao diện cho phép tải ảnh, xem nhãn phân loại, lớp phủ phân đoạn (overlay) và tỷ lệ vùng bệnh trên lá.

**Trạng thái hiện tại:** bản demo giao diện, chưa kết nối mô hình. Chỉ ảnh mẫu có kết quả mô phỏng; ảnh tải lên được xem trước và hiển thị thông báo chưa kết nối mô hình khi nhấn **Phân tích**.

## Chức năng

- Tải, xem trước, thay đổi và xóa một ảnh JPG/JPEG/PNG.
- Minh họa bốn lớp: Healthy, Common Rust, Gray Leaf Spot và Blight.
- Hiển thị nhãn, độ tin cậy (confidence), ảnh gốc, overlay và tỷ lệ vùng bệnh từ mask.
- Xóa kết quả cũ khi đổi ảnh; thông báo khi ảnh không hợp lệ hoặc quá giới hạn.

Ảnh mẫu được tạo bằng hình học, kèm nhãn và confidence cố định để minh họa giao diện. Đây không phải kết quả đánh giá mô hình. Giới hạn ảnh hiện tại: 10 MB/tệp và 16 triệu pixel.

## Yêu cầu

- Python 3.11 trở lên.
- Các thư viện trong [requirements.txt](requirements.txt).
- Bản demo giao diện không yêu cầu GPU, CUDA, dataset hay checkpoint.

## Cài đặt và chạy

Mở terminal tại thư mục `corn_leaf_ui`. Nếu đang ở thư mục gốc repository, chạy `cd corn_leaf_ui` trước.

### Windows (PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Nếu máy sử dụng Python Launcher, có thể thay `python` ở lệnh đầu bằng `py -3`; interpreter được chọn cần đáp ứng phiên bản Python ở trên.

### macOS / Linux

```bash
python3 -m venv .venv
./.venv/bin/python -m pip install -r requirements.txt
./.venv/bin/python -m streamlit run app.py
```

Mở địa chỉ Streamlit hiển thị trong terminal, thường là `http://localhost:8501`. Dừng ứng dụng bằng `Ctrl+C`. Những lần chạy sau, chỉ cần lệnh cuối tương ứng với hệ điều hành.

Các lệnh dùng trực tiếp Python trong môi trường ảo, không cần kích hoạt môi trường. Chạy từ thư mục `corn_leaf_ui` để Streamlit đọc cấu hình trong `.streamlit/config.toml`.

## Sử dụng

- **Xem demo kết quả:** chọn một lớp → **Nạp ảnh mẫu** → **Phân tích**.
- **Xem ảnh của người dùng:** tải ảnh lên bằng ô chọn tệp hoặc kéo thả. Chức năng dự đoán cho ảnh tải lên sẽ có sau khi tích hợp mô hình.

Tỷ lệ vùng bệnh được tính bằng số pixel vùng bệnh chia tổng số pixel lá khỏe và vùng bệnh, không tính nền. Nếu mask không có pixel lá, ứng dụng báo không thể tính tỷ lệ.

## Cấu trúc mã nguồn

| Tệp | Vai trò |
| --- | --- |
| `app.py` | Bố cục, trạng thái phiên và hiển thị kết quả |
| `inference.py` | Dữ liệu đầu vào/đầu ra, kết quả mô phỏng và điểm nối mô hình |
| `images.py` | Đọc, kiểm tra ảnh, tạo overlay và tính tỷ lệ vùng bệnh |
| `style.css` | Định dạng giao diện |
| `.streamlit/config.toml` | Theme và cấu hình Streamlit |
| `requirements.txt` | Thư viện cần cài |
| `tests/test_ui.py` | Kiểm thử xử lý ảnh và luồng giao diện |

## Tích hợp mô hình

Điểm tích hợp là hàm `analyze` trong `inference.py`. Đầu vào chứa ảnh PIL RGB đã chỉnh hướng EXIF; đầu ra là `AnalysisResult` với nhãn bệnh, confidence, mask phân đoạn và thông tin tác nhân nếu có nguồn xác minh.

Mask là mảng hai chiều có cùng kích thước với ảnh đầu vào, dùng nhãn `0 = nền`, `1 = lá khỏe`, `2 = vùng bệnh`. Nếu mô hình resize/crop/padding ảnh, cần đưa mask về đúng hệ tọa độ ảnh gốc trước khi trả kết quả. Có thể dùng `segmentation_mask=None` khi chưa có phân đoạn. Kết quả từ mô hình thật phải đặt `simulated=False`.

## Kiểm thử

Sau khi cài các thư viện, chạy từ thư mục `corn_leaf_ui`:

**Windows:**

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

**macOS / Linux:**

```bash
./.venv/bin/python -m unittest discover -s tests -v
```

Phạm vi và kết quả kiểm tra đã ghi nhận nằm trong [TEST_REPORT.md](TEST_REPORT.md).
