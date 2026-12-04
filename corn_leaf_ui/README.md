# Giao diện Streamlit cho đồ án bệnh lá ngô

Bản giao diện Python dựa trên bố cục Lovable Corn Leaf Lens: nền sáng, tông xanh, một trang với ảnh đầu vào bên trái và kết quả bên phải. Đây là mốc **giao diện chạy với dữ liệu mô phỏng**, chưa tích hợp checkpoint hay mô hình thật.

## Chạy trên Windows

Cần Python 3.11 trở lên; môi trường đã kiểm thử là Python 3.12. Không cần PyTorch, CUDA, dataset hoặc checkpoint để chạy mốc giao diện này.

1. Giải nén gói tải về. Có thể đặt thư mục `corn_leaf_ui` vào thư mục gốc repo `classification_leaf_corn`, cạnh `dang_classification`.
2. Trong VS Code, mở Terminal ở thư mục `corn_leaf_ui` rồi chạy:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m streamlit run app.py
```

Nếu máy không có Python 3.12, dùng Python 3.11+ đã cài, ví dụ `python -m venv .venv`. Không cần kích hoạt venv nên không phải thay đổi execution policy của PowerShell.

Mở URL local mà Streamlit in ra (thường là `http://localhost:8501`). Dừng app bằng Ctrl+C. Chạy từ thư mục `corn_leaf_ui` để Streamlit đọc đúng cấu hình giao diện trong `.streamlit/config.toml`.

Lần chạy sau chỉ cần:

```powershell
.venv\Scripts\python.exe -m streamlit run app.py
```

Trên Linux/macOS, thay đường dẫn interpreter bằng `.venv/bin/python`.

## Chức năng ở mốc này

- Một ảnh JPG/JPEG/PNG; kéo thả hoặc chọn tệp, xem trước, đổi và xóa ảnh.
- Đổi ảnh bằng chính ô upload. Chọn ảnh mới luôn xóa kết quả cũ; file hỏng cũng xóa ảnh/kết quả trước đó.
- Nút Phân tích bị khóa khi chưa có ảnh hoặc đang xử lý.
- Trạng thái trống, sẵn sàng, đang xử lý, thành công, lỗi và chưa kết nối mô hình.
- Bốn ví dụ cố định tương ứng Healthy, Common Rust, Gray Leaf Spot, Blight.
- Kết quả mẫu có nhãn mô phỏng, lớp dự đoán, confidence, ảnh gốc và overlay, chú giải 3 lớp, tỷ lệ vùng bệnh.
- Tỷ lệ = pixel nhãn 2 / (pixel nhãn 1 + pixel nhãn 2). Nếu không có pixel lá, hiển thị không tính được thay vì 0%.
- Tác nhân mặc định `Unknown / chưa xác minh`; không tự gán tác nhân theo nhãn dự đoán.

**Ảnh mẫu là hình minh họa tổng hợp bằng hình học.** Confidence và nhãn là số liệu cố định để thử UI; hình dạng vùng bệnh không phải nhãn chuyên gia, không phải dữ liệu huấn luyện và không chứng minh chất lượng mô hình. Tỷ lệ được tính thật từ mask minh họa để nhất quán với overlay.

Với ảnh người dùng tự upload, app chỉ xem trước và báo chưa kết nối pipeline khi nhấn Phân tích. App không gán kết quả mẫu cho ảnh này.

Giới hạn **tạm thời do bản triển khai chọn**, không phải yêu cầu đã chốt của nhóm: 10 MB/tệp, 16 triệu pixel. Có kiểm tra nội dung ảnh, chuyển RGB và xử lý hướng xoay EXIF. Không áp dụng ngưỡng confidence tự đặt hay tuyên bố tự phát hiện ảnh ngoài miền.

## Kiểm tra nhanh trên máy

| Thao tác | Kết quả cần thấy |
| --- | --- |
| Mở app lần đầu | Chưa có kết quả; Phân tích bị khóa |
| Nạp ảnh mẫu → Phân tích | Nhãn MÔ PHỎNG, confidence, ảnh gốc–overlay, tỷ lệ |
| Chọn Healthy rồi Nạp ảnh mẫu → Phân tích | Không có vùng bệnh; tỷ lệ 0.0% |
| Thử lần lượt bốn lớp mẫu | Nhãn đúng ví dụ đã nạp; không lẫn kết quả cũ |
| Upload ảnh JPG/PNG thật | Preview đúng hướng; kết quả cũ biến mất |
| Phân tích ảnh upload | Thông báo chưa kết nối mô hình; không có dự đoán giả |
| Upload file JPEG hỏng | Lỗi dễ hiểu; không còn ảnh/kết quả cũ |
| Xóa ảnh | Preview và kết quả biến mất; Phân tích bị khóa |
| Thu hẹp cửa sổ | Các cột tự xuống hàng; kiểm tra không cắt chữ/nút |

Trình duyệt của môi trường tạo gói không truy cập được máy chạy Streamlit, nên kiểm tra hình thức trên desktop/điện thoại chưa được xác nhận. Các luồng ứng dụng đã được kiểm tra bằng Streamlit AppTest, xem `TEST_REPORT.md`.

## Vai trò từng file

| File | Vai trò |
| --- | --- |
| `app.py` | Bố cục, trạng thái phiên, thao tác upload và hiển thị kết quả |
| `inference.py` | Kiểu dữ liệu và điểm gọi `analyze`; chỉ trả kết quả mẫu đã gắn nhãn |
| `images.py` | Kiểm tra ảnh, kiểm tra mask, tạo overlay, tính tỷ lệ pixel |
| `style.css` | Màu, chữ và khoảng cách dựa trên bố cục Lovable |
| `.streamlit/config.toml` | Theme sáng và giới hạn upload của bản mẫu |
| `tests/test_ui.py` | Kiểm thử hợp đồng ảnh/mask và luồng Streamlit |

Data flow: upload → đọc/kiểm tra ảnh → giữ ảnh trong session → bấm Phân tích → gọi `analyze` → render kết quả. Chọn ảnh mới/xóa ảnh sẽ xóa kết quả trước. Không lưu ảnh upload ra đĩa hay gửi tới một dịch vụ bên ngoài.

## Điểm nối mô hình sau này

Chỉ thay phần adapter trong `inference.py`; giữ logic mô hình ngoài `app.py`. `AnalysisResult` dùng `disease_label`, `confidence`, `segmentation_mask`, `pathogen` tương ứng với tên trường của `integrated_predict` đã đọc trong repo. Cờ `simulated` là trường bổ sung của UI để phân biệt kết quả thật/mẫu.

Khi tích hợp, truyền **ảnh RGB gốc đã chỉnh hướng EXIF** vào pipeline. Mask phải là mảng 2D nhãn 0/1/2 và có cùng kích thước `(height, width)` với ảnh được hiển thị. Pipeline/adapter cần hoàn nguyên resize/crop/padding trước khi trả mask; UI sẽ báo lỗi nếu kích thước không khớp. Nếu classification đã sẵn sàng còn segmentation chưa có, cho `segmentation_mask=None`; UI sẽ hiển thị chưa có kết quả phân đoạn. Kết quả thật phải dùng `simulated=False`.

Chưa thực hiện trong gói này: import hoặc sửa module Đăng, nạp checkpoint, chạy dự đoán thật, tạo Python API, triển khai cloud, đẩy GitHub hay cập nhật checklist nhóm thành hoàn thành.

## Chạy kiểm thử

Trong thư mục `corn_leaf_ui` và môi trường đã cài requirements:

```powershell
.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Không cần cài pytest. Bài kiểm thử lỗi pipeline cố ý tạo exception rồi xác nhận UI báo lỗi và thử lại được; traceback có thể xuất hiện trong log của ca kiểm thử này mà không có nghĩa suite thất bại. Xem dòng tổng kết `OK` ở cuối.

## Nguồn thiết kế và phạm vi

- Lovable project: https://lovable.dev/projects/59142d6b-8289-4118-a1eb-767db11e472f
- Repo nhóm: https://github.com/FireHaru/classification_leaf_corn
- Đối chiếu README và mã nguồn repo tại main `73111285e6df3e308453e6be19117af159567835`.
- Bản phân công: Ánh phụ trách giao diện Streamlit; module inference do nhóm bàn giao. Phần tác nhân vẫn cần mapping đã kiểm chứng.
- API Streamlit tham khảo từ tài liệu chính thức: https://docs.streamlit.io/develop/api-reference/widgets/st.file_uploader và https://docs.streamlit.io/develop/api-reference/app-testing/st.testing.v1.apptest

Bố cục được triển khai bằng widget Streamlit, không nhúng lại toàn bộ ứng dụng React. Phần tiếng Việt là nội dung chính của app; nút/chú thích mặc định của widget upload có thể theo ngôn ngữ của Streamlit.
