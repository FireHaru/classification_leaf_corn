# Lá ngô — Giao diện phân tích ảnh

Chạy API của mô hình trước. Từ thư mục `corn_leaf_ui`, cài thư viện của UI bằng môi trường Python đang dùng rồi chạy Streamlit:

```powershell
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Giao diện dùng nền nông trại ngô và khung kính trong mờ thu gọn giữa màn hình. Khi có ảnh, ảnh gốc thay hình lá minh họa ở bên trái. Bên phải hiển thị nhãn tiếng Việt, tỷ lệ vùng bệnh và ảnh tô tổn thương trong các thẻ riêng. Khi đã có kết quả, các thao tác đổi và xóa ảnh vẫn sẵn dùng. Khung được căn theo chiều cao màn hình máy tính để xem trọn kết quả, màn hình hẹp xếp ảnh trên phần kết quả.

Các file chính:

- `app.py` phục vụ trang mở đầu, tài nguyên và khởi động Streamlit.
- `analysis_ui.py` chứa luồng chọn ảnh, phân tích và hiển thị kết quả.
- `entry.html` chứa bố cục mở đầu.
- `style.css` chứa màu sắc, kích thước, hiệu ứng kính và bố cục theo màn hình.
- `assets/` chứa ảnh nền, hình lá và mã điều khiển chọn ảnh.
- `inference.py`, `images.py`, `result_views.py` chứa hợp đồng kết quả, kiểm tra ảnh và phần tô vùng tổn thương.

## Trạng thái xử lý

Chọn hoặc kéo thả ảnh lá ngô, rồi bấm **Phân tích ảnh**. UI gọi `POST /predict` tại `http://127.0.0.1:8000/predict`. Nếu API chạy ở địa chỉ khác, đặt biến môi trường `CORN_PREDICTION_URL` thành URL đầy đủ của endpoint dự đoán trước khi chạy Streamlit. Đổi ảnh sẽ xóa kết quả cũ.

Nhãn phân loại và mặt nạ là hai đầu ra riêng. Tỷ lệ vùng bệnh tính trên phần lá trong mặt nạ, không tính nền. Khi mô hình chưa xác định được vùng lá, UI đề nghị chọn ảnh rõ hơn.

## Kiểm thử

```powershell
python -m unittest discover -s tests -v
```

Các kiểm thử bao gồm luồng tải và đổi ảnh, phản hồi từ API, kiểm tra mặt nạ và xử lý lỗi.

## Ghi chú hiển thị và khả năng tiếp cận

`app.py` dùng API `st.App` để gửi giao diện mở đầu ngay trong tài liệu HTML và nén JavaScript/CSS. `analysis_ui.py` chứa luồng phân tích Streamlit. Bộ chọn ảnh gốc của trình duyệt mở được trước khi runtime tải xong. Chọn ảnh sẽ khởi động runtime, có thông báo chờ và đường tải lại nếu gặp lỗi.

Hình lá có kích thước khai báo và hiệu ứng tôn trọng tùy chọn giảm chuyển động. `assets/uploader_a11y.html` bổ sung tên tiếng Việt cho điều khiển Streamlit. Mẫu dùng bảng màu xanh xám, khung ngoài trong mờ và điểm nhấn xanh chanh theo ảnh tham khảo. Phần kết nối runtime và giao diện HTML phụ thuộc Streamlit 1.68.0 đã ghim, cần kiểm tra lại khi nâng phiên bản.

## Nền nông trại và kính mờ
Ảnh nền assets/farm-background-v1.webp được tạo bằng công cụ tạo ảnh tích hợp và tối ưu WebP (130.954 byte). Nội dung tạo ảnh là nông trại ngô buổi sớm, hàng cây ở tiền cảnh, đồi xa phủ sương, ánh sáng xanh xám dịu và vùng trung tâm thoáng để đặt giao diện kính. Bản gốc được giữ trong thư mục generated_images của Codex.

Khung ngoài rộng tối đa 1500px, độ mờ 10px (8px trên điện thoại) và lớp nền trắng trong suốt. Vùng chọn ảnh hòa với nền chung. Các thẻ đầu ra dùng lớp màu trong suốt trên cùng khung chính để tránh lặp nhiều bộ lọc mờ.
