# Kiểm tra giao diện hòa nền — 08/12/2026

28/28 kiểm thử đạt với Python 3.12, Streamlit 1.68.0. Kiểm tra cú pháp đạt.

Đã kiểm tra nút Nạp ảnh mẫu mở thẳng kết quả, kết quả mang cờ mô phỏng nội bộ; khi tải ảnh riêng thì nhãn/mặt nạ mẫu bị xóa, bấm phân tích chỉ báo chưa nối mô hình. Giữ các kiểm tra đọc ảnh, định dạng, kích thước, EXIF, độ trong suốt, mặt nạ, tỷ lệ, lỗi/thử lại và khóa thao tác khi xử lý.

Không thêm thư viện hoặc thay logic suy luận cho ảnh tải lên. Bỏ khung trắng và các thẻ trang trí; phóng lớn hình lá, tiêu đề và vùng làm việc.

Kiểm tra trình duyệt: không còn nền trắng bao ngoài, hình lá và vùng tải ảnh hòa nền. Nút Nạp ảnh mẫu đã được bấm trên ứng dụng thật, mở được nhãn Bệnh gỉ sắt thường, tỷ lệ mẫu 6,6% và hai ảnh đối chiếu. Mục Đổi ảnh không dùng viền bao kín.

Đã kiểm tra cả màn hình tải ảnh và màn hình kết quả ở chiều rộng 390: chiều rộng tài liệu bằng 390, không tràn ngang. Các vùng nội dung không dùng nền trắng hoặc viền bao kín. Đã trả lại kích thước trình duyệt ban đầu.

Tinh chỉnh tiếp: câu hướng dẫn là “Đảm bảo ảnh rõ nét, đủ sáng và thấy trọn bề mặt lá.”; bỏ tiêu đề lặp trên vùng tải ảnh, nền/viền nút chọn ảnh, nét đứt và đường phân cách kết quả. Nạp ảnh mẫu dùng chữ không gạch chân kèm mũi tên. Thêm họa tiết lá ở hai rìa, không ở trung tâm. 28/28 kiểm thử đạt.

Đã xem trực tiếp đầu vào và kết quả trên trình duyệt: không còn đường nét đứt, gạch chân, nền nút chọn ảnh hoặc tiêu đề Chọn ảnh lá ngô bị lặp. Nạp ảnh mẫu vẫn mở được kết quả. Họa tiết lá nằm ở hai mép, không thêm lá vào vùng trung tâm. Màn hình 390 × 844 không tràn ngang; đã trả lại kích thước trình duyệt.

Tinh chỉnh phân cấp và tương tác: Tình trạng lá, Diện tích vùng bệnh, Đối chiếu trên ảnh dùng chung đề mục h2 24px, đậm và màu #143c2a (22px trên điện thoại). Nhãn metric mặc định được ẩn để không lặp chữ. Chọn ảnh có hiệu ứng nhấc 4px khi rê chuột; các thao tác ảnh thống nhất bo tròn viền mảnh, nền trong suốt. Phóng lớn hình lá và chữ Vùng tổn thương. 28/28 kiểm thử đạt.

Kiểm tra trình duyệt: ba đề mục kết quả cùng cấp h2, cao 30px trên desktop (cỡ chữ 24px, dòng 1,25), cùng cao 27,5px trên điện thoại (cỡ chữ 22px). Chiều rộng tài liệu ở màn hình 390 bằng 390, không tràn ngang. Các nút thao tác ảnh đã bo thống nhất. Bổ sung giãn khoảng cách ký tự: bỏ tracking âm ở tiêu đề, nới nhẹ đề mục, giá trị và nút bấm theo góp ý tiếp theo.

Ngày 08/12/2026 — rà soát hai báo cáo Lighthouse 010953 và 011150:
- Báo cáo cũ: Performance 39 (Mobile) và 41 (Desktop), CLS 0,332 và 0,739; không cùng cấu hình đo. Cả hai chứa tài nguyên tiện ích mở rộng. Chưa đo lại Lighthouse sau sửa.
- Chuyển HTML do ứng dụng tạo sang st.html; nạp tệp CSS bằng st.html để phần tử chỉ chứa CSS nằm trong event container, không chiếm chỗ nội dung chính.
- Giữ hình lá lớn và hiệu ứng; hiển thị SVG qua img có width/height để giữ tỷ lệ và dành chỗ trước khi ảnh sẵn sàng. SVG nội tuyến bị trình lọc st.html loại bỏ nên không dùng cách đó.
- Bổ sung tên truy cập tiếng Việt thực cho nút chọn/hủy/xóa tệp và input; sửa role=presentation thành group ở vùng tải ảnh. Đoạn JavaScript chỉ thay thuộc tính của uploader, không đọc nội dung ảnh hoặc gửi dữ liệu ra ngoài. Phụ thuộc vào data-testid của Streamlit 1.68.0 đã ghim; cần kiểm tra lại nếu nâng cấp Streamlit.
- 28/28 kiểm thử đạt (10,535 giây). Trình duyệt: ảnh mẫu mở kết quả, thay bằng ảnh tải lên xóa kết quả mẫu, phân tích ảnh tải lên thông báo chưa nối mô hình; tên nút và role đúng. Màn hình 390 x 844 không tràn ngang.
- Chưa có điểm Lighthouse sau sửa; các thay đổi hạn chế rủi ro xê dịch và sửa lỗi khả năng tiếp cận, không bảo đảm một mức điểm cụ thể.

08/12/2026 — bản tối ưu theo ảnh tham khảo:
- app.py dùng st.App phục vụ giao diện mở đầu, CSS và hình lá cùng tài liệu. Bộ chọn tệp HTML hoạt động ngay. Runtime Streamlit tải khi chọn ảnh hoặc nạp mẫu, có trạng thái chờ và liên kết tải lại khi lỗi.
- Bổ sung nén gzip cho HTML/JS/CSS công khai. Giữ nguyên các tuyến phiên, tải tệp và WebSocket của Streamlit.
- Một khung ngoài trong mờ, nền xanh xám có lớp xa gần và màu nhấn xanh chanh theo ảnh người dùng gửi. Chưa tái tạo ảnh phong cảnh và chiếc lá quang thực trong mẫu.
- 28/28 kiểm thử đạt (9,589 giây). Đã kiểm tra trình duyệt chọn ảnh riêng, nạp mẫu, thay ảnh, phản hồi chưa nối mô hình và màn hình 390 px không tràn ngang.
- Lighthouse 13.7.0 trên Chrome sạch ở cổng 8501: Mobile và Desktop đều Performance/Accessibility/Best Practices/SEO 100. LCP 1,8 giây Mobile, 0,4 giây Desktop, CLS 0. Dung lượng trang mở đầu 184.317 byte.
- Đây là phép đo tải trang mở đầu. Sau thao tác đầu tiên, runtime tải thêm và người dùng có thời gian chờ khởi động. Các kết quả đánh giá này không đo độ chính xác của mô hình.
- Kết quả JSON nằm trong C:/Users/Admins/Documents/ChatGPT/12/lighthouse_review/reference-mobile.json và reference-desktop.json. Các lượt đo trước đó của giao diện chưa đổi màu nằm trong ready-*.json.

08/12/2026 — đưa giao diện mới vào bản trong VS Code:
Đã đồng bộ giao diện đang duyệt vào classification_leaf_corn/corn_leaf_ui, dùng .venv của chính thư mục này (Streamlit 1.68.0). 28/28 kiểm thử đạt trong 11,017 giây. Đã kiểm tra trình duyệt mở ảnh mẫu, nhãn tiếng Việt và tỷ lệ, các ảnh đối chiếu, không có nút Phân tích ảnh ở trạng thái đã có kết quả. Ứng dụng ở localhost:8501 chạy app.py trong thư mục dự án này. Bản sao file trước thay nằm ở C:/Users/Admins/Documents/ChatGPT/12/repo_ui_before_sync_20261208.

09/12/2026 — bố cục ảnh gốc và kết quả:
Ảnh gốc thay hình minh họa bên trái qua cùng URL ảnh do Streamlit quản lý. Bên phải chỉ còn nhãn, tỷ lệ và ảnh tô tổn thương. Xóa ảnh trả lại hình minh họa. Đã kiểm tra không có cuộn ở 1280x720, 1366x768, 1280x650 và 1366x600. Màn hình 390x844 hiển thị đủ tên bệnh, không tràn ngang, không cần cuộn trong trường hợp ảnh mẫu. Khung không dùng cắt nội dung để đạt chiều cao. Kiểm tra bằng ảnh mẫu trên trình duyệt và kiểm thử ảnh tải lên trong AppTest. Không kiểm tra lại tải tệp qua trình duyệt vì thao tác này đã bị từ chối quyền trước đó.
