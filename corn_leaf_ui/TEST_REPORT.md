# Kết quả kiểm tra giao diện

Ngày thực hiện: 02/12/2026 theo ngữ cảnh phiên làm việc.

## Môi trường

- Python 3.12, Linux, virtual environment riêng.
- Streamlit 1.68.0, Pillow 12.3.0, NumPy 2.5.5.
- Không PyTorch, không checkpoint, không gọi inference thật.

## Kết quả

Lệnh đã chạy từ thư mục cha của `corn_leaf_ui`:

```bash
.venv-ui/bin/python -m unittest discover -s corn_leaf_ui/tests -v
```

Kết quả lần chạy cuối: **13 tests, 9.104 giây, OK**.

| Phạm vi | Kết quả |
| --- | --- |
| Ảnh grayscale → RGB, xoay EXIF | Đạt |
| Tệp rỗng, hỏng, sai đuôi, quá dung lượng/kích thước | Đạt |
| Ảnh BMP đổi đuôi PNG | Bị từ chối đúng |
| PNG trong suốt | Ghép nền trắng đúng |
| Tỷ lệ pixel loại trừ nền; mask không có lá | Đạt, trường hợp không có lá trả None |
| Overlay đúng vị trí/kích thước; pixel nền giữ nguyên | Đạt |
| Mask sai kích thước, nhãn 255 hoặc nhãn thập phân | Bị từ chối đúng |
| Bốn mẫu có nhãn mô phỏng; Healthy không có vùng bệnh | Đạt |
| Ảnh upload không được gán kết quả mẫu | Đạt |
| App khởi động; trạng thái trống và kết quả bốn lớp | Đạt qua AppTest |
| Đổi/xóa ảnh xóa kết quả cũ | Đạt qua AppTest |
| File hỏng xóa input/result cũ và cho phép phục hồi | Đạt qua AppTest |
| Trong lúc xử lý, nút Phân tích/Nạp mẫu/Xóa bị khóa | Đạt qua kiểm tra lời gọi widget trong AppTest |
| Adapter lỗi → UI báo lỗi → thử lại thành công | Đạt qua AppTest với lỗi giả lập |
| Kết quả có mask sai frame không hiển thị như thành công | Đạt qua AppTest |

Các dòng kiểm tra có thể cùng nằm trong một test method; tổng số unittest là 13.

Một test ban đầu đọc snapshot AppTest của lượt render trước để đo trạng thái đang xử lý nên thất bại. Test đã được sửa để quan sát tham số widget ngay trong lượt render đang xử lý; không thay đổi logic app để làm test qua.

## Giới hạn kiểm chứng

- Đã khởi động tiến trình Streamlit, nhận thông báo server sẵn sàng. AppTest xác nhận app chạy không có exception qua các luồng đã thử.
- Chưa kiểm tra trực quan bằng trình duyệt hoặc thiết bị thật: trình duyệt từ xa không truy cập được server cục bộ trong môi trường này.
- AppTest mô phỏng widget/file upload; chưa kiểm chứng thao tác kéo thả/file picker của trình duyệt thật, thời gian hiện spinner thực tế hay bố cục responsive.
- Kích thước mask trùng ảnh là điều kiện cần; test không chứng minh pipeline tương lai đã hoàn nguyên crop/resize/padding chính xác.
- Chưa đánh giá accuracy, confidence calibration, Dice/IoU, phát hiện ngoài miền hay mapping tác nhân. Đây là mốc giao diện dùng dữ liệu minh họa.
- Chưa chạy trên máy Windows của người dùng; hướng dẫn dùng interpreter venv trực tiếp để tránh phụ thuộc kích hoạt PowerShell.
