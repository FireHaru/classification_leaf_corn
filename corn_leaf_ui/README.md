# Lá ngô — Giao diện phân tích ảnh

Ứng dụng Streamlit gửi ảnh lá ngô đến FastAPI và hiển thị tên, điểm dự đoán, tỷ lệ diện tích và vùng tô của từng bệnh phát hiện được.

## 1. Demo nhanh trên Windows

Nếu máy đã được chuẩn bị ở mục 3, không cần mở VS Code hoặc nhập lệnh.

1. Mở thư mục `classification_leaf_corn` bằng File Explorer.
2. Nhấp đúp vào [`DEMO.bat`](../DEMO.bat).
3. Trình duyệt tự mở tại [http://127.0.0.1:8501](http://127.0.0.1:8501/).
4. Chọn một hoặc nhiều ảnh lá ngô và bấm nút **Phân tích**.

Giữ hai cửa sổ **Corn Leaf API** và **Corn Leaf UI** mở trong khi sử dụng. Có thể thu nhỏ chúng.

Ứng dụng chạy offline sau khi đã cài đủ thư viện và có ba checkpoint mô hình trên máy. Không cần huấn luyện lại mô hình.

## 2. Sử dụng ứng dụng

1. Chọn hoặc kéo thả một hay nhiều ảnh JPG, JPEG hoặc PNG. Mỗi ảnh tối đa 10 MB và 16 triệu pixel.
2. Bấm nút **Phân tích** để xử lý tất cả ảnh đã chọn. Dùng nút **Trước**, **Sau**, phím **← / →** hoặc ô **Ảnh đang xem** để chuyển giữa các ảnh. Bảng kết quả hiển thị điểm dự đoán và phần trăm diện tích của từng bệnh trên vùng lá đã xác định.
3. Bấm vào ảnh phân đoạn hoặc nút **Phóng to** để xem rõ vùng tổn thương. Dùng **Tải ảnh hiện tại (PNG)** để lưu ảnh đang xem ở kích thước gốc. Mở **Tải nhiều ảnh (ZIP)** để tải tất cả ảnh phân đoạn hoặc chỉ tải những ảnh đã chọn. Màu cạnh tên bệnh khớp với vùng tô trên ảnh.
4. Bấm **Đổi bộ ảnh** để thay các ảnh đang xem, hoặc **Xóa tất cả** để quay lại màn hình chọn ảnh. Nếu ảnh không được xác nhận là lá ngô, giao diện hiển thị thẻ cảnh báo và gợi ý chụp lại; ứng dụng không phân tích bệnh trên ảnh đó.

Khi kết thúc, nhấn `Ctrl+C` trong từng cửa sổ server để dừng ứng dụng.

Mô hình kiểm tra ba bệnh gồm gỉ sắt thường, đốm lá xám và cháy lá. Khi cả ba bệnh đều dưới ngưỡng phát hiện, giao diện hiển thị **Chưa phát hiện bệnh** và để diện tích ở trạng thái **Chưa xác định**. Các dấu hiệu ngoài nhóm này cần được đánh giá riêng.

### Cho thiết bị khác thử qua mạng nội bộ

Kết nối các thiết bị vào cùng mạng Wi-Fi hoặc LAN đáng tin cậy. Mở địa chỉ LAN tương ứng với card mạng đang sử dụng được hiển thị trong cửa sổ `DEMO.bat`. Máy chủ phải tiếp tục chạy; mạng phải cho phép các thiết bị kết nối với nhau và Windows Firewall phải cho phép kết nối đến cổng 8501 trên mạng riêng. Đây không phải link web công khai trên Internet.

## 3. Chuẩn bị máy lần đầu

Chỉ thực hiện một lần trên mỗi máy Windows, hoặc khi cần cập nhật thư viện. Cần Internet để tải mã nguồn và cài thư viện lần đầu.

- Cài Python 3.12.
- Tải phiên bản repository đã có cả Backend, Frontend và `DEMO.bat`. Kiểm tra ba file checkpoint trong `outputs/checkpoints/` của Backend: `step0_corn_gate_effnet_b0_v2.pt`, `step1_classifier_effnet_b0.pt` và `step23_multidisease_resnet34_unet_512.pt`.
- Mở thư mục gốc `classification_leaf_corn` trong File Explorer. Nhập `powershell` vào thanh địa chỉ rồi nhấn Enter. Chạy lần lượt hai dòng sau:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt -r corn_leaf_ui\requirements.txt
```

Sau khi cài đặt thành công, đóng PowerShell và quay lại mục 1. Những lần sử dụng tiếp theo chỉ cần nhấp đúp `DEMO.bat`.

## 4. Kiểm tra trước buổi báo cáo

- Dừng các server cũ, ngắt Internet rồi mở lại `DEMO.bat`.
- Kiểm tra giao diện, tải ảnh thật và xác nhận kết quả phân tích hiển thị đầy đủ.
- Thử chọn nhiều ảnh, chuyển giữa các kết quả và tải ảnh PNG. Thử đổi bộ ảnh và xóa ảnh.
- Nếu cần demo qua LAN, kiểm tra riêng từ một thiết bị khác trên cùng mạng.

Nếu có lỗi, kiểm tra cửa sổ server:

| Thông báo | Cách xử lý |
| --- | --- |
| `Missing .venv` | Thực hiện mục 3. |
| `Missing corn_leaf_ui` | Đặt `DEMO.bat` tại thư mục gốc repository. |
| `Backend not found` | Kiểm tra Backend đã được tích hợp hoặc có worktree API đúng tên. |
| `Missing local model checkpoints` | Kiểm tra ba file checkpoint ở mục 3. |
| `Port 8000 or 8501 may already be in use` | Dừng API và Streamlit đang chạy rồi mở lại `DEMO.bat`. |
| `A service did not become ready` | Xem lỗi trong cửa sổ server, dừng server đã chạy trước khi thử lại. |
| PyTorch báo `WinError 126` kèm thiếu Visual C++ Redistributable | Cài [Microsoft Visual C++ Redistributable x64](https://aka.ms/vc14/vc_redist.x64.exe) rồi thử lại. |

## 5. Dành cho developer (không cần khi demo)

<details>
<summary>Chạy thủ công và kiểm thử</summary>

### Chạy thủ công

Từ thư mục gốc của repository đã tích hợp cả API và UI, mở hai terminal PowerShell.

Terminal 1 — FastAPI:

```powershell
.\.venv\Scripts\python.exe -m uvicorn api:app --host 127.0.0.1 --port 8000
```

Terminal 2 — Streamlit:

```powershell
Set-Location corn_leaf_ui
..\.venv\Scripts\python.exe -m streamlit run app.py --server.port 8501
```

- UI: [localhost:8501](http://localhost:8501/).
- API: [127.0.0.1:8000/docs](http://127.0.0.1:8000/docs), endpoint `POST /predict`.
- UI mặc định gửi ảnh tới `http://127.0.0.1:8000/predict`. Nếu thay đổi địa chỉ API, đặt biến môi trường `CORN_PREDICTION_URL` thành URL đầy đủ của `/predict` trước khi khởi động Streamlit.

### Dữ liệu đa bệnh từ API

Phản hồi `status: ok` có `active_diseases` (danh sách bệnh vượt ngưỡng phát hiện) và `disease_stats` (gồm `multi_prob_pct` và `area_pct` cho từng bệnh). `disease_mask_png_base64` là PNG một kênh cùng kích thước với ảnh gửi lên. Pixel nằm ngoài lá mang mã 0, phần lá ngoài các vùng bệnh đã phát hiện mang mã 1, gỉ sắt thường mang mã 2, đốm lá xám mang mã 3 và cháy lá mang mã 4. API giữ trường `mask_png_base64` với mặt nạ gộp 0–2 để các phiên bản UI cũ tiếp tục đọc được.

Khi tìm thấy lá và `active_diseases` rỗng, trường `label` mô tả kết quả trong nhóm bệnh hỗ trợ. Mã `Healthy` trong `disease_label` được giữ để tương thích với các phiên bản cũ. Ứng dụng dùng `active_diseases` để diễn giải kết quả phát hiện.

### Kiểm thử

Từ thư mục `corn_leaf_ui`:

```powershell
..\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Các kiểm thử dùng phản hồi API giả lập. Để kiểm tra tích hợp thực tế, tải ảnh thật qua UI và xác nhận API ghi nhận `POST /predict` trả mã `200`, đồng thời UI hiển thị kết quả.

</details>

## Các file chính

- [app.py](app.py): khởi động Streamlit và phục vụ trang mở đầu.
- [analysis_ui.py](analysis_ui.py): điều khiển tải ảnh và hiển thị kết quả.
- [inference.py](inference.py): gửi ảnh đến API và đọc kết quả.
- [style.css](style.css): định dạng giao diện.
