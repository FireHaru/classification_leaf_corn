# Lá ngô — Giao diện phân tích ảnh

Giao diện Streamlit gửi ảnh lá ngô đến API của mô hình và hiển thị nhãn dự đoán, tỷ lệ diện tích vùng bệnh và ảnh tô vùng tổn thương.

## Chạy trên Windows

Hướng dẫn dùng **Python 3.12** và **PowerShell**. Mở terminal ở thư mục gốc của repo, nơi có `api.py`, `corn_leaf_ui/` và `outputs/checkpoints/`.

**Cài thư viện lần đầu**

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt -r corn_leaf_ui\requirements.txt
```

**Terminal 1 — Chạy API**

```powershell
.\.venv\Scripts\python.exe -m uvicorn api:app --host 127.0.0.1 --port 8000
```

Giữ terminal này mở. Có thể thử API riêng tại [127.0.0.1:8000/docs](http://127.0.0.1:8000/docs) bằng `POST /predict`.

Nếu PyTorch báo `WinError 126` kèm thông báo thiếu Visual C++ Redistributable, cài [Microsoft Visual C++ Redistributable x64](https://aka.ms/vc14/vc_redist.x64.exe) rồi chạy lại API.

**Terminal 2 — Chạy Streamlit**

Mở terminal thứ hai ở thư mục gốc của repo:

```powershell
Set-Location corn_leaf_ui
..\.venv\Scripts\python.exe -m streamlit run app.py --server.port 8501
```

Mở [localhost:8501](http://localhost:8501). UI mặc định gọi `http://127.0.0.1:8000/predict`. Nếu API chạy ở địa chỉ khác, đặt biến môi trường `CORN_PREDICTION_URL` thành URL đầy đủ của `/predict` trước khi chạy Streamlit.

## Sử dụng giao diện

1. Chọn hoặc kéo thả ảnh lá ngô định dạng JPG, JPEG hoặc PNG, tối đa 10 MB và 16 triệu pixel.
2. Bấm **Phân tích ảnh** để xem nhãn dự đoán, tỷ lệ diện tích bệnh và ảnh tô vùng tổn thương. Tỷ lệ tính trên vùng lá tìm thấy trong mặt nạ.
3. Chọn **Đổi ảnh** hoặc **Xóa ảnh** để bỏ kết quả vừa xem. Nếu mô hình chưa xác định được vùng lá, thử ảnh rõ nét hơn.

## Kiểm thử

Từ thư mục `corn_leaf_ui`, dùng cùng môi trường đã cài thư viện UI:

```powershell
..\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Các kiểm thử dùng phản hồi API giả lập. Để kiểm tra cả hai dịch vụ, tải ảnh thật qua UI rồi xác nhận UI hiện kết quả và terminal API ghi nhận `POST /predict` trả mã `200`.

## Các file chính

- [app.py](app.py) khởi động Streamlit và phục vụ trang mở đầu.
- [analysis_ui.py](analysis_ui.py) điều khiển luồng tải ảnh và hiển thị kết quả.
- [inference.py](inference.py) gửi ảnh đến API và đọc kết quả.
- [style.css](style.css) định dạng giao diện desktop và mobile.
