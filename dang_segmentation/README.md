# Segmentation module của Linh

U-Net với encoder ResNet34 ImageNet pretrained, ba lớp đầu ra `0=background`, `1=target_leaf`, `2=diseased_region`. Dữ liệu ảnh/mask lấy từ manifest của Cường; augment lật ngang/dọc được áp dụng đồng bộ ảnh và mask.

Notebook đầy đủ từ rà dữ liệu, huấn luyện đến thử ảnh thật: [Segmentation_Training.ipynb](Segmentation_Training.ipynb). Chọn kernel `Python (.venv CUDA)`.

## Trước khi train

Đọc [quy tắc rà soát mask](ANNOTATION_GUIDELINE_LINH.md). Bộ handoff gốc đặt 40 mask ở trạng thái `pending_peer_review`; workspace hiện tại đã được người dùng xác nhận mask ổn và đánh dấu `approved`. Nếu bạn dùng bản handoff chưa cập nhật, chương trình mặc định chỉ nhận các hàng đã duyệt trong manifest. Sau khi rà xong, cập nhật `review_status` của các mask đạt yêu cầu thành `approved`.

Để thử pipeline trên mask chưa duyệt, phải ghi rõ đây là pilot bằng `--allow-pending-review`; không dùng kết quả đó làm metric chính thức.

## Huấn luyện

Chạy ở thư mục gốc project. Mặc định script tự tìm folder dữ liệu Cường. Có thể truyền `--data-root` tới thư mục chứa `segmentation/manifest.csv`.

```powershell
.venv\Scripts\python.exe dang_segmentation\train.py --epochs 40 --batch-size 4
```

Trên máy này PyTorch dùng GPU CUDA nếu khả dụng. Encoder mặc định tải ImageNet weights nếu chưa có cache. Checkpoint được chọn theo Dice lớp bệnh trên validation; lưu `best.pt` và `history.json` trong `dang_segmentation/artifacts/`.

Thử nghiệm trên mask chờ duyệt (chỉ để kiểm tra code):

```powershell
.venv\Scripts\python.exe dang_segmentation\train.py --allow-pending-review --epochs 5 --output-dir dang_segmentation\artifacts\pilot_unreviewed
```

Validation pilot hiện chỉ có 4 ảnh (một ảnh/lớp), vì vậy Dice có thể dao động mạnh. Không tinh chỉnh liên tục dựa trên tập test.

Kết quả phân đoạn 3 lớp (argmax, chưa khoanh lá chính): checkpoint tốt nhất ở epoch 18. Với tương phản đầu vào 1,05x, validation disease Dice 0,718; trên test 8 ảnh, disease Dice 0,678, IoU 0,513, Precision 0,611 và Recall 0,762. Xem `artifacts/evaluation_test/metrics.json`; đây là pilot nhỏ, không nên khái quát sang ảnh ngoài miền. Mức 1,05x được chọn theo validation để tăng nhẹ Recall mà giữ Dice gần mức xử lý gốc. Ở file thử ảnh, khi khoanh lá chính, ngưỡng xác suất bệnh 0,40 được chọn theo validation bên trong vùng lá; đây là chế độ bắt thêm đốm bệnh, nên có thể thêm dương tính giả và không phải các metric test ở trên.

## Đánh giá và ảnh minh họa

Chỉ chạy test sau khi chốt checkpoint dựa trên validation:

```powershell
.venv\Scripts\python.exe dang_segmentation\evaluate.py --checkpoint dang_segmentation\artifacts\best.pt --split test
```

Kết quả có `metrics.json`, metric từng lớp dạng CSV và ảnh gốc/ground truth/prediction/overlay trong thư mục `evaluation_test/`. Dice, IoU, precision và recall của lớp bệnh được ghi riêng.

## Interface cho Ánh và Đăng

```python
from dang_segmentation.inference import SegmentationPredictor

segmenter = SegmentationPredictor("dang_segmentation/artifacts/best.pt")
mask = segmenter.predict_mask("leaf.jpg")  # uint8 H×W, labels 0/1/2
```

`segmenter` cũng callable với ảnh PIL RGB để dùng tại điểm tích hợp classification. Mask trả về cùng kích thước ảnh gốc. Lớp 1 là lá chính đã thấy; các lá nền/không chắc chắn để nền lớp 0.

Sau khi huấn luyện và có `artifacts/best.pt`, chạy file test ảnh thật:

```powershell
.venv\Scripts\python.exe dang_segmentation\test_segmenter.py
```

Sau khi chọn ảnh, cửa sổ yêu cầu khoanh quanh viền **lá chính** để bỏ lá/nền phía sau: bấm chuột trái để thêm điểm, `Backspace` để lùi điểm, `Enter` để áp dụng, `Esc` để bỏ qua. Bên trong vùng đã khoanh, model dùng ngưỡng xác suất bệnh 0,40 thay vì chỉ chọn lớp có điểm cao nhất; ngưỡng thấp hơn bắt thêm đốm vàng nhưng có thể tạo thêm dương tính giả. Ảnh khỏe giữ nguyên màu, chỉ tổn thương dự đoán được tô đỏ. Tương phản đầu vào mặc định là 1,05x. Dùng `--contrast 1.0` cho tương phản gốc, `--contrast 1.10` để tăng thêm; có thể tăng độ nhạy nhưng giảm precision. `--disease-threshold 0.35` bắt nhiều vùng hơn, còn `0.45` khắt khe hơn. Có thể dùng `--polygon-json` với JSON tọa độ pixel để lặp lại lựa chọn. Script lưu mask nhãn gốc, mask màu chỉ hiển thị vùng bệnh, dự đoán tự động chưa lọc, overlay và ảnh so sánh trong `dang_segmentation/artifacts/real_image_predictions/`. Dùng `--no-primary-leaf-selection` để bỏ qua khoanh lá chính.

## Giới hạn hiện tại

Chỉ có 40 cặp ảnh-mask pilot. Một số ảnh có lá chồng lấp hoặc màu nền gần giống lá chính; model không thể khôi phục quy tắc target leaf nếu ground truth chưa gán nhất quán. 9 ảnh được báo cáo có tổn thương bị cắt ở mép mask, tổng 2.783 pixel; cần rà overlay, nhất là ID `98dddaa00c9e` và `18e28174dd18`.
