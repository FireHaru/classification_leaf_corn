# Quy tắc rà soát mask segmentation

## Phạm vi nhãn

Mỗi ảnh chỉ phân đoạn **lá chính đã chọn làm mục tiêu**. Không cố gắng phân đoạn mọi lá trong ảnh.

- `0`: nền, bao gồm lá phía sau/khác không được chọn làm mục tiêu.
- `1`: phần nhìn thấy được của lá chính, không bị bệnh.
- `2`: tổn thương nhìn thấy rõ trên phần lá chính.

## Lá chồng lấp hoặc ranh giới không rõ

- Chỉ gán nhãn phần lá chính nhìn thấy được. Không nội suy phần bị che khuất.
- Lá phía sau có màu gần giống lá chính vẫn để `0` nếu không xác định chắc ranh giới.
- Không gán bệnh cho vết nằm trên lá nền nếu không xác định được nó thuộc lá chính.
- Không đoán. Ghi `image_id`, đánh dấu cần người duyệt và trao đổi với Linh/Cường.

## Rà soát mask

1. Xem ảnh RGB, mask và overlay cạnh nhau.
2. Kiểm tra mask grayscale, cùng kích thước ảnh và chỉ có pixel `0/1/2`.
3. Rà mép lá chính, vùng che khuất và các vết bệnh gần ranh giới. Bàn giao Cường ghi nhận 9 ảnh bị cắt nét bệnh ở mép, tổng cộng 2.783 pixel; xem trước `98dddaa00c9e` và `18e28174dd18`.
4. Rà các ca nhiều lá, lá nền cùng màu, quầng vàng, chấm nhỏ và rìa mờ theo một quy tắc chung.
5. Chỉ sau khi Linh/Cường duyệt mới đổi `review_status` từ `pending_peer_review` sang trạng thái đã duyệt.

Mask pilot hiện có được gán theo guideline cũ, có thể bao gồm nhiều lá. Quy tắc “chỉ lá chính” cần được rà và sửa thủ công; code không tự xác định lá chính.
