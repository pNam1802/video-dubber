# Tiện ích Nora — nghe YouTube bằng tiếng Việt

Đọc "Bản chép lời" của video đang xem, gửi về web Nora để dịch và đọc (`app/watch.py`, `core/watch_voice.py`),
rồi phát giọng Việt đè lên video. Không tải video.

Người dùng cài theo trang `/nghe-youtube` của web. Khi sửa code: mở `chrome://extensions` → **Tải tiện ích đã
giải nén** → chọn thư mục này; sửa xong bấm nút tải lại của tiện ích rồi tải lại trang YouTube.

Địa chỉ máy chủ lấy từ `host_permissions` trong `manifest.json`.
