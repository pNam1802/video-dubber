# Tiện ích Nora cho YouTube (bản thử)

Nghe video YouTube bằng giọng Nora: đọc "Bản chép lời" của video, dịch, rồi phát giọng Việt đè lên
video đang xem. Không tải video. Chỉ chạy với máy chủ thử nghiệm trên chính máy này.

1. `python extension/dev_server.py` (cần `modal setup`; Windows thêm `PYTHONUTF8=1`), để cửa sổ mở.
2. Mở `chrome://extensions` → bật **Chế độ dành cho nhà phát triển** → **Tải tiện ích đã giải nén** → chọn thư mục `extension`.
3. Mở một video YouTube có phụ đề, bấm **Nghe tiếng Việt**.

Giọng đã làm được lưu ở `data/extension_cache/<mã video>`, mở lại không tốn thêm.
