# Cảnh viết tay cho từng tập

Mỗi tập có thể có hình vẽ riêng thay cho 14 bố cục chung của `core/explainer_scene.py`.

- `<module>_vi.txt`: kịch bản đúng như trong Xưởng (mỗi đoạn một dòng). Số thứ tự câu trong `BOARD` tính theo file này.
- `<module>.py`:
  - `BOARD = [(câu bắt đầu, "tên_hàm"), ...]`
  - mỗi cảnh là một hàm `def tên_hàm(sc, spec, k)`:
    - `sc.at(i)` cho biết lúc câu thứ i của cảnh bắt đầu được đọc;
    - `sc.wait_until(t)` chờ tới mốc `t`; `sc.run(...)` chạy hiệu ứng;
    - `k` gồm màu (`k.ACCENT`, `k.GOLD`...), `k.label(...)`, `k.FRAME_W`.

Mảnh ghép vẽ dùng chung (thẻ, mũi tên, khối code, hình trụ cơ sở dữ liệu...) ở `_kit.py`: `sys.path.insert(0, thư mục này); from _kit import ...`.

Xem trước trên máy (không tốn Modal), mỗi cảnh ra một mp4 và một ảnh 4 khung:

    PYTHONUTF8=1 python scripts/preview_episode.py s1e01 [--only tên_hàm]

Bản tiếng Anh có chữ trên hình riêng: viết cảnh dạng `def tên(sc, spec, k, lang="vi")`, kịch bản `<module>_en.txt`
cùng ranh giới câu với bản Việt, rồi thêm `<module>_en.py` gồm BOARD giống hệt và mỗi cảnh một dòng
`def tên(sc, s, k): _vi.tên(sc, s, k, "en")` (bảng phân cảnh chỉ nhận cảnh có dòng `def` thật). Ví dụ: s6e01.

Thumbnail: thêm hàm `thumbnail(sc, k, lang)` (vẽ tĩnh, khung 1280x720). Lúc đăng YouTube app tự vẽ và đặt thumbnail.
Xem trước: `python scripts/preview_episode.py s1e01 --thumb --lang en`.

Dùng trong video: `python scripts/preview_episode.py s1e01 --board` in ra bảng phân cảnh dạng
`{"layout": "custom", "module": ..., "scene": ...}`. Dán bảng đó vào Xưởng (hoặc PATCH `storyboard_vi`), deploy, rồi tạo video.

## Tập chữa đề thi thử (dựng từ dữ liệu)

`_mockexam.py` vẽ mỗi câu thành một cảnh: tình huống (tuỳ chọn) » đề tiếng Anh + thẻ từ khoá » 4 lựa chọn »
đáp án đúng » lý do từng lựa chọn sai » mẹo. Lời giảng viết trong một file plan JSON, rồi:

    PYTHONUTF8=1 python scripts/build_mock_episode.py <plan.json> <exams.json>

sinh `<module>_vi.txt`, `<module>.py` (BOARD + mỗi câu một hàm) và `private/<module>.json`.
Đề thi có bản quyền nên ba file này nằm trong .gitignore (`core/episodes/ccarp_m*`, `core/episodes/private/`);
`modal deploy` vẫn mang chúng lên vì `add_local_dir` không đọc .gitignore. Đừng đăng các tập này lên YouTube.
