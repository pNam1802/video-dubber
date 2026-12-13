"""
core/stickman
Kiểu hình "Người que" của Đọc kịch bản: người que vẽ tay kiểu B1 Minimal Line
Art (kaomei/stickman-video-director, MIT), dựng bằng code và chỉ dùng CPU, có
tư thế, biểu cảm, đạo cụ, chữ viết tay và phụ đề theo cụm.

    draw.py    nét bút run tay ổn định, nền giấy, chữ
    figure.py  người que có khớp + POSES / FACES
    props.py   đạo cụ, bong bóng, biểu đồ
    scenes.py  bảng phân cảnh -> khung hình -> video
    director.py Gemini chia cảnh, chọn bố cục / tư thế / đạo cụ
    sound.py   hiệu ứng đúng lúc hình có chuyện + nhạc nền nhẹ dưới giọng
"""
from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import List, Optional, Tuple

TAIL_SEC = 1.2  # giữ khung cuối sau câu cuối

log = logging.getLogger(__name__)


def render(sentences: List[str], timings: List[Tuple[float, float]], audio: Path, output: Path, work_dir: Path,
           progress=lambda percent, message: None, board: Optional[list] = None, direct: bool = True,
           sound: str = "full") -> dict:
    """Toàn bộ kiểu "Người que". board: các cảnh đã có (câu đếm từ 0); None thì
    nhờ Gemini dựng (direct=True), Gemini lỗi thì dùng cảnh dự phòng.
    sound: "full" hiệu ứng + nhạc nền, "sfx" chỉ hiệu ứng, "none" chỉ giọng đọc.
    Trả về thời gian từng bước (giây)."""
    from core.stickman.scenes import Timeline, fallback_board, make_video, normalize_board

    t0 = time.time()
    if board is None and direct:
        from core.stickman.director import direct as ask_director

        board = ask_director(sentences, timings)
    t1 = time.time()
    scenes = normalize_board(board, timings) if board else []
    if not scenes:
        scenes = fallback_board(timings)
    timeline = Timeline(scenes, sentences, timings, timings[-1][1] + TAIL_SEC)
    progress(85, f"Đang vẽ {len(scenes)} cảnh người que...")
    work_dir.mkdir(parents=True, exist_ok=True)
    track = audio
    if sound != "none":
        from core.stickman.sound import mix

        try:
            mix(audio, timeline.cues(), timeline.total, work_dir / "stickman_mix.wav", mode=sound)
            track = work_dir / "stickman_mix.wav"
        except Exception:  # thiếu tiếng thì vẫn ra video có giọng đọc
            log.exception("Không trộn được hiệu ứng âm thanh người que")
    make_video(timeline, track, output,
               lambda done, total: progress(85 + int(13 * done / max(1, total)), "Đang vẽ người que..."))
    # Không trả khoá "images": khoá đó tính theo giá GPU, ở đây chỉ CPU.
    return {"storyboard": round(t1 - t0, 2), "stickman": round(time.time() - t1, 2)}
