"""
core/shorts.py
Hai tuỳ chọn chung cho mọi kiểu hình của "Đọc kịch bản":

  - Khung dọc 9:16 để đăng YouTube Shorts. Manhwa recap (ảnh vốn dọc 4:5) và
    Video stock (cắt giữa clip) dựng thẳng khổ dọc SHORTS_SIZE. Các kiểu còn lại
    vẽ cho 16:9 (chữ, sơ đồ trải ngang), nên dựng 16:9 như cũ rồi đặt vào giữa
    khung dọc, trên nền là chính hình đó phóng kín, mờ và tối (PAD_SIZE).
  - Nhạc nền: bản có sẵn của Người que, hoặc bài người dùng tự tải lên (gợi ý ở
    core/music_suggest.py); cùng cách trộn của core/stickman/sound.py — nhạc tự nhỏ lại
    khi có giọng đọc, giọng giữ nguyên.
    Trộn vào giọng đọc TRƯỚC khi dựng hình, nên kiểu hình nào cũng chỉ việc ghép tiếng.
"""
from __future__ import annotations

from pathlib import Path

from utils.proc import run_command

ASPECTS = ("16:9", "9:16")
# Recap/stock dựng thẳng khổ dọc: nguồn chỉ ~720 px (ảnh 768x960, clip 1280x720) nên 720x1280 là đủ.
SHORTS_SIZE = (720, 1280)
# Khung 16:9 1280x720 đặt giữa khung dọc rộng 1080 thì gần như giữ nguyên độ nét.
PAD_SIZE = (1080, 1920)
# Kiểu hình tự dựng được khổ dọc; còn lại dựng 16:9 rồi to_vertical().
NATIVE_VERTICAL = ("recap", "stock")
# YouTube chỉ xếp vào Shorts video dài tối đa 3 phút.
SHORTS_MAX_SEC = 180
# Kiểu hình đã có nhạc riêng: Người que tự chọn âm thanh, Video giải thích dùng nhạc của series.
OWN_MUSIC = ("stickman", "explainer")
# Nền mờ: thu nhỏ trước khi làm mờ cho nhẹ — video 20 phút là ~30.000 khung hình.
BLUR_SCALE = 10
BLUR_RADIUS = 6
BACKGROUND_BRIGHTNESS = -0.18


def wants_music(mode: str, enabled: bool) -> bool:
    """Có tự thêm nhạc nền không. "none" là chỉ lấy giọng đọc (mp3) nên không thêm."""
    return enabled and mode not in OWN_MUSIC and mode != "none"


def pad_filter(size: tuple[int, int] = PAD_SIZE) -> str:
    """Hình 16:9 nằm giữa khung dọc, trên/dưới là chính hình đó phủ kín, mờ và tối."""
    w, h = size
    sw, sh = w // BLUR_SCALE, h // BLUR_SCALE
    return (f"[0:v]split=2[bg][fg];"
            f"[bg]scale={sw}:{sh}:force_original_aspect_ratio=increase,crop={sw}:{sh},"
            f"boxblur={BLUR_RADIUS}:2,scale={w}:{h},eq=brightness={BACKGROUND_BRIGHTNESS}[back];"
            f"[fg]scale={w}:-2[front];"
            f"[back][front]overlay=(W-w)/2:(H-h)/2,setsar=1,format=yuv420p[v]")


def to_vertical(video: Path, output: Path) -> None:
    """Video 16:9 -> khung dọc 9:16, giữ nguyên tiếng."""
    run_command(
        ["ffmpeg", "-v", "error", "-y", "-i", str(video), "-filter_complex", pad_filter(), "-map", "[v]",
         "-map", "0:a?", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-c:a", "copy",
         "-movflags", "+faststart", str(output)],
        timeout=3600, error_message="Không chuyển được video sang khung dọc 9:16.",
    )


def add_music(voice: Path, output: Path, music: Path | str | None = None) -> Path:
    """Giọng đọc + nhạc nền nhẹ (tự nhỏ lại khi có giọng) -> wav `output`.
    music: bài người dùng tự tải lên; None = bản mặc định của Người que."""
    from core.stickman.sound import mix

    mix(voice, [], None, output, mode="full", music=Path(music) if music else None)
    return output
