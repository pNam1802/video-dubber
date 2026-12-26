"""
core/video_link.py
Lấy video từ link YouTube để lồng tiếng (thay cho tải file lên).

Chỉ nhận link YouTube và tự dựng lại link chuẩn từ mã video, nên người dùng không
bắt máy chủ gọi tới địa chỉ tuỳ ý được. YouTube hay đòi máy chủ đám mây xác minh
"không phải bot" (thử thật 27/12/2026: cùng một container, video này tải được, video
kia bị chặn). KHÔNG lách bằng cookie hay proxy — báo rõ để người dùng tải file lên.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Callable, Optional
from urllib.parse import parse_qs, urlparse

_HOSTS = {"youtube.com", "www.youtube.com", "m.youtube.com", "music.youtube.com"}
_VIDEO_ID = re.compile(r"[A-Za-z0-9_-]{11}")
# Ưu tiên H.264 + AAC: ghép ra mp4 không phải mã hoá lại.
_FORMAT = "bv*[height<=1080][vcodec^=avc1]+ba[ext=m4a]/bv*[height<=1080]+ba/b[height<=1080]/b"

UPLOAD_INSTEAD = "Bạn hãy tải video về máy rồi dùng ô tải file lên."


class VideoLinkError(RuntimeError):
    """Lỗi lấy video từ link, câu chữ hiện thẳng cho người dùng."""


def youtube_id(url: str) -> Optional[str]:
    """Mã video trong link YouTube; None nếu không phải link một video YouTube."""
    url = (url or "").strip()
    if "://" not in url:
        url = "https://" + url
    try:
        parts = urlparse(url)
        host = (parts.hostname or "").lower()
    except ValueError:
        return None
    if parts.scheme not in ("http", "https"):
        return None
    path = [p for p in parts.path.split("/") if p]
    if host == "youtu.be":
        candidate = path[0] if path else ""
    elif host in _HOSTS and path == ["watch"]:
        candidate = parse_qs(parts.query).get("v", [""])[0]
    elif host in _HOSTS and len(path) >= 2 and path[0] in ("shorts", "live", "embed"):
        candidate = path[1]
    else:
        return None
    return candidate if _VIDEO_ID.fullmatch(candidate) else None


def _friendly(message: str) -> str:
    low = message.lower()
    if "not a bot" in low or "429" in low or "403" in low:
        return f"YouTube không cho máy chủ tải video này. {UPLOAD_INSTEAD}"
    if "private" in low or "members-only" in low or "join this channel" in low:
        return "Video này ở chế độ riêng tư hoặc chỉ dành cho hội viên."
    if "confirm your age" in low or "age-restricted" in low:
        return f"Video này giới hạn độ tuổi nên không lấy bằng link được. {UPLOAD_INSTEAD}"
    if "unavailable" in low or "removed" in low or "not available" in low:
        return "Video này không tồn tại, đã bị xoá hoặc bị chặn theo khu vực."
    return f"Không lấy được video từ link này. {UPLOAD_INSTEAD}"


def download(url: str, output: Path, max_minutes: int, max_mb: int,
             progress: Callable[[int, str], None] = lambda percent, message: None) -> str:
    """Tải video về `output` (.mp4), trả về tiêu đề. Mọi lỗi ném VideoLinkError."""
    video_id = youtube_id(url)
    if not video_id:
        raise VideoLinkError("Link không hợp lệ — hãy dán link một video YouTube.")
    try:
        import yt_dlp
    except ImportError as exc:
        raise VideoLinkError("Máy chủ chưa cài yt-dlp nên chưa lấy được video từ link.") from exc

    max_bytes = max_mb * 1024 * 1024
    done = {}  # hình và tiếng tải thành hai file riêng: cộng dồn để chặn quá dung lượng

    def hook(state: dict) -> None:
        done[state.get("filename")] = state.get("downloaded_bytes") or 0
        if sum(done.values()) > max_bytes:
            raise VideoLinkError(f"Video vượt quá giới hạn {max_mb} MB.")
        progress(5, "Đang tải video từ YouTube...")

    options = {
        "quiet": True, "no_warnings": True, "noprogress": True, "noplaylist": True,
        "format": _FORMAT, "merge_output_format": "mp4",
        "outtmpl": str(output.with_suffix("")).replace("%", "%%") + ".%(ext)s",
        "socket_timeout": 30, "retries": 2, "progress_hooks": [hook],
    }
    try:
        progress(3, "Đang đọc thông tin video...")
        with yt_dlp.YoutubeDL(options) as ydl:
            link = f"https://www.youtube.com/watch?v={video_id}"
            info = ydl.extract_info(link, download=False)
            if info.get("is_live") or info.get("live_status") in ("is_live", "is_upcoming"):
                raise VideoLinkError("Video đang phát trực tiếp — hãy đợi phát xong rồi thử lại.")
            if (info.get("duration") or 0) > max_minutes * 60:
                raise VideoLinkError(f"Video dài quá {max_minutes} phút, chưa lồng tiếng bằng link được.")
            ydl.process_ie_result(info, download=True)
        if not output.is_file():
            raise VideoLinkError(_friendly(""))
        return str(info.get("title") or f"YouTube {video_id}")
    except Exception as exc:
        for leftover in output.parent.glob(output.stem + ".*"):
            leftover.unlink(missing_ok=True)
        if isinstance(exc, VideoLinkError):
            raise
        if sum(done.values()) > max_bytes:  # yt-dlp có thể bọc lỗi ném từ hook
            raise VideoLinkError(f"Video vượt quá giới hạn {max_mb} MB.") from exc
        print(f"[Link video] {video_id}: {exc}")
        raise VideoLinkError(_friendly(str(exc))) from exc
