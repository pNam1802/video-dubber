"""Khung dọc 9:16 (Shorts) và nhạc nền tự động của "Đọc kịch bản": core/shorts.py."""
from __future__ import annotations

import json
import shutil
import subprocess

import pytest

from core import script_images, shorts
from tests.test_script_reader import _post_script, _tone

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="cần ffmpeg")


def _streams(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,width,height",
                          "-of", "json", str(path)], capture_output=True, check=True).stdout
    return json.loads(out)["streams"]


# ── API ──────────────────────────────────────────────────────
def test_script_job_passes_aspect_and_music(as_user, monkeypatch):
    _, captured = _post_script(as_user, monkeypatch, aspect="9:16", music="auto")
    assert captured["config"].video_aspect == "9:16" and captured["config"].script_music is True
    # Giá trị lạ về 16:9; client cũ không gửi "music" thì không thêm nhạc như trước.
    _, captured = _post_script(as_user, monkeypatch, aspect="4:3")
    assert captured["config"].video_aspect == "16:9" and captured["config"].script_music is False
    _, captured = _post_script(as_user, monkeypatch, music="off")
    assert captured["config"].script_music is False


def test_script_form_offers_shorts_and_music(as_user):
    html = as_user.get("/doc-kich-ban").get_data(as_text=True)
    assert 'name="aspect" value="9:16"' in html and 'name="music" value="auto"' in html
    assert '"aspect", "music"' in html  # submitScript() gửi kèm hai trường này


def test_music_only_where_mode_has_none_of_its_own():
    assert shorts.wants_music("recap", True) and shorts.wants_music("stock", True)
    assert not shorts.wants_music("recap", False)
    for mode in ("stickman", "explainer", "none"):
        assert not shorts.wants_music(mode, True)


# ── Dựng video ───────────────────────────────────────────────
def test_native_vertical_modes_get_shorts_size(monkeypatch, tmp_path):
    seen = {}
    monkeypatch.setattr(script_images, "_illustrate", lambda *a, **kw: seen.update(kw) or {})
    script_images.illustrate([], [], tmp_path / "a.mp3", tmp_path / "o.mp4", tmp_path, "recap", aspect="9:16")
    assert seen["size"] == shorts.SHORTS_SIZE
    seen.clear()
    script_images.illustrate([], [], tmp_path / "a.mp3", tmp_path / "o.mp4", tmp_path, "recap")
    assert "size" not in seen


@needs_ffmpeg
def test_wide_modes_are_padded_into_vertical_frame(monkeypatch, tmp_path):
    def wide_video(sentences, timings, audio, output, *args, **kwargs):
        assert "size" not in kwargs
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=size=1280x720:rate=25:d=1",
                        "-f", "lavfi", "-i", "sine=d=1", "-shortest", "-c:v", "libx264", "-c:a", "aac",
                        str(output)], check=True)
        return {"slideshow": 1.0}

    monkeypatch.setattr(script_images, "_illustrate", wide_video)
    output = tmp_path / "o.mp4"
    steps = script_images.illustrate([], [], tmp_path / "a.mp3", output, tmp_path, "stickman", aspect="9:16")
    video = next(s for s in _streams(output) if s["codec_type"] == "video")
    assert (video["width"], video["height"]) == shorts.PAD_SIZE
    assert any(s["codec_type"] == "audio" for s in _streams(output))
    assert "vertical" in steps and not (tmp_path / "o_wide.mp4").exists()


def test_recap_frame_fills_width_in_vertical(tmp_path):
    import io

    from PIL import Image

    from core import recap

    buf = io.BytesIO()
    Image.new("RGB", (768, 960), (240, 240, 240)).save(buf, "PNG")
    recap.compose_frame(buf.getvalue(), tmp_path / "f.png", size=shorts.SHORTS_SIZE)
    frame = Image.open(tmp_path / "f.png")
    assert frame.size == shorts.SHORTS_SIZE
    # Ảnh 4:5 phủ kín bề ngang: mép trái giữa khung là ảnh sáng, không phải nền mờ tối.
    assert sum(frame.getpixel((2, shorts.SHORTS_SIZE[1] // 2))) > 600


@needs_ffmpeg
def test_add_music_keeps_voice_length(tmp_path):
    pytest.importorskip("pydub")
    voice = _tone(tmp_path / "v.mp3", 3.0)
    mixed = shorts.add_music(voice, tmp_path / "m.wav")
    import wave

    with wave.open(str(mixed)) as wav:
        seconds = wav.getnframes() / wav.getframerate()
    assert abs(seconds - 3.0) < 0.1


@needs_ffmpeg
def test_add_music_uses_users_own_track(tmp_path):
    pytest.importorskip("pydub")
    import wave

    import numpy as np

    voice = _tone(tmp_path / "v.mp3", 3.0)
    own = tmp_path / "own.wav"
    with wave.open(str(own), "wb") as wav:  # 2 giây im lặng: trộn vào thì kết quả chỉ còn giọng
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(8000)
        wav.writeframes(b"\x00\x00" * 16000)
    from core.stickman.sound import decode

    plain = decode(shorts.add_music(voice, tmp_path / "a.wav", own))
    default = decode(shorts.add_music(voice, tmp_path / "b.wav"))
    head = slice(0, 8000)  # nửa giây đầu: tiếng nhạc khác nhau rõ nhất
    assert not np.allclose(plain[head], default[head])
