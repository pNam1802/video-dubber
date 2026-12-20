"""
core/stickman/sound.py
Lớp âm thanh của kiểu "Người que": hiệu ứng nhỏ đặt đúng lúc hình có chuyện
(bong bóng bật, gạch chân, đạo cụ xuất hiện, vấp ngã...) và nhạc nền nhẹ tự
hạ xuống khi có giọng đọc. Giọng đọc giữ nguyên, không kéo giãn, không đổi âm lượng.

Mức của hiệu ứng và nhạc tính theo chính giọng đọc, nên giọng to hay nhỏ thì
hiệu ứng vẫn nằm dưới giọng. Âm thanh lấy từ thư viện của
kaomei/stickman-video-director: sounds/CREDITS.md.
"""
from __future__ import annotations

import subprocess
import wave
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

SOUNDS_DIR = Path(__file__).with_name("sounds")
MUSIC = SOUNDS_DIR / "music_easy_lemon.ogg"
# Nhạc CC BY 4.0: bật nhạc thì phải ghi dòng này vào mô tả video.
MUSIC_CREDIT = ('"Easy Lemon" Kevin MacLeod (incompetech.com) — Licensed under Creative Commons: '
                'By Attribution 4.0 License — http://creativecommons.org/licenses/by/4.0/')

SR = 32000
BLOCK = 0.02           # giây: khối đo giọng có đang nói không
# Đỉnh của từng hiệu ứng so với đỉnh giọng đọc. Tiếng ngắn (tick) nghe nhỏ hơn
# đỉnh của nó nên được cao hơn.
GAINS: Dict[str, float] = {
    "page": 0.3, "page_open": 0.3, "page_place": 0.3, "coins": 0.25, "scratch": 0.28, "scratch2": 0.28,
    "tick": 0.4, "tick2": 0.4, "pluck": 0.3, "pluck2": 0.3, "ding": 0.25, "click": 0.3, "question": 0.22,
    "pop": 0.3, "bing": 0.28, "thud": 0.4, "thud2": 0.35, "thump": 0.42, "swish": 0.22,
    "step": 0.2, "step2": 0.2, "step3": 0.2, "drink": 0.3,
}
MUSIC_GAP = 0.30       # RMS nhạc lúc không có giọng, so với RMS giọng
MUSIC_UNDER = 0.13     # RMS nhạc dưới giọng
MUSIC_XFADE = 2.0      # giây nối vòng nhạc
FADE_IN, FADE_OUT = 1.5, 2.0


def decode(path: Path) -> np.ndarray:
    """File âm thanh bất kỳ -> mono float32 ở SR."""
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-f", "f32le", "-ac", "1", "-ar", str(SR), "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.float32).copy()


def load_clip(name: str) -> Tuple[np.ndarray, int]:
    """(hiệu ứng chuẩn hoá đỉnh = 1, mẫu đầu tiên đạt nửa đỉnh). Vài file có
    đoạn dẫn nhỏ (lật giấy mất 0,6 s mới "phạch"), nên canh mốc theo điểm này."""
    clip = decode(SOUNDS_DIR / f"{name}.ogg")
    clip /= float(np.abs(clip).max()) or 1.0
    return clip, int(np.argmax(np.abs(clip) >= 0.5))


def speech_activity(voice: np.ndarray) -> Tuple[np.ndarray, float, float]:
    """(mức đang nói 0..1 theo từng khối BLOCK, RMS lúc nói, đỉnh) của giọng đọc."""
    step = int(SR * BLOCK)
    n = len(voice) // step
    if n == 0:
        return np.zeros(0, np.float32), 0.1, 0.5
    rms = np.sqrt(np.mean(voice[:n * step].reshape(n, step) ** 2, axis=1))
    loud = float(np.percentile(rms, 95))
    speaking = rms > max(1e-4, 0.1 * loud)
    ref = float(np.sqrt(np.mean(rms[speaking] ** 2))) if speaking.any() else 0.1
    peak = float(np.percentile(np.abs(voice), 99.9)) or 0.5
    # Lên nhanh (0,1 s) xuống chậm (0,6 s): nhạc lùi ngay khi nói, trở lại từ từ.
    up, down = 1 - np.exp(-BLOCK / 0.1), 1 - np.exp(-BLOCK / 0.6)
    act = np.empty(n, np.float32)
    level = 0.0
    for i, on in enumerate(speaking):
        level += ((up if on else down) * ((1.0 if on else 0.0) - level))
        act[i] = level
    return act, ref, peak


def _music_loop(n: int, path: Path = MUSIC) -> np.ndarray:
    """Nhạc nền dài n mẫu, RMS = 1, nối vòng có chồng mép."""
    music = decode(path)
    music /= float(np.sqrt(np.mean(music ** 2))) or 1.0
    xf = int(MUSIC_XFADE * SR)
    if len(music) <= 2 * xf:
        return np.resize(music, n)
    body = music[:len(music) - xf].copy()
    ramp = np.linspace(0, 1, xf, dtype=np.float32)
    body[:xf] = body[:xf] * ramp + music[len(music) - xf:] * (1 - ramp)
    return np.resize(body, n) if n > len(body) else body[:n].copy()


def mix(voice_path: Path, cues: List[Tuple[float, str]], total: float | None, output: Path,
        mode: str = "full", music: Path | None = None) -> dict:
    """Giọng + hiệu ứng (+ nhạc) -> wav dài total giây (None = dài bằng giọng đọc).
    cues: [(giây, tên hiệu ứng)]. music: file nhạc nền khác bản mặc định MUSIC."""
    voice = decode(voice_path)
    n = len(voice) if total is None else int(total * SR)
    out = np.zeros(n, np.float32)
    out[:min(n, len(voice))] = voice[:n]
    act, ref, peak = speech_activity(voice)

    placed = 0
    clips: Dict[str, Tuple[np.ndarray, int]] = {}
    for t, name in cues if mode in ("full", "sfx") else []:
        if name not in GAINS:
            continue
        if name not in clips:
            clips[name] = load_clip(name)
        clip, attack = clips[name]
        i = int(t * SR) - attack   # tiếng chính rơi đúng mốc, phần dẫn đi trước
        if i < 0:
            clip, i = clip[-i:], 0
        clip = clip[:max(0, n - i)]
        if not len(clip):
            continue
        out[i:i + len(clip)] += clip * (GAINS[name] * peak)
        placed += 1

    if mode == "full":
        step = int(SR * BLOCK)
        env = np.repeat(act, step)[:n]
        env = np.pad(env, (0, n - len(env)), constant_values=act[-1] if len(act) else 0.0)
        gain = ref * (MUSIC_GAP - (MUSIC_GAP - MUSIC_UNDER) * env)
        fi, fo = min(n, int(FADE_IN * SR)), min(n, int(FADE_OUT * SR))
        gain[:fi] *= np.linspace(0, 1, fi, dtype=np.float32)
        gain[n - fo:] *= np.linspace(1, 0, fo, dtype=np.float32)
        out += _music_loop(n, Path(music) if music else MUSIC) * gain

    top = float(np.abs(out).max()) if n else 0.0
    if top > 0.97:
        out *= 0.97 / top
    with wave.open(str(output), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(SR)
        wav.writeframes((np.clip(out, -1, 1) * 32767).astype("<i2").tobytes())
    return {"sfx": placed, "music": mode == "full"}
