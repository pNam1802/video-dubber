"""
core/watch_voice.py
Giọng Việt cho người đang xem YouTube (tiện ích extension/): nhận bản chép lời của video, dịch, đọc bằng
giọng Nora và xếp từng câu vào đúng mốc. Không đụng tới hình hay tiếng của video.

Làm theo từng phần để người xem nghe được phần đầu trong lúc phần sau còn đang đọc.
"""
from __future__ import annotations

import base64
import re
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, Iterator, List, Tuple

MIN_SEC, MAX_CHARS = 3.0, 230
MAX_SPEED = 1.3         # nhanh hơn mức này nghe hụt hơi
GAP = 0.08
FIRST_PART, NEXT_PARTS = 12, 40   # số câu: phần đầu ngắn để có tiếng sớm

Row = Tuple[float, float, str]


def merge_cues(cues: List[dict], duration: float) -> List[Row]:
    """Dòng chép lời (mốc tròn giây, ngắt giữa câu) -> [(đầu, cuối, câu)]. Mốc giữa dòng chia theo số ký tự."""
    pieces: List[Row] = []
    for k, cue in enumerate(cues):
        start = float(cue["start"])
        end = float(cues[k + 1]["start"]) if k + 1 < len(cues) else min(duration, start + 8)
        end = max(end, start + 0.3)
        text = re.sub(r"\[[^\]]*\]|♪", " ", str(cue["text"]))   # [Music], [Âm nhạc]
        parts = [p for p in re.split(r"(?<=[.!?…])\s+|(?<=[。！？])", " ".join(text.split())) if p.strip()]
        total, at = sum(map(len, parts)) or 1, start
        for part in parts:
            stop = at + (end - start) * len(part) / total
            pieces.append((at, stop, part.strip()))
            at = stop
    ends = ".!?…。！？"
    # Phụ đề tự động thường không có dấu câu: khi đó gộp theo thời gian.
    punctuated = sum(p[2][-1] in ends for p in pieces) > len(pieces) / 6
    out: List[Row] = []
    for start, end, text in pieces:
        if out:
            s, e, t = out[-1]
            finished = t[-1] in ends if punctuated else e - s >= 6
            short = e - s < MIN_SEC and start - e < 0.5
            if (not finished or short) and start - e < 2 and len(t) + len(text) < MAX_CHARS:
                out[-1] = (s, end, f"{t} {text}")
                continue
        out.append((start, end, text))
    return out


def part_ranges(count: int) -> List[Tuple[int, int]]:
    """Chia ``count`` câu thành các phần [(từ, đến)]."""
    edges = [0, *range(FIRST_PART, count, NEXT_PARTS), count] if count else [0]
    return list(zip(edges, edges[1:]))


def fit(start: float, length: float, limit: float, free: float) -> Tuple[float, float]:
    """(lúc bắt đầu, tốc độ): câu dài hơn chỗ trống thì đọc nhanh lên, vẫn thiếu thì câu sau lùi lại."""
    begin = max(start, free)
    return begin, min(MAX_SPEED, max(1.0, length / max(0.3, limit - begin - GAP)))


def _seconds(path: Path) -> float:
    return float(subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)], timeout=60))


def make_parts(rows: List[Row], duration: float, translator, speak: Callable[[List[str]], List[bytes]],
               on_message: Callable[[str], None] = lambda message: None) -> Iterator[Tuple[int, List[str], List[dict]]]:
    """Trả dần (số phần, bản dịch của từng câu, [{start, end, text, audio}]); ``audio`` là mp3 mã base64.

    Dịch chạy trước một luồng riêng: đang đọc phần này thì phần sau đã được dịch.
    """
    on_message("Đang đọc hiểu nội dung video...")
    try:
        translator.notes = translator.understand([row[2] for row in rows]) or ""
    except Exception as exc:  # bước phụ, như BaseTranslator.translate_segments
        print(f"[Watch] Bước đọc hiểu lỗi, dịch không kèm bảng từ: {exc}")

    ranges = part_ranges(len(rows))
    free = 0.0
    pool = ThreadPoolExecutor(max_workers=1)
    try:
        pending = [pool.submit(translator.translate_batch, [r[2] for r in rows[a:b]]) for a, b in ranges]
        on_message(f"Đang dịch {len(rows)} câu sang tiếng Việt...")
        for number, ((a, b), future) in enumerate(zip(ranges, pending)):
            texts = [str(t or "").strip() for t in future.result()]
            on_message(f"Nora đang đọc câu {a + 1}–{b} trên {len(rows)}...")
            wanted = [k for k, text in enumerate(texts) if text]
            voices = speak([texts[k] for k in wanted]) if wanted else []
            clips = []
            with tempfile.TemporaryDirectory() as tmp:
                for k, data in zip(wanted, voices):
                    path = Path(tmp) / f"{k}.mp3"
                    path.write_bytes(data)
                    row = a + k
                    limit = rows[row + 1][0] if row + 1 < len(rows) else duration
                    begin, speed = fit(rows[row][0], _seconds(path), limit, free)
                    if speed > 1.005:
                        fast = Path(tmp) / f"{k}-fast.mp3"
                        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(path), "-af", f"atempo={speed:.3f}",
                                        "-b:a", "64k", str(fast)], check=True, capture_output=True, timeout=120)
                        path = fast
                    end = begin + _seconds(path)
                    free = end + GAP
                    clips.append({"start": round(begin, 2), "end": round(end, 2), "text": texts[k],
                                  "audio": base64.b64encode(path.read_bytes()).decode("ascii")})
            yield number, texts, clips
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
