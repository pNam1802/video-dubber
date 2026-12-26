"""
extension/dev_server.py
Máy chủ thử nghiệm cho tiện ích Nora, chỉ chạy trên máy này:

    python extension/dev_server.py

Nhận bản chép lời -> gộp thành câu -> dịch (DeepSeek) -> đọc (Nora). Key DeepSeek và GPU
nằm trên Modal, nên dịch chạy bằng một Modal app tạm, giọng gọi VoiceCloner đã deploy.
Khi làm chính thức, phần này thành endpoint của web (đăng nhập + hạn mức như job thường).
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent if len(Path(__file__).resolve().parents) > 1 else Path("/root")
sys.path.insert(0, str(ROOT))
os.environ.setdefault("JOB_RUNNER", "modal")

import modal  # noqa: E402

MAX_MINUTES = 30        # bản thử: chặn video dài cho khỏi tốn credit
MIN_SEC, MAX_CHARS = 3.0, 230
MAX_SPEED = 1.3         # giọng nhanh hơn mức này nghe hụt hơi
GAP = 0.08

image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("openai==2.52.0", "python-dotenv==1.2.2", "numpy")
         .add_local_dir(ROOT / "core", "/root/core", ignore=["**/__pycache__/**", "episodes/**", "stickman/**", "voices/**"])
         .add_local_dir(ROOT / "config", "/root/config", ignore=["**/__pycache__/**"])
         .add_local_dir(ROOT / "utils", "/root/utils", ignore=["**/__pycache__/**"])
         if modal.is_local() else modal.Image.debian_slim())
app = modal.App("nora-extension-dev")


@app.function(image=image, secrets=[modal.Secret.from_name("video-dubber")], timeout=300, serialized=True,
              env={"DATA_DIR": "/tmp/data"})
def translate(rows: list) -> list:
    import sys

    sys.path.insert(0, "/root")
    from core.transcriber import Segment
    from core.translator import get_translator

    translator = get_translator("deepseek", source_language="auto", target_language="vi")
    segments = translator.translate_segments([Segment(s, e, t) for s, e, t in rows])
    return [segment.translated for segment in segments]


# ── Gộp câu, xếp giọng ───────────────────────────────────────
def merge_cues(cues: list, duration: float) -> list:
    """Dòng chép lời (mốc tròn giây, ngắt giữa câu) -> [(đầu, cuối, câu)]. Mốc giữa dòng chia theo số ký tự."""
    pieces = []
    for k, cue in enumerate(cues):
        start = float(cue["start"])
        end = float(cues[k + 1]["start"]) if k + 1 < len(cues) else min(duration, start + 8)
        end = max(end, start + 0.3)
        text = re.sub(r"\[[^\]]*\]|♪", " ", str(cue["text"]))   # [Music], [Âm nhạc]
        parts = [p for p in re.split(r"(?<=[.!?…])\s+", " ".join(text.split())) if p]
        total, at = sum(map(len, parts)) or 1, start
        for part in parts:
            stop = at + (end - start) * len(part) / total
            pieces.append((at, stop, part))
            at = stop
    punctuated = sum(p[2][-1] in ".!?…" for p in pieces) > len(pieces) / 6
    out: list = []
    for start, end, text in pieces:
        if out:
            s, e, t = out[-1]
            finished = t[-1] in ".!?…" if punctuated else e - s >= 6
            short = e - s < MIN_SEC and start - e < 0.5
            if (not finished or short) and start - e < 2 and len(t) + len(text) < MAX_CHARS:
                out[-1] = (s, end, f"{t} {text}")
                continue
        out.append((start, end, text))
    return out


def place(starts: list, lengths: list, duration: float) -> list:
    """[(lúc bắt đầu, tốc độ)]: câu dài hơn chỗ trống thì đọc nhanh lên, vẫn thiếu thì câu sau lùi lại."""
    out, free = [], 0.0
    for k, (start, length) in enumerate(zip(starts, lengths)):
        begin = max(start, free)
        limit = starts[k + 1] if k + 1 < len(starts) else duration
        speed = min(MAX_SPEED, max(1.0, length / max(0.3, limit - begin - GAP)))
        out.append((begin, speed))
        free = begin + length / speed + GAP
    return out


def seconds(path: Path) -> float:
    return float(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)]))


# ── Việc nền ─────────────────────────────────────────────────
jobs: dict = {}
lock = threading.Lock()


def make(video_id: str, cues: list, duration: float, folder: Path) -> None:
    from config.settings import NORA_VOICE_REF
    from core import vieneu_client

    try:
        rows = merge_cues(cues, duration)
        jobs[video_id] = {"message": f"Đang dịch {len(rows)} câu sang tiếng Việt..."}
        texts = [str(t or "").strip() for t in translate.remote(rows)]
        rows, texts = map(list, zip(*[(r, t) for r, t in zip(rows, texts) if t]))
        jobs[video_id] = {"message": f"Nora đang đọc {len(texts)} câu (khoảng 1–2 phút)..."}
        voices = vieneu_client.synthesize(texts, ref_wav=NORA_VOICE_REF.read_bytes())
        folder.mkdir(parents=True, exist_ok=True)
        raws = []
        for k, data in enumerate(voices):
            raws.append(folder / f"raw{k}.mp3")
            raws[-1].write_bytes(data)
        placed = place([r[0] for r in rows], [seconds(p) for p in raws], duration)
        clips = []
        for k, (raw, (begin, speed)) in enumerate(zip(raws, placed)):
            final = folder / f"{k}.mp3"
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(raw), "-af", f"atempo={speed:.3f}", "-b:a", "64k", str(final)], check=True)
            raw.unlink()
            clips.append({"start": round(begin, 2), "end": round(begin + seconds(final), 2), "text": texts[k],
                          "source": rows[k][2], "source_start": round(rows[k][0], 2), "speed": round(speed, 2),
                          "audio": f"/audio/{video_id}/{k}.mp3"})
        done = {"clips": clips}
        (folder / "clips.json").write_text(json.dumps(done, ensure_ascii=False, indent=1), encoding="utf-8")
        jobs[video_id] = done
    except Exception as exc:
        print(f"[Nora] {video_id}: {exc!r}")
        jobs[video_id] = {"error": "Không tạo được giọng cho video này. Xem cửa sổ máy chủ Nora để biết lý do."}


def create_server():
    from flask import Flask, abort, jsonify, request, send_from_directory

    from config.settings import DATA_DIR

    cache = Path(DATA_DIR) / "extension_cache"
    server = Flask(__name__)
    valid = re.compile(r"[\w-]{11}")

    @server.before_request
    def only_extension():
        # Trang web lạ không gửi được header này nếu máy chủ không mở CORS.
        if request.headers.get("X-Nora") != "1":
            abort(403)

    @server.post("/dub")
    def dub():
        body = request.get_json(silent=True) or {}
        video_id, cues = str(body.get("video_id") or ""), body.get("cues") or []
        duration = float(body.get("duration") or 0)
        if not valid.fullmatch(video_id) or not cues:
            return jsonify({"error": "Thiếu bản chép lời."}), 400
        if duration > MAX_MINUTES * 60:
            return jsonify({"error": f"Bản thử chỉ nhận video tối đa {MAX_MINUTES} phút."}), 400
        saved = cache / video_id / "clips.json"
        with lock:
            state = jobs.get(video_id)
            if saved.is_file():
                state = jobs[video_id] = json.loads(saved.read_text(encoding="utf-8"))
            elif state is None or "error" in state:
                state = jobs[video_id] = {"message": "Đang gửi lời thoại..."}
                threading.Thread(target=make, args=(video_id, cues, duration, saved.parent), daemon=True).start()
        return jsonify(state)

    @server.get("/dub/<video_id>")
    def state(video_id):
        return jsonify(jobs.get(video_id) or {"error": "Máy chủ Nora vừa khởi động lại, hãy bấm lại."})

    @server.get("/audio/<video_id>/<name>")
    def audio(video_id, name):
        if not valid.fullmatch(video_id):
            abort(404)
        return send_from_directory(cache / video_id, name)

    return server


if __name__ == "__main__":
    print("Đang nối Modal...")
    with app.run():
        print("Máy chủ Nora sẵn sàng ở http://127.0.0.1:5055 — để cửa sổ này mở, Ctrl+C để tắt.")
        create_server().run(host="127.0.0.1", port=5055, threaded=True)
