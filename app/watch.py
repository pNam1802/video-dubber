"""
app/watch.py
Máy chủ cho tiện ích trình duyệt "Nora — nghe YouTube bằng tiếng Việt" (thư mục extension/).

Tiện ích gửi bản chép lời của video đang xem; job chạy core/watch_voice.py và ghi từng phần giọng ra
DATA_DIR/watch/<job>/<phần>.json. Video đã làm rồi thì ai mở cũng dùng lại, không tính lượt.

Khoá của một video = mã YouTube + mã băm bản chép lời: người gửi bản chép lời bịa chỉ nhận lại bản của
chính họ, không ghi đè được bản người khác đang nghe.
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import re
import threading
import zipfile
from datetime import timedelta
from pathlib import Path

from flask import Blueprint, Flask, abort, current_app, jsonify, render_template, request, send_file
from flask_login import current_user, login_required

from app.extensions import csrf, db, limiter
from app.models import Job, JobKind, JobStatus, TranscriptSegment, utcnow
from app.quota import check_quota, estimate_cost
from app.storage import commit_volume, locate_file
from config.settings import (
    DATA_DIR,
    DEEPSEEK_API_KEY,
    DEEPSEEK_MODEL,
    JOB_RUNNER,
    MODAL_APP_NAME,
    NORA_VOICE_REF,
    RATELIMIT_UPLOAD,
    WATCH_MAX_MINUTES,
)
from core.watch_voice import make_parts, merge_cues, part_ranges

bp = Blueprint("watch", __name__)

WATCH_DIR = DATA_DIR / "watch"
EXTENSION_DIR = Path(__file__).resolve().parent.parent / "extension"
MAX_CUES = 5000
MAX_CHARS = WATCH_MAX_MINUTES * 60 * 25   # nói rất nhanh cũng chỉ ~20 ký tự/giây
#: Job chạy lâu hơn mức này coi như container đã chết, cho làm lại.
STALE = timedelta(minutes=30)
_KEY = re.compile(r"[\w-]{11}-[0-9a-f]{16}", re.ASCII)


# ── API cho tiện ích ─────────────────────────────────────────
def _require_extension() -> None:
    """Thay cho token CSRF: trang web lạ muốn gửi kèm header riêng phải được CORS cho phép, app không cho ai."""
    if request.headers.get("X-Nora") != "1":
        abort(403, "Yêu cầu này chỉ dành cho tiện ích Nora.")


def _clean_cues(raw) -> list[dict]:
    cues = []
    for item in raw if isinstance(raw, list) else []:
        try:
            start, text = float(item["start"]), " ".join(str(item["text"]).split())[:1000]
        except (KeyError, TypeError, ValueError):
            continue
        if math.isfinite(start) and start >= 0 and text:
            cues.append({"start": start, "text": text})
    return sorted(cues, key=lambda cue: cue["start"])


def _find(key: str) -> Job | None:
    """Bản dùng được của video này: đã xong, hoặc đang làm."""
    jobs = Job.query.filter(Job.kind == JobKind.WATCH, Job.video_name == key)
    done = jobs.filter(Job.status == JobStatus.DONE).order_by(Job.id.desc()).first()
    return done or (jobs.filter(Job.status.in_(JobStatus.ACTIVE), Job.created_at >= utcnow() - STALE)
                    .order_by(Job.id.desc()).first())


def _state(job: Job) -> dict:
    total = job.segment_count or 0
    ready = TranscriptSegment.query.filter_by(job_id=job.id).count()
    return {
        "key": job.video_name,
        "status": job.status,
        "message": job.message,
        "parts": sum(end <= ready for _, end in part_ranges(total)),
    }


@bp.post("/api/watch")
@csrf.exempt
@login_required
@limiter.limit(RATELIMIT_UPLOAD)
def create():
    _require_extension()
    body = request.get_json(silent=True)
    body = body if isinstance(body, dict) else {}
    video_id = str(body.get("video_id") or "")
    cues = _clean_cues(body.get("cues"))
    try:
        duration = float(body.get("duration") or 0)
    except (TypeError, ValueError):
        duration = 0.0
    if not re.fullmatch(r"[\w-]{11}", video_id, re.ASCII) or not cues or not math.isfinite(duration) or duration <= 0:
        return jsonify({"error": "Không đọc được bản chép lời của video này."}), 400
    if duration > WATCH_MAX_MINUTES * 60:
        return jsonify({"error": f"Hiện chỉ nghe được video tối đa {WATCH_MAX_MINUTES} phút."}), 400
    cues = [cue for cue in cues if cue["start"] < duration]
    if len(cues) > MAX_CUES or sum(len(cue["text"]) for cue in cues) > MAX_CHARS:
        return jsonify({"error": "Bản chép lời của video này dài quá."}), 400
    rows = merge_cues(cues, duration)
    if not rows:
        return jsonify({"error": "Video này không có lời nói để dịch."}), 400

    digest = hashlib.sha256(json.dumps(cues, ensure_ascii=False).encode()).hexdigest()[:16]
    key = f"{video_id}-{digest}"
    job = _find(key)
    if job is not None:
        return jsonify(_state(job))

    if not DEEPSEEK_API_KEY:
        return jsonify({"error": "Máy chủ chưa bật dịch (thiếu DEEPSEEK_API_KEY)."}), 503
    quota = check_quota(current_user)
    if not quota.allowed:
        return jsonify({"error": quota.reason, "code": 429, "quota": quota.kind}), 429

    title = " ".join(str(body.get("title") or "").split())[:255]
    job = Job(
        user_id=current_user.id, kind=JobKind.WATCH, status=JobStatus.QUEUED, progress=0,
        message="Đã nhận bản chép lời, đang khởi động...", source_filename=title or f"YouTube {video_id}",
        video_name=key, video_url=f"https://www.youtube.com/watch?v={video_id}",
        translator_engine="deepseek", tts_engine="vieneu", tts_voice="female",
        target_language="vi", segment_count=len(rows), duration_sec=duration,
    )
    db.session.add(job)
    db.session.commit()
    _start(current_app._get_current_object(), job, rows, duration)
    db.session.refresh(job)
    return jsonify(_state(job)), 202


@bp.get("/api/watch/<key>")
@login_required
def state(key: str):
    _require_extension()
    job = _find(key) if _KEY.fullmatch(key) else None
    if job is None:
        # Vừa hỏng: báo cho người đang chờ biết, không để họ chờ mãi.
        return jsonify({"error": "Chưa làm được giọng cho video này, hãy bấm lại sau ít phút."}), 404
    return jsonify(_state(job))


@bp.get("/api/watch/<key>/<int:number>")
@login_required
def part(key: str, number: int):
    _require_extension()
    job = _find(key) if _KEY.fullmatch(key) else None
    if job is None or number >= _state(job)["parts"]:
        return jsonify({"error": "Phần này chưa đọc xong."}), 404
    path = locate_file(WATCH_DIR / str(job.id) / f"{number}.json")
    if not path.is_file():
        return jsonify({"error": "Không tìm thấy file giọng của video này."}), 404
    response = send_file(path, mimetype="application/json", max_age=0)
    response.headers["Cache-Control"] = "no-store"
    return response


# ── Chạy job ─────────────────────────────────────────────────
def _start(flask_app: Flask, job: Job, rows: list, duration: float) -> None:
    if JOB_RUNNER == "modal":
        import modal

        try:
            call = modal.Cls.from_name(MODAL_APP_NAME, "Composer")().run_watch.spawn(job.id, rows, duration)
        except Exception:
            _fail(job)
            raise
        job.modal_call_id = call.object_id
        db.session.commit()
        return
    threading.Thread(target=run_watch_job, args=(flask_app, job.id, rows, duration), daemon=True,
                     name=f"watch-job-{job.id}").start()


def _fail(job: Job, error: str = "") -> None:
    job.status, job.error = JobStatus.FAILED, error or None
    job.message = "Không tạo được giọng cho video này."
    job.finished_at = utcnow()
    db.session.commit()


def _translator():
    from core.translator import get_translator

    return get_translator("deepseek", api_key=DEEPSEEK_API_KEY, model=DEEPSEEK_MODEL,
                          source_language="auto", target_language="vi")


def _speak(texts: list[str]) -> list[bytes]:
    from core import vieneu_client

    return vieneu_client.synthesize(texts, ref_wav=NORA_VOICE_REF.read_bytes())


def _warm_voice() -> None:
    """Đánh thức container giọng (nạp model ~50 giây) trong lúc còn đang dịch."""
    if JOB_RUNNER != "modal":
        return
    try:
        import modal

        modal.Cls.from_name(MODAL_APP_NAME, "VoiceCloner")().synthesize.spawn(
            ["Xin chào."], None, NORA_VOICE_REF.read_bytes())
    except Exception as exc:
        print(f"[Watch] Không đánh thức được container giọng: {exc}")


def run_watch_job(flask_app: Flask, job_id: int, rows: list, duration: float) -> None:
    from core.translator.llm_common import estimate_llm_cost

    with flask_app.app_context():
        job = db.session.get(Job, job_id)
        if job is None or job.status not in JobStatus.ACTIVE:
            return
        job.status, job.started_at = JobStatus.PROCESSING, utcnow()
        db.session.commit()

        def on_message(message: str) -> None:
            job.message = message
            db.session.commit()

        folder = WATCH_DIR / str(job_id)
        ranges = part_ranges(len(rows))
        try:
            _warm_voice()
            translator = _translator()
            folder.mkdir(parents=True, exist_ok=True)
            for number, texts, clips in make_parts(rows, duration, translator, _speak, on_message):
                db.session.refresh(job)
                if job.status != JobStatus.PROCESSING:   # bị huỷ giữa chừng
                    return
                (folder / f"{number}.json").write_text(json.dumps({"clips": clips}, ensure_ascii=False), encoding="utf-8")
                commit_volume()   # trước khi báo phần này sẵn sàng, web mới đọc được
                first, last = ranges[number]
                db.session.add_all(
                    TranscriptSegment(job_id=job_id, idx=first + k, start_sec=row[0], end_sec=row[1],
                                      text_source=row[2], text_target=text)
                    for k, (row, text) in enumerate(zip(rows[first:last], texts)))
                job.progress = min(99, 100 * last // len(rows))
                db.session.commit()
            job.status, job.progress, job.message = JobStatus.DONE, 100, "Đã đọc xong."
            job.translate_prompt_tokens = getattr(translator, "usage_prompt_tokens", 0) or None
            job.translate_completion_tokens = getattr(translator, "usage_completion_tokens", 0) or None
            job.translate_cost_usd = estimate_llm_cost(
                DEEPSEEK_MODEL, job.translate_prompt_tokens or 0, job.translate_completion_tokens or 0)
        except Exception as exc:
            flask_app.logger.exception("Job nghe YouTube %s lỗi", job_id)
            db.session.rollback()
            _fail(job, repr(exc))
        job.finished_at = utcnow()
        started = job.started_at if job.started_at.tzinfo else job.started_at.replace(tzinfo=job.finished_at.tzinfo)
        job.elapsed_sec = (job.finished_at - started).total_seconds()
        job.estimated_cost_usd = estimate_cost(job.elapsed_sec)
        db.session.commit()


# ── Trang cài tiện ích ───────────────────────────────────────
@bp.get("/nghe-youtube")
@login_required
def page():
    return render_template("watch.html", max_minutes=WATCH_MAX_MINUTES)


@bp.get("/nghe-youtube/nora-extension.zip")
@login_required
def download():
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(EXTENSION_DIR.rglob("*")):
            if path.suffix in {".json", ".js", ".css", ".png"}:
                archive.write(path, Path("nora-extension") / path.relative_to(EXTENSION_DIR))
    buffer.seek(0)
    return send_file(buffer, mimetype="application/zip", as_attachment=True, download_name="nora-extension.zip", max_age=0)
