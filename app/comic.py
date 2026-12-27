"""
app/comic.py
Trang "Review truyện": tải ảnh một chương truyện, AI viết lời kể khớp từng ảnh (hoặc người dùng dán lời
của mình), người dùng sửa, rồi Nora đọc và dựng thành video. Phần xử lý nằm ở core/comic.py.

Container web không có Pillow nên chỉ cất file; ảnh được kiểm tra và cắt ở Composer. Ảnh nhỏ cho trình
sửa gộp trong một file thumbs.json, đỡ phải đọc volume vài trăm lần.
"""
from __future__ import annotations

import json
import shutil
import threading
from datetime import timedelta, timezone
from pathlib import Path

from flask import Blueprint, Flask, abort, current_app, jsonify, render_template, request, send_file, url_for
from flask_login import current_user, login_required

from app.extensions import db, limiter
from app.jobs import save_segments, start_script_job
from app.models import ComicProject, ComicStatus, Job, JobKind, JobStatus, utcnow
from app.quota import check_quota, get_usage
from app.storage import commit_volume, locate_file
from config.settings import (
    DATA_DIR,
    DEEPSEEK_API_KEY,
    DEEPSEEK_MODEL,
    JOB_RUNNER,
    MODAL_APP_NAME,
    RATELIMIT_UPLOAD,
    script_max_chars_for,
)
from core import comic
from core.pipeline import DubbingConfig
from core.transcriber import Segment

bp = Blueprint("comic", __name__)

COMIC_DIR = DATA_DIR / "comic"
MAX_FILES = 300
MAX_FILE_BYTES = 15 * 1024 * 1024
MAX_TOTAL_BYTES = 400 * 1024 * 1024
MAX_PROJECTS = 20
MAX_ROWS = 800
MAX_HINT = 3000
#: Giọng đọc theo ngôn ngữ lời kể: (engine:khoá của TTS_VOICES, tên hiện ra). Giọng đầu là mặc định.
VOICES = {
    "vi": [("vieneu:female", "Nora, nữ"), ("vieneu:havy", "Hạ Vy, nữ review truyện"), ("vieneu:quynhanh", "Quỳnh Anh, nữ đọc truyện"),
           ("vieneu:ngochuyen", "Ngọc Huyền, nữ"), ("vieneu:myduyen", "Mỹ Duyên, nữ miền Nam"),
           ("vieneu:kimthanh", "Kim Thanh, nữ miền Nam"), ("vieneu:male", "Thiện Minh, nam kể chuyện"),
           ("vieneu:ductri", "Đức Trí, nam miền Nam"), ("vieneu:mine", "Giọng của bạn")],
    "en": [("chatterbox:narrator", "Narrator, kể chuyện"), ("chatterbox:audioview", "audio view mỹ"),
           ("chatterbox:female", "Giọng nữ Chatterbox"), ("edge-tts:female", "Aria, nữ"), ("edge-tts:male", "Guy, nam"),
           ("chatterbox:mine", "Giọng của bạn")],
    "ja": [("edge-tts:female", "Nanami, nữ"), ("edge-tts:male", "Keita, nam")],
    "zh": [("edge-tts:female", "Xiaoxiao, nữ"), ("edge-tts:male", "Yunxi, nam")],
    "ko": [("edge-tts:female", "SunHi, nữ"), ("edge-tts:male", "InJoon, nam")],
}
#: Bước AI im lặng lâu hơn mức này coi như container đã chết, cho làm lại.
STALE = timedelta(minutes=15)


def _aware(value):
    return value if value.tzinfo else value.replace(tzinfo=timezone.utc)


def _folder(project: ComicProject) -> Path:
    return COMIC_DIR / str(project.id)


def _get(project_id: int) -> ComicProject:
    project = db.session.get(ComicProject, project_id)
    if project is None or project.user_id != current_user.id:
        abort(404)
    return project


def _working(project: ComicProject) -> bool:
    return project.status == ComicStatus.WORKING and _aware(project.updated_at) > utcnow() - STALE


def _error(message: str, code: int = 400):
    return jsonify({"error": message, "code": code}), code


def _body() -> dict:
    body = request.get_json(silent=True)
    return body if isinstance(body, dict) else {}


def _voices() -> dict[str, list[dict]]:
    """Giọng chọn được của từng ngôn ngữ, kèm file nghe thử. "Giọng của bạn" chỉ hiện khi đã có giọng mẫu."""
    from app.main import _voice_preview_urls

    previews = _voice_preview_urls()
    out: dict[str, list[dict]] = {}
    for language, voices in VOICES.items():
        out[language] = []
        for voice, name in voices:
            engine, key = voice.split(":")
            if key == "mine" and not current_user.has_voice_sample_in(language):
                continue
            native = f"{language}_{key}" if engine == "edge-tts" else key
            out[language].append({"id": voice, "name": name, "preview": previews.get(engine, {}).get(native, "")})
    return out


def _state(project: ComicProject) -> dict:
    status, message = project.status, project.message
    if status == ComicStatus.WORKING and not _working(project):
        status, message = ComicStatus.FAILED, "Máy chủ dừng giữa chừng, hãy bấm thử lại."
    job = db.session.get(Job, project.job_id) if project.job_id else None
    return {
        "id": project.id, "title": project.title, "language": project.language, "hint": project.hint, "script": project.script,
        "status": status, "progress": project.progress, "message": message, "rows": project.rows or [],
        "pages": [{"n": p["n"], "skip": p["skip"], "scene": p["scene"]} for p in project.pages or []],
        "job": {"url": url_for("main.job_detail", job_id=job.id), "status": job.status} if job else None,
    }


# ── Trang ────────────────────────────────────────────────────
@bp.get("/review-truyen")
@login_required
def page():
    projects = ComicProject.query.filter_by(user_id=current_user.id).order_by(ComicProject.id.desc()).all()
    return render_template("comic.html", project=None, projects=projects, languages=comic.LANGUAGES,
                           max_files=MAX_FILES, max_chars=comic.MAX_ROW_CHARS)


@bp.get("/review-truyen/<int:project_id>")
@login_required
def editor(project_id: int):
    project = _get(project_id)
    return render_template("comic.html", project=_state(project), projects=[], languages=comic.LANGUAGES, voices=_voices(),
                           speeds=comic.CHARS_PER_SECOND,
                           max_files=MAX_FILES, max_chars=comic.MAX_ROW_CHARS)


# ── API ──────────────────────────────────────────────────────
@bp.post("/api/comic")
@login_required
@limiter.limit(RATELIMIT_UPLOAD)
def create():
    if not DEEPSEEK_API_KEY:
        return _error("Máy chủ chưa bật AI (thiếu DEEPSEEK_API_KEY).", 503)
    mine = ComicProject.query.filter_by(user_id=current_user.id)
    if mine.count() >= MAX_PROJECTS:
        return _error(f"Bạn đang có {MAX_PROJECTS} chương, hãy xoá bớt chương cũ trước khi thêm chương mới.")
    quota = check_quota(current_user)
    if not quota.allowed:
        return _error(quota.reason, 429)
    # Bước AI chưa tạo Job nên không tự tính lượt: chặn riêng bằng cùng con số.
    today = mine.filter(ComicProject.created_at >= utcnow() - timedelta(days=1)).count()
    if not current_user.is_unlimited and today >= get_usage(current_user).jobs_limit:
        return _error("Bạn đã dùng hết lượt làm chương mới trong 24 giờ.", 429)
    # Tự đặt tên theo giờ Việt Nam; tên này cũng là tên file video khi tải về nên không dùng / và :
    title = f"Review truyện {utcnow().astimezone(timezone(timedelta(hours=7))):%d-%m-%Y %Hh%M}"
    project = ComicProject(user_id=current_user.id, title=title, pages=[], rows=[])
    db.session.add(project)
    db.session.commit()
    return jsonify({"id": project.id, "url": url_for("comic.editor", project_id=project.id)}), 201


def _image_suffix(head: bytes) -> str | None:
    if head.startswith(b"\xff\xd8\xff"):
        return ".jpg"
    if head.startswith(b"\x89PNG\r\n\x1a\n"):
        return ".png"
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return ".webp"
    return None


@bp.post("/api/comic/<int:project_id>/images")
@login_required
def upload(project_id: int):
    """Một lượt vài ảnh: ``files`` và ``index`` (số thứ tự từng ảnh, trình duyệt đã xếp theo tên)."""
    project = _get(project_id)
    if project.status != ComicStatus.UPLOADING:
        return _error("Chương này đã nhận đủ ảnh.", 409)
    files, order = request.files.getlist("files"), request.form.getlist("index")
    if not files or len(files) != len(order):
        return _error("Không nhận được ảnh nào.")
    folder = _folder(project) / "up"
    if request.form.get("first") == "1":   # chọn lại ảnh sau lần tải dở: bỏ ảnh của lần trước
        shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True, exist_ok=True)
    total = sum(path.stat().st_size for path in folder.iterdir())
    for file, index in zip(files, order):
        if not index.isdecimal() or int(index) >= MAX_FILES:
            return _error(f"Mỗi chương tối đa {MAX_FILES} ảnh.")
        data = file.read(MAX_FILE_BYTES + 1)
        suffix = _image_suffix(data[:12])
        name = Path(file.filename or "").name[:80]
        if suffix is None:
            return _error(f"{name or 'File này'} không phải ảnh JPG, PNG hoặc WebP.")
        total += len(data)
        if len(data) > MAX_FILE_BYTES or total > MAX_TOTAL_BYTES:
            return _error(f"Ảnh nặng quá: mỗi ảnh tối đa {MAX_FILE_BYTES >> 20} MB, cả chương tối đa {MAX_TOTAL_BYTES >> 20} MB.")
        (folder / f"{int(index):04}{suffix}").write_bytes(data)
    commit_volume()
    return jsonify({"ok": True})


@bp.post("/api/comic/<int:project_id>/write")
@login_required
@limiter.limit(RATELIMIT_UPLOAD)
def write(project_id: int):
    """Bắt đầu (hoặc làm lại) phần AI. Ảnh đã xem rồi thì chỉ viết lại lời kể."""
    project, body = _get(project_id), _body()
    if _working(project):
        return _error("AI đang làm chương này rồi.", 409)
    if not DEEPSEEK_API_KEY:
        return _error("Máy chủ chưa bật AI (thiếu DEEPSEEK_API_KEY).", 503)
    language = body.get("language") or project.language
    if not isinstance(language, str) or language not in comic.LANGUAGES:
        return _error("Ngôn ngữ này chưa hỗ trợ, hãy chọn lại.")
    script = str(body.get("script") or "").strip()
    if len(script) > script_max_chars_for(current_user):
        return _error("Lời kể dài quá giới hạn của tài khoản, hãy chia làm nhiều phần.")
    if script and len(comic.split_story(script, language)) > MAX_ROWS // 2:
        return _error("Lời kể có quá nhiều câu, hãy chia làm nhiều phần.")
    project.language = language
    project.script, project.hint = script, str(body.get("hint") or "").strip()[:MAX_HINT]
    project.status, project.progress, project.message = ComicStatus.WORKING, 1, "Đang khởi động..."
    project.updated_at = utcnow()
    db.session.commit()
    try:
        _start(current_app._get_current_object(), project.id)
    except Exception:
        project.status, project.message = ComicStatus.FAILED, "Không khởi động được AI, hãy bấm thử lại."
        db.session.commit()
        raise
    db.session.refresh(project)
    return jsonify(_state(project)), 202


@bp.get("/api/comic/<int:project_id>")
@login_required
def state(project_id: int):
    return jsonify(_state(_get(project_id)))


@bp.get("/api/comic/<int:project_id>/thumbs")
@login_required
def thumbs(project_id: int):
    path = locate_file(_folder(_get(project_id)) / "thumbs.json")
    if not path.is_file():
        return _error("Chưa có ảnh nhỏ của chương này.", 404)
    return send_file(path, mimetype="application/json", max_age=0)


def _clean_rows(raw, project: ComicProject) -> list[dict]:
    images = {page["n"] for page in project.pages or []}
    if not isinstance(raw, list) or len(raw) > MAX_ROWS:
        raise ValueError(f"Lời kể tối đa {MAX_ROWS} dòng.")
    rows = []
    for number, item in enumerate(raw, 1):
        if not isinstance(item, dict) or type(item.get("image")) is not int or item["image"] not in images:
            raise ValueError(f"Dòng {number} chưa có ảnh.")
        text = " ".join(str(item.get("text") or "").split())
        if len(text) > comic.MAX_ROW_CHARS:
            raise ValueError(f"Dòng {number} dài quá {comic.MAX_ROW_CHARS} ký tự, hãy tách làm hai.")
        rows.append({"text": text, "image": item["image"], "scene": bool(item.get("scene"))})
    return rows


@bp.put("/api/comic/<int:project_id>/rows")
@login_required
def save_rows(project_id: int):
    project = _get(project_id)
    if _working(project) or not project.pages:
        return _error("AI chưa viết xong chương này.", 409)
    try:
        project.rows = _clean_rows(_body().get("rows"), project)
    except ValueError as exc:
        return _error(str(exc))
    db.session.commit()
    return jsonify({"ok": True})


@bp.post("/api/comic/<int:project_id>/render")
@login_required
@limiter.limit(RATELIMIT_UPLOAD)
def render(project_id: int):
    project = _get(project_id)
    if _working(project):
        return _error("AI chưa viết xong chương này.", 409)
    job = db.session.get(Job, project.job_id) if project.job_id else None
    if job is not None and job.status in JobStatus.ACTIVE:
        return _error("Video của chương này đang được dựng.", 409)
    sentences = comic.sentences_of(project.rows or [], project.language)
    if not sentences:
        return _error("Chưa có lời kể nào để đọc.")
    if sum(len(s["text"]) for s in sentences) > script_max_chars_for(current_user):
        return _error("Lời kể dài quá giới hạn của tài khoản, hãy chia làm nhiều phần.")
    quota = check_quota(current_user)
    if not quota.allowed:
        return _error(quota.reason, 429)

    language, choices = project.language, [voice for voice, _ in VOICES[project.language]]
    choice = _body().get("voice") or choices[0]
    if choice not in choices:
        return _error("Giọng này không đọc được ngôn ngữ của lời kể, hãy chọn lại.")
    engine, voice = choice.split(":")
    ref_audio = None
    if voice == "mine":
        if not current_user.has_voice_sample_in(language):
            return _error("Bạn chưa có giọng mẫu cho ngôn ngữ này, hãy thêm ở trang Cài đặt.")
        ref_audio = str(current_user.voice_sample_file(language))

    folder, used = _folder(project) / "pages", {image for s in sentences for image, _ in s["shots"]}
    pictures = {str(p["n"]): {"path": str(folder / f"{p['n']:04}.jpg"), "box": p["box"], "focus": p["focus"]}
                for p in project.pages if p["n"] in used}
    job = Job(
        user_id=current_user.id, kind=JobKind.SCRIPT, status=JobStatus.QUEUED, progress=1,
        message="Đã nhận lời kể, đang khởi tạo tác vụ...", source_filename=project.title,
        tts_engine=engine, tts_voice=voice, source_language=language, target_language=language,
        subtitle_mode="target", segment_count=len(sentences), translate_cost_usd=project.ai_cost_usd or None,
    )
    db.session.add(job)
    db.session.commit()
    app = current_app._get_current_object()
    if not save_segments(app, job.id, [Segment(start=s["scene"], end=s["scene"], text=s["text"], translated=s["text"])
                                       for s in sentences]):
        job.status, job.finished_at = JobStatus.FAILED, utcnow()
        job.error = job.message = "Không lưu được lời kể."
        db.session.commit()
        return _error("Không lưu được lời kể, hãy thử lại.", 500)
    # Chi phí AI đã ghi vào job này, dựng lại lần nữa không cộng thêm.
    project.job_id, project.ai_cost_usd = job.id, 0.0
    db.session.commit()
    job_id = job.id
    start_script_job(app, job_id, DubbingConfig(
        tts_engine=engine, tts_voice=voice, tts_ref_audio=ref_audio, target_language=language, subtitle_mode="target",
        script_images="comic", comic={"shots": [s["shots"] for s in sentences], "pictures": pictures}))
    return jsonify({"job_id": job_id, "url": url_for("main.job_detail", job_id=job_id)}), 202


@bp.delete("/api/comic/<int:project_id>")
@login_required
def delete(project_id: int):
    """Xoá ảnh và lời kể. Video đã dựng nằm ở Lịch sử, không đụng tới."""
    project = _get(project_id)
    job = db.session.get(Job, project.job_id) if project.job_id else None
    if _working(project) or (job is not None and job.status in JobStatus.ACTIVE):
        return _error("Chương này đang được xử lý, chờ xong rồi hãy xoá.", 409)
    folder = _folder(project)
    db.session.delete(project)
    db.session.commit()
    shutil.rmtree(folder, ignore_errors=True)
    commit_volume()
    return jsonify({"ok": True})


# ── Bước AI ──────────────────────────────────────────────────
def _start(flask_app: Flask, project_id: int) -> None:
    if JOB_RUNNER == "modal":
        import modal

        modal.Cls.from_name(MODAL_APP_NAME, "Composer")().run_comic.spawn(project_id)
        return
    threading.Thread(target=run_comic_task, args=(flask_app, project_id), daemon=True,
                     name=f"comic-{project_id}").start()


def run_comic_task(flask_app: Flask, project_id: int) -> None:
    """Xem ảnh (nếu chưa xem) rồi viết hoặc ghép lời kể. Lỗi thì ghi vào .message, không ném ra."""
    from core.translator.llm_common import estimate_llm_cost

    with flask_app.app_context():
        project = db.session.get(ComicProject, project_id)
        if project is None or project.status != ComicStatus.WORKING:
            return

        def progress(percent: int, message: str) -> None:
            project.progress, project.message, project.updated_at = percent, message[:500], utcnow()
            db.session.commit()

        ask = None
        try:
            ask = comic.DeepSeek()
            if not project.pages:
                _read(project, ask, progress)
            if project.script:
                rows = comic.match_story(comic.split_story(project.script, project.language), project.pages, ask, progress,
                                         project.language)
            else:
                rows = comic.write_story(project.pages, ask, project.hint, progress, project.language)
            project.rows = rows[:MAX_ROWS]
            project.status, project.progress, project.message = ComicStatus.READY, 100, "Đã viết xong lời kể."
        except Exception as exc:
            flask_app.logger.exception("Review truyện #%s lỗi", project_id)
            db.session.rollback()
            project = db.session.get(ComicProject, project_id)
            if project is None:
                return
            project.status = ComicStatus.FAILED
            project.message = (f"{exc}."[:500] if type(exc) is RuntimeError
                               else "AI gặp lỗi khi làm chương này, hãy bấm thử lại.")
        if ask is not None:
            project.ai_cost_usd = (project.ai_cost_usd or 0) + (
                estimate_llm_cost(DEEPSEEK_MODEL, ask.prompt_tokens, ask.completion_tokens) or 0)
        db.session.commit()


def _read(project: ComicProject, ask, progress) -> None:
    folder = _folder(project)
    uploads = sorted((folder / "up").glob("*"))
    if not uploads:
        raise RuntimeError("Chương này chưa có ảnh nào")
    progress(2, "Đang chuẩn bị ảnh...")
    notes = comic.read_pages(comic.prepare_pages(uploads, folder / "pages"), ask, progress)
    (folder / "thumbs.json").write_text(json.dumps({n["n"]: n.pop("thumb") for n in notes}), encoding="utf-8")
    shutil.rmtree(folder / "up", ignore_errors=True)
    commit_volume()   # trước khi báo có ảnh, web mới đọc được
    project.pages = notes
    db.session.commit()
