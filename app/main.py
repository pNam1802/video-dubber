"""
app/main.py
Trang chính, phục vụ file kết quả và healthcheck.
"""
from __future__ import annotations

import shutil
import zlib
from datetime import timezone
from functools import lru_cache
from pathlib import Path

from flask import Blueprint, abort, current_app, flash, jsonify, redirect, render_template, request, send_from_directory, url_for
from flask_login import current_user, login_required
from sqlalchemy import text

from app.extensions import db
from app.legal import PRIVACY, TERMS, UPDATED
from app.models import Job, JobKind, JobStatus
from app.permissions import require_admin_page
from app.quota import get_usage
from app.storage import locate_file
from app.voices import (
    VoiceSampleError,
    accept_voice_upload,
    delete_voice_sample,
    sample_language,
    voice_sample_url,
)
from config.settings import (
    FFMPEG_BIN,
    LINK_MAX_MINUTES,
    MAX_UPLOAD_MB,
    script_max_chars_for,
    FFPROBE_BIN,
    DEEPSEEK_API_KEY,
    DEEPSEEK_MODEL,
    GEMINI_API_KEY,
    GEMINI_MODEL,
    CLONE_SAMPLE_LANGUAGE,
    TTS_ENGINE_LANGUAGES,
    VOICE_SAMPLE_LANGUAGES,
    TTS_VOICES,
    OPENAI_API_KEY,
    OPENAI_MODEL,
    OUTPUT_DIR,
    PIXABAY_API_KEY,
    VOICE_SAMPLE_MAX_MB,
    VOICE_SAMPLE_MAX_SEC,
    VOICE_SAMPLE_MIN_SEC,
)
from core.voice_previews import PREVIEW_DIR, preview_name, preview_voices

bp = Blueprint("main", __name__)


def _utc_iso(value) -> str | None:
    """SQLite trả datetime không múi giờ (dù lưu UTC); thiếu múi giờ thì
    trình duyệt hiểu nhầm là giờ địa phương."""
    if value is None:
        return None
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.isoformat()


def _recent_outputs(limit: int = 8) -> list[dict[str, str | None]]:
    jobs = (
        Job.query.filter_by(user_id=current_user.id, status=JobStatus.DONE)
        .filter(Job.kind != JobKind.WATCH)
        .order_by(Job.created_at.desc())
        .limit(limit)
        .all()
    )
    return [
        {
            "id": job.id,
            "display_name": job.display_name,
            "video_url": job.video_url,
            "download_video_name": job.download_video_name,
            "is_script": job.is_script,
            "is_audio_only": job.is_audio_only,
            # ISO có múi giờ (UTC) — trình duyệt tự đổi sang giờ của người xem.
            "created_at": _utc_iso(job.created_at),
            "target_language": job.target_language,
        }
        for job in jobs
    ]


def _tts_voice_keys() -> dict[str, list[str]]:
    """Giọng chọn được theo từng engine. "Giọng của bạn" luôn có: chưa có
    giọng mẫu thì chọn nó sẽ mở ô tải giọng mẫu ngay trong form."""
    return {engine: list(voices) for engine, voices in TTS_VOICES.items()}


@lru_cache(maxsize=256)
def _file_version(path: Path, size: int) -> str:
    """Mã phiên bản theo NỘI DUNG file. Không dùng mtime: trên Modal file
    mount vào có mtime 1970, đổi file cũng không đổi. Khoá theo cả size để
    đọc lại khi file thay (file nghe thử chỉ vài chục KB)."""
    return format(zlib.crc32(path.read_bytes()), "08x")


def _voice_preview_urls() -> dict[str, dict[str, str]]:
    """File nghe thử của từng giọng (core/voice_previews.py) — giọng nào chưa
    có file thì không hiện nút. "Giọng của bạn" phát lại chính file mẫu.

    Kèm ?v=: file tĩnh được cache 1 năm (SEND_FILE_MAX_AGE_DEFAULT), thiếu nó
    thì tạo lại file nghe thử xong người dùng vẫn nghe bản cũ."""
    urls: dict[str, dict[str, str]] = {}
    for engine, key in preview_voices():
        name = preview_name(engine, key)
        path = PREVIEW_DIR / name
        if path.is_file():
            version = _file_version(path, path.stat().st_size)
            urls.setdefault(engine, {})[key] = url_for("static", filename=f"voices/{name}", v=version)
    # Giọng edge-tts bản xứ: khoá "<ngôn ngữ>_<giọng>" (core/voice_previews.NATIVE_TEXTS).
    for path in PREVIEW_DIR.glob("edge-tts/??_*.mp3"):
        version = _file_version(path, path.stat().st_size)
        urls.setdefault("edge-tts", {})[path.stem] = url_for("static", filename=f"voices/edge-tts/{path.name}", v=version)
    for engine, language in CLONE_SAMPLE_LANGUAGE.items():
        if current_user.has_voice_sample_in(language):
            urls.setdefault(engine, {})["mine"] = voice_sample_url(current_user, language)
    return urls


# Video mẫu cho landing page — cũng là video nhúng trong README.
DEMO_DIR = Path(__file__).resolve().parent.parent / "demo" / "voices"


@bp.get("/")
def index():
    # Khách chưa đăng nhập thấy trang giới thiệu thay vì bị đẩy thẳng sang
    # form đăng nhập; đã đăng nhập thì vào thẳng công cụ như trước.
    if not current_user.is_authenticated:
        return render_template("landing.html")
    return _render_tool("video")


@bp.get("/doc-kich-ban")
@login_required
def script_reader():
    """Đọc kịch bản dán vào thành mp3 + SRT — cùng form với trang lồng tiếng
    (dùng chung phần chọn giọng), chỉ hiện các ô của chế độ này."""
    return _render_tool("script")


def _render_tool(mode: str):
    return render_template(
        "index.html",
        mode=mode,
        outputs=_recent_outputs(),
        openai_key_exists=bool(OPENAI_API_KEY),
        default_openai_model=OPENAI_MODEL,
        deepseek_key_exists=bool(DEEPSEEK_API_KEY),
        default_deepseek_model=DEEPSEEK_MODEL,
        gemini_key_exists=bool(GEMINI_API_KEY),
        tts_voice_keys=_tts_voice_keys(),
        tts_engine_languages={engine: sorted(langs) for engine, langs in TTS_ENGINE_LANGUAGES.items()},
        clone_sample_language=CLONE_SAMPLE_LANGUAGE,
        voice_samples={lang: current_user.has_voice_sample_in(lang) for lang in VOICE_SAMPLE_LANGUAGES},
        voice_preview_urls=_voice_preview_urls(),
        voice_min_sec=VOICE_SAMPLE_MIN_SEC,
        voice_max_sec=VOICE_SAMPLE_MAX_SEC,
        voice_max_mb=VOICE_SAMPLE_MAX_MB,
        default_gemini_model=GEMINI_MODEL,
        usage=get_usage(current_user).as_dict(),
        max_upload_mb=MAX_UPLOAD_MB,
        link_max_minutes=LINK_MAX_MINUTES,
        script_max_chars=script_max_chars_for(current_user),
        stock_enabled=bool(PIXABAY_API_KEY),
    )


@bp.get("/gioi-thieu")
def landing():
    return render_template("landing.html")


@bp.get("/demo/<path:filename>")
def demo_media(filename: str):
    # Công khai, chỉ đọc trong demo/voices; send_from_directory chặn "../".
    # Cache một ngày: video demo hầu như không đổi.
    return send_from_directory(DEMO_DIR, filename, max_age=86400)


@bp.get("/lich-su")
@login_required
def history():
    return render_template("history.html")


@bp.route("/cai-dat", methods=["GET", "POST"])
@login_required
def account_settings():
    """Email nhận thông báo job — tài khoản đăng ký thường không có email
    cho tới khi tự thêm vào đây (khác Google, đã có sẵn email đã xác thực
    lúc đăng nhập, xem app/oauth.py)."""
    if request.method == "POST":
        if current_user.uses_google:
            # Email lay tu Google, khong cho sua tay o day — chi doi duoc
            # co nhan thong bao hay khong.
            current_user.notify_email = "notify_email" in request.form
        else:
            email = request.form.get("email", "").strip()
            if email and "@" not in email:
                flash("Email không hợp lệ.", "danger")
                return _render_settings()
            current_user.email = email or None
            current_user.notify_email = "notify_email" in request.form
        db.session.commit()
        flash("Đã lưu cài đặt.", "success")
        return redirect(url_for("main.account_settings"))
    return _render_settings()


def _render_settings():
    return render_template(
        "account_settings.html",
        voice_languages=VOICE_SAMPLE_LANGUAGES,
        voice_sample_url=voice_sample_url,
        voice_min_sec=VOICE_SAMPLE_MIN_SEC,
        voice_max_sec=VOICE_SAMPLE_MAX_SEC,
        voice_max_mb=VOICE_SAMPLE_MAX_MB,
    )


@bp.post("/cai-dat/giong")
@login_required
def upload_voice_sample():
    """Tải giọng mẫu để clone (xem app/voices.accept_voice_upload)."""
    try:
        seconds, language = accept_voice_upload(current_user, request)
    except VoiceSampleError as exc:
        flash(str(exc), "danger")
        return redirect(url_for("main.account_settings"))
    flash(f"Đã lưu giọng mẫu {VOICE_SAMPLE_LANGUAGES[language]} ({seconds:.1f} giây). "
          "Chọn \"Giọng của bạn\" khi tạo bản lồng tiếng.", "success")
    return redirect(url_for("main.account_settings"))


@bp.get("/cai-dat/giong.wav")
@login_required
def voice_sample_audio():
    language = sample_language(request.args.get("lang"))
    if not current_user.has_voice_sample_in(language):
        abort(404)
    path = locate_file(current_user.voice_sample_file(language))
    if not path.exists():
        abort(404)
    return send_from_directory(path.parent, path.name, max_age=0)


@bp.post("/cai-dat/giong/xoa")
@login_required
def remove_voice_sample():
    language = sample_language(request.form.get("language"))
    delete_voice_sample(current_user, language)
    flash(f"Đã xoá giọng mẫu {VOICE_SAMPLE_LANGUAGES[language]}.", "success")
    return redirect(url_for("main.account_settings"))


@bp.get("/quan-tri/thong-ke")
@require_admin_page
def admin_stats():
    return render_template("admin_stats.html")


@bp.get("/quan-tri/nguoi-dung")
@require_admin_page
def admin_users():
    return render_template("admin_users.html")


@bp.get("/quan-tri/he-thong")
@require_admin_page
def admin_system():
    return render_template("admin_system.html")


@bp.get("/job/<int:job_id>")
@login_required
def job_detail(job_id: int):
    """Trang riêng cho một job: chia sẻ được link, tải lại trang không mất tiến trình."""
    job = Job.query.filter_by(id=job_id, user_id=current_user.id).first()
    if job is None or job.kind == JobKind.WATCH:
        abort(404)
    return render_template("job.html", job=job)


@bp.get("/media/output/<path:filename>")
@login_required
def serve_output(filename: str):
    owned = Job.query.filter(
        Job.user_id == current_user.id,
        (Job.video_name == filename) | (Job.srt_name == filename),
    ).first()
    if owned is None:
        return jsonify({"error": "Bạn không có quyền truy cập hoặc file không tồn tại."}), 403

    # Tren Modal, file do container GPU ghi co the chua hien ra tren mount
    # volume cua container web; locate_file reload hoac tai thang ve dia tam.
    path = locate_file(OUTPUT_DIR / filename)
    return send_from_directory(path.parent, path.name, as_attachment=False)


@bp.get("/privacy")
def privacy():
    """Công khai: Google yêu cầu URL này mới cho publish ứng dụng OAuth."""
    return render_template("legal.html", page_title="Chính sách bảo mật",
                           sections=PRIVACY, updated=UPDATED)


@bp.get("/terms")
def terms():
    return render_template("legal.html", page_title="Điều khoản sử dụng",
                           sections=TERMS, updated=UPDATED)


@bp.get("/healthz")
def healthz():
    """Kiểm tra các phụ thuộc bắt buộc trước khi nhận traffic."""
    checks: dict[str, bool] = {}
    try:
        db.session.execute(text("SELECT 1"))
        checks["database"] = True
    except Exception:
        current_app.logger.exception("Healthcheck: database unreachable")
        checks["database"] = False
    checks["ffmpeg"] = shutil.which(FFMPEG_BIN) is not None
    checks["ffprobe"] = shutil.which(FFPROBE_BIN) is not None

    healthy = all(checks.values())
    return jsonify({"status": "ok" if healthy else "degraded", "checks": checks}), (200 if healthy else 503)
