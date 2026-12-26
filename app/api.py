"""
app/api.py
Endpoint JSON cho upload và theo dõi tiến trình.
"""
from __future__ import annotations

import json
import uuid
from pathlib import Path

from flask import Blueprint, current_app, jsonify, request
from flask_login import current_user, login_required
from werkzeug.utils import secure_filename

from app.extensions import db, limiter
from app.jobs import cancel_job, continue_job, save_segments, start_job, start_script_job
from app.models import Job, JobKind, JobStatus, TranscriptSegment, utcnow
from app.quota import check_quota
from app.storage import commit_uploads, commit_volume
from app.voices import VoiceSampleError, accept_voice_upload, voice_sample_url
from config.settings import (
    OUTPUT_DIR,
    RATELIMIT_UPLOAD,
    SCRIPT_LANGUAGES,
    script_max_chars_for,
    CLONE_SAMPLE_LANGUAGE,
    DEEPSEEK_API_KEY,
    DEEPSEEK_MODEL,
    GEMINI_API_KEY,
    GEMINI_MODEL,
    MAX_VIDEO_SPEED,
    TTS_VOICES,
    OPENAI_API_KEY,
    PIXABAY_API_KEY,
    OPENAI_MODEL,
    SCRIPT_MUSIC_DIR,
    SCRIPT_MUSIC_EXTENSIONS,
    SCRIPT_MUSIC_MAX_MB,
    UPLOAD_DIR,
    VOICE_SAMPLE_LANGUAGES,
    tts_engine_supports,
)
from core.pipeline import DubbingConfig
from core.script_images import MODES as SCRIPT_IMAGE_MODES
from core.script_images import RECAP_CHARACTER_STYLES, RECAP_PACINGS, STICKMAN_SOUNDS
from core.script_reader import split_script
from core.shorts import ASPECTS, wants_music
from core.transcriber import Segment
from core.translator import get_translator
from core.video_link import youtube_id
from core.translator.llm_common import TRANSLATION_STYLES
from core.translator.llm_common import estimate_llm_cost

bp = Blueprint("api", __name__, url_prefix="/api")

ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
# MarianMT (fine-tune rieng EN->VI) bi khoa khoi lua chon cua nguoi dung: no
# dich sai trong im lang khi nguon khong phai tieng Anh (van "thanh cong"),
# va khong dich duoc sang Nhat/Trung/Han. Du an gio dung day du Gemini/OpenAI
# nen khong can phuong an mien phi/offline nay nua.
ALLOWED_TRANSLATORS = {"deepseek", "openai", "gemini"}
ALLOWED_WHISPER_MODELS = {"tiny", "base", "small", "medium", "large"}
# "auto" = Whisper tu nhan dang; con lai la khi nguoi dung tu chon vi tu nhan
# dang doan sai (video co nhac nen dai, giong khong ro o dau video...).
ALLOWED_SOURCE_LANGUAGES = {"auto", "en", "vi", "ja", "zh", "ko"}
ALLOWED_TARGET_LANGUAGES = {"vi", "en", "ja", "zh", "ko"}
ALLOWED_DEVICES = {"auto", "cuda", "cpu"}
ALLOWED_TTS_ENGINES = set(TTS_VOICES)
ALLOWED_SUBTITLE_MODES = {"bilingual", "target", "source", "none"}


def _pick(field: str, allowed: set[str], default: str) -> str:
    value = request.form.get(field, default)
    return value if value in allowed else default


@bp.post("/voice-sample")
@login_required
def upload_voice_sample():
    """Tải giọng mẫu ngay trong form tạo job (trang Cài đặt dùng form thường)."""
    try:
        seconds, language = accept_voice_upload(current_user, request)
    except VoiceSampleError as exc:
        return jsonify({"error": str(exc)}), 400
    return jsonify({
        "seconds": round(seconds, 1),
        "language": language,
        "url": voice_sample_url(current_user, language),
    })


@bp.post("/upload")
@login_required
@limiter.limit(RATELIMIT_UPLOAD)
def upload_video():
    video = request.files.get("video")
    video_url = request.form.get("video_url", "").strip()
    link_id = None
    if video and video.filename:
        if Path(video.filename).suffix.lower() not in ALLOWED_VIDEO_EXTENSIONS:
            return jsonify({"error": "Định dạng video không được hỗ trợ."}), 400
    elif video_url:
        link_id = youtube_id(video_url)
        if not link_id:
            return jsonify({"error": "Link không hợp lệ — hãy dán link một video YouTube."}), 400
        if request.form.get("video_rights") != "1":
            return jsonify({"error": "Hãy xác nhận bạn có quyền dùng video này."}), 400
    else:
        return jsonify({"error": "Vui lòng chọn file video hoặc dán link YouTube."}), 400

    translator_engine = _pick("translator_engine", ALLOWED_TRANSLATORS, "deepseek")
    target_language = _pick("target_language", ALLOWED_TARGET_LANGUAGES, "vi")
    translation_style = _pick("translation_style", set(TRANSLATION_STYLES), "natural")

    openai_api_key = request.form.get("openai_api_key", "").strip() or OPENAI_API_KEY
    if translator_engine == "openai" and not openai_api_key:
        return jsonify({"error": "Cần OPENAI API key để dùng OpenAI translator."}), 400

    gemini_api_key = request.form.get("gemini_api_key", "").strip() or GEMINI_API_KEY
    if translator_engine == "gemini" and not gemini_api_key:
        return jsonify({"error": "Cần GEMINI API key để dùng Gemini translator."}), 400

    deepseek_api_key = request.form.get("deepseek_api_key", "").strip() or DEEPSEEK_API_KEY
    if translator_engine == "deepseek" and not deepseek_api_key:
        return jsonify({"error": "Cần DEEPSEEK API key để dùng DeepSeek translator."}), 400

    whisper_model = _pick("whisper_model", ALLOWED_WHISPER_MODELS, "base")
    source_language = _pick("source_language", ALLOWED_SOURCE_LANGUAGES, "auto")
    compute_device = _pick("compute_device", ALLOWED_DEVICES, "auto")
    tts_engine = _pick("tts_engine", ALLOWED_TTS_ENGINES, "edge-tts")
    # Mỗi engine có bộ giọng riêng — giọng không thuộc engine đã chọn (form
    # cũ, client sửa tay) thì rơi về giọng mặc định của engine đó.
    tts_voice = _pick("tts_voice", set(TTS_VOICES[tts_engine]), "female")
    if not tts_engine_supports(tts_engine, target_language):
        return jsonify({"error": "Công cụ đọc này không đọc được ngôn ngữ đích đã chọn — "
                                 "VieNeu chỉ đọc tiếng Việt, Chatterbox chỉ đọc tiếng Anh."}), 400
    if tts_engine == "gemini" and not GEMINI_API_KEY:
        return jsonify({"error": "Cần GEMINI API key trên máy chủ để dùng giọng Gemini."}), 400
    sample_lang = CLONE_SAMPLE_LANGUAGE.get(tts_engine, "vi")
    if tts_voice == "mine" and not current_user.has_voice_sample_in(sample_lang):
        return jsonify({"error": f"Bạn chưa tải giọng mẫu {VOICE_SAMPLE_LANGUAGES[sample_lang]} — "
                                 "vào Cài đặt để thêm giọng của bạn."}), 400
    subtitle_mode = _pick("subtitle_mode", ALLOWED_SUBTITLE_MODES, "bilingual")
    # Checkbox: form không gửi gì nghĩa là đã bỏ chọn. Client cũ không biết
    # trường này thì gửi retime_video vắng mặt -> tắt, giữ cách ghép cũ.
    max_video_speed = MAX_VIDEO_SPEED if request.form.get("retime_video") == "on" else 0.0

    try:
        original_volume = float(request.form.get("original_volume", "0"))
    except ValueError:
        original_volume = 0.0
    original_volume = max(0.0, min(50.0, original_volume)) / 100.0

    # Kiem tra han muc TRUOC khi ghi file: khong de mot nguoi vuot quota
    # van kip do day dia bang cac file rac.
    quota = check_quota(current_user, request.content_length or 0)
    if not quota.allowed:
        return jsonify({"error": quota.reason, "code": 429, "quota": quota.kind}), 429

    if link_id:
        # File chưa có: giai đoạn 1 tải về đúng đường dẫn này (app/jobs.run_job).
        upload_path = UPLOAD_DIR / f"{uuid.uuid4().hex}_{link_id}.mp4"
        source_filename, file_size = f"YouTube {link_id}", 0
    else:
        upload_path = UPLOAD_DIR / f"{uuid.uuid4().hex}_{secure_filename(video.filename)}"
        video.save(upload_path)
        source_filename, file_size = video.filename, upload_path.stat().st_size
        # Container GPU doc file nay qua Volume nen phai commit truoc khi spawn.
        commit_uploads()

    job = Job(
        user_id=current_user.id,
        status=JobStatus.QUEUED,
        progress=1,
        message="Đã nhận video, đang khởi tạo tác vụ...",
        source_filename=source_filename,
        file_size=file_size,
        # Luu lai duong dan that su tren dia/Volume: can dung o buoc duyet
        # transcript (giai doan 2 doc lai tu day, xem app/jobs.py) va o
        # /api/jobs (danh sach) neu can don file cua job bi bo do.
        upload_path=str(upload_path),
        translator_engine=translator_engine,
        translation_style=translation_style,
        tts_engine=tts_engine,
        whisper_model=whisper_model,
        target_language=target_language,
        # Chi dung o giai doan 2 (xem app/jobs.py::run_job_phase2) — phai
        # luu tu day vi /continue khong con DubbingConfig nao cua request
        # nay de doc lai.
        tts_voice=tts_voice,
        max_video_speed=max_video_speed,
        original_volume=original_volume,
        subtitle_mode=subtitle_mode,
    )
    db.session.add(job)
    db.session.commit()

    config = DubbingConfig(
        translator_engine=translator_engine,
        openai_api_key=openai_api_key,
        openai_model=request.form.get("openai_model", OPENAI_MODEL) or OPENAI_MODEL,
        gemini_api_key=gemini_api_key,
        gemini_model=request.form.get("gemini_model", GEMINI_MODEL) or GEMINI_MODEL,
        deepseek_api_key=deepseek_api_key,
        deepseek_model=request.form.get("deepseek_model", DEEPSEEK_MODEL) or DEEPSEEK_MODEL,
        source_url=f"https://www.youtube.com/watch?v={link_id}" if link_id else "",
        whisper_model=whisper_model,
        source_language=source_language,
        target_language=target_language,
        translation_style=translation_style,
        compute_device=compute_device,
        tts_engine=tts_engine,
        tts_voice=tts_voice,
        max_video_speed=max_video_speed,
        original_volume=original_volume,
        subtitle_mode=subtitle_mode,
    )

    start_job(current_app._get_current_object(), job.id, upload_path, config)
    return jsonify({"job_id": job.id}), 202


def _script_title(text: str, limit: int = 60) -> str:
    """Tên job kịch bản: đầu dòng đầu tiên, cắt ở ranh giới từ."""
    first = next((line.strip() for line in text.splitlines() if line.strip()), "")
    if len(first) <= limit:
        return first
    return first[:limit].rsplit(" ", 1)[0].rstrip(",.;:") + "…"


@bp.post("/script")
@login_required
@limiter.limit(RATELIMIT_UPLOAD)
def create_script_job():
    """"Đọc kịch bản": dán văn bản, nhận mp3 + SRT. Đọc nguyên văn, không dịch."""
    text = (request.form.get("script") or "").strip()
    if not text:
        return jsonify({"error": "Hãy dán kịch bản cần đọc."}), 400
    max_chars = script_max_chars_for(current_user)
    if len(text) > max_chars:
        def count(n: int) -> str:
            return f"{n:,}".replace(",", ".")

        return jsonify({"error": f"Kịch bản dài {count(len(text))} ký tự, vượt giới hạn {count(max_chars)} — "
                                 "hãy chia thành nhiều phần."}), 400
    sentences = split_script(text)
    if not sentences:
        return jsonify({"error": "Kịch bản không có câu nào để đọc."}), 400

    language = _pick("target_language", SCRIPT_LANGUAGES, "vi")
    # Giao diện cho chọn Manhwa recap (mặc định) hoặc Video stock; các chế độ
    # khác vẫn nhận nếu gửi tường minh (CLI, client cũ).
    script_images = _pick("script_images", set(SCRIPT_IMAGE_MODES), "recap")
    # Video giải thích (Manim) đang thử nghiệm: chỉ admin. Chặn ở đây vì ai
    # cũng gửi thẳng được giá trị này, giao diện ẩn đi là chưa đủ.
    if script_images == "explainer" and not current_user.is_admin:
        return jsonify({"error": "Kiểu Video giải thích hiện chỉ dành cho quản trị viên.", "code": 403}), 403
    # Bảng phân cảnh đã duyệt ở Xưởng kịch bản (JSON). Chỉ áp cho Video giải thích; hỏng thì
    # báo lỗi ngay thay vì âm thầm để Gemini phân cảnh lại.
    explainer_board = None
    if script_images == "explainer" and request.form.get("storyboard"):
        from core.explainer import board_from_list, board_to_list

        try:
            raw_board = json.loads(request.form["storyboard"])
        except ValueError:
            return jsonify({"error": "Bảng phân cảnh không phải JSON hợp lệ."}), 400
        board = board_from_list(raw_board, len(sentences))
        if not board:
            return jsonify({"error": "Bảng phân cảnh không có cảnh hợp lệ nào."}), 400
        explainer_board = board_to_list(board)
    # Giọng tự thu ở Xưởng kịch bản (chỉ admin): mỗi đoạn của kịch bản phải có bản thu khớp chữ.
    recorded = None
    if request.form.get("recorded_episode"):
        if not current_user.is_admin:
            return jsonify({"error": "Giọng tự thu hiện chỉ dành cho quản trị viên.", "code": 403}), 403
        from app.studio import recorded_paragraphs_for

        try:
            recorded = recorded_paragraphs_for(current_user, int(request.form["recorded_episode"]), language, text)
        except (ValueError, LookupError) as exc:
            return jsonify({"error": str(exc) or "Không tìm thấy tập này."}), 400
    # Video giải thích: chất lượng và nhạc nền của series (Xưởng kịch bản, chỉ admin).
    explainer_quality, background_music = "720p", None
    if script_images == "explainer":
        explainer_quality = _pick("quality", {"720p", "1080p"}, "720p")
        if request.form.get("music_series"):
            from app.studio import music_path_for

            try:
                background_music = music_path_for(current_user, int(request.form["music_series"]))
            except (ValueError, LookupError):
                return jsonify({"error": "Series này chưa có nhạc nền."}), 400
    if script_images == "stock" and not PIXABAY_API_KEY:
        return jsonify({"error": "Kiểu Video stock chưa được bật trên máy chủ (thiếu PIXABAY_API_KEY)."}), 400
    recap_style = _pick("recap_style", set(RECAP_CHARACTER_STYLES), RECAP_CHARACTER_STYLES[0])
    recap_pacing = _pick("recap_pacing", set(RECAP_PACINGS), RECAP_PACINGS[0])
    stickman_sound = _pick("stickman_sound", set(STICKMAN_SOUNDS), STICKMAN_SOUNDS[0])
    # Khung dọc 9:16 cho YouTube Shorts và nhạc nền (core/shorts.py): "auto" bản có sẵn, "mine" bài
    # người dùng tự tải lên. Client cũ không gửi "music" thì giữ như trước: không nhạc.
    video_aspect = _pick("aspect", set(ASPECTS), ASPECTS[0])
    music_choice = _pick("music", {"auto", "mine", "off"}, "off")
    script_music = music_choice in ("auto", "mine")
    own_music = music_choice == "mine" and wants_music(script_images, True)
    if own_music:
        upload = request.files.get("music_file")
        if upload is None or not upload.filename:
            return jsonify({"error": "Hãy chọn file nhạc nền của bạn, hoặc chọn nhạc có sẵn."}), 400
        if request.form.get("music_rights") != "1":
            return jsonify({"error": "Hãy xác nhận bạn có quyền dùng bản nhạc này."}), 400
        if Path(upload.filename).suffix.lower() not in SCRIPT_MUSIC_EXTENSIONS:
            return jsonify({"error": "File nhạc phải là mp3, wav, ogg, m4a, aac, flac hoặc opus."}), 400
    tts_engine = _pick("tts_engine", ALLOWED_TTS_ENGINES, "edge-tts")
    tts_voice = _pick("tts_voice", set(TTS_VOICES[tts_engine]), "female")
    if not tts_engine_supports(tts_engine, language):
        return jsonify({"error": "Công cụ đọc này không đọc được ngôn ngữ đã chọn — "
                                 "VieNeu chỉ đọc tiếng Việt, Chatterbox chỉ đọc tiếng Anh."}), 400
    if tts_engine == "gemini" and not GEMINI_API_KEY:
        return jsonify({"error": "Cần GEMINI API key trên máy chủ để dùng giọng Gemini."}), 400
    ref_audio = None
    if tts_voice == "mine":
        sample_lang = CLONE_SAMPLE_LANGUAGE.get(tts_engine, "vi")
        if not current_user.has_voice_sample_in(sample_lang):
            return jsonify({"error": f"Bạn chưa tải giọng mẫu {VOICE_SAMPLE_LANGUAGES[sample_lang]} — "
                                     "vào Cài đặt để thêm giọng của bạn."}), 400
        ref_audio = str(current_user.voice_sample_file(sample_lang))

    quota = check_quota(current_user)
    if not quota.allowed:
        return jsonify({"error": quota.reason, "code": 429, "quota": quota.kind}), 429

    if own_music:
        # Lưu sau khi đã qua hạn mức để không để lại file rác; job xong thì app/jobs.py xoá.
        try:
            background_music = save_script_music(request.files["music_file"])
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400

    job = Job(
        user_id=current_user.id,
        kind=JobKind.SCRIPT,
        status=JobStatus.QUEUED,
        progress=1,
        message="Đã nhận kịch bản, đang khởi tạo tác vụ...",
        source_filename=_script_title(text) or "Kịch bản",
        tts_engine=tts_engine,
        tts_voice="recorded" if recorded else tts_voice,
        source_language=language,
        target_language=language,
        subtitle_mode="target",
        segment_count=len(sentences),
    )
    db.session.add(job)
    db.session.commit()
    # chưa đọc thì chưa có mốc thời gian — start/end giữ số thứ tự đoạn văn
    # để core/script_reader.assemble() biết chỗ nào nghỉ dài.
    saved = save_segments(current_app._get_current_object(), job.id,
                          [Segment(start=para, end=para, text=sentence, translated=sentence)
                           for para, sentence in sentences])
    if not saved:
        job.status = JobStatus.FAILED
        job.error = job.message = "Không lưu được kịch bản."
        job.finished_at = utcnow()
        db.session.commit()
        return jsonify({"error": "Không lưu được kịch bản, hãy thử lại.", "code": 500}), 500

    config = DubbingConfig(tts_engine=tts_engine, tts_voice=tts_voice, tts_ref_audio=ref_audio,
                           target_language=language, subtitle_mode="target", script_images=script_images,
                           recap_style=recap_style, recap_pacing=recap_pacing, explainer_board=explainer_board,
                           recorded_paragraphs=recorded, explainer_quality=explainer_quality,
                           background_music=background_music, stickman_sound=stickman_sound,
                           video_aspect=video_aspect, script_music=script_music)
    start_script_job(current_app._get_current_object(), job.id, config)
    return jsonify({"job_id": job.id}), 202


def save_script_music(upload) -> str:
    """Lưu file nhạc người dùng tải lên vào volume, kiểm tra đúng là âm thanh đọc được."""
    from core.recorded_voice import duration

    SCRIPT_MUSIC_DIR.mkdir(parents=True, exist_ok=True)
    path = SCRIPT_MUSIC_DIR / f"{uuid.uuid4().hex}{Path(upload.filename).suffix.lower()}"
    upload.save(path)
    try:
        if path.stat().st_size > SCRIPT_MUSIC_MAX_MB * 1024 * 1024:
            raise ValueError(f"File nhạc lớn quá {SCRIPT_MUSIC_MAX_MB} MB.")
        try:
            seconds = duration(path)
        except Exception:
            raise ValueError("Không đọc được file nhạc này — hãy thử file mp3 khác.") from None
        if seconds < 5:
            raise ValueError("File nhạc ngắn quá (dưới 5 giây).")
    except ValueError:
        path.unlink(missing_ok=True)
        raise
    commit_volume()  # container dựng video đọc file này qua volume
    return str(path)


@bp.post("/music/suggest")
@login_required
@limiter.limit("20 per hour")
def suggest_music():
    """Bài đang hot trên TikTok hợp kịch bản, kèm link để người dùng tự mở nghe."""
    from core.music_suggest import MusicSuggestError, suggest

    text = (request.form.get("script") or "").strip()
    if not text:
        return jsonify({"error": "Hãy dán kịch bản trước để gợi ý nhạc hợp nội dung."}), 400
    try:
        return jsonify(suggest(text))
    except MusicSuggestError as exc:
        return jsonify({"error": str(exc)}), 503


@bp.get("/jobs")
@login_required
def list_jobs():
    """Lịch sử job của chính người dùng, có lọc và phân trang."""
    query = Job.query.filter(Job.user_id == current_user.id, Job.kind != JobKind.WATCH)

    status = request.args.get("status", "").strip()
    if status and status != "all":
        query = query.filter(Job.status == status)

    engine = request.args.get("engine", "").strip()
    if engine and engine != "all":
        query = query.filter(
            db.or_(Job.translator_actual == engine, Job.translator_engine == engine)
        )

    keyword = request.args.get("q", "").strip()
    if keyword:
        query = query.filter(Job.source_filename.ilike(f"%{keyword}%"))

    try:
        page = max(1, int(request.args.get("page", 1)))
    except ValueError:
        page = 1
    per_page = 20

    total = query.count()
    jobs = (
        query.order_by(Job.created_at.desc(), Job.id.desc())
        .limit(per_page)
        .offset((page - 1) * per_page)
        .all()
    )

    return jsonify(
        {
            "items": [job.to_list_dict() for job in jobs],
            "page": page,
            "per_page": per_page,
            "total": total,
            "pages": max(1, -(-total // per_page)),
        }
    )


@bp.delete("/jobs/<int:job_id>")
@login_required
def delete_job(job_id: int):
    job = Job.query.filter_by(id=job_id, user_id=current_user.id).first()
    if job is None:
        return jsonify({"error": "Không tìm thấy job.", "code": 404}), 404
    if job.status in JobStatus.OPEN:
        return jsonify({"error": "Job đang chạy, hãy huỷ trước khi xoá.", "code": 409}), 409

    # Xoá luôn file trên đĩa, không chỉ bản ghi — nếu không thì dung lượng
    # vẫn bị tính vào hạn mức mà người dùng không còn thấy video đâu.
    removed = 0
    for name in (job.video_name, job.srt_name):
        if not name:
            continue
        try:
            path = OUTPUT_DIR / name
            if path.exists():
                path.unlink()
                removed += 1
        except OSError:
            current_app.logger.exception("Không xoá được file %s", name)

    # upload_path bình thường đã được job.py dọn khi job kết thúc — còn sót
    # lại chỉ khi job bị INTERRUPTED (server tắt giữa chừng, không ai dọn).
    if job.upload_path:
        try:
            path = Path(job.upload_path)
            if path.exists():
                path.unlink()
                removed += 1
        except OSError:
            current_app.logger.exception("Không xoá được file upload %s", job.upload_path)

    if removed:
        commit_volume()

    db.session.delete(job)
    db.session.commit()
    return jsonify({"deleted": job_id, "files_removed": removed})


@bp.post("/jobs/<int:job_id>/cancel")
@login_required
def cancel(job_id: int):
    job = Job.query.filter_by(id=job_id, user_id=current_user.id).first()
    if job is None:
        return jsonify({"error": "Không tìm thấy job.", "code": 404}), 404
    if job.status not in JobStatus.OPEN:
        return jsonify({"error": "Job đã kết thúc, không huỷ được.", "code": 409}), 409

    stopped = cancel_job(current_app._get_current_object(), job)
    return jsonify({
        "status": job.status,
        # Runner thread khong dung giua chung duoc; Modal thi dung han.
        "stopped": stopped,
        "message": "Đã huỷ job." if stopped else "Đã đánh dấu huỷ, phần đang chạy sẽ dừng ở bước kế tiếp.",
    })


@bp.get("/progress/<int:job_id>")
@login_required
def job_progress(job_id: int):
    job = Job.query.filter_by(id=job_id, user_id=current_user.id).first()
    if job is None:
        return jsonify({"error": "Không tìm thấy job."}), 404

    payload = job.to_progress_dict()
    if job.status == JobStatus.QUEUED:
        # max_containers gioi han so container GPU, nen job den sau xep hang
        # that su. Khong bao thi nguoi dung tuong he thong bi treo.
        payload["queue_position"] = (
            Job.query.filter(Job.status == JobStatus.QUEUED, Job.id < job.id).count()
        )
    return jsonify(payload)


@bp.get("/jobs/<int:job_id>/segments")
@login_required
def job_segments(job_id: int):
    """Transcript song ngữ đã có mốc thời gian của một job.

    Job chạy trước khi có bảng này thì trả danh sách rỗng chứ không phải 404:
    job vẫn tồn tại, chỉ là không còn transcript. Cờ `available` để giao diện
    phân biệt "chưa từng lưu" với "video không có lời nào".
    """
    job = Job.query.filter_by(id=job_id, user_id=current_user.id).first()
    if job is None:
        return jsonify({"error": "Không tìm thấy job."}), 404

    segments = job.segments.all()
    return jsonify({
        "job_id": job.id,
        "count": len(segments),
        "available": bool(segments),
        "segments": [segment.to_dict() for segment in segments],
    })


def _json_body() -> dict:
    return request.get_json(silent=True) or {}


@bp.patch("/jobs/<int:job_id>/segments/<int:seg_id>")
@login_required
def update_segment(job_id: int, seg_id: int):
    """Sửa tay một dòng transcript trước khi tạo giọng đọc.

    Chỉ cho phép khi job đang AWAITING_REVIEW — sau đó dữ liệu đã được đọc
    để chạy TTS, sửa lúc này không còn tác dụng và dễ khiến người dùng
    tưởng nhầm là video sẽ tự cập nhật theo.
    """
    job = Job.query.filter_by(id=job_id, user_id=current_user.id).first()
    if job is None:
        return jsonify({"error": "Không tìm thấy job.", "code": 404}), 404
    if job.status != JobStatus.AWAITING_REVIEW:
        return jsonify({"error": "Job không ở trạng thái chờ duyệt.", "code": 409}), 409

    segment = TranscriptSegment.query.filter_by(id=seg_id, job_id=job_id).first()
    if segment is None:
        return jsonify({"error": "Không tìm thấy dòng transcript.", "code": 404}), 404

    body = _json_body()
    if "source" not in body and "target" not in body:
        return jsonify({"error": "Cần ít nhất một trong hai trường 'source' hoặc 'target'.", "code": 400}), 400

    if "source" in body:
        segment.text_source = str(body["source"] or "").strip()[:2000]
    if "target" in body:
        segment.text_target = str(body["target"] or "").strip()[:2000]
    segment.edited = True
    db.session.commit()
    return jsonify(segment.to_dict())


@bp.post("/jobs/<int:job_id>/segments/<int:seg_id>/retranslate")
@login_required
def retranslate_segment(job_id: int, seg_id: int):
    """Dịch lại một dòng bằng đúng engine/ngôn ngữ đích của job.

    Dùng khi người dùng sửa bản gốc (nghe nhầm ASR) và muốn máy dịch lại
    theo bản mới, thay vì tự tay gõ luôn bản dịch. API key KHÔNG được lưu
    lại sau lúc upload (chỉ giữ trong bộ nhớ lúc chạy pipeline) nên phải
    nhận lại ở đây — rơi về key mặc định của hệ thống nếu client không gửi,
    giống hệt cách /upload xử lý.
    """
    job = Job.query.filter_by(id=job_id, user_id=current_user.id).first()
    if job is None:
        return jsonify({"error": "Không tìm thấy job.", "code": 404}), 404
    if job.status != JobStatus.AWAITING_REVIEW:
        return jsonify({"error": "Job không ở trạng thái chờ duyệt.", "code": 409}), 409

    segment = TranscriptSegment.query.filter_by(id=seg_id, job_id=job_id).first()
    if segment is None:
        return jsonify({"error": "Không tìm thấy dòng transcript.", "code": 404}), 404
    if not segment.text_source.strip():
        return jsonify({"error": "Không có gì để dịch — bản gốc đang rỗng.", "code": 400}), 400

    body = _json_body()
    # translator_engine cua job co the la "marian" (job tao truoc khi MarianMT
    # bi khoa) — khong con dung duoc nua, rơi ve gemini cho chac.
    engine = job.translator_engine if job.translator_engine in ALLOWED_TRANSLATORS else "gemini"
    if engine == "openai":
        api_key = (body.get("openai_api_key") or "").strip() or OPENAI_API_KEY
        model = OPENAI_MODEL
    elif engine == "deepseek":
        api_key = (body.get("deepseek_api_key") or "").strip() or DEEPSEEK_API_KEY
        model = DEEPSEEK_MODEL
    else:
        api_key = (body.get("gemini_api_key") or "").strip() or GEMINI_API_KEY
        model = GEMINI_MODEL
    if not api_key:
        return jsonify({"error": f"Cần {engine.upper()} API key để dịch lại.", "code": 400}), 400

    try:
        translator = get_translator(
            engine, api_key=api_key, model=model,
            source_language=job.source_language or "en",
            target_language=job.target_language,
            style=job.translation_style or "natural",
        )
        # Bảng từ đã đọc hiểu ở giai đoạn 1: dịch lại một câu lẻ vẫn hiểu
        # đúng tiếng lóng/ngữ cảnh cả video, không phải đọc hiểu lại.
        translator.notes = job.translation_notes or ""
        segment.text_target = (translator.translate_text(segment.text_source) or "").strip()
    except Exception as exc:
        current_app.logger.warning("Dịch lại segment %s của job %s thất bại: %s", seg_id, job_id, exc)
        return jsonify({"error": f"Dịch lại thất bại: {exc}", "code": 502}), 502

    segment.edited = True

    # Cộng dồn vào chi phí dịch đã ghi từ giai đoạn 1 — đây là lượt gọi API
    # THÊM, không phải thay thế. added_cost=None (model lạ) thì bỏ qua,
    # KHÔNG được ghi đè job.translate_cost_usd đã biết trước đó thành None.
    added_cost = estimate_llm_cost(model, translator.usage_prompt_tokens, translator.usage_completion_tokens)
    job.translate_prompt_tokens = (job.translate_prompt_tokens or 0) + translator.usage_prompt_tokens
    job.translate_completion_tokens = (job.translate_completion_tokens or 0) + translator.usage_completion_tokens
    if added_cost is not None:
        job.translate_cost_usd = (job.translate_cost_usd or 0.0) + added_cost

    db.session.commit()
    return jsonify(segment.to_dict())


@bp.post("/jobs/<int:job_id>/continue")
@login_required
def continue_after_review(job_id: int):
    """Xác nhận đã duyệt xong transcript — chạy tiếp giai đoạn 2 (TTS + ghép
    video). Không cần API key ở bước này: giai đoạn 2 không gọi translator.
    """
    job = Job.query.filter_by(id=job_id, user_id=current_user.id).first()
    if job is None:
        return jsonify({"error": "Không tìm thấy job.", "code": 404}), 404
    if job.status != JobStatus.AWAITING_REVIEW:
        return jsonify({"error": "Job không ở trạng thái chờ duyệt.", "code": 409}), 409
    if not job.segments.count():
        return jsonify({"error": "Không còn transcript để tạo giọng đọc.", "code": 409}), 409
    # Giọng clone đọc file mẫu ở THỜI ĐIỂM tạo giọng — người dùng đã xoá nó
    # sau khi tạo job thì báo ngay, đừng để giai đoạn 2 lặng lẽ đọc giọng khác.
    ref_audio = None
    sample_lang = CLONE_SAMPLE_LANGUAGE.get(job.tts_engine, "vi")
    if job.tts_voice == "mine":
        if not current_user.has_voice_sample_in(sample_lang):
            return jsonify({
                "error": "Giọng mẫu của bạn đã bị xoá — tải lại ở Cài đặt rồi xác nhận lại.",
                "code": 409,
            }), 409
        ref_audio = str(current_user.voice_sample_file(sample_lang))

    # Chuyển trạng thái NGAY trong request này — tránh bấm "xác nhận" nhiều
    # lần liên tiếp spawn trùng giai đoạn 2 trước khi trạng thái kịp đổi
    # (nhất là với Modal: có độ trễ giữa lúc spawn và lúc run_job_phase2()
    # thực sự bắt đầu chạy để tự đổi thành PROCESSING).
    job.status = JobStatus.QUEUED
    job.progress = 66
    job.message = "Đã xác nhận, đang xếp hàng tạo giọng đọc..."
    db.session.commit()

    config = DubbingConfig(
        translator_engine=job.translator_engine or "gemini",
        tts_engine=job.tts_engine or "edge-tts",
        tts_voice=job.tts_voice or "female",
        tts_ref_audio=ref_audio,
        max_video_speed=job.max_video_speed or 0.0,
        original_volume=job.original_volume if job.original_volume is not None else 0.1,
        subtitle_mode=job.subtitle_mode or "bilingual",
        target_language=job.target_language,
    )
    continue_job(current_app._get_current_object(), job.id, config)
    return jsonify({"job_id": job.id, "status": job.status})
