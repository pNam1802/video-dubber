"""VieNeu-TTS: giọng mặc định Nora, giọng có sẵn, giọng clone của người dùng."""
from __future__ import annotations

import io
import subprocess

import pytest

from app.extensions import db
from app.models import User, utcnow
from core.transcriber import Segment
from core.tts_engine import TTSEngine
from tests.test_jobs import _awaiting_review_job, _upload_and_capture_config


def _tone(seconds: float) -> bytes:
    """WAV thật (ffmpeg tạo) — bước chuẩn hoá giọng mẫu gọi ffmpeg/ffprobe thật."""
    return subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"sine=frequency=220:duration={seconds}",
         "-f", "wav", "-"],
        check=True, capture_output=True,
    ).stdout


# ── TTSEngine ────────────────────────────────────────────────
def test_vieneu_default_voice_is_nora_clone(tmp_path):
    engine = TTSEngine(engine="vieneu", voice="female", tts_dir=tmp_path)
    voice, ref = engine._vieneu_args()
    assert voice is None and ref  # clone từ core/voices/nora.wav
    assert TTSEngine(engine="vieneu", voice="ngochuyen", tts_dir=tmp_path)._vieneu_args() == ("Ngọc Huyền", None)


def test_vieneu_havy_clones_its_own_sample(monkeypatch, tmp_path):
    from core import tts_engine

    sample = tmp_path / "havy.wav"   # mẫu thật không nằm trong git
    sample.write_bytes(b"RIFFhavy")
    monkeypatch.setitem(tts_engine.BUNDLED_VIENEU_REFS, "@havy", sample)
    assert TTSEngine(engine="vieneu", voice="havy", tts_dir=tmp_path)._vieneu_args() == (None, b"RIFFhavy")


def test_vieneu_mine_reads_user_sample(tmp_path):
    sample = tmp_path / "me.wav"
    sample.write_bytes(b"RIFFme")
    engine = TTSEngine(engine="vieneu", voice="mine", tts_dir=tmp_path, ref_audio=sample)
    assert engine._vieneu_args() == (None, b"RIFFme")


def test_vieneu_reads_whole_video_in_one_call(monkeypatch, tmp_path):
    """GPU chỉ nhanh khi đọc theo lô — phải gửi mọi câu trong MỘT lần gọi."""
    from core import vieneu_client

    calls: list[list[str]] = []

    def fake_synthesize(texts, voice=None, ref_wav=None):
        calls.append(list(texts))
        return [f"mp3:{t}".encode() for t in texts]

    monkeypatch.setattr(vieneu_client, "synthesize", fake_synthesize)
    monkeypatch.setattr(TTSEngine, "_trim_silence", staticmethod(lambda p: None))
    monkeypatch.setattr(TTSEngine, "_duration", staticmethod(lambda p: 3.0))

    engine = TTSEngine(engine="vieneu", voice="ngochuyen", tts_dir=tmp_path, concurrency=4)
    segments = [Segment(i, i + 1, "x", f"Câu số {i} đủ dài.") for i in range(5)]
    results = engine.synthesize_all(segments)
    assert len(calls) == 1 and len(calls[0]) == 5
    assert [p.read_bytes() for _, p in results] == [f"mp3:Câu số {i} đủ dài.".encode() for i in range(5)]


def test_vieneu_failure_falls_back_to_edge(monkeypatch, tmp_path):
    from core import vieneu_client

    def boom(*a, **k):
        raise RuntimeError("GPU hết chỗ")

    edge_calls: list[str] = []
    monkeypatch.setattr(vieneu_client, "synthesize", boom)
    monkeypatch.setattr(TTSEngine, "_synthesize_edge",
                        lambda self, text, out, speed=1.0: (edge_calls.append(self.edge_voice), out.write_bytes(b"e")))
    monkeypatch.setattr(TTSEngine, "_trim_silence", staticmethod(lambda p: None))
    monkeypatch.setattr(TTSEngine, "_duration", staticmethod(lambda p: 3.0))

    engine = TTSEngine(engine="vieneu", voice="female", tts_dir=tmp_path)
    results = engine.synthesize_all([Segment(0, 1, "x", "Một câu đủ dài để đọc.")])
    assert len(results) == 1
    assert edge_calls == ["vi-VN-HoaiMyNeural"]


def test_vieneu_speed_change_uses_atempo(monkeypatch, tmp_path):
    engine = TTSEngine(engine="vieneu", voice="female", tts_dir=tmp_path)
    path = tmp_path / "seg_00000.mp3"
    path.write_bytes(b"audio")
    tempos: list[float] = []
    monkeypatch.setattr(engine, "synthesize_text", lambda *a, **k: (_ for _ in ()).throw(AssertionError("gọi lại")))
    monkeypatch.setattr(TTSEngine, "_atempo", staticmethod(lambda p, speed: tempos.append(speed)))
    monkeypatch.setattr(TTSEngine, "_duration", staticmethod(lambda p: 3.0))
    engine._resynthesize((Segment(0, 3, "Hi.", "Xin chào các bạn."), path), 1.1)
    assert tempos == [1.1]


# ── Giọng mẫu ở trang cài đặt ────────────────────────────────
def _post_sample(client, seconds: float = 5.0, consent: bool = True, name: str = "me.wav"):
    data = {"voice_sample": (io.BytesIO(_tone(seconds)), name)}
    if consent:
        data["voice_consent"] = "on"
    return client.post("/cai-dat/giong", data=data, content_type="multipart/form-data", follow_redirects=True)


def test_voice_sample_requires_consent(app, as_user, user):
    body = _post_sample(as_user, consent=False).get_data(as_text=True)
    assert "xác nhận" in body
    with app.app_context():
        assert db.session.get(User, user).voice_sample_at is None


def test_voice_sample_too_short_rejected(app, as_user, user):
    body = _post_sample(as_user, seconds=1.0).get_data(as_text=True)
    assert "quá ngắn" in body
    with app.app_context():
        assert db.session.get(User, user).voice_sample_at is None


def test_voice_sample_saved_trimmed_and_deletable(app, as_user, user):
    from app.voices import _duration

    assert "Đã lưu giọng mẫu" in _post_sample(as_user, seconds=20.0).get_data(as_text=True)
    with app.app_context():
        u = db.session.get(User, user)
        assert u.has_voice_sample
        path = u.voice_sample_path
    assert path.exists() and _duration(path) <= 15.05

    assert as_user.get("/cai-dat/giong.wav").status_code == 200
    # Nghe thử "Giọng của bạn" bằng chính file mẫu.
    assert '"mine": "/cai-dat/giong.wav?lang=vi' in as_user.get("/").get_data(as_text=True)

    as_user.post("/cai-dat/giong/xoa")
    with app.app_context():
        assert db.session.get(User, user).voice_sample_at is None
    assert not path.exists()
    assert as_user.get("/cai-dat/giong.wav").status_code == 404


def test_voice_sample_rejects_non_audio_extension(app, as_user):
    assert "Định dạng không hỗ trợ" in _post_sample(as_user, name="me.exe").get_data(as_text=True)


def test_mine_voice_offered_with_inline_upload_without_sample(as_user):
    # Luôn chọn được "Giọng của bạn"; chưa có mẫu thì tải ngay trong form.
    html = as_user.get("/").get_data(as_text=True)
    assert '"mine"' in html and 'id="voiceSamplePanel"' in html
    assert '"mine": "/cai-dat/giong.wav' not in html  # chưa có gì để nghe thử
    # Ô tải giọng mẫu không có name: không được lọt vào form tạo job.
    assert 'name="voice_sample"' not in html


# ── Tải giọng mẫu ngay trong form tạo job ────────────────────────
def _post_sample_api(client, seconds: float = 5.0, consent: bool = True):
    data = {"voice_sample": (io.BytesIO(_tone(seconds)), "me.wav")}
    if consent:
        data["voice_consent"] = "on"
    return client.post("/api/voice-sample", data=data, content_type="multipart/form-data")


def test_api_voice_sample_saves_and_returns_preview_url(app, as_user, user):
    response = _post_sample_api(as_user)
    assert response.status_code == 200
    body = response.get_json()
    assert body["seconds"] == pytest.approx(5.0, abs=0.2)
    assert body["url"].startswith("/cai-dat/giong.wav?lang=vi&v=")
    assert body["language"] == "vi"
    with app.app_context():
        assert db.session.get(User, user).has_voice_sample


def test_api_voice_sample_accepts_mic_recording_webm(app, as_user, user, tmp_path):
    """Nút thu mic gửi webm/opus (Chrome) — loại file trình duyệt tự ghi."""
    webm = tmp_path / "ghi-am.webm"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=frequency=220:duration=5",
         "-c:a", "libopus", str(webm)],
        check=True,
    )
    response = as_user.post(
        "/api/voice-sample",
        data={"voice_sample": (io.BytesIO(webm.read_bytes()), "ghi-am.webm"), "voice_consent": "on"},
        content_type="multipart/form-data",
    )
    assert response.status_code == 200, response.get_json()
    assert response.get_json()["seconds"] == pytest.approx(5.0, abs=0.2)


def test_index_has_mic_recorder(as_user):
    html = as_user.get("/").get_data(as_text=True)
    assert 'id="voiceRecordBtn"' in html and "MediaRecorder" in html


def test_api_voice_sample_errors_are_json(app, as_user, user):
    assert _post_sample_api(as_user, consent=False).get_json()["error"].startswith("Bạn cần xác nhận")
    response = _post_sample_api(as_user, seconds=1.0)
    assert response.status_code == 400 and "quá ngắn" in response.get_json()["error"]
    with app.app_context():
        assert db.session.get(User, user).voice_sample_at is None


def test_other_user_cannot_hear_my_sample(app, as_user, as_other, user):
    _post_sample(as_user)
    assert as_other.get("/cai-dat/giong.wav").status_code == 404


# ── Upload / tiếp tục job ────────────────────────────────────
def test_upload_mine_without_sample_refused(app, as_user, monkeypatch):
    response, config = _upload_and_capture_config(as_user, monkeypatch, tts_engine="vieneu", tts_voice="mine")
    assert response.status_code == 400
    assert config is None


def test_upload_vieneu_default_voice(app, as_user, monkeypatch):
    response, config = _upload_and_capture_config(as_user, monkeypatch, tts_engine="vieneu", tts_voice="female")
    assert response.status_code == 202
    assert (config.tts_engine, config.tts_voice) == ("vieneu", "female")


def _set_sample(app, user_id):
    with app.app_context():
        u = db.session.get(User, user_id)
        u.voice_sample_at = utcnow()
        db.session.commit()
        return u.voice_sample_path


def test_continue_passes_user_sample_to_phase2(app, as_user, user, monkeypatch, tmp_path):
    import app.api as api_mod

    captured = {}
    monkeypatch.setattr(api_mod, "continue_job", lambda flask_app, job_id, config: captured.update(config=config))
    path = _set_sample(app, user)
    job_id, _, _ = _awaiting_review_job(app, user, tmp_path, tts_engine="vieneu", tts_voice="mine")
    assert as_user.post(f"/api/jobs/{job_id}/continue").status_code == 200
    assert captured["config"].tts_ref_audio == str(path)


def test_continue_refused_when_sample_deleted(app, as_user, user, tmp_path):
    job_id, _, _ = _awaiting_review_job(app, user, tmp_path, tts_engine="vieneu", tts_voice="mine")
    response = as_user.post(f"/api/jobs/{job_id}/continue")
    assert response.status_code == 409
    assert "Giọng mẫu" in response.get_json()["error"]


@pytest.mark.parametrize("voice", ["female", "ngochuyen", "male"])
def test_continue_preset_voices_need_no_sample(app, as_user, user, monkeypatch, tmp_path, voice):
    import app.api as api_mod

    captured = {}
    monkeypatch.setattr(api_mod, "continue_job", lambda flask_app, job_id, config: captured.update(config=config))
    job_id, _, _ = _awaiting_review_job(app, user, tmp_path, tts_engine="vieneu", tts_voice=voice)
    assert as_user.post(f"/api/jobs/{job_id}/continue").status_code == 200
    assert captured["config"].tts_ref_audio is None


def test_vieneu_never_slows_down_only_speeds_up(monkeypatch, tmp_path):
    """atempo chậm tới ~0,79 lần nghe lê (job #40): VieNeu chỉ được TĂNG tốc."""
    engine = TTSEngine(engine="vieneu", voice="female", tts_dir=tmp_path)
    paths = []
    for i in range(3):
        p = tmp_path / f"seg_{i}.mp3"
        p.write_bytes(b"a")
        paths.append(p)
    # Câu 0, 1 ngắn hơn hẳn khe gốc (edge-tts sẽ bị làm chậm); câu 2 dài quá khe.
    segs = [Segment(0, 5, "x", "Câu một."), Segment(5, 10, "x", "Câu hai."), Segment(10, 12, "x", "Câu ba.")]
    lengths = {paths[0]: 2.0, paths[1]: 2.0, paths[2]: 6.0}
    monkeypatch.setattr(TTSEngine, "_duration", staticmethod(lambda p: lengths.get(p, 6.0 / 1.35)))
    speeds: list[float] = []
    monkeypatch.setattr(engine, "_resynthesize", lambda pair, speed: speeds.append(speed))
    engine.place_on_timeline(list(zip(segs, paths)))
    assert speeds and all(s > 1.0 for s in speeds)


def test_edge_still_slows_down_to_fill_gaps(monkeypatch, tmp_path):
    engine = TTSEngine(engine="edge-tts", voice="female", tts_dir=tmp_path)
    paths = [tmp_path / f"seg_{i}.mp3" for i in range(2)]
    for p in paths:
        p.write_bytes(b"a")
    segs = [Segment(0, 5, "x", "Câu một."), Segment(5, 10, "x", "Câu hai.")]
    monkeypatch.setattr(TTSEngine, "_duration", staticmethod(lambda p: 2.0))
    speeds: list[float] = []
    monkeypatch.setattr(engine, "_resynthesize", lambda pair, speed: speeds.append(speed))
    engine.place_on_timeline(list(zip(segs, paths)))
    assert speeds and min(speeds) < 1.0
