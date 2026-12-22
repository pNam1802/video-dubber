"""Gợi ý nhạc nền (core/music_suggest.py) và nhạc người dùng tự tải lên ở "Đọc kịch bản"."""
from __future__ import annotations

import io
import json
import math
import shutil
import struct
import wave

import pytest

from core import music_suggest
from core.music_suggest import MusicSuggestError, parse_picks, suggest
from tests.test_script_reader import _post_script

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffprobe") is None, reason="cần ffprobe")


REPORT = 'Trending now: "Slow Piano" by An; "Big Drums" by Binh; "Loud Funk" by Binh.'


def _picks(*pairs):
    return json.dumps({"topic": "Buổi sáng", "mood": "Nhẹ",
                       "tracks": [{"title": t, "artist": a, "reason": "Hợp."} for t, a in pairs]})


class FakeHttp:
    """Trả lần lượt báo cáo có tìm kiếm rồi JSON chọn bài, như Gemini."""

    def __init__(self, picks, searched=True, status=200):
        self.answers, self.searched, self.status, self.bodies = [REPORT, picks], searched, status, []

    def post(self, url, json, **kwargs):
        self.bodies.append(json)
        candidate = {"content": {"parts": [{"text": "nháp", "thought": True},
                                           {"text": self.answers[len(self.bodies) - 1]}]}}
        if self.searched and "tools" in json:
            candidate["groundingMetadata"] = {"webSearchQueries": ["trending tiktok songs"]}
        status = self.status

        class Response:
            def raise_for_status(self):
                if status >= 400:
                    raise RuntimeError(f"HTTP {status}")

            def json(self):
                return {"candidates": [candidate]}

        return Response()


@pytest.fixture
def gemini_key(monkeypatch):
    monkeypatch.setattr("config.settings.GEMINI_API_KEY", "test")


# ── Chọn bài ─────────────────────────────────────────────────
def test_picks_must_come_from_report_one_per_artist():
    raw = _picks(("Slow piano", "An"), ("Bài bịa", "Ai đó"), ("Big Drums", "Binh"), ("Loud Funk", "Binh"), ("!!", "X"))
    result = parse_picks("```json\n" + raw + "\n```", REPORT)
    assert [t["title"] for t in result["tracks"]] == ["Slow piano", "Big Drums"]
    assert result["topic"] == "Buổi sáng"


def test_picks_survive_broken_answers():
    for raw in ("", "không phải json", '{"tracks": "x"}', '{"tracks": [1, {"title": 5}]}', "{hỏng}"):
        assert parse_picks(raw, REPORT)["tracks"] == []


def test_links_are_built_by_app_not_model():
    raw = json.dumps({"tracks": [{"title": "Slow Piano", "artist": "An & Co", "tiktok": "https://evil.example"}]})
    track = parse_picks(raw, REPORT)["tracks"][0]
    assert track["tiktok"] == "https://www.tiktok.com/search/video?q=Slow+Piano+An+%26+Co"
    assert track["youtube"].startswith("https://www.youtube.com/results?search_query=Slow+Piano")


def test_suggest_searches_then_picks(gemini_key):
    http = FakeHttp(_picks(("Slow Piano", "An")))
    assert suggest("Kịch bản buổi sáng", http)["tracks"][0]["artist"] == "An"
    first, second = http.bodies
    assert first["tools"] == [{"google_search": {}}] and "tools" not in second
    picked_from = second["contents"][0]["parts"][0]["text"]
    assert REPORT in picked_from and "nháp" not in picked_from


@pytest.mark.parametrize("http", [
    FakeHttp(_picks(("Slow Piano", "An")), searched=False),  # trả lời theo trí nhớ, không tìm
    FakeHttp(_picks(("Slow Piano", "An")), status=429),
    FakeHttp(_picks(("Bài bịa", "Ai đó"))),
])
def test_suggest_reports_failure(gemini_key, http):
    with pytest.raises(MusicSuggestError):
        suggest("Kịch bản", http)


# ── API ──────────────────────────────────────────────────────
def test_suggest_endpoint(as_user, monkeypatch):
    monkeypatch.setattr(music_suggest, "suggest", lambda text: {"topic": text, "mood": "", "tracks": []})
    res = as_user.post("/api/music/suggest", data={"script": "Xin chào."})
    assert res.status_code == 200 and res.get_json()["topic"] == "Xin chào."
    assert as_user.post("/api/music/suggest", data={}).status_code == 400

    def fail(text):
        raise MusicSuggestError("hỏng")

    monkeypatch.setattr(music_suggest, "suggest", fail)
    assert as_user.post("/api/music/suggest", data={"script": "Xin chào."}).status_code == 503


def _wav(seconds=6.0):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(8000)
        w.writeframes(b"".join(struct.pack("<h", int(8000 * math.sin(i / 10))) for i in range(int(8000 * seconds))))
    buf.seek(0)
    return buf


def test_own_music_needs_file_and_rights(as_user, monkeypatch):
    res, _ = _post_script(as_user, monkeypatch, music="mine")
    assert res.status_code == 400
    res, _ = _post_script(as_user, monkeypatch, music="mine", music_file=(_wav(), "nhac.mp3"))
    assert res.status_code == 400 and "quyền" in res.get_json()["error"]
    res, _ = _post_script(as_user, monkeypatch, music="mine", music_rights="1", music_file=(_wav(), "nhac.exe"))
    assert res.status_code == 400


@needs_ffmpeg
def test_own_music_is_saved_and_dropped_after_job(app, as_user, monkeypatch, tmp_path):
    import app.api as api_mod
    from app import jobs
    from pathlib import Path

    monkeypatch.setattr(api_mod, "SCRIPT_MUSIC_DIR", tmp_path)
    monkeypatch.setattr("config.settings.SCRIPT_MUSIC_DIR", tmp_path)
    res, captured = _post_script(as_user, monkeypatch, music="mine", music_rights="1",
                                 music_file=(_wav(), "nhac.wav"))
    assert res.status_code == 202
    config = captured["config"]
    assert config.script_music and Path(config.background_music).parent == tmp_path
    assert Path(config.background_music).is_file()

    monkeypatch.setattr(jobs, "_run_script_job", lambda *args: None)
    jobs.run_script_job(app, captured["job_id"], config)
    assert not Path(config.background_music).exists()


@needs_ffmpeg
def test_own_music_rejects_non_audio(as_user, monkeypatch, tmp_path):
    import app.api as api_mod

    monkeypatch.setattr(api_mod, "SCRIPT_MUSIC_DIR", tmp_path)
    res, _ = _post_script(as_user, monkeypatch, music="mine", music_rights="1",
                          music_file=(io.BytesIO(b"not audio at all"), "nhac.mp3"))
    assert res.status_code == 400 and not list(tmp_path.iterdir())


def test_own_music_ignored_for_modes_with_their_own(as_user, monkeypatch):
    res, captured = _post_script(as_user, monkeypatch, script_images="stickman", music="mine")
    assert res.status_code == 202 and captured["config"].background_music is None
