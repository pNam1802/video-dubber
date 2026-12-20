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
from core.music_suggest import MusicLibrary, MusicSuggestError, parse_moods, suggest, to_track
from tests.test_script_reader import _post_script

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffprobe") is None, reason="cần ffprobe")


def _hit(i, license_="by", tags=("calm", "instrumental"), duration=120_000, **extra):
    return {"id": f"t{i}", "title": f"Bài {i}", "creator": "Ai đó", "license": license_, "license_version": "4.0",
            "url": f"https://audio.example/{i}.mp3", "foreign_landing_url": f"https://page.example/{i}",
            "attribution": f'"Bài {i}" by Ai đó is licensed under CC BY 4.0.', "duration": duration,
            "source": "jamendo", "tags": [{"name": t} for t in tags], **extra}


class FakeResponse:
    def __init__(self, body, status=200):
        self.body, self.status_code = body, status

    def json(self):
        return self.body

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


class FakeHttp:
    def __init__(self, results, status=200):
        self.results, self.status, self.calls = results, status, []

    def get(self, url, **kwargs):
        self.calls.append(kwargs["params"])
        return FakeResponse({"results": self.results}, self.status)


# ── Lọc bài ──────────────────────────────────────────────────
def test_track_keeps_only_commercial_safe_instrumentals():
    assert to_track(_hit(1))["license"] == "CC BY 4.0"
    assert to_track(_hit(2, license_="cc0"))["license"] == "CC0"
    for bad in ("by-nd", "by-sa", "by-nc"):
        assert to_track(_hit(3, license_=bad)) is None
    assert to_track(_hit(4, tags=("calm", "vocal"))) is None
    assert to_track(_hit(5, duration=30_000)) is None
    assert to_track(_hit(6, url=None)) is None


def test_parse_moods_keeps_known_keys_only():
    assert parse_moods('{"moods": ["Sad", "epic", "jazz", "sad"]}') == ["sad", "epic"]
    assert parse_moods("Sure! {\"moods\": [\"calm\"]}") == ["calm"]
    assert parse_moods("{}") == []


# ── Openverse + cache ────────────────────────────────────────
def test_library_searches_once_then_uses_cache(tmp_path):
    http = FakeHttp([_hit(1), _hit(2, license_="by-nd"), _hit(3)])
    library = MusicLibrary(tmp_path, http)
    assert [t["id"] for t in library.tracks("calm")] == ["t1", "t3"]
    assert [t["id"] for t in library.tracks("calm")] == ["t1", "t3"]
    assert len(http.calls) == 1 and http.calls[0]["page_size"] <= 20
    assert http.calls[0]["license"] == "by,cc0" and http.calls[0]["q"] == "calm"


def test_library_ranks_tag_matches_first(tmp_path):
    title_only = dict(_hit(1, tags=("techno", "instrumental")), title="Harsh Calm")
    tagged = _hit(2, tags=("calm",))
    assert [t["id"] for t in MusicLibrary(tmp_path, FakeHttp([title_only, tagged])).tracks("calm")] == ["t2", "t1"]


def test_library_drops_duplicate_uploads(tmp_path):
    twin = dict(_hit(2), title="Bài 1")
    assert [t["id"] for t in MusicLibrary(tmp_path, FakeHttp([_hit(1), twin])).tracks("epic")] == ["t1"]


def test_library_falls_back_to_stale_cache_then_errors(tmp_path):
    (tmp_path / "sad.json").write_text(json.dumps([to_track(_hit(9))]), encoding="utf-8")
    import os

    os.utime(tmp_path / "sad.json", (0, 0))  # cache quá hạn
    library = MusicLibrary(tmp_path, FakeHttp([], status=429))
    assert [t["id"] for t in library.tracks("sad")] == ["t9"]
    with pytest.raises(MusicSuggestError):
        library.tracks("epic")


def test_suggest_interleaves_two_moods(tmp_path, monkeypatch):
    monkeypatch.setattr(music_suggest, "pick_moods", lambda text, http: ["calm", "epic"])

    class Library(MusicLibrary):
        def tracks(self, mood):
            return [to_track(_hit(f"{mood}{k}")) for k in range(4)]

    result = suggest("kịch bản", Library(tmp_path, FakeHttp([])))
    assert result["moods"] == ["calm", "epic"]
    assert [t["id"] for t in result["tracks"]][:3] == ["tcalm0", "tepic0", "tcalm1"]
    assert len(result["tracks"]) == music_suggest.SUGGEST_COUNT


def test_pick_moods_falls_back_to_defaults(monkeypatch):
    monkeypatch.setattr(music_suggest, "_ask_gemini", lambda request, http: (_ for _ in ()).throw(RuntimeError("x")))
    monkeypatch.setattr(music_suggest, "_ask_deepseek", lambda request, http: '{"moods": ["nope"]}')
    assert music_suggest.pick_moods("abc", object()) == list(music_suggest.DEFAULT_MOODS)


# ── API ──────────────────────────────────────────────────────
def test_suggest_endpoint(as_user, monkeypatch):
    import core.music_suggest as mod

    monkeypatch.setattr(mod, "suggest", lambda text, library, mood=None: {"moods": [mood or "calm"], "tracks": []})
    res = as_user.post("/api/music/suggest", data={"script": "Xin chào."})
    assert res.status_code == 200 and res.get_json()["moods"] == ["calm"]
    assert any(o["key"] == "epic" for o in res.get_json()["options"])
    assert as_user.post("/api/music/suggest", data={"mood": "epic"}).get_json()["moods"] == ["epic"]
    assert as_user.post("/api/music/suggest", data={"mood": "jazz"}).status_code == 400
    assert as_user.post("/api/music/suggest", data={}).status_code == 400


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
