"""Xưởng kịch bản: các bước LLM (core/studio.py) và API chỉ-admin (app/studio.py)."""
from __future__ import annotations

import pytest

from core import studio as cs

PLAN = {
    "title": "LLM & AI Agent", "description": "Từ token tới agent.", "style_guide": ["Mở bằng câu hỏi", "Một ví dụ xuyên suốt"],
    "glossary": [{"vi": "nhúng", "en": "embedding", "definition": "vector biểu diễn nghĩa"}, {"vi": "", "en": "x"}],
    "episodes": [{"title": "Token là gì", "goal": "Hiểu token", "key_points": ["BPE", "giá theo token"]},
                 {"title": "Embedding", "goal": "Hiểu embedding", "key_points": ["vector"]}, {"title": ""}],
}


def test_plan_series_cleans_llm_output():
    plan = cs.plan_series("LLM", "dev", 5, ask=lambda prompt: PLAN)
    assert [e["title"] for e in plan["episodes"]] == ["Token là gì", "Embedding"]
    assert plan["glossary"] == [{"vi": "nhúng", "en": "embedding", "definition": "vector biểu diễn nghĩa"}]
    assert plan["style_guide"] == "Mở bằng câu hỏi\nMột ví dụ xuyên suốt"


def test_clean_script_strips_markdown_and_blank_lines():
    assert cs.clean_script("# Mở đầu\n\n* Token là gì?  \n- Câu   hai.\n") == "Mở đầu\nToken là gì?\nCâu hai."


def test_merge_glossary_keeps_first_translation():
    old = [{"vi": "nhúng", "en": "Embedding", "definition": ""}]
    new = [{"vi": "véc-tơ nhúng", "en": "embedding", "definition": ""}, {"vi": "chú ý", "en": "attention", "definition": ""}]
    assert [g["vi"] for g in cs.merge_glossary(old, new)] == ["nhúng", "chú ý"]


def test_memory_context_has_glossary_and_earlier_summaries_but_not_current():
    series = {"title": "S", "topic": "t", "audience": "a", "style_guide": "ngắn gọn",
              "glossary": [{"vi": "nhúng", "en": "embedding", "definition": "d"}]}
    episodes = [{"number": 1, "title": "Token", "goal": "g1", "summary": "Đã giải thích token bằng ví dụ bánh mì."},
                {"number": 2, "title": "Embedding", "goal": "g2", "summary": "tóm tắt tập hiện tại"}]
    text = cs.memory_context(series, episodes, current_number=2)
    assert "nhúng = embedding" in text and "bánh mì" in text
    assert "tóm tắt tập hiện tại" not in text and "<- CURRENT" in text


def test_review_falls_back_to_draft_when_reviewer_returns_nothing():
    out = cs.review_script("ctx", {"number": 1, "title": "T"}, "notes", "Bản nháp.", ask=lambda p: {"issues": ["x"]})
    assert out == {"issues": ["x"], "script": "Bản nháp."}


def test_write_and_review_use_relaxed_teaching_voice():
    """Viết và soát kịch bản đều mang giọng giảng chung, không còn công thức hook/recap cứng."""
    prompts = []

    def ask(prompt):
        prompts.append(prompt)
        return {"script": "Câu một."}

    episode = {"number": 1, "title": "T", "goal": "g"}
    cs.write_script("ctx", episode, "notes", ask=ask)
    cs.review_script("ctx", episode, "notes", "Bản nháp.", ask=ask)
    for prompt in prompts:
        assert cs.TEACHING_VOICE in prompt
        assert "Hook the viewer" not in prompt and "missing hook" not in prompt


def test_dedupe_sources():
    assert cs.dedupe_sources([{"title": "A", "url": "u"}, {"title": "A2", "url": "u"}, {"title": "", "url": ""}]) \
        == [{"title": "A", "url": "u"}]


# ── API ──────────────────────────────────────────────────────
@pytest.fixture()
def fake_agent(app, monkeypatch):
    """Chạy các bước đồng bộ, LLM giả."""
    import app.studio as st

    monkeypatch.setattr(st, "start_task", lambda flask_app, kind, target_id: st.run_task(flask_app, kind, target_id))
    monkeypatch.setattr(cs, "_ask_json", lambda prompt: {})
    real_plan = cs.plan_series
    monkeypatch.setattr(cs, "plan_series", lambda topic, audience, count: real_plan(topic, audience, count, ask=lambda p: PLAN))
    monkeypatch.setattr(cs, "research", lambda ctx, ep: ("Ghi chú về token.", [{"title": "Paper", "url": "https://arxiv.org/x"}]))
    monkeypatch.setattr(cs, "write_script", lambda ctx, ep, notes: {
        "outline": ["Mở"], "script": "Token là gì?\nHết.", "quiz": [{"q": "Token?", "a": "Mảnh chữ"}],
        "new_terms": [{"vi": "mã thông báo", "en": "token", "definition": "mảnh chữ"}]})
    monkeypatch.setattr(cs, "review_script", lambda ctx, ep, notes, script: {"issues": ["Sửa câu dài"], "script": script + "\nĐã soát."})
    monkeypatch.setattr(cs, "translate", lambda ctx, script: "What is a token?")
    monkeypatch.setattr(cs, "wrap_up", lambda script: {"summary": "Tập 1 giải thích token.", "new_terms": []})
    return st


def test_studio_is_admin_only(as_user):
    assert as_user.get("/api/studio/series").status_code == 403
    assert as_user.post("/api/studio/series", json={"topic": "x"}).status_code == 403
    assert as_user.get("/quan-tri/xuong-kich-ban").status_code == 403


def test_full_episode_flow_builds_series_memory(as_admin, fake_agent):
    res = as_admin.post("/api/studio/series", json={"topic": "LLM & AI Agent", "episodes": 2})
    assert res.status_code == 202
    series_id = res.get_json()["id"]
    series = as_admin.get(f"/api/studio/series/{series_id}").get_json()
    assert series["title"] == "LLM & AI Agent" and series["task"] is None
    assert [e["title"] for e in series["episodes"]] == ["Token là gì", "Embedding"]
    ep = series["episodes"][0]

    assert as_admin.post(f"/api/studio/episodes/{ep['id']}/write").status_code == 202
    ep = as_admin.get(f"/api/studio/series/{series_id}").get_json()["episodes"][0]
    assert ep["status"] == "drafted" and ep["script_vi"].endswith("Đã soát.")
    assert ep["sources"][0]["url"].startswith("https://") and ep["review"] == ["Sửa câu dài"]

    as_admin.post(f"/api/studio/episodes/{ep['id']}/translate")
    as_admin.post(f"/api/studio/episodes/{ep['id']}/wrap")
    series = as_admin.get(f"/api/studio/series/{series_id}").get_json()
    ep = series["episodes"][0]
    assert ep["status"] == "done" and ep["script_en"] == "What is a token?" and ep["summary"]
    assert {g["en"] for g in series["glossary"]} == {"embedding", "token"}
    assert "/quan-tri/xuong-kich-ban" in as_admin.get(f"/quan-tri/xuong-kich-ban/{series_id}").get_data(as_text=True)


def test_step_error_is_recorded_not_raised(as_admin, fake_agent, monkeypatch):
    series_id = as_admin.post("/api/studio/series", json={"topic": "x", "episodes": 1}).get_json()["id"]
    ep_id = as_admin.get(f"/api/studio/series/{series_id}").get_json()["episodes"][0]["id"]

    def boom(ctx, ep):
        raise RuntimeError("429 RESOURCE_EXHAUSTED")

    monkeypatch.setattr(cs, "research", boom)
    as_admin.post(f"/api/studio/episodes/{ep_id}/write")
    ep = as_admin.get(f"/api/studio/series/{series_id}").get_json()["episodes"][0]
    assert ep["task"] is None and "429" in ep["error"] and ep["status"] == "planned"


def test_cannot_touch_other_admins_series(app, as_admin, fake_agent):
    from app.models import Series, User
    from app.extensions import db
    from tests.conftest import make_user

    with app.app_context():
        other = make_user("admin2", role="admin")
        series = Series(user_id=other.id, topic="riêng", title="riêng")
        db.session.add(series)
        db.session.commit()
        series_id = series.id
        assert User.query.count() >= 2
    assert as_admin.get(f"/api/studio/series/{series_id}").status_code == 404
    assert as_admin.delete(f"/api/studio/series/{series_id}").status_code == 404


def test_patch_episode_saves_script_and_only_own_jobs(as_admin, fake_agent, app):
    from tests.conftest import make_job, make_user

    series_id = as_admin.post("/api/studio/series", json={"topic": "x", "episodes": 1}).get_json()["id"]
    ep_id = as_admin.get(f"/api/studio/series/{series_id}").get_json()["episodes"][0]["id"]
    with app.app_context():
        stranger_job_id = make_job(make_user("stranger").id).id
    res = as_admin.patch(f"/api/studio/episodes/{ep_id}", json={"script_vi": "## Xin chào\n\nCác bạn.",
                                                                 "job_vi_id": stranger_job_id})
    data = res.get_json()
    assert data["script_vi"] == "Xin chào\nCác bạn." and data["job_vi_id"] is None


def test_series_page_ships_voice_previews(as_admin, fake_agent, monkeypatch):
    import app.main as main

    monkeypatch.setattr(main, "_voice_preview_urls", lambda: {"vieneu": {"female": "/static/voices/vieneu/female.mp3"}})
    series_id = as_admin.post("/api/studio/series", json={"topic": "x", "episodes": 1}).get_json()["id"]
    html = as_admin.get(f"/quan-tri/xuong-kich-ban/{series_id}").get_data(as_text=True)
    assert "/static/voices/vieneu/female.mp3" in html and "VOICE_SAMPLES" in html


def _drafted_episode(as_admin):
    series_id = as_admin.post("/api/studio/series", json={"topic": "x", "episodes": 1}).get_json()["id"]
    ep_id = as_admin.get(f"/api/studio/series/{series_id}").get_json()["episodes"][0]["id"]
    as_admin.patch(f"/api/studio/episodes/{ep_id}", json={"script_vi": "Câu một. Câu hai.\nCâu ba."})
    return series_id, ep_id


def test_storyboard_step_preview_and_reset_on_script_change(as_admin, fake_agent, monkeypatch, tmp_path):
    import json as _json

    import app.studio as st
    from core import explainer

    series_id, ep_id = _drafted_episode(as_admin)
    board = {"scenes": [{"start": 1, "layout": "title", "title": "Mở"}, {"start": 3, "layout": "number", "value": 3}]}
    monkeypatch.setattr(explainer, "ask_gemini_json", lambda request: _json.dumps(board))
    assert as_admin.post(f"/api/studio/episodes/{ep_id}/board_vi").status_code == 202
    ep = as_admin.get(f"/api/studio/series/{series_id}").get_json()["episodes"][0]
    assert [s["start"] for s in ep["storyboard_vi"]] == [0, 2] and len(ep["sentences_vi"]) == 3

    # Vẽ thử: render giả, file nằm trong OUTPUT_DIR và chỉ chủ tập xem được.
    monkeypatch.setattr("config.settings.OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(explainer, "render_scene", lambda scene, frames, out, work: out.write_bytes(b"mp4"))
    monkeypatch.setattr("app.storage.commit_volume", lambda: None)
    assert as_admin.post(f"/api/studio/episodes/{ep_id}/preview", json={"lang": "vi", "index": 1}).status_code == 202
    ep = as_admin.get(f"/api/studio/series/{series_id}").get_json()["episodes"][0]
    name = ep["previews"]["vi:1"]
    assert (tmp_path / name).read_bytes() == b"mp4"
    monkeypatch.setattr("app.storage.locate_file", lambda path: path)
    assert as_admin.get(f"/quan-tri/xuong-kich-ban/xem-thu/{name}").status_code == 200
    assert as_admin.get(f"/quan-tri/xuong-kich-ban/xem-thu/studio_{ep_id}_vi_9_deadbeef.mp4").status_code == 404
    assert as_admin.post(f"/api/studio/episodes/{ep_id}/preview", json={"lang": "vi", "index": 7}).status_code == 400

    # Sửa phân cảnh tay rồi đổi kịch bản: bảng cũ không còn khớp câu nên bị xoá.
    res = as_admin.patch(f"/api/studio/episodes/{ep_id}", json={"storyboard_vi": [{"start": 0, "layout": "python"}]})
    assert res.status_code == 400
    res = as_admin.patch(f"/api/studio/episodes/{ep_id}", json={"script_vi": "Khác hẳn."})
    assert res.get_json()["storyboard_vi"] == [] and res.get_json()["previews"] == {}
    assert st.TASK_LABELS["board"]


# ── Đăng YouTube ─────────────────────────────────────────────
TIMINGS = [(0.0, 4.0), (4.5, 12.0), (12.4, 20.0), (20.5, 31.0), (31.4, 45.0)]


def test_chapter_marks_follow_youtube_rules():
    chapters = [{"title": "Embedding", "sentence": 4}, {"title": "Mở đầu", "sentence": 1},
                {"title": "Token", "sentence": 2}, {"title": "Quá sát", "sentence": 3},
                {"title": "", "sentence": 0}, {"title": "Ngoài", "sentence": 99}]
    marks = cs.chapter_marks(chapters, TIMINGS)
    # Chapter đầu luôn ở 0:00; "Quá sát" cách "Token" 8,1 giây (< 10) nên bị bỏ; dòng rỗng/ngoài phạm vi bị bỏ.
    assert [(m["time"], m["title"]) for m in marks] == [(0.0, "Mở đầu"), (12.4, "Token"), (31.4, "Embedding")]
    assert cs.chapter_marks([{"title": "Một", "sentence": 0}], TIMINGS) == []  # < 3 chapter thì YouTube không nhận


def test_translate_lines_keeps_line_count():
    answers = iter([{"lines": ["one"]}, {"lines": ["one", "two"]}])
    assert cs.translate_lines("ctx", ["một", "hai"], "en", ask=lambda p: next(answers)) == ["one", "two"]
    with pytest.raises(RuntimeError):
        cs.translate_lines("ctx", ["một", "hai"], "en", ask=lambda p: {"lines": ["x"]})


def test_translate_lines_in_chunks():
    lines = [f"câu {i}" for i in range(cs.SUBTITLE_CHUNK * 2 + 5)]
    calls = []

    def ask(prompt):
        n = int(prompt.rsplit("exactly ", 1)[1].split()[0])
        calls.append(n)
        return {"lines": [f"line {len(calls)}.{i}" for i in range(n)]}

    out = cs.translate_lines("ctx", lines, "en", ask=ask)
    assert len(out) == len(lines) and calls == [cs.SUBTITLE_CHUNK, cs.SUBTITLE_CHUNK, 5]


def test_srt_and_clock_format():
    assert cs.srt_text(["Xin chào"], [(61.5, 63.25)]) == "1\n00:01:01,500 --> 00:01:03,250\nXin chào\n"
    assert cs.clock(75) == "1:15" and cs.clock(3725) == "1:02:05"


def test_publish_step_makes_both_subtitles_and_package(app, as_admin, fake_agent, monkeypatch, tmp_path):
    from app.extensions import db
    from app.models import Episode, Job, JobStatus, TranscriptSegment, User

    monkeypatch.setattr("config.settings.OUTPUT_DIR", tmp_path)
    monkeypatch.setattr("app.storage.commit_volume", lambda: None)
    monkeypatch.setattr("app.storage.locate_file", lambda path: path)
    monkeypatch.setattr(cs, "translate_lines", lambda ctx, lines, target: [f"EN {line}" for line in lines])
    monkeypatch.setattr(cs, "youtube_package", lambda ctx, ep, lang, lines, timings, series="": {
        "title": "Token là gì?", "description": "Mô tả\n\n0:00 Mở đầu", "tags": ["llm"],
        "chapters": [{"time": 0.0, "title": "Mở đầu"}]})
    series_id, ep_id = _drafted_episode(as_admin)
    assert as_admin.post(f"/api/studio/episodes/{ep_id}/publish_vi").status_code == 202
    ep = as_admin.get(f"/api/studio/series/{series_id}").get_json()["episodes"][0]
    assert "chưa làm xong" in ep["error"]

    with app.app_context():
        admin = User.query.filter_by(role="admin").first()
        job = Job(user_id=admin.id, status=JobStatus.DONE, video_name="abc_script.mp4", message="xong")
        db.session.add(job)
        db.session.flush()
        for i, (text, (a, b)) in enumerate(zip(["Câu một.", "Câu hai."], TIMINGS)):
            db.session.add(TranscriptSegment(job_id=job.id, idx=i, start_sec=i, end_sec=i, play_start_sec=a,
                                             play_end_sec=b, text_source=text, text_target=text))
        db.session.get(Episode, ep_id).job_vi_id = job.id
        db.session.commit()
    as_admin.post(f"/api/studio/episodes/{ep_id}/publish_vi")
    ep = as_admin.get(f"/api/studio/series/{series_id}").get_json()["episodes"][0]
    pack = ep["publish"]["vi"]
    assert ep["error"] is None and pack["title"] == "Token là gì?" and ep["job_vi_status"] == "done"
    assert (tmp_path / pack["srt"]["en"]).read_text(encoding="utf-8").splitlines()[2] == "EN Câu một."
    assert "00:00:04,500 --> 00:00:12,000" in (tmp_path / pack["srt"]["vi"]).read_text(encoding="utf-8")
    res = as_admin.get(f"/quan-tri/xuong-kich-ban/phu-de/{ep_id}/{pack['srt']['en']}")
    assert res.status_code == 200 and b"EN C" in res.data
    assert as_admin.get(f"/quan-tri/xuong-kich-ban/phu-de/{ep_id}/khac.srt").status_code == 404


def test_youtube_package_appends_computed_chapters():
    answer = {"title": "Token là gì? " + "x" * 200, "description": "Bạn sẽ học token.", "tags": ["llm", "token"],
              "chapters": [{"title": "Mở đầu", "sentence": 0}, {"title": "Token", "sentence": 2},
                           {"title": "Kết", "sentence": 4}]}
    pack = cs.youtube_package("ctx", {"number": 1, "title": "Token"}, "vi", ["a"] * 5, TIMINGS, ask=lambda p: answer)
    assert len(pack["title"]) == 100 and pack["tags"] == ["llm", "token"]
    assert pack["description"].endswith("0:00 Mở đầu\n0:12 Token\n0:31 Kết")


@pytest.mark.skipif(__import__("shutil").which("ffmpeg") is None, reason="cần ffmpeg")
def test_music_upload_and_video_options(app, as_admin, as_user, fake_agent, monkeypatch, tmp_path):
    import io
    import subprocess

    import app.api as api

    monkeypatch.setattr("config.settings.DATA_DIR", tmp_path)
    monkeypatch.setattr("app.storage.commit_volume", lambda: None)
    series_id = as_admin.post("/api/studio/series", json={"topic": "x", "episodes": 1}).get_json()["id"]
    song = tmp_path / "song.mp3"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "sine=frequency=330:duration=2", str(song)],
                   check=True)

    def upload(client=as_admin, data=song.read_bytes()):
        return client.post(f"/api/studio/series/{series_id}/music", data={"file": (io.BytesIO(data), "nhac.mp3")},
                           content_type="multipart/form-data")

    assert upload(data=b"khong phai nhac").status_code == 400
    assert upload(as_user).status_code == 403
    assert upload().status_code == 200
    assert as_admin.get(f"/api/studio/series/{series_id}").get_json()["has_music"] is True
    assert as_admin.get(f"/quan-tri/xuong-kich-ban/nhac/{series_id}.m4a").status_code == 200

    captured: dict = {}
    monkeypatch.setattr(api, "start_script_job", lambda flask_app, job_id, config: captured.update(config=config))
    form = {"script": "Một. Hai.", "target_language": "vi", "tts_engine": "edge-tts", "tts_voice": "female",
            "script_images": "explainer", "quality": "1080p", "music_series": str(series_id)}
    assert as_admin.post("/api/script", data=form).status_code == 202
    assert captured["config"].explainer_quality == "1080p"
    assert captured["config"].background_music.endswith(f"{series_id}.m4a")

    assert as_admin.delete(f"/api/studio/series/{series_id}/music").get_json() == {"has_music": False}
    assert as_admin.post("/api/script", data=form).status_code == 400


def test_youtube_step_uploads_private_video_and_both_captions(app, as_admin, fake_agent, monkeypatch, tmp_path):
    from app.extensions import db
    from app.models import Episode, Job, JobStatus, User
    from core import youtube as yt

    monkeypatch.setattr("config.settings.OUTPUT_DIR", tmp_path)
    monkeypatch.setattr("app.storage.locate_file", lambda path: path)
    (tmp_path / "abc_script.mp4").write_bytes(b"mp4")
    (tmp_path / "abc.vi.srt").write_bytes(b"1\nvi")
    (tmp_path / "abc.en.srt").write_bytes(b"1\nen")
    calls = {}
    monkeypatch.setattr(yt, "access_token", lambda rt, cid, sec: "at-" + rt)
    monkeypatch.setattr(yt, "upload_video", lambda token, path, body: calls.update(video=(token, path.name, body)) or "VID1")

    def caption(token, vid, lang, name, srt):
        if lang == "en":
            raise yt.YouTubeError("hết quota")
        calls.setdefault("captions", []).append((vid, lang, srt))

    monkeypatch.setattr(yt, "upload_caption", caption)
    series_id, ep_id = _drafted_episode(as_admin)
    url = f"/api/studio/episodes/{ep_id}/youtube"
    assert as_admin.post(url, json={"lang": "vi"}).status_code == 400  # chưa soạn gói

    with app.app_context():
        admin = User.query.filter_by(role="admin").first()
        job = Job(user_id=admin.id, status=JobStatus.DONE, video_name="abc_script.mp4", message="xong")
        db.session.add(job)
        db.session.flush()
        db.session.get(Episode, ep_id).publish = {"vi": {"title": "Token", "description": "Mô tả", "tags": ["llm"],
                                                         "job_id": job.id, "srt": {"vi": "abc.vi.srt", "en": "abc.en.srt"}}}
        db.session.commit()
    assert as_admin.post(url, json={"lang": "vi"}).get_json()["error"] == "Chưa kết nối kênh YouTube."
    with app.app_context():
        User.query.filter_by(role="admin").first().youtube_token = yt.seal("rt", app.config["SECRET_KEY"])
        db.session.commit()
    assert as_admin.post(url, json={"lang": "vi", "publish_at": "2020-01-01T00:00:00Z"}).status_code == 400
    assert as_admin.post(url, json={"lang": "vi", "publish_at": "2099-01-01T19:00"}).status_code == 400  # thiếu múi giờ

    assert as_admin.post(url, json={"lang": "vi", "publish_at": "2099-01-02T02:00:00+07:00"}).status_code == 202
    ep = as_admin.get(f"/api/studio/series/{series_id}").get_json()["episodes"][0]
    tube = ep["publish"]["vi"]["youtube"]
    assert ep["error"] is None and tube["id"] == "VID1" and tube["url"] == "https://youtu.be/VID1"
    assert tube["publish_at"] == "2099-01-01T19:00:00Z" and tube["captions"] == ["vi"]
    assert "hết quota" in tube["caption_errors"][0]
    token, name, body = calls["video"]
    assert token == "at-rt" and name == "abc_script.mp4"
    assert body["status"] == {"privacyStatus": "private", "selfDeclaredMadeForKids": False, "embeddable": True,
                              "publishAt": "2099-01-01T19:00:00Z"}
    assert calls["captions"] == [("VID1", "vi", "1\nvi".encode())]
    assert as_admin.post(url, json={"lang": "vi"}).status_code == 409  # không đăng trùng


def test_series_playlist_is_saved_and_used_after_upload(app, as_admin, fake_agent, monkeypatch, tmp_path):
    from app.extensions import db
    from app.models import Episode, Job, JobStatus, User
    from core import youtube as yt

    series_id, ep_id = _drafted_episode(as_admin)
    patch = lambda value: as_admin.patch(f"/api/studio/series/{series_id}", json={"youtube_playlist": value})
    assert patch("không hợp lệ!").status_code == 400
    assert patch("PLabcdefghij_-12").status_code == 200
    assert as_admin.get(f"/api/studio/series/{series_id}").get_json()["youtube_playlist"] == "PLabcdefghij_-12"

    monkeypatch.setattr("config.settings.OUTPUT_DIR", tmp_path)
    monkeypatch.setattr("app.storage.locate_file", lambda path: path)
    (tmp_path / "v.mp4").write_bytes(b"mp4")
    monkeypatch.setattr(yt, "access_token", lambda *a: "at")
    monkeypatch.setattr(yt, "upload_video", lambda *a: "VID9")
    added = []
    monkeypatch.setattr(yt, "add_to_playlist", lambda token, playlist, vid: added.append((playlist, vid)))
    with app.app_context():
        admin = User.query.filter_by(role="admin").first()
        admin.youtube_token = yt.seal("rt", app.config["SECRET_KEY"])
        job = Job(user_id=admin.id, status=JobStatus.DONE, video_name="v.mp4", message="xong")
        db.session.add(job)
        db.session.flush()
        db.session.get(Episode, ep_id).publish = {"vi": {"title": "T", "job_id": job.id, "srt": {}}}
        db.session.commit()
    as_admin.post(f"/api/studio/episodes/{ep_id}/youtube", json={"lang": "vi"})
    tube = as_admin.get(f"/api/studio/series/{series_id}").get_json()["episodes"][0]["publish"]["vi"]["youtube"]
    assert added == [("PLabcdefghij_-12", "VID9")] and tube["playlist"] == "PLabcdefghij_-12"


def test_upload_sets_episode_thumbnail_when_board_uses_custom_scenes(app, as_admin, fake_agent, monkeypatch, tmp_path):
    from app.extensions import db
    from app.models import Episode, Job, JobStatus, User
    from core import explainer as ex
    from core import youtube as yt

    monkeypatch.setattr("config.settings.OUTPUT_DIR", tmp_path)
    monkeypatch.setattr("app.storage.locate_file", lambda path: path)
    (tmp_path / "v.mp4").write_bytes(b"mp4")
    monkeypatch.setattr(yt, "access_token", lambda *a: "at")
    monkeypatch.setattr(yt, "upload_video", lambda *a: "VID7")
    rendered, uploaded = [], []
    monkeypatch.setattr(ex, "render_thumbnail", lambda module, lang, out, work: rendered.append((module, lang))
                        or out.write_bytes(b"png"))
    monkeypatch.setattr(yt, "set_thumbnail", lambda token, vid, png: uploaded.append((vid, png)))
    series_id, ep_id = _drafted_episode(as_admin)
    with app.app_context():
        admin = User.query.filter_by(role="admin").first()
        admin.youtube_token = yt.seal("rt", app.config["SECRET_KEY"])
        job = Job(user_id=admin.id, status=JobStatus.DONE, video_name="v.mp4", message="xong")
        db.session.add(job)
        db.session.flush()
        ep = db.session.get(Episode, ep_id)
        ep.publish = {"vi": {"title": "T", "job_id": job.id, "srt": {}}}
        ep.storyboard_vi = [{"start": 0, "layout": "custom", "module": "s1e01", "scene": "takeaway"}]
        db.session.commit()
    as_admin.post(f"/api/studio/episodes/{ep_id}/youtube", json={"lang": "vi"})
    tube = as_admin.get(f"/api/studio/series/{series_id}").get_json()["episodes"][0]["publish"]["vi"]["youtube"]
    assert rendered == [("s1e01", "vi")] and uploaded == [("VID7", b"png")] and tube["thumbnail"] is True


def test_series_title_and_description_can_be_edited(as_admin, fake_agent):
    series_id = as_admin.post("/api/studio/series", json={"topic": "x", "episodes": 1}).get_json()["id"]
    res = as_admin.patch(f"/api/studio/series/{series_id}",
                         json={"title": "  Học AI cùng   GS. Lý  ", "description": "Kể lại bài giảng."})
    assert res.status_code == 200
    assert res.get_json()["title"] == "Học AI cùng GS. Lý"
    assert res.get_json()["description"] == "Kể lại bài giảng."
    assert as_admin.patch(f"/api/studio/series/{series_id}", json={"title": "   "}).status_code == 400
    assert as_admin.get(f"/api/studio/series/{series_id}").get_json()["title"] == "Học AI cùng GS. Lý"


def test_retitle_youtube_pack(app, as_admin, fake_agent):
    from app.models import Episode, db
    series_id, ep_id = _drafted_episode(as_admin)
    url = f"/api/studio/episodes/{ep_id}/youtube_title"
    assert as_admin.post(url, json={"lang": "vi"}).status_code == 400  # chưa có gói YouTube
    with app.app_context():
        ep = db.session.get(Episode, ep_id)
        ep.title, ep.publish = "Token là gì?", {"vi": {"title": "Cũ"}}
        db.session.commit()
    assert as_admin.post(url, json={"lang": "vi"}).status_code == 400  # chưa biết tên loạt
    res = as_admin.post(url, json={"lang": "vi", "series": "Ôn thi"})
    assert res.status_code == 200 and res.get_json()["publish"]["vi"]["title"] == "Ôn thi · Tập 1: Token là gì?"
    res = as_admin.post(url, json={"lang": "vi", "subject": "Mở đầu"})  # tên loạt lấy từ tiêu đề đã có
    assert res.get_json()["publish"]["vi"]["title"] == "Ôn thi · Tập 1: Mở đầu"
