"""Review truyện: cắt ảnh, gộp câu, xếp ảnh theo thời gian, dựng hình và API app/comic.py."""
from __future__ import annotations

import io
import json
import re
import subprocess

import pytest
from PIL import Image, ImageDraw

from app import comic as web
from app.models import ComicProject, ComicStatus, Job, JobStatus, TranscriptSegment
from core import comic
from core.pipeline import DubbingPipeline


def _panel(width=400, height=900, color=(90, 40, 40), panels=1):
    """Ảnh trắng có ``panels`` khung tranh xếp dọc."""
    image = Image.new("RGB", (width, height), "white")
    step = height // panels
    for k in range(panels):
        ImageDraw.Draw(image).rectangle((0, k * step + 100, width, (k + 1) * step - 100), fill=color)
    return image


def _file(name="1.jpg", **kwargs):
    buffer = io.BytesIO()
    _panel(**kwargs).save(buffer, "JPEG")
    return io.BytesIO(buffer.getvalue()), name


class FakeAsk:
    """Thay DeepSeek: trả ghi chú cho đúng số ảnh được gửi, rồi lời kể hoặc cách ghép."""
    prompt_tokens = completion_tokens = 1000

    def __call__(self, content, vision):
        prompt = content[0]["text"]
        if vision:
            first, last = map(int, re.search(r"đánh số (\d+) đến (\d+)", prompt).groups())
            return json.dumps({"images": [{"n": n, "skip": n == 1, "scene": f"cảnh {n}", "dialogue": "", "focus": 50}
                                          for n in range(first, last + 1)]})
        if "LỜI KỂ (câu" in prompt:
            return json.dumps({"lines": [{"s": 1, "images": [3]}]})
        return json.dumps({"names": "", "summary": "", "scenes": [
            [{"t": "Quản lý Kim bước vào quán ăn đông nghịt người, rồi gọi ngay hai bát mì rẻ nhất", "i": [2, 3]}],
            [{"t": "Hẹn gặp lại \"các bạn\".", "i": [99]}]]})


# ── core/comic.py ────────────────────────────────────────────
def test_art_box_and_strip():
    assert comic.art_box(_panel()) == (104, 797)
    assert comic.strip_cuts(_panel(height=3000)) == [(0, 3000)]
    pieces = comic.strip_cuts(_panel(width=300, height=6000, panels=10))
    assert len(pieces) == 10 and pieces[0][0] == 0 and pieces[-1][1] == 6000
    assert all(a[1] == b[0] for a, b in zip(pieces, pieces[1:]))
    # Dải dài không có khoảng trắng nào vẫn phải cắt nhỏ.
    assert len(comic.strip_cuts(Image.new("RGB", (300, 6000), "black"))) > 5


def test_prepare_pages_skips_broken_files(tmp_path):
    (tmp_path / "0.jpg").write_bytes(b"\xff\xd8\xff hong")
    _panel(width=2400).save(tmp_path / "1.png")
    pages = comic.prepare_pages([tmp_path / "0.jpg", tmp_path / "1.png"], tmp_path / "pages")
    assert [p.name for p in pages] == ["0001.jpg"] and Image.open(pages[0]).width == comic.PAGE_WIDTH
    with pytest.raises(RuntimeError):
        comic.prepare_pages([tmp_path / "0.jpg"], tmp_path / "none")


def test_sentences_join_until_full_stop():
    rows = [{"text": "Quản lý Kim cười,", "image": 1, "scene": True}, {"text": "rồi bỏ đi.", "image": 2, "scene": False},
            {"text": "Hết chuyện chưa", "image": 3, "scene": False}, {"text": "Chưa.", "image": 4, "scene": True},
            {"text": "", "image": 5, "scene": False}]
    out = comic.sentences_of(rows)
    assert [(s["text"], s["scene"]) for s in out] == [
        ("Quản lý Kim cười, rồi bỏ đi.", 0), ("Hết chuyện chưa", 0), ("Chưa.", 1)]
    assert out[0]["shots"][0] == [1, 0.0] and out[0]["shots"][1][0] == 2 and 0.5 < out[0]["shots"][1][1] < 0.7


def test_timeline_covers_everything_and_never_flashes():
    sentences = [{"text": "Một câu ngắn.", "shots": [[1, 0], [2, 0.5], [3, 0.6]]}, {"text": "Câu sau.", "shots": [[3, 0], [4, 0.9]]}]
    shots, subtitles = comic.timeline(sentences, [(0, 4), (4.35, 8)], 8.6)
    assert shots[0][1] == 0 and shots[-1][2] == round(8.6 * comic.FPS)
    assert all(a[2] == b[1] for a, b in zip(shots, shots[1:]))
    assert all(last - first >= 0.7 * comic.FPS for _, first, last in shots)
    assert [s[2] for s in subtitles] == ["Một câu ngắn.", "Câu sau."]


def test_match_story_keeps_words_and_fills_missing_images():
    notes = [{"n": n, "skip": False, "scene": "x", "dialogue": ""} for n in (3, 4, 5, 6)]
    rows = comic.match_story([("Câu một.", True), ("Câu hai.", False)], notes, FakeAsk())
    assert [(r["text"], r["image"], r["scene"]) for r in rows] == [("Câu một.", 3, True), ("Câu hai.", 5, False)]


def test_long_sentence_borrows_next_unused_image():
    long = "Quản lý Kim nhắc cô trợ lý rằng chi phí công ty không phải tiền tiêu vặt, rồi gọi hai bát mì rẻ nhất."
    chosen = {1: [9], 2: [8], 3: [2], 4: [4], 5: [6]}
    comic._borrow_images([(long, False)] * 4 + [("Ngắn.", False)], chosen, [{"n": n} for n in (2, 3, 4, 6, 7, 8, 9)])
    assert chosen == {1: [9], 2: [8], 3: [2, 3], 4: [4], 5: [6]}


def test_bad_answers_are_retried():
    answers = iter(["không phải json", "{}", '{"images": [1]}'])
    assert comic._ask_json(lambda c, v: next(answers), [], True, lambda d: "images" in d) == {"images": [1]}


# ── app/comic.py ─────────────────────────────────────────────
@pytest.fixture()
def ready(monkeypatch, tmp_path):
    monkeypatch.setattr(web, "COMIC_DIR", tmp_path / "comic")
    monkeypatch.setattr(web, "DEEPSEEK_API_KEY", "key")
    monkeypatch.setattr(comic, "DeepSeek", FakeAsk)
    monkeypatch.setattr(web, "_start", web.run_comic_task)


def _new(client, count=3, **write):
    project_id = client.post("/api/comic", json={"title": "Chương 1"}).get_json()["id"]
    res = client.post(f"/api/comic/{project_id}/images", data={
        "first": "1", "files": [_file(f"{k}.jpg") for k in range(count)], "index": [str(k) for k in range(count)]})
    assert res.status_code == 200, res.get_json()
    return project_id, client.post(f"/api/comic/{project_id}/write", json=write)


def test_ai_writes_story(ready, as_user):
    project_id, res = _new(as_user)
    data = res.get_json()
    assert res.status_code == 202 and data["status"] == "ready", data["message"]
    assert [r["image"] for r in data["rows"]] == [2, 3, 3] and data["rows"][2] == {
        "text": "Hẹn gặp lại các bạn.", "image": 3, "scene": True}
    assert [p["skip"] for p in data["pages"]] == [True, False, False]
    assert set(as_user.get(f"/api/comic/{project_id}/thumbs").get_json()) == {"1", "2", "3"}
    assert not (web.COMIC_DIR / str(project_id) / "up").exists()
    assert b"Ch\xc6\xb0\xc6\xa1ng 1" in as_user.get("/review-truyen").data
    assert as_user.get(f"/review-truyen/{project_id}").status_code == 200


def test_own_script_is_kept(ready, as_user):
    _, res = _new(as_user, script="Lời của tôi.\nĐoạn hai.")
    assert [(r["text"], r["scene"]) for r in res.get_json()["rows"]] == [("Lời của tôi.", True), ("Đoạn hai.", True)]


def test_failure_can_be_retried(ready, as_user, monkeypatch):
    def broken(*args):
        raise RuntimeError("AI không viết được lời kể")

    with monkeypatch.context() as patch:
        patch.setattr(comic, "write_story", broken)
        project_id, res = _new(as_user)
    assert res.get_json()["status"] == "failed" and "không viết được" in res.get_json()["message"]
    assert res.get_json()["pages"]   # ảnh đã xem thì lần sau không phải xem lại
    monkeypatch.setattr(comic, "read_pages", broken)
    assert as_user.post(f"/api/comic/{project_id}/write", json={}).get_json()["status"] == "ready"


def test_bad_uploads_and_rows(ready, as_user):
    project_id = as_user.post("/api/comic", json={"title": "x"}).get_json()["id"]
    url = f"/api/comic/{project_id}"
    assert as_user.post(url + "/images", data={"files": [(io.BytesIO(b"<svg>"), "a.jpg")], "index": ["0"]}).status_code == 400
    assert as_user.post(url + "/images", data={"files": [_file()], "index": ["../1"]}).status_code == 400
    assert as_user.put(url + "/rows", json={"rows": []}).status_code == 409
    assert as_user.post("/api/comic", json={"title": " "}).status_code == 400
    project_id, _ = _new(as_user)
    url = f"/api/comic/{project_id}"
    for row in ({"text": "a", "image": 99}, {"text": "a" * 251, "image": 2}, {"text": "a", "image": True}, "a"):
        assert as_user.put(url + "/rows", json={"rows": [row]}).status_code == 400
    assert as_user.put(url + "/rows", json={"rows": [{"text": " Sửa  rồi. ", "image": 2}]}).status_code == 200
    assert as_user.get(url).get_json()["rows"] == [{"text": "Sửa rồi.", "image": 2, "scene": False}]


def test_other_users_cannot_see_it(ready, as_user, as_other, client):
    project_id, _ = _new(as_user)
    for method, path in (("get", ""), ("get", "/thumbs"), ("post", "/render"), ("delete", ""), ("post", "/write"),
                         ("post", "/images"), ("put", "/rows")):
        assert getattr(as_other, method)(f"/api/comic/{project_id}{path}").status_code == 404
    assert as_other.get(f"/review-truyen/{project_id}").status_code == 404
    assert client.get(f"/api/comic/{project_id}").status_code in (401, 302)


def test_render_and_delete(ready, as_user, db, monkeypatch, tmp_path):
    started = []
    monkeypatch.setattr(web, "start_script_job", lambda app, job_id, config: started.append(config))
    project_id, _ = _new(as_user)
    for voice in ("vieneu:mine", "edge-tts:female", "havy", ["x"]):   # chưa có mẫu, sai ngôn ngữ, không có
        assert as_user.post(f"/api/comic/{project_id}/render", json={"voice": voice}).status_code == 400
    res = as_user.post(f"/api/comic/{project_id}/render", json={"voice": "vieneu:havy"})
    job = db.session.get(Job, res.get_json()["job_id"])
    assert res.status_code == 202 and job.segment_count == 2 and job.translate_cost_usd > 0
    assert as_user.post(f"/api/comic/{project_id}/render").status_code == 409   # đang dựng
    assert as_user.delete(f"/api/comic/{project_id}").status_code == 409

    # Dựng thật bằng giọng giả để chắc cấu hình gửi đi dùng được.
    config = started[0]
    assert config.tts_voice == job.tts_voice == "havy"
    config.output_dir = tmp_path

    def fake_tts(self, segments):
        out = []
        for k, segment in enumerate(segments):
            path = tmp_path / f"{k}.mp3"
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "sine=duration=2", str(path)], check=True)
            out.append((segment, path))
        return out

    monkeypatch.setattr("core.pipeline.TTSEngine.synthesize_all", fake_tts)
    from core.transcriber import Segment

    rows = TranscriptSegment.query.filter_by(job_id=job.id).order_by(TranscriptSegment.idx).all()
    result = DubbingPipeline(config).synthesize_script(
        [Segment(start=r.start_sec, end=r.end_sec, text=r.text_source, translated=r.text_target) for r in rows])
    assert result.success, result.error
    probe = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,width:format=duration", "-of", "json",
                            str(result.output_video)], capture_output=True, text=True, check=True)
    info = json.loads(probe.stdout)
    assert {s["codec_type"] for s in info["streams"]} == {"video", "audio"} and 5 < float(info["format"]["duration"]) < 6.5

    job.status = JobStatus.DONE
    db.session.commit()
    assert as_user.delete(f"/api/comic/{project_id}").status_code == 200
    assert db.session.get(ComicProject, project_id) is None and not (web.COMIC_DIR / str(project_id)).exists()


def test_background_is_the_part_being_told(tmp_path):
    """Trang dài: nền hai bên là chính đoạn tranh đang kể, đủ sáng để nhận ra, không phải khúc giữa trang."""
    page = Image.new("RGB", (600, 3000), (0, 0, 200))
    page.paste((200, 0, 0), (0, 2000, 600, 3000))
    page.save(tmp_path / "1.png")
    for focus, channel in ((0.2, 2), (0.9, 0)):
        pixel = comic.frame({"path": str(tmp_path / "1.png"), "box": [0, 3000], "focus": focus}, 0).getpixel((100, 540))
        assert pixel[channel] > 100 and pixel[2 - channel] < 20


def test_every_voice_exists_and_can_be_previewed(ready, as_user, app):
    from config.settings import TTS_VOICES, tts_engine_supports
    from core.tts_engine import TTSEngine

    assert set(web.VOICES) == set(comic.LANGUAGES) == set(comic.CHARS_PER_SECOND)
    for language, voices in web.VOICES.items():
        for voice, _ in voices:
            engine, key = voice.split(":")
            assert key in TTS_VOICES[engine] and tts_engine_supports(engine, language), voice
            if engine == "edge-tts":
                assert TTSEngine(engine=engine, voice=key, language=language).voice_name.startswith(language)
    project_id, _ = _new(as_user)
    html = as_user.get(f"/review-truyen/{project_id}").get_data(as_text=True)
    shown = json.loads(re.search(r"const VOICES = (\{.*?\}), SPEEDS", html).group(1))
    assert all(v["preview"] for voices in shown.values() for v in voices)
    assert not any(v["id"].endswith(":mine") for voices in shown.values() for v in voices)


def test_story_in_another_language(ready, as_user, db, monkeypatch):
    prompts, started = [], []

    class Japanese(FakeAsk):
        def __call__(self, content, vision):
            if vision:
                return super().__call__(content, vision)
            prompts.append(content[0]["text"])
            return json.dumps({"scenes": [[{"t": "「金部長」は混雑した店に入り、一番安いラーメンを二つ頼んだのであった", "i": [2, 3]}]]})

    monkeypatch.setattr(comic, "DeepSeek", Japanese)
    monkeypatch.setattr(web, "start_script_job", lambda app, job_id, config: started.append(config))
    project_id, res = _new(as_user, language="ja")
    assert "entirely in Japanese" in prompts[0]
    assert [r["text"] for r in res.get_json()["rows"]] == ["金部長は混雑した店に入り、", "一番安いラーメンを二つ頼んだのであった。"]
    assert as_user.post(f"/api/comic/{project_id}/render", json={"voice": "vieneu:female"}).status_code == 400
    job = db.session.get(Job, as_user.post(f"/api/comic/{project_id}/render").get_json()["job_id"])
    assert (job.tts_engine, job.target_language, started[0].target_language) == ("edge-tts", "ja", "ja")
    assert TranscriptSegment.query.filter_by(job_id=job.id).one().text_target == "金部長は混雑した店に入り、一番安いラーメンを二つ頼んだのであった。"
    assert as_user.post(f"/api/comic/{project_id}/write", json={"language": "xx"}).status_code == 400
    # Không gửi ngôn ngữ thì giữ ngôn ngữ đang có.
    assert as_user.post(f"/api/comic/{project_id}/write", json={}).get_json()["language"] == "ja"


def test_japanese_script_and_subtitles_split_without_spaces(monkeypatch):
    assert [s for s, _ in comic.split_story("彼は笑った。そして去った！終わり", "ja")] == ["彼は笑った。", "そして去った！", "終わり"]

    class Font:
        getlength = staticmethod(lambda text: 46 * len(text))

    monkeypatch.setattr(comic, "_font", lambda language="vi": Font)
    text = "彼は店に入り、" + "あ" * 60 + "。"
    chunks = comic.subtitle_chunks(text, "ja")
    assert "".join(chunks) == text and all(46 * len(c) <= comic.SUB_WIDTH * 1.8 + 46 for c in chunks)
    lines = comic.subtitle_lines("あ" * 26 + "、" + "い" * 14, "ja")
    assert len(lines) == 2 and lines[1][0] != "、" and "".join(lines) == "あ" * 26 + "、" + "い" * 14


def test_stale_work_can_restart(ready, as_user, db):
    from datetime import timedelta

    from app.models import utcnow

    project_id, _ = _new(as_user)
    db.session.query(ComicProject).filter_by(id=project_id).update(
        {"status": ComicStatus.WORKING, "updated_at": utcnow() - timedelta(hours=1)})
    db.session.commit()
    assert as_user.get(f"/api/comic/{project_id}").get_json()["status"] == "failed"
    assert as_user.post(f"/api/comic/{project_id}/write", json={}).status_code == 202
