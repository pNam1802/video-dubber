"""Tiện ích nghe YouTube: gộp câu, xếp giọng, API app/watch.py và gói cài đặt."""
from __future__ import annotations

import io
import json
import subprocess
import zipfile
from datetime import timedelta
from pathlib import Path

import pytest

from app import watch
from app.extensions import db
from app.models import Job, JobKind, JobStatus, TranscriptSegment, utcnow
from core import watch_voice
from core.watch_voice import fit, make_parts, merge_cues, part_ranges

NORA = {"X-Nora": "1"}
CUES = [{"start": i * 5, "text": f"This is sentence number {i}."} for i in range(20)]
BODY = {"video_id": "HDlDcRhCR0Q", "title": "10 Cross Tips", "duration": 100, "cues": CUES}


class FakeTranslator:
    notes = ""
    usage_prompt_tokens = usage_completion_tokens = 10

    def understand(self, texts):
        return "ghi chú"

    def translate_batch(self, texts):
        return [f"Dịch: {t}" for t in texts]


@pytest.fixture(scope="module")
def mp3(tmp_path_factory):
    path = tmp_path_factory.mktemp("voice") / "a.mp3"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "sine=duration=1", str(path)], check=True)
    return path.read_bytes()


@pytest.fixture()
def ready(monkeypatch, mp3):
    """Chạy job ngay trong request, dịch và giọng giả."""
    monkeypatch.setattr(watch, "DEEPSEEK_API_KEY", "key")
    monkeypatch.setattr(watch, "_translator", FakeTranslator)
    monkeypatch.setattr(watch, "_speak", lambda texts: [mp3] * len(texts))
    monkeypatch.setattr(watch, "_start", lambda app, job, rows, duration: watch.run_watch_job(app, job.id, rows, duration))


# ── Gộp câu, xếp giọng ───────────────────────────────────────
def test_merge_joins_sentence_split_across_lines_and_drops_music():
    rows = merge_cues([{"start": 0, "text": "Think of the cross as one step, instead of"},
                       {"start": 7, "text": "four pieces. And there are a lot of tips here."},
                       {"start": 16, "text": "[Music]"}, {"start": 22, "text": "Now we can start for real."}], 30)
    assert [r[2] for r in rows] == ["Think of the cross as one step, instead of four pieces.",
                                    "And there are a lot of tips here.", "Now we can start for real."]
    assert rows[0][0] == 0 and 7 < rows[0][1] < 16 and rows[2][0] == 22


def test_merge_auto_captions_without_punctuation_by_time():
    rows = merge_cues([{"start": i * 3, "text": "some words here"} for i in range(20)], 60)
    assert 5 <= len(rows) <= 12
    assert all(end - start <= 12 for start, end, _ in rows)


def test_fit_speeds_up_then_pushes_next_sentence():
    assert fit(0, 2, 5, 0) == (0, 1.0)
    begin, speed = fit(0, 10, 5, 0)
    assert (begin, speed) == (0, watch_voice.MAX_SPEED)
    assert fit(5, 1, 9, 7.8)[0] == 7.8


@pytest.mark.parametrize("count", [0, 1, 12, 13, 52, 53, 200])
def test_part_ranges_cover_every_sentence_once(count):
    assert [k for a, b in part_ranges(count) for k in range(a, b)] == list(range(count))


def test_parts_never_overlap_across_boundary(mp3):
    rows = [(i * 0.5, i * 0.5 + 0.5, f"c{i}") for i in range(30)]   # chỗ trống bằng nửa giọng đọc
    clips = [c for _, _, part in make_parts(rows, 15, FakeTranslator(), lambda t: [mp3] * len(t)) for c in part]
    assert len(clips) == 30
    assert all(a["end"] <= b["start"] for a, b in zip(clips, clips[1:]))


# ── API ──────────────────────────────────────────────────────
def test_full_flow_and_shared_with_other_user_for_free(as_user, as_other, ready, app):
    state = as_user.post("/api/watch", json=BODY, headers=NORA).get_json()
    assert (state["status"], state["parts"]) == ("done", 2)
    part = as_user.get(f"/api/watch/{state['key']}/0", headers=NORA)
    assert part.headers["Cache-Control"] == "no-store"
    clips = part.get_json()["clips"]
    assert len(clips) == 12 and clips[0]["text"].startswith("Dịch: ") and clips[0]["audio"]
    assert as_user.get(f"/api/watch/{state['key']}/2", headers=NORA).status_code == 404

    again = as_other.post("/api/watch", json=BODY, headers=NORA)
    assert again.status_code == 200 and again.get_json() == state
    with app.app_context():
        assert Job.query.count() == 1


def test_forged_transcript_gets_its_own_copy(as_user, as_other, ready):
    real = as_user.post("/api/watch", json=BODY, headers=NORA).get_json()
    fake = as_other.post("/api/watch", json={**BODY, "cues": [{"start": 0, "text": "Fake."}]}, headers=NORA).get_json()
    assert fake["key"] != real["key"]


def test_requires_login_and_extension_header(client, as_user):
    assert client.post("/api/watch", json=BODY, headers=NORA).status_code == 401
    assert as_user.post("/api/watch", json=BODY).status_code == 403
    assert as_user.get("/api/watch/x").status_code == 403


def test_works_with_csrf_protection_on(app, as_user, ready):
    app.config["WTF_CSRF_ENABLED"] = True
    assert as_user.post("/api/watch", json=BODY, headers=NORA).status_code == 202


@pytest.mark.parametrize("change", [
    {"video_id": "../../etc"}, {"cues": []}, {"cues": "x"}, {"duration": "nan"}, {"duration": 0},
    {"duration": 99999}, {"cues": [{"start": 0, "text": "[Music]"}]},
    {"cues": [{"start": i / 100, "text": "a" * 900} for i in range(100)]},
])
def test_bad_input_is_rejected(as_user, ready, change):
    response = as_user.post("/api/watch", json={**BODY, **change}, headers=NORA)
    assert response.status_code == 400 and response.get_json()["error"]


def test_quota_applies(as_user, ready, monkeypatch):
    monkeypatch.setattr("app.quota.QUOTA_JOBS_PER_DAY", 0)
    assert as_user.post("/api/watch", json=BODY, headers=NORA).status_code == 429


def test_failed_job_reports_error_and_can_be_retried(as_user, ready, app, monkeypatch, mp3):
    def broken(texts):
        raise RuntimeError("GPU hỏng")

    monkeypatch.setattr(watch, "_speak", broken)
    state = as_user.post("/api/watch", json=BODY, headers=NORA).get_json()
    assert as_user.get(f"/api/watch/{state['key']}", headers=NORA).status_code == 404
    monkeypatch.setattr(watch, "_speak", lambda texts: [mp3] * len(texts))
    assert as_user.post("/api/watch", json=BODY, headers=NORA).get_json()["status"] == "done"


def test_running_job_is_joined_but_dead_one_is_not(as_user, ready, app, user):
    with app.app_context():
        key = as_user.post("/api/watch", json=BODY, headers=NORA).get_json()["key"]
        job = Job.query.one()
        job.status = JobStatus.PROCESSING
        TranscriptSegment.query.filter(TranscriptSegment.idx >= 12).delete()
        db.session.commit()
        joined = as_user.post("/api/watch", json=BODY, headers=NORA).get_json()
        assert (joined["key"], joined["status"], joined["parts"]) == (key, "processing", 1)
        job.created_at = utcnow() - timedelta(hours=1)
        db.session.commit()
        assert as_user.post("/api/watch", json=BODY, headers=NORA).status_code == 202


def test_hidden_from_history_home_and_job_page(as_user, ready, app):
    as_user.post("/api/watch", json=BODY, headers=NORA)
    assert as_user.get("/api/jobs").get_json()["total"] == 0
    assert "10 Cross Tips" not in as_user.get("/").get_data(as_text=True)
    with app.app_context():
        job = Job.query.one()
        assert job.kind == JobKind.WATCH
        assert as_user.get(f"/job/{job.id}").status_code == 404


# ── Cài đặt ──────────────────────────────────────────────────
def test_install_page_and_zip(as_user, client):
    assert "Nghe YouTube bằng tiếng Việt" in as_user.get("/nghe-youtube").get_data(as_text=True)
    archive = zipfile.ZipFile(io.BytesIO(as_user.get("/nghe-youtube/nora-extension.zip").data))
    manifest = json.loads(archive.read("nora-extension/manifest.json"))
    files = [manifest["background"]["service_worker"], *manifest["icons"].values()]
    for script in manifest["content_scripts"]:
        files += script["js"] + script["css"]
    assert {f"nora-extension/{name}" for name in files} <= set(archive.namelist())
    assert not [n for n in archive.namelist() if n.endswith(".py")]


def test_extension_only_talks_to_https_server():
    manifest = json.loads((Path(watch.EXTENSION_DIR) / "manifest.json").read_text(encoding="utf-8"))
    assert [h.startswith("https://") for h in manifest["host_permissions"]] == [True]
