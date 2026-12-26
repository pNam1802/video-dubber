"""Lồng tiếng từ link YouTube: kiểm link, tải (yt-dlp giả), API và giai đoạn 1."""
import io
import sys
import types
from pathlib import Path

import pytest

from app.extensions import db
from app.models import Job, JobStatus
from core import video_link
from core.pipeline import DubbingConfig
from tests.conftest import make_job

ID = "aqz-KE-bpKQ"
URL = f"https://www.youtube.com/watch?v={ID}"


@pytest.mark.parametrize("url", [
    URL, f"youtube.com/watch?list=PL1&v={ID}&t=3s", f"https://youtu.be/{ID}?si=x",
    f"https://m.youtube.com/shorts/{ID}", f"  https://www.youtube.com/live/{ID}  ",
])
def test_youtube_id_accepts_video_links(url):
    assert video_link.youtube_id(url) == ID


@pytest.mark.parametrize("url", [
    "", "abc", "https://vimeo.com/76979871", f"https://youtube.com.evil.com/watch?v={ID}",
    f"https://evil.com/?u=youtube.com/watch?v={ID}", f"file:///watch?v={ID}", "http://169.254.169.254/latest",
    "https://www.youtube.com/@kenh", "https://www.youtube.com/playlist?list=PL123", "https://youtu.be/ngan", "http://[",
])
def test_youtube_id_rejects_everything_else(url):
    assert video_link.youtube_id(url) is None


def _fake_yt_dlp(monkeypatch, info=None, error=None, size=10):
    class YoutubeDL:
        def __init__(self, options):
            self.options = options

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def extract_info(self, link, download):
            assert link == URL and download is False
            if error:
                raise RuntimeError(error)
            return {"title": "Phim thử", "duration": 60, **(info or {})}

        def process_ie_result(self, _info, download):
            path = Path(self.options["outtmpl"] % {"ext": "mp4"})
            path.write_bytes(b"x" * 10)
            for hook in self.options["progress_hooks"]:
                hook({"filename": str(path), "downloaded_bytes": size})

    monkeypatch.setitem(sys.modules, "yt_dlp", types.SimpleNamespace(YoutubeDL=YoutubeDL))


def test_download_returns_title_and_file(monkeypatch, tmp_path):
    _fake_yt_dlp(monkeypatch)
    out = tmp_path / "v.mp4"
    assert video_link.download(f"https://youtu.be/{ID}", out, 60, 100) == "Phim thử"
    assert out.is_file()


@pytest.mark.parametrize("kwargs, expected", [
    ({"error": "Sign in to confirm you’re not a bot."}, "tải file lên"),
    ({"error": "Private video"}, "riêng tư"),
    ({"error": "Video unavailable"}, "không tồn tại"),
    ({"info": {"duration": 3601}}, "60 phút"),
    ({"info": {"is_live": True}}, "trực tiếp"),
    ({"size": 2 * 1024 * 1024}, "1 MB"),
])
def test_download_failures_are_friendly_and_leave_nothing(monkeypatch, tmp_path, kwargs, expected):
    _fake_yt_dlp(monkeypatch, **kwargs)
    with pytest.raises(video_link.VideoLinkError, match=expected):
        video_link.download(URL, tmp_path / "v.mp4", 60, 1)
    assert list(tmp_path.iterdir()) == []


# ── API ──────────────────────────────────────────────────────
def _post(client, monkeypatch, **form):
    seen = {}
    monkeypatch.setattr("app.api.start_job", lambda _app, job_id, path, config: seen.update(path=path, config=config))
    data = {"deepseek_api_key": "k", **form}
    return client.post("/api/upload", data=data, content_type="multipart/form-data"), seen


def test_link_creates_job_with_canonical_url(app, as_user, monkeypatch):
    response, seen = _post(as_user, monkeypatch, video_url=f"https://youtu.be/{ID}?si=abc", video_rights="1")
    assert response.status_code == 202
    assert seen["config"].source_url == URL
    assert seen["path"].name.endswith(f"_{ID}.mp4") and not seen["path"].exists()


@pytest.mark.parametrize("form, expected", [
    ({"video_url": "https://vimeo.com/1", "video_rights": "1"}, "Link không hợp lệ"),
    ({"video_url": URL}, "quyền"),
])
def test_bad_link_rejected(as_user, monkeypatch, form, expected):
    response, seen = _post(as_user, monkeypatch, **form)
    assert response.status_code == 400 and expected in response.get_json()["error"]
    assert not seen


def test_file_wins_over_link(as_user, monkeypatch):
    response, seen = _post(as_user, monkeypatch, video_url=URL, video=(io.BytesIO(b"fake"), "v.mp4"))
    assert response.status_code == 202 and seen["config"].source_url == ""


# ── Giai đoạn 1 ──────────────────────────────────────────────
def test_run_job_reports_link_error(app, user, monkeypatch, tmp_path):
    from app import jobs

    def blocked(*_args):
        raise video_link.VideoLinkError("YouTube không cho tải.")

    monkeypatch.setattr(jobs, "download", blocked)
    with app.app_context():
        job_id = getattr(make_job(user, status=JobStatus.QUEUED), "id", None) or Job.query.first().id
    jobs.run_job(app, job_id, tmp_path / "v.mp4", DubbingConfig(source_url=URL))
    with app.app_context():
        job = db.session.get(Job, job_id)
        assert job.status == JobStatus.FAILED and job.message == "YouTube không cho tải."


def test_run_job_downloads_before_pipeline(app, user, monkeypatch, tmp_path):
    from app import jobs
    from core.pipeline import DubbingResult

    def fake_download(_url, output, *_args):
        output.write_bytes(b"12345")
        return "Phim thử"

    def fake_phase1(_self, path, progress_cb=None):
        assert Path(path).is_file()
        return DubbingResult(success=False, error="dừng ở đây")

    monkeypatch.setattr(jobs, "download", fake_download)
    monkeypatch.setattr(jobs.DubbingPipeline, "transcribe_and_translate", fake_phase1)
    with app.app_context():
        job_id = getattr(make_job(user, status=JobStatus.QUEUED), "id", None) or Job.query.first().id
    jobs.run_job(app, job_id, tmp_path / "v.mp4", DubbingConfig(source_url=URL))
    with app.app_context():
        job = db.session.get(Job, job_id)
        assert job.source_filename == "Phim thử" and job.file_size == 5


def test_create_page_offers_link(as_user):
    body = as_user.get("/").get_data(as_text=True)
    assert 'id="videoUrl"' in body and 'id="videoRights"' in body
