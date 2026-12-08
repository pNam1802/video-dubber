"""Bộ giới hạn tốc độ của Gemini TTS: giãn cách đều các lần gọi, dùng chung mọi luồng."""
import threading

from core import tts_engine
from core.tts_engine import _RateLimiter


def test_rate_limiter_spaces_calls(monkeypatch):
    clock = [100.0]
    slept = []
    monkeypatch.setattr(tts_engine.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(tts_engine.time, "sleep", lambda s: slept.append(round(s, 3)))
    limiter = _RateLimiter(12)  # 5 giây một lần
    for _ in range(3):
        limiter.wait()
    assert slept == [5.0, 10.0]


def test_rate_limiter_zero_means_unlimited(monkeypatch):
    monkeypatch.setattr(tts_engine.time, "sleep", lambda s: (_ for _ in ()).throw(AssertionError("không được chờ")))
    limiter = _RateLimiter(0)
    for _ in range(5):
        limiter.wait()


def test_rate_limiter_shared_across_threads(monkeypatch):
    clock = [0.0]
    slept = []
    lock = threading.Lock()
    monkeypatch.setattr(tts_engine.time, "monotonic", lambda: clock[0])

    def fake_sleep(s):
        with lock:
            slept.append(round(s, 3))

    monkeypatch.setattr(tts_engine.time, "sleep", fake_sleep)
    limiter = _RateLimiter(60)  # 1 giây một lần
    threads = [threading.Thread(target=limiter.wait) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sorted(slept) == [1.0, 2.0, 3.0]


class _QuotaError(Exception):
    status_code = 429


def _gemini_engine(monkeypatch, tmp_path, create):
    from types import SimpleNamespace

    from core.translator import llm_common
    from core.tts_engine import TTSEngine

    monkeypatch.setattr(tts_engine, "GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(tts_engine._GEMINI_LIMITER, "interval", 0.0)
    monkeypatch.setattr(llm_common.time, "sleep", lambda s: None)
    engine = TTSEngine(engine="gemini", voice="male", language="vi", tts_dir=tmp_path)
    engine._gemini_client = SimpleNamespace(interactions=SimpleNamespace(create=create))
    return engine


def test_daily_quota_stops_whole_job_without_fallback(monkeypatch, tmp_path):
    import pytest

    from core.transcriber import Segment
    from core.tts_engine import GeminiQuotaExhausted

    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        raise _QuotaError("Rate limit exceeded for model x (limit: 100 requests per day on Tier 1). Please retry in 22h48m51s")

    engine = _gemini_engine(monkeypatch, tmp_path, create)
    monkeypatch.setattr(engine, "_synthesize_edge", lambda *a, **k: pytest.fail("không được rơi về edge-tts"))
    segments = [Segment(start=i, end=i + 1, text=f"Câu thử số {i} đủ dài.") for i in range(5)]
    with pytest.raises(GeminiQuotaExhausted, match="22h48m51s"):
        engine.synthesize_all(segments)
    # Mỗi luồng (tối đa 2 với Gemini) gọi nhiều nhất một lần: sau đó dừng ngay, không thử lại.
    assert 1 <= len(calls) <= 2
    assert calls[0]["timeout"] == tts_engine._GEMINI_TIMEOUT


def test_per_minute_limit_is_retried(monkeypatch, tmp_path):
    from core.tts_engine import GeminiQuotaExhausted

    attempts = []

    def create(**kwargs):
        attempts.append(1)
        raise _QuotaError("Rate limit exceeded (limit: 10 requests per minute on Tier 1)")

    engine = _gemini_engine(monkeypatch, tmp_path, create)
    try:
        engine._synthesize_gemini("Câu thử.", tmp_path / "a.mp3")
    except GeminiQuotaExhausted:
        raise AssertionError("hạn mức phút không phải hạn mức ngày")
    except Exception:
        pass
    assert len(attempts) == 6


def test_hung_sdk_call_stops_job(monkeypatch, tmp_path):
    import threading as th

    import pytest

    from core.tts_engine import GeminiQuotaExhausted

    release = th.Event()
    calls = []

    def create(**kwargs):
        calls.append(1)
        release.wait(5)  # SDK ngủ chờ Retry-After

    engine = _gemini_engine(monkeypatch, tmp_path, create)
    monkeypatch.setattr(tts_engine, "_GEMINI_DEADLINE", 0.2)
    try:
        with pytest.raises(GeminiQuotaExhausted, match="không trả lời"):
            engine._synthesize_gemini("Câu thử.", tmp_path / "a.mp3")
        with pytest.raises(GeminiQuotaExhausted):
            engine._synthesize_gemini("Câu sau.", tmp_path / "b.mp3")
    finally:
        release.set()
    assert len(calls) == 1
