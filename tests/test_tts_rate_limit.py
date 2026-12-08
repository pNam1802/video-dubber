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
