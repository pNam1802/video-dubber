"""
Bản tiếng Anh của s6e02 (Ôn thi CCAR-P, tập 2): cùng cảnh, chữ trên hình bằng tiếng Anh.
Kịch bản: core/episodes/s6e02_en.txt (cùng ranh giới câu với bản Việt nên dùng chung BOARD).
Mỗi cảnh phải là một dòng `def tên(` thật trong file này để bảng phân cảnh nhận ra.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s6e02 as _vi  # noqa: E402

# Giữ nguyên như s6e02.BOARD (scripts/preview_episode.py đọc BOARD bằng ast).
BOARD = [(0, "series_open"), (2, "whole_system"), (5, "p95"), (10, "six_blocks"), (13, "architecture"),
         (39, "creds_trap"), (45, "trace_intro"), (48, "sequence"), (60, "pattern"), (64, "cadence_rule"),
         (67, "three_cadences"), (76, "cadence_examples"), (80, "mechanisms_intro"), (83, "mechanisms"),
         (89, "idempotent"), (94, "latency_budget"), (101, "failure_paths"), (110, "recap"),
         (116, "practice_intro"), (119, "q1"), (131, "q2"), (138, "q3"), (144, "q4"), (149, "closing")]


def series_open(sc, s, k):
    _vi.series_open(sc, s, k, "en")


def whole_system(sc, s, k):
    _vi.whole_system(sc, s, k, "en")


def p95(sc, s, k):
    _vi.p95(sc, s, k, "en")


def six_blocks(sc, s, k):
    _vi.six_blocks(sc, s, k, "en")


def architecture(sc, s, k):
    _vi.architecture(sc, s, k, "en")


def creds_trap(sc, s, k):
    _vi.creds_trap(sc, s, k, "en")


def trace_intro(sc, s, k):
    _vi.trace_intro(sc, s, k, "en")


def sequence(sc, s, k):
    _vi.sequence(sc, s, k, "en")


def pattern(sc, s, k):
    _vi.pattern(sc, s, k, "en")


def cadence_rule(sc, s, k):
    _vi.cadence_rule(sc, s, k, "en")


def three_cadences(sc, s, k):
    _vi.three_cadences(sc, s, k, "en")


def cadence_examples(sc, s, k):
    _vi.cadence_examples(sc, s, k, "en")


def mechanisms_intro(sc, s, k):
    _vi.mechanisms_intro(sc, s, k, "en")


def mechanisms(sc, s, k):
    _vi.mechanisms(sc, s, k, "en")


def idempotent(sc, s, k):
    _vi.idempotent(sc, s, k, "en")


def latency_budget(sc, s, k):
    _vi.latency_budget(sc, s, k, "en")


def failure_paths(sc, s, k):
    _vi.failure_paths(sc, s, k, "en")


def recap(sc, s, k):
    _vi.recap(sc, s, k, "en")


def practice_intro(sc, s, k):
    _vi.practice_intro(sc, s, k, "en")


def q1(sc, s, k):
    _vi.q1(sc, s, k, "en")


def q2(sc, s, k):
    _vi.q2(sc, s, k, "en")


def q3(sc, s, k):
    _vi.q3(sc, s, k, "en")


def q4(sc, s, k):
    _vi.q4(sc, s, k, "en")


def closing(sc, s, k):
    _vi.closing(sc, s, k, "en")


def thumbnail(sc, k, lang="en"):
    _vi.thumbnail(sc, k, "en")
