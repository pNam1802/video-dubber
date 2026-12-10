"""
Bản tiếng Anh của s6e10 (Ôn thi CCAR-P, tập 10): cùng cảnh, chữ trên hình bằng tiếng Anh.
Kịch bản: core/episodes/s6e10_en.txt (cùng ranh giới câu với bản Việt nên dùng chung BOARD).
Mỗi cảnh phải là một dòng `def tên(` thật trong file này để bảng phân cảnh nhận ra.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s6e10 as _vi  # noqa: E402

# Giữ nguyên như s6e10.BOARD (scripts/preview_episode.py đọc BOARD bằng ast).
BOARD = [(0, "series_open"), (2, "the_question"), (8, "what_counts"), (18, "long_docs"), (25, "include_or_not"),
         (31, "strategies"), (42, "history_cost"), (49, "limits"), (55, "drill"), (61, "recap"), (67, "q1"), (78, "q2"),
         (89, "q3"), (100, "q4"), (109, "closing")]


def series_open(sc, s, k):
    _vi.series_open(sc, s, k, "en")


def the_question(sc, s, k):
    _vi.the_question(sc, s, k, "en")


def what_counts(sc, s, k):
    _vi.what_counts(sc, s, k, "en")


def long_docs(sc, s, k):
    _vi.long_docs(sc, s, k, "en")


def include_or_not(sc, s, k):
    _vi.include_or_not(sc, s, k, "en")


def strategies(sc, s, k):
    _vi.strategies(sc, s, k, "en")


def history_cost(sc, s, k):
    _vi.history_cost(sc, s, k, "en")


def limits(sc, s, k):
    _vi.limits(sc, s, k, "en")


def drill(sc, s, k):
    _vi.drill(sc, s, k, "en")


def recap(sc, s, k):
    _vi.recap(sc, s, k, "en")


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
