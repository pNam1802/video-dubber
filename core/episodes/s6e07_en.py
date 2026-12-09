"""
Bản tiếng Anh của s6e07 (Ôn thi CCAR-P, tập 7): cùng cảnh, chữ trên hình bằng tiếng Anh.
Kịch bản: core/episodes/s6e07_en.txt (cùng ranh giới câu với bản Việt nên dùng chung BOARD).
Mỗi cảnh phải là một dòng `def tên(` thật trong file này để bảng phân cảnh nhận ra.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s6e07 as _vi  # noqa: E402

# Giữ nguyên như s6e07.BOARD (scripts/preview_episode.py đọc BOARD bằng ast).
BOARD = [(0, "series_open"), (2, "the_question"), (6, "triangle"), (16, "tiers"), (22, "method"), (33, "effort"),
         (44, "bill"), (55, "drill"), (63, "recap"), (69, "q1"), (80, "q2"), (91, "q3"), (102, "q4"),
         (110, "closing")]


def series_open(sc, s, k):
    _vi.series_open(sc, s, k, "en")


def the_question(sc, s, k):
    _vi.the_question(sc, s, k, "en")


def triangle(sc, s, k):
    _vi.triangle(sc, s, k, "en")


def tiers(sc, s, k):
    _vi.tiers(sc, s, k, "en")


def method(sc, s, k):
    _vi.method(sc, s, k, "en")


def effort(sc, s, k):
    _vi.effort(sc, s, k, "en")


def bill(sc, s, k):
    _vi.bill(sc, s, k, "en")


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
