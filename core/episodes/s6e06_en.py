"""
Bản tiếng Anh của s6e06 (Ôn thi CCAR-P, tập 6): cùng cảnh, chữ trên hình bằng tiếng Anh.
Kịch bản: core/episodes/s6e06_en.txt (cùng ranh giới câu với bản Việt nên dùng chung BOARD).
Mỗi cảnh phải là một dòng `def tên(` thật trong file này để bảng phân cảnh nhận ra.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s6e06 as _vi  # noqa: E402

# Giữ nguyên như s6e06.BOARD (scripts/preview_episode.py đọc BOARD bằng ast).
BOARD = [(0, "series_open"), (2, "the_question"), (6, "pillars"), (18, "value_tree"), (29, "net_value"),
         (40, "cost_levers"), (49, "sla"), (58, "story"), (67, "drill"), (74, "recap"), (81, "q1"),
         (93, "q2"), (104, "q3"), (115, "q4"), (123, "closing")]


def series_open(sc, s, k):
    _vi.series_open(sc, s, k, "en")


def the_question(sc, s, k):
    _vi.the_question(sc, s, k, "en")


def pillars(sc, s, k):
    _vi.pillars(sc, s, k, "en")


def value_tree(sc, s, k):
    _vi.value_tree(sc, s, k, "en")


def net_value(sc, s, k):
    _vi.net_value(sc, s, k, "en")


def cost_levers(sc, s, k):
    _vi.cost_levers(sc, s, k, "en")


def sla(sc, s, k):
    _vi.sla(sc, s, k, "en")


def story(sc, s, k):
    _vi.story(sc, s, k, "en")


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
