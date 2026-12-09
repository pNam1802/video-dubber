"""
Bản tiếng Anh của s6e08 (Ôn thi CCAR-P, tập 8): cùng cảnh, chữ trên hình bằng tiếng Anh.
Kịch bản: core/episodes/s6e08_en.txt (cùng ranh giới câu với bản Việt nên dùng chung BOARD).
Mỗi cảnh phải là một dòng `def tên(` thật trong file này để bảng phân cảnh nhận ra.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s6e08 as _vi  # noqa: E402

# Giữ nguyên như s6e08.BOARD (scripts/preview_episode.py đọc BOARD bằng ast).
BOARD = [(0, "series_open"), (2, "the_question"), (6, "blocks"), (16, "why_rule"), (22, "template"),
         (31, "hallucination"), (39, "layers"), (50, "drill"), (56, "recap"), (62, "q1"), (73, "q2"), (84, "q3"),
         (95, "q4"), (103, "closing")]


def series_open(sc, s, k):
    _vi.series_open(sc, s, k, "en")


def the_question(sc, s, k):
    _vi.the_question(sc, s, k, "en")


def blocks(sc, s, k):
    _vi.blocks(sc, s, k, "en")


def why_rule(sc, s, k):
    _vi.why_rule(sc, s, k, "en")


def template(sc, s, k):
    _vi.template(sc, s, k, "en")


def hallucination(sc, s, k):
    _vi.hallucination(sc, s, k, "en")


def layers(sc, s, k):
    _vi.layers(sc, s, k, "en")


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
