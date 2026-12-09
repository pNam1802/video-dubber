"""
Bản tiếng Anh của s6e09 (Ôn thi CCAR-P, tập 9): cùng cảnh, chữ trên hình bằng tiếng Anh.
Kịch bản: core/episodes/s6e09_en.txt (cùng ranh giới câu với bản Việt nên dùng chung BOARD).
Mỗi cảnh phải là một dòng `def tên(` thật trong file này để bảng phân cảnh nhận ra.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s6e09 as _vi  # noqa: E402

# Giữ nguyên như s6e09.BOARD (scripts/preview_episode.py đọc BOARD bằng ast).
BOARD = [(0, "series_open"), (2, "the_question"), (6, "three"), (14, "diverse"), (23, "rds"), (28, "thinking_rules"),
         (36, "prefill"), (41, "choose"), (50, "drill"), (56, "recap"), (62, "q1"), (73, "q2"), (84, "q3"), (95, "q4"),
         (104, "closing")]


def series_open(sc, s, k):
    _vi.series_open(sc, s, k, "en")


def the_question(sc, s, k):
    _vi.the_question(sc, s, k, "en")


def three(sc, s, k):
    _vi.three(sc, s, k, "en")


def diverse(sc, s, k):
    _vi.diverse(sc, s, k, "en")


def rds(sc, s, k):
    _vi.rds(sc, s, k, "en")


def thinking_rules(sc, s, k):
    _vi.thinking_rules(sc, s, k, "en")


def prefill(sc, s, k):
    _vi.prefill(sc, s, k, "en")


def choose(sc, s, k):
    _vi.choose(sc, s, k, "en")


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
