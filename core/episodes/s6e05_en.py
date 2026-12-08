"""
Bản tiếng Anh của s6e05 (Ôn thi CCAR-P, tập 5): cùng cảnh, chữ trên hình bằng tiếng Anh.
Kịch bản: core/episodes/s6e05_en.txt (cùng ranh giới câu với bản Việt nên dùng chung BOARD).
Mỗi cảnh phải là một dòng `def tên(` thật trong file này để bảng phân cảnh nhận ra.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s6e05 as _vi  # noqa: E402

# Giữ nguyên như s6e05.BOARD (scripts/preview_episode.py đọc BOARD bằng ast).
BOARD = [(0, "series_open"), (2, "the_question"), (6, "monolith"), (15, "pipeline"), (26, "three_cuts"),
         (38, "contract"), (46, "structured"), (50, "dag"), (63, "granularity"), (68, "traps"),
         (73, "drill"), (80, "recap"), (87, "q1"), (99, "q2"), (110, "q3"), (122, "q4"), (132, "closing")]


def series_open(sc, s, k):
    _vi.series_open(sc, s, k, "en")


def the_question(sc, s, k):
    _vi.the_question(sc, s, k, "en")


def monolith(sc, s, k):
    _vi.monolith(sc, s, k, "en")


def pipeline(sc, s, k):
    _vi.pipeline(sc, s, k, "en")


def three_cuts(sc, s, k):
    _vi.three_cuts(sc, s, k, "en")


def contract(sc, s, k):
    _vi.contract(sc, s, k, "en")


def structured(sc, s, k):
    _vi.structured(sc, s, k, "en")


def dag(sc, s, k):
    _vi.dag(sc, s, k, "en")


def granularity(sc, s, k):
    _vi.granularity(sc, s, k, "en")


def traps(sc, s, k):
    _vi.traps(sc, s, k, "en")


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
