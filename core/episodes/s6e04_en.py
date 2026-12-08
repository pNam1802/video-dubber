"""
Bản tiếng Anh của s6e04 (Ôn thi CCAR-P, tập 4): cùng cảnh, chữ trên hình bằng tiếng Anh.
Kịch bản: core/episodes/s6e04_en.txt (cùng ranh giới câu với bản Việt nên dùng chung BOARD).
Mỗi cảnh phải là một dòng `def tên(` thật trong file này để bảng phân cảnh nhận ra.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s6e04 as _vi  # noqa: E402

# Giữ nguyên như s6e04.BOARD (scripts/preview_episode.py đọc BOARD bằng ast).
BOARD = [(0, "series_open"), (2, "the_question"), (5, "token_cost"), (12, "why_works"), (20, "research_run"),
         (35, "fit_check"), (47, "fit_cases"), (51, "bad_fits"), (55, "vague_brief"), (61, "full_brief"),
         (67, "effort"), (74, "topologies"), (81, "production"), (93, "evals"), (97, "recap"),
         (105, "q1"), (116, "q2"), (125, "q3"), (137, "q4"), (145, "closing")]


def series_open(sc, s, k):
    _vi.series_open(sc, s, k, "en")


def the_question(sc, s, k):
    _vi.the_question(sc, s, k, "en")


def token_cost(sc, s, k):
    _vi.token_cost(sc, s, k, "en")


def why_works(sc, s, k):
    _vi.why_works(sc, s, k, "en")


def research_run(sc, s, k):
    _vi.research_run(sc, s, k, "en")


def fit_check(sc, s, k):
    _vi.fit_check(sc, s, k, "en")


def fit_cases(sc, s, k):
    _vi.fit_cases(sc, s, k, "en")


def bad_fits(sc, s, k):
    _vi.bad_fits(sc, s, k, "en")


def vague_brief(sc, s, k):
    _vi.vague_brief(sc, s, k, "en")


def full_brief(sc, s, k):
    _vi.full_brief(sc, s, k, "en")


def effort(sc, s, k):
    _vi.effort(sc, s, k, "en")


def topologies(sc, s, k):
    _vi.topologies(sc, s, k, "en")


def production(sc, s, k):
    _vi.production(sc, s, k, "en")


def evals(sc, s, k):
    _vi.evals(sc, s, k, "en")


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
