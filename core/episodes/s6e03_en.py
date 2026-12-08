"""
Bản tiếng Anh của s6e03 (Ôn thi CCAR-P, tập 3): cùng cảnh, chữ trên hình bằng tiếng Anh.
Kịch bản: core/episodes/s6e03_en.txt (cùng ranh giới câu với bản Việt nên dùng chung BOARD).
Mỗi cảnh phải là một dòng `def tên(` thật trong file này để bảng phân cảnh nhận ra.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s6e03 as _vi  # noqa: E402

# Giữ nguyên như s6e03.BOARD (scripts/preview_episode.py đọc BOARD bằng ast).
BOARD = [(0, "series_open"), (2, "the_question"), (5, "ladder"), (18, "augmented"), (27, "five_patterns"),
         (30, "chaining"), (37, "routing"), (44, "parallel"), (53, "orchestrator"), (59, "evaluator"),
         (65, "confusion"), (70, "agent_intro"), (77, "agent_loop"), (87, "brakes"), (96, "decision"),
         (111, "apply_cases"), (116, "principles"), (121, "framework_trap"), (124, "recap"),
         (129, "practice_intro"), (132, "q1"), (145, "q2"), (157, "q3"), (169, "q4"), (177, "closing")]


def series_open(sc, s, k):
    _vi.series_open(sc, s, k, "en")


def the_question(sc, s, k):
    _vi.the_question(sc, s, k, "en")


def ladder(sc, s, k):
    _vi.ladder(sc, s, k, "en")


def augmented(sc, s, k):
    _vi.augmented(sc, s, k, "en")


def five_patterns(sc, s, k):
    _vi.five_patterns(sc, s, k, "en")


def chaining(sc, s, k):
    _vi.chaining(sc, s, k, "en")


def routing(sc, s, k):
    _vi.routing(sc, s, k, "en")


def parallel(sc, s, k):
    _vi.parallel(sc, s, k, "en")


def orchestrator(sc, s, k):
    _vi.orchestrator(sc, s, k, "en")


def evaluator(sc, s, k):
    _vi.evaluator(sc, s, k, "en")


def confusion(sc, s, k):
    _vi.confusion(sc, s, k, "en")


def agent_intro(sc, s, k):
    _vi.agent_intro(sc, s, k, "en")


def agent_loop(sc, s, k):
    _vi.agent_loop(sc, s, k, "en")


def brakes(sc, s, k):
    _vi.brakes(sc, s, k, "en")


def decision(sc, s, k):
    _vi.decision(sc, s, k, "en")


def apply_cases(sc, s, k):
    _vi.apply_cases(sc, s, k, "en")


def principles(sc, s, k):
    _vi.principles(sc, s, k, "en")


def framework_trap(sc, s, k):
    _vi.framework_trap(sc, s, k, "en")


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
