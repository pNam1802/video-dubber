"""
Bản tiếng Anh của s6e01 (Ôn thi CCAR-P, tập 1): cùng cảnh, chữ trên hình bằng tiếng Anh.
Kịch bản: core/episodes/s6e01_en.txt (cùng ranh giới câu với bản Việt nên dùng chung BOARD).
Mỗi cảnh phải là một dòng `def tên(` thật trong file này để bảng phân cảnh nhận ra.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s6e01 as _vi  # noqa: E402

# Giữ nguyên như s6e01.BOARD (scripts/preview_episode.py đọc BOARD bằng ast).
BOARD = [(0, "series_open"), (5, "vague_request"), (7, "agent_loop"), (10, "ptobs"), (17, "order"),
         (20, "hotel"), (25, "numbers"), (32, "bottleneck"), (34, "problem_gap"), (39, "fence"),
         (48, "vague_statement"), (51, "follow_message"), (54, "five_tasks"), (60, "task_tests"),
         (64, "one_score_trap"), (66, "four_owners"), (68, "owner_flow"), (78, "order_matters"),
         (82, "owner_examples"), (87, "limits"), (92, "three_ways"), (95, "ownership_chart"),
         (103, "managed_caveat"), (107, "constraint_rule"), (108, "funnel"), (115, "deploy_traps"),
         (119, "smart"), (122, "metric_bars"), (126, "rewrite_table"), (135, "one_page"),
         (142, "practice_intro"), (144, "q1"), (157, "q2"), (166, "q3"), (172, "q4"), (178, "closing")]



def series_open(sc, s, k):
    _vi.series_open(sc, s, k, "en")


def vague_request(sc, s, k):
    _vi.vague_request(sc, s, k, "en")


def agent_loop(sc, s, k):
    _vi.agent_loop(sc, s, k, "en")


def ptobs(sc, s, k):
    _vi.ptobs(sc, s, k, "en")


def order(sc, s, k):
    _vi.order(sc, s, k, "en")


def hotel(sc, s, k):
    _vi.hotel(sc, s, k, "en")


def numbers(sc, s, k):
    _vi.numbers(sc, s, k, "en")


def bottleneck(sc, s, k):
    _vi.bottleneck(sc, s, k, "en")


def problem_gap(sc, s, k):
    _vi.problem_gap(sc, s, k, "en")


def fence(sc, s, k):
    _vi.fence(sc, s, k, "en")


def vague_statement(sc, s, k):
    _vi.vague_statement(sc, s, k, "en")


def follow_message(sc, s, k):
    _vi.follow_message(sc, s, k, "en")


def five_tasks(sc, s, k):
    _vi.five_tasks(sc, s, k, "en")


def task_tests(sc, s, k):
    _vi.task_tests(sc, s, k, "en")


def one_score_trap(sc, s, k):
    _vi.one_score_trap(sc, s, k, "en")


def four_owners(sc, s, k):
    _vi.four_owners(sc, s, k, "en")


def owner_flow(sc, s, k):
    _vi.owner_flow(sc, s, k, "en")


def order_matters(sc, s, k):
    _vi.order_matters(sc, s, k, "en")


def owner_examples(sc, s, k):
    _vi.owner_examples(sc, s, k, "en")


def limits(sc, s, k):
    _vi.limits(sc, s, k, "en")


def three_ways(sc, s, k):
    _vi.three_ways(sc, s, k, "en")


def ownership_chart(sc, s, k):
    _vi.ownership_chart(sc, s, k, "en")


def managed_caveat(sc, s, k):
    _vi.managed_caveat(sc, s, k, "en")


def constraint_rule(sc, s, k):
    _vi.constraint_rule(sc, s, k, "en")


def funnel(sc, s, k):
    _vi.funnel(sc, s, k, "en")


def deploy_traps(sc, s, k):
    _vi.deploy_traps(sc, s, k, "en")


def smart(sc, s, k):
    _vi.smart(sc, s, k, "en")


def metric_bars(sc, s, k):
    _vi.metric_bars(sc, s, k, "en")


def rewrite_table(sc, s, k):
    _vi.rewrite_table(sc, s, k, "en")


def one_page(sc, s, k):
    _vi.one_page(sc, s, k, "en")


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
    _vi.thumbnail(sc, k, lang)
