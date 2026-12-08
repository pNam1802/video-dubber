"""
Series "Ôn thi CCAR-P", tập 3: Mảng 1 · Augmented LLM, workflow hay agent? —
thang ba bậc tự chủ, năm mẫu workflow (chaining, routing, song song, orchestrator-workers,
evaluator-optimizer), vòng lặp agent và sáu cái phanh, cây quyết định chọn mẫu.
Tình huống xuyên suốt: khách sạn Sen Vàng (bản Anh: Golden Lotus).

Kịch bản: s6e03_vi.txt và s6e03_en.txt cùng 180 câu, cùng ranh giới đoạn nên dùng chung BOARD.
Bản Anh: s6e03_en.py gọi lại từng cảnh với lang="en". Dùng lại vài hàm phụ của s6e01.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from manim import (
    DOWN, LEFT, RIGHT, UP, Arrow, Circle, Create, DashedVMobject, FadeIn, FadeOut, FunctionGraph, GrowArrow,
    Indicate, Line, RoundedRectangle, Square, SurroundingRectangle, VGroup, Write,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _kit import bubble, card, check, code_card, heading  # noqa: E402
import s6e01 as _e1  # noqa: E402

_tr, _box, _question, _mark, _wipe = _e1._tr, _e1._box, _e1._question, _e1._mark, _e1._wipe

# Không có cảnh practice_intro: chỉ dài ~8 giây, dưới ngưỡng gộp cảnh (tổng thời lượng / 81 ≈ 8,2 giây)
# nên bộ ghép cảnh nhập luôn q1 vào nó; để recap kéo qua lời mời luyện đề, q1 giữ cảnh riêng.
BOARD = [(0, "series_open"), (2, "the_question"), (5, "ladder"), (18, "augmented"), (27, "five_patterns"),
         (30, "chaining"), (37, "routing"), (44, "parallel"), (53, "orchestrator"), (59, "evaluator"),
         (65, "confusion"), (70, "agent_intro"), (77, "agent_loop"), (87, "brakes"), (96, "decision"),
         (111, "apply_cases"), (116, "principles"), (121, "framework_trap"), (124, "recap"),
         (132, "q1"), (145, "q2"), (157, "q3"), (169, "q4"), (177, "closing")]


def _arr(k, a, b, color=None, width=4):
    return Arrow(a, b, buff=0.08, color=color or k.MUTED, stroke_width=width, max_tip_length_to_length_ratio=0.15)


def _xmark(k, size=0.4, color=None):
    c = color or k.PINK
    return VGroup(Line(UP * size / 2 + LEFT * size / 2, DOWN * size / 2 + RIGHT * size / 2, color=c, stroke_width=7),
                  Line(DOWN * size / 2 + LEFT * size / 2, UP * size / 2 + RIGHT * size / 2, color=c, stroke_width=7))


def _captioner(sc, k, y=-3.35, size=26):
    """Dòng chú thích dưới khung, câu sau thay câu trước."""
    current = [None]

    def say(text, color=None):
        new = k.label(text, size, color or k.INK, bold=True, max_width=12.8).move_to(UP * y)
        anims = [FadeIn(new, shift=UP * 0.1)]
        if current[0] is not None:
            anims.append(FadeOut(current[0]))
        sc.run(*anims, run_time=0.4)
        current[0] = new
        return new

    return say


def _dot_travel(sc, k, points, color=None, run_time=1.2):
    dot = Circle(radius=0.13, stroke_width=0).set_fill(color or k.GOLD, 1).move_to(points[0])
    sc.run(FadeIn(dot), run_time=0.15)
    step = run_time / max(1, len(points) - 1)
    for p in points[1:]:
        sc.run(dot.animate.move_to(p), run_time=step)
    return dot


_RUNGS = [  # (vi, en, sub vi, sub en, màu)
    ("Bậc 1 · Augmented LLM", "Rung 1 · Augmented LLM", "1 lần gọi + tra cứu · công cụ · bộ nhớ",
     "one call + retrieval · tools · memory", "ACCENT"),
    ("Bậc 2 · Workflow", "Rung 2 · Workflow", "code quyết định đường đi", "code decides the path", "GOLD"),
    ("Bậc 3 · Agent", "Rung 3 · Agent", "model quyết định đường đi", "the model decides the path", "PINK"),
]


# ── Mở đầu ───────────────────────────────────────────────────
def series_open(sc, s, k, lang="vi"):
    t = _tr(lang)
    code = k.label("CCAR-P", 84, k.GOLD, bold=True).move_to(UP * 2.2)
    ep = k.label(t("Tập 3 · Augmented LLM, workflow hay agent?", "Episode 3 · Augmented LLM, workflow or agent?"), 34, k.INK)
    ep.next_to(code, DOWN, buff=0.35)
    sc.run(Write(code), FadeIn(ep), run_time=0.9)
    sc.wait_until(sc.at(1))
    names = [t("Gateway", "Gateway"), "Orchestrator", t("Ngữ cảnh", "Context"), "Claude", t("Công cụ", "Tools"),
             t("Kiểm đầu ra", "Output check")]
    cells = VGroup(*[card(k, n, k.MUTED, 20, 14, pad=0.3, min_w=1.9) for n in names]).arrange(RIGHT, buff=0.15)
    cells.move_to(DOWN * 0.9)
    cells[3][0].set_stroke(k.ORANGE).set_fill(k.ORANGE, 0.25)
    cap = k.label(t("Tập 2: sáu khối của một hệ thống dùng Claude", "Episode 2: the six boxes of a Claude system"), 26, k.MUTED)
    cap.next_to(cells, DOWN, buff=0.4)
    sc.run(*[FadeIn(x, shift=UP * 0.1) for x in cells], FadeIn(cap), run_time=0.7)
    dot = _dot_travel(sc, k, [cells[0].get_top() + UP * 0.3] + [c.get_top() + UP * 0.3 for c in cells[1:]], run_time=1.0)
    sc.run(FadeOut(dot), run_time=0.2)


def the_question(sc, s, k, lang="vi"):
    t = _tr(lang)
    heading(sc, k, t("Câu đề hỏi nhiều nhất ở Mảng 1", "The most-asked Domain 1 question"))
    opts = VGroup(*[_box(k, a, b, getattr(k, c), w=3.8, h=1.5, size=26, sub_size=20) for a, b, c in (
        (t("Một lần gọi", "One call"), "augmented LLM", "ACCENT"),
        (t("Quy trình cố định", "Fixed workflow"), "workflow", "GOLD"),
        ("Agent", t("tự chủ", "autonomous"), "PINK"))]).arrange(RIGHT, buff=0.5).move_to(UP * 0.9)
    qs = VGroup(*[k.label("?", 36, k.MUTED, bold=True).next_to(o, UP, buff=0.12) for o in opts])
    for o, q in zip(opts, qs):
        sc.run(FadeIn(o, shift=UP * 0.1), FadeIn(q), run_time=0.35)
    sc.wait_until(sc.at(1))
    rule = card(k, t("Dùng thiết kế ĐƠN GIẢN NHẤT mà vẫn đạt mục tiêu", "Use the SIMPLEST design that still reaches the goal"),
                k.GREEN, 28, 50).move_to(DOWN * 1.3)
    sc.run(FadeIn(rule, shift=UP * 0.2), FadeOut(qs), Indicate(opts[0], color=k.GREEN), run_time=0.6)
    sc.wait_until(sc.at(2))
    hard = k.label(t("Cái khó: đọc tình huống → nhận ra mẫu nào", "The hard part: read the scenario → spot the pattern"),
                   26, k.GOLD, bold=True).move_to(DOWN * 2.8)
    sc.run(FadeIn(hard), run_time=0.4)


# ── Thang ba bậc ─────────────────────────────────────────────
def ladder(sc, s, k, lang="vi"):
    t = _tr(lang)
    head = heading(sc, k, t("Một chiếc thang, ba bậc", "One ladder, three rungs"), 36)
    sc.wait_until(sc.at(1))
    q = k.label(t("Ai quyết định bước tiếp theo: code hay model?", "Who decides the next step: code or the model?"),
                28, k.GOLD, bold=True).next_to(head, DOWN, buff=0.25)
    sc.run(FadeIn(q), run_time=0.4)
    pos = [(-4.4, -1.85), (0.0, -0.5), (4.4, 0.85)]
    boxes = [_box(k, t(vi, en), t(svi, sen), getattr(k, c), w=4.1, h=1.25, size=24, sub_size=18).move_to(RIGHT * x + UP * y)
             for (vi, en, svi, sen, c), (x, y) in zip(_RUNGS, pos)]
    for i, at in enumerate((2, 4, 7)):
        sc.wait_until(sc.at(at))
        anims = [FadeIn(boxes[i], shift=UP * 0.2)]
        if i:
            anims.append(GrowArrow(_arr(k, boxes[i - 1].get_right() + UP * 0.2, boxes[i].get_left() + DOWN * 0.2)))
        sc.run(*anims, run_time=0.5)
    sc.wait_until(sc.at(3))
    sc.run(Indicate(boxes[0][1][1], color=k.ACCENT), run_time=0.6)
    sc.wait_until(sc.at(5))
    sc.run(Indicate(boxes[1][1][1], color=k.GOLD), run_time=0.6)
    sc.wait_until(sc.at(8))
    sc.run(Indicate(boxes[2], color=k.PINK), run_time=0.6)
    sc.wait_until(sc.at(9))
    cons = k.label(t("linh hoạt · nhưng tốn, chậm, khó đoán", "flexible · but costly, slow, unpredictable"), 20, k.PINK,
                   width_chars=24)
    cons.next_to(boxes[2], DOWN, buff=0.15)
    sc.run(FadeIn(cons), run_time=0.4)
    sc.wait_until(sc.at(10))
    bar = _arr(k, LEFT * 6.3 + DOWN * 2.95, RIGHT * 6.3 + DOWN * 2.95, k.MUTED, 5)
    up = k.label(t("tự chủ · chi phí · độ trễ ↑", "autonomy · cost · latency ↑"), 22, k.PINK, bold=True)
    down = k.label(t("độ dự đoán được ↓", "predictability ↓"), 22, k.ORANGE, bold=True)
    up.next_to(bar, DOWN, buff=0.12).align_to(bar, LEFT)
    down.next_to(bar, DOWN, buff=0.12).align_to(bar, RIGHT)
    sc.run(GrowArrow(bar), FadeIn(up), FadeIn(down), run_time=0.6)
    sc.wait_until(sc.at(11))
    climb = card(k, t("Chỉ leo khi bậc dưới không đủ", "Climb only when the lower rung falls short"), k.GREEN, 22, 24)
    climb.move_to(LEFT * 4.3 + UP * 0.75)
    sc.run(FadeIn(climb, shift=UP * 0.15), run_time=0.4)
    sc.wait_until(sc.at(12))
    meas = k.label(t("bằng con số đo được, không bằng cảm giác", "with a measured number, not a feeling"), 20, k.GREEN,
                   width_chars=24)
    meas.next_to(climb, DOWN, buff=0.15)
    sc.run(FadeIn(meas), run_time=0.4)


def augmented(sc, s, k, lang="vi"):
    t = _tr(lang)
    heading(sc, k, t("Bậc 1 · Augmented LLM: viên gạch nền", "Rung 1 · Augmented LLM: the building block"), 36)
    say = _captioner(sc, k)
    sc.wait_until(sc.at(1))
    hotel = k.label(_e1._hotel_name(lang), 24, k.MUTED, bold=True).move_to(LEFT * 4.6 + UP * 2.6)
    sc.run(FadeIn(hotel), run_time=0.3)
    sc.wait_until(sc.at(2))
    guest = bubble(k, t("“Gói phòng của tôi có kèm bữa sáng không?”", "“Does my room package include breakfast?”"), k.MUTED, 20, 24)
    guest.move_to(LEFT * 4.6 + UP * 1.4)
    sc.run(FadeIn(guest, shift=UP * 0.15), run_time=0.5)
    sc.wait_until(sc.at(3))
    claude = _box(k, "Claude", t("1 lần gọi", "one call"), k.ORANGE, w=2.4, h=1.3, size=28).move_to(LEFT * 0.4 + UP * 0.2)
    a0 = _arr(k, guest.get_bottom() + RIGHT * 0.8, claude.get_left(), k.MUTED)
    sats = [_box(k, a, b, getattr(k, c), w=3.6, h=1.0, size=22, sub_size=17).move_to(RIGHT * 4.4 + UP * y)
            for (a, b, c), y in zip(((t("Tra cứu", "Retrieval"), t("chính sách · FAQ", "policies · FAQs"), "PURPLE"),
                                     (t("Công cụ", "Tools"), t("tra cứu đặt phòng", "booking lookup"), "GREEN"),
                                     (t("Bộ nhớ", "Memory"), t("lịch sử khách", "guest history"), "GOLD")), (1.6, 0.2, -1.2))]
    links = [_arr(k, claude.get_right(), sat.get_left(), getattr(k, c), 3) for sat, c in zip(sats, ("PURPLE", "GREEN", "GOLD"))]
    sc.run(GrowArrow(a0), FadeIn(claude), run_time=0.5)
    say(t("Hệ thống gọi Claude đúng MỘT lần", "The system calls Claude exactly ONCE"), k.ORANGE)
    sc.wait_until(sc.at(4))
    for sat, ln in zip(sats, links):
        sc.run(GrowArrow(ln), FadeIn(sat, shift=LEFT * 0.15), run_time=0.4)
    sc.wait_until(sc.at(5))
    frame = DashedVMobject(SurroundingRectangle(VGroup(claude, *sats), color=k.ORANGE, buff=0.25, corner_radius=0.2),
                           num_dashes=60)
    sc.run(Create(frame), run_time=0.6)
    say(t("Claude tự quyết tra gì, gọi công cụ nào, trong 1 lần gọi", "Claude picks what to search and which tool, within one call"), k.ORANGE)
    sc.wait_until(sc.at(6))
    say(t("Rất nhiều việc: chừng này là đủ", "For many tasks: this is enough"), k.GREEN)
    sc.wait_until(sc.at(7))
    tips = VGroup(*[card(k, x, k.GREEN, 20, 20, bold=False, pad=0.3) for x in (
        t("prompt rõ", "clear prompt"), t("tra đúng đoạn", "right passages"), t("vài ví dụ mẫu", "a few examples"))])
    tips.arrange(RIGHT, buff=0.3).move_to(DOWN * 2.45)
    sc.run(*[FadeIn(x, shift=UP * 0.1) for x in tips], run_time=0.5)
    say(t("Làm tốt lần gọi này trước", "Make this one call great first"), k.GREEN)
    sc.wait_until(sc.at(8))
    say(t("…rồi mới tính lần gọi thứ hai", "…only then add a second call"), k.MUTED)


# ── Năm mẫu workflow ─────────────────────────────────────────
_PATTERNS = [("Chaining", "nối chuỗi", "chain", "ACCENT"), ("Routing", "phân luồng", "route", "GREEN"),
             ("Parallel", "song song", "parallel", "PURPLE"), ("Orchestrator", "điều phối", "coordinate", "ORANGE"),
             ("Evaluator", "viết · chấm", "write · grade", "PINK")]


def five_patterns(sc, s, k, lang="vi"):
    t = _tr(lang)
    heading(sc, k, t("Bậc 2 · Năm mẫu workflow", "Rung 2 · Five workflow patterns"))
    sc.wait_until(sc.at(1))
    cards = VGroup(*[_box(k, f"{i + 1} · {n}", t(vi, en), getattr(k, c), w=2.45, h=1.6, size=22, sub_size=19)
                     for i, (n, vi, en, c) in enumerate(_PATTERNS)]).arrange(RIGHT, buff=0.15).move_to(UP * 0.5)
    sc.run(*[FadeIn(c, shift=UP * 0.15) for c in cards], run_time=0.8)
    sc.wait_until(sc.at(2))
    asks = VGroup(card(k, t("Khi nào dùng?", "When to use it?"), k.GOLD, 26, 20),
                  card(k, t("Từ khóa nào trong đề?", "Which keywords in the question?"), k.GOLD, 26, 30))
    asks.arrange(RIGHT, buff=0.6).move_to(DOWN * 1.9)
    sc.run(*[FadeIn(a, shift=UP * 0.15) for a in asks], run_time=0.5)


def chaining(sc, s, k, lang="vi"):
    t = _tr(lang)
    heading(sc, k, t("Mẫu 1 · Prompt chaining (nối chuỗi)", "Pattern 1 · Prompt chaining"), 36)
    sc.wait_until(sc.at(1))
    y = 0.8
    inp = k.label(t("Vào", "In"), 24, k.MUTED, bold=True).move_to(LEFT * 6.25 + UP * y)
    out = k.label(t("Ra", "Out"), 24, k.MUTED, bold=True).move_to(RIGHT * 5.4 + UP * y)
    l1 = _box(k, "LLM 1", t("trích dữ kiện", "extract facts"), k.ACCENT, w=2.3, h=1.2).move_to(LEFT * 4.2 + UP * y)
    l2 = _box(k, "LLM 2", t("soạn trả lời", "draft reply"), k.ACCENT, w=2.3, h=1.2).move_to(RIGHT * 0.4 + UP * y)
    l3 = _box(k, "LLM 3", t("dịch", "translate"), k.ACCENT, w=2.3, h=1.2).move_to(RIGHT * 3.0 + UP * y)
    direct = _arr(k, l1.get_right(), l2.get_left())
    sc.run(FadeIn(inp), FadeIn(l1), GrowArrow(_arr(k, inp.get_right(), l1.get_left())), run_time=0.4)
    sc.run(GrowArrow(direct), FadeIn(l2), run_time=0.4)
    sc.run(GrowArrow(_arr(k, l2.get_right(), l3.get_left())), FadeIn(l3), run_time=0.4)
    sc.run(GrowArrow(_arr(k, l3.get_right(), out.get_left())), FadeIn(out), run_time=0.4)
    sc.wait_until(sc.at(2))
    hotel = k.label(_e1._hotel_name(lang), 22, k.MUTED, bold=True).move_to(UP * 2.5)
    sc.run(FadeIn(hotel), run_time=0.2)
    dot = _dot_travel(sc, k, [inp.get_center() + DOWN * 0.8, l1.get_bottom() + DOWN * 0.25, l2.get_bottom() + DOWN * 0.25,
                              l3.get_bottom() + DOWN * 0.25, out.get_center() + DOWN * 0.8], run_time=1.6)
    sc.run(FadeOut(dot), run_time=0.2)
    sc.wait_until(sc.at(3))
    gate = Square(0.85, color=k.GOLD, stroke_width=3).set_fill(k.GOLD, 0.15).rotate(np.pi / 4).move_to(LEFT * 1.9 + UP * y)
    gl = k.label(t("cổng\n(code)", "gate\n(code)"), 15, k.GOLD, bold=True).move_to(gate)
    sc.run(FadeOut(direct), FadeIn(gate), FadeIn(gl), GrowArrow(_arr(k, l1.get_right(), gate.get_left(), k.GOLD)),
           GrowArrow(_arr(k, gate.get_right(), l2.get_left(), k.GOLD)), run_time=0.5)
    sc.wait_until(sc.at(4))
    dot = _dot_travel(sc, k, [l1.get_center(), gate.get_center()], k.PINK, run_time=0.6)
    stop = k.label(t("không có mã đặt phòng → dừng", "no booking number → stop"), 22, k.PINK, bold=True).next_to(gate, DOWN, buff=0.35)
    sc.run(gate.animate.set_stroke(k.PINK).set_fill(k.PINK, 0.3), FadeIn(stop), run_time=0.4)
    sc.wait_until(sc.at(5))
    sc.run(FadeOut(dot), run_time=0.2)
    pros = VGroup(card(k, t("mỗi bước dễ hơn → chính xác hơn", "easier steps → more accurate"), k.GREEN, 22, 34),
                  card(k, t("đổi lại: chậm hơn chút", "cost: a bit slower"), k.ORANGE, 22, 24)).arrange(RIGHT, buff=0.4)
    pros.move_to(DOWN * 1.55)
    sc.run(FadeIn(pros, shift=UP * 0.15), run_time=0.5)
    sc.wait_until(sc.at(6))
    kw = k.label(t("Từ khóa: “trước tiên… sau đó…” · “lần nào cũng các bước giống nhau”",
                   "Keywords: “first… then…” · “always the same steps”"), 24, k.GOLD, bold=True, max_width=12.8)
    kw.move_to(DOWN * 2.95)
    sc.run(FadeIn(kw), run_time=0.4)


def routing(sc, s, k, lang="vi"):
    t = _tr(lang)
    heading(sc, k, t("Mẫu 2 · Routing (phân luồng)", "Pattern 2 · Routing"), 36)
    say = _captioner(sc, k)
    sc.wait_until(sc.at(1))
    say(t("như lễ tân hỏi bạn cần gì rồi chỉ đúng quầy", "like a receptionist pointing you to the right desk"), k.MUTED)
    sc.wait_until(sc.at(2))
    inp = k.label(t("Tin nhắn", "Message"), 24, k.MUTED, bold=True).move_to(LEFT * 6.0 + UP * 0.6)
    router = _box(k, "Router", t("model nhỏ, nhanh", "small, fast model"), k.GREEN, w=2.8, h=1.3).move_to(LEFT * 2.9 + UP * 0.6)
    hs = [_box(k, a, b, getattr(k, c), w=4.0, h=1.0, size=22, sub_size=17).move_to(RIGHT * 3.2 + UP * y)
          for (a, b, c), y in zip(((t("Hoàn tiền", "Refunds"), t("model mạnh", "strong model"), "PINK"),
                                   (t("Đổi phòng", "Room changes"), t("công cụ đặt phòng", "booking tools"), "GOLD"),
                                   (t("Câu hỏi thường gặp", "Common questions"), t("model nhỏ", "small model"), "ACCENT")),
                                  (2.0, 0.6, -0.8))]
    sc.run(FadeIn(inp), GrowArrow(_arr(k, inp.get_right(), router.get_left())), FadeIn(router), run_time=0.5)
    sc.run(*[GrowArrow(_arr(k, router.get_right(), h.get_left(), getattr(k, c), 3)) for h, c in zip(hs, ("PINK", "GOLD", "ACCENT"))],
           *[FadeIn(h, shift=LEFT * 0.15) for h in hs], run_time=0.6)
    sc.wait_until(sc.at(3))
    say(t("khi: các loại rõ ràng + phân loại được chính xác", "when: clear types + accurate classification"), k.GREEN)
    sc.wait_until(sc.at(4))
    cheap = k.label(t("rẻ hơn", "cheaper"), 22, k.GREEN, bold=True).next_to(hs[2], RIGHT, buff=0.15)
    sc.run(Indicate(hs[2], color=k.GREEN), FadeIn(cheap), run_time=0.6)
    sc.wait_until(sc.at(5))
    kw = bubble(k, t("“chỉnh prompt cho hoàn tiền lại làm hỏng phần trả lời FAQ”",
                     "“tuning the refund prompt breaks the FAQ answers”"), k.GOLD, 34, 22).move_to(LEFT * 1.6 + DOWN * 2.35)
    sc.run(FadeIn(kw, shift=UP * 0.15), run_time=0.5)
    sc.wait_until(sc.at(6))
    split = card(k, t("→ tách luồng", "→ split the flow"), k.GREEN, 24, 16).next_to(kw, RIGHT, buff=0.4)
    say(t("dấu hiệu của routing", "a routing signal"), k.GOLD)
    sc.run(FadeIn(split, shift=LEFT * 0.15), run_time=0.4)


def parallel(sc, s, k, lang="vi"):
    t = _tr(lang)
    head = heading(sc, k, t("Mẫu 3 · Parallelization (song song)", "Pattern 3 · Parallelization"), 36)
    sc.wait_until(sc.at(1))
    tl = k.label(t("CHIA PHẦN", "SECTIONING"), 24, k.PURPLE, bold=True).move_to(LEFT * 3.6 + UP * 2.6)
    tr_ = k.label(t("BỎ PHIẾU", "VOTING"), 24, k.PURPLE, bold=True).move_to(RIGHT * 3.6 + UP * 2.6)
    div = Line(UP * 2.9, DOWN * 2.6, color=k.MUTED, stroke_width=2).set_opacity(0.5)
    sc.run(FadeIn(tl), FadeIn(tr_), Create(div), run_time=0.4)

    sc.wait_until(sc.at(2))
    doc = _box(k, t("Hợp đồng dài", "Long contract"), None, k.MUTED, w=3.0, h=0.8, size=22).move_to(LEFT * 3.6 + UP * 1.6)
    parts = [_box(k, a, None, k.PURPLE, w=2.4, h=0.8, size=20).move_to(LEFT * 3.6 + RIGHT * dx + UP * 0.1)
             for a, dx in ((t("§ điều khoản hủy", "§ cancellation"), -1.4), (t("§ bảng giá", "§ rates"), 1.4))]
    merge = _box(k, t("gộp (code)", "merge (code)"), None, k.GOLD, w=2.6, h=0.8, size=20).move_to(LEFT * 3.6 + DOWN * 1.4)
    sc.run(FadeIn(doc), run_time=0.3)
    sc.run(*[GrowArrow(_arr(k, doc.get_bottom(), p.get_top(), k.PURPLE, 3)) for p in parts], *[FadeIn(p) for p in parts], run_time=0.4)
    sc.run(*[GrowArrow(_arr(k, p.get_bottom(), merge.get_top(), k.GOLD, 3)) for p in parts], FadeIn(merge), run_time=0.4)
    sc.wait_until(sc.at(3))
    sc.run(*[Indicate(p, color=k.PURPLE) for p in parts], run_time=0.7)
    same = k.label(t("cùng lúc", "at the same time"), 20, k.PURPLE, bold=True).move_to(LEFT * 3.6 + UP * 0.85)
    sc.run(FadeIn(same), run_time=0.3)

    sc.wait_until(sc.at(4))
    rev = _box(k, t("1 đánh giá", "1 review"), None, k.MUTED, w=3.0, h=0.8, size=22).move_to(RIGHT * 3.6 + UP * 1.6)
    tries = [_box(k, t(f"lần {i + 1}", f"run {i + 1}"), None, k.PURPLE, w=1.6, h=0.8, size=20)
             .move_to(RIGHT * (3.6 + (i - 1) * 1.9) + UP * 0.1) for i in range(3)]
    verdict = _box(k, t("2/3 → gắn cờ", "2 of 3 → flag"), None, k.PINK, w=2.6, h=0.8, size=20).move_to(RIGHT * 3.6 + DOWN * 1.4)
    sc.run(FadeIn(rev), *[FadeIn(x) for x in tries], *[GrowArrow(_arr(k, rev.get_bottom(), x.get_top(), k.PURPLE, 3)) for x in tries],
           run_time=0.5)
    sc.wait_until(sc.at(5))
    marks = [check(k, 0.35).next_to(tries[0], UP, buff=0.08).shift(RIGHT * 0.55),
             check(k, 0.35).next_to(tries[1], UP, buff=0.08).shift(RIGHT * 0.55),
             _xmark(k, 0.3, k.MUTED).next_to(tries[2], UP, buff=0.12).shift(RIGHT * 0.55)]
    marks[0].set_color(k.PINK)
    marks[1].set_color(k.PINK)
    sc.run(*[Create(m) for m in marks], run_time=0.5)
    sc.run(*[GrowArrow(_arr(k, x.get_bottom(), verdict.get_top(), k.PINK, 3)) for x in tries], FadeIn(verdict), run_time=0.4)
    sc.wait_until(sc.at(6))
    fast = k.label(t("→ nhanh hơn", "→ faster"), 26, k.GREEN, bold=True).move_to(LEFT * 3.6 + DOWN * 2.4)
    sure = k.label(t("→ đáng tin hơn", "→ more reliable"), 26, k.GREEN, bold=True).move_to(RIGHT * 3.6 + DOWN * 2.4)
    sc.run(FadeIn(fast), FadeIn(sure), run_time=0.4)

    sc.wait_until(sc.at(7))
    _wipe(sc, head)
    msg = _box(k, t("Tin nhắn của khách", "Guest message"), None, k.MUTED, w=3.4, h=1.0, size=24).move_to(LEFT * 4.2)
    ans = _box(k, t("Trả lời khách", "Answer the guest"), "LLM", k.ACCENT, w=3.6, h=1.1).move_to(RIGHT * 2.2 + UP * 1.2)
    scr = _box(k, t("Soát nội dung lạm dụng", "Screen for abuse"), "LLM", k.PINK, w=3.6, h=1.1).move_to(RIGHT * 2.2 + DOWN * 1.2)
    sc.run(FadeIn(msg), run_time=0.3)
    sc.run(GrowArrow(_arr(k, msg.get_right(), ans.get_left(), k.ACCENT)), GrowArrow(_arr(k, msg.get_right(), scr.get_left(), k.PINK)),
           FadeIn(ans), FadeIn(scr), run_time=0.6)
    both = k.label(t("chạy cùng lúc", "run at once"), 22, k.PURPLE, bold=True).move_to(LEFT * 0.6 + UP * 0.0)
    sc.run(FadeIn(both), run_time=0.3)
    sc.wait_until(sc.at(8))
    g = card(k, t("= rào chắn chạy song song", "= a guardrail running in parallel"), k.GOLD, 28, 34).move_to(DOWN * 2.9)
    sc.run(FadeIn(g, shift=UP * 0.15), Indicate(scr, color=k.PINK), run_time=0.6)


def orchestrator(sc, s, k, lang="vi"):
    t = _tr(lang)
    heading(sc, k, t("Mẫu 4 · Orchestrator–workers", "Pattern 4 · Orchestrator–workers"), 36)
    say = _captioner(sc, k)
    sc.wait_until(sc.at(1))
    say(t("không đoán trước việc con: tùy từng yêu cầu", "subtasks can't be predicted: they depend on the request"), k.ORANGE)
    sc.wait_until(sc.at(2))
    req = bubble(k, t("“Tổ chức đám cưới cho 60 khách”", "“Host a wedding for 60 guests”"), k.MUTED, 16, 22).move_to(LEFT * 5.0 + UP * 1.6)
    orch = _box(k, "Orchestrator · Claude", t("chia việc con lúc đang chạy", "decides subtasks at run time"), k.ORANGE,
                w=4.4, h=1.2).move_to(RIGHT * 0.8 + UP * 1.6)
    sc.run(FadeIn(req), FadeIn(orch), GrowArrow(_arr(k, req.get_right(), orch.get_left())), run_time=0.6)

    def workers(names, tag):
        ws = VGroup(*[_box(k, n, "worker", k.GOLD, w=2.6, h=1.0, size=20, sub_size=15) for n in names]).arrange(RIGHT, buff=0.3)
        ws.move_to(RIGHT * 0.8 + DOWN * 0.5)
        lab = k.label(tag, 22, k.MUTED, bold=True).next_to(ws, LEFT, buff=0.35)
        arrs = VGroup(*[_arr(k, orch.get_bottom(), w.get_top(), k.ORANGE, 3) for w in ws])
        return VGroup(ws, lab, arrs)

    sc.wait_until(sc.at(3))
    a = workers([t("phòng", "rooms"), t("xe đưa đón", "transfers")], t("Đơn A", "Order A"))
    sc.run(FadeIn(a[1]), *[GrowArrow(x) for x in a[2]], *[FadeIn(w, shift=DOWN * 0.15) for w in a[0]], run_time=0.6)
    sc.wait_until(sc.at(4))
    b = workers([t("phòng tiệc", "banquet hall"), t("thực đơn", "menu"), t("thư mời visa", "visa letters")], t("Đơn B", "Order B"))
    sc.run(FadeOut(a), run_time=0.3)
    sc.run(FadeIn(b[1]), *[GrowArrow(x) for x in b[2]], *[FadeIn(w, shift=DOWN * 0.15) for w in b[0]], run_time=0.6)
    sc.wait_until(sc.at(5))
    syn = _box(k, t("Tổng hợp", "Synthesize"), None, k.GREEN, w=3.0, h=0.8, size=22).move_to(RIGHT * 0.8 + DOWN * 2.2)
    sc.run(*[GrowArrow(_arr(k, w.get_bottom(), syn.get_top(), k.GREEN, 3)) for w in b[0]], FadeIn(syn), run_time=0.5)
    say(t("Claude tự quyết việc con · giao worker · gộp kết quả", "Claude decides subtasks · hands them out · combines"), k.ORANGE)


def evaluator(sc, s, k, lang="vi"):
    t = _tr(lang)
    heading(sc, k, t("Mẫu 5 · Evaluator–optimizer", "Pattern 5 · Evaluator–optimizer"), 36)
    say = _captioner(sc, k)
    sc.wait_until(sc.at(1))
    say(t("một bên viết, một bên chấm, như biên tập viên", "one writes, one grades, like an editor"), k.MUTED)
    sc.wait_until(sc.at(2))
    gen = _box(k, t("Bên viết", "Generator"), t("quảng cáo tiếng Hàn", "Korean ad copy"), k.ACCENT, w=3.6, h=1.4).move_to(LEFT * 3.9 + UP * 0.6)
    ev = _box(k, t("Bên chấm", "Evaluator"), t("checklist giọng thương hiệu", "brand-voice checklist"), k.PINK, w=3.6, h=1.4)
    ev.move_to(RIGHT * 3.9 + UP * 0.6)
    fwd = _arr(k, gen.get_right() + UP * 0.35, ev.get_left() + UP * 0.35, k.ACCENT)
    back = _arr(k, ev.get_left() + DOWN * 0.35, gen.get_right() + DOWN * 0.35, k.PINK)
    lf = k.label(t("bản nháp", "draft"), 20, k.ACCENT).next_to(fwd, UP, buff=0.1)
    lb = k.label(t("góp ý cụ thể", "specific feedback"), 20, k.PINK).next_to(back, DOWN, buff=0.1)
    sc.run(FadeIn(gen), FadeIn(ev), run_time=0.4)
    sc.run(GrowArrow(fwd), FadeIn(lf), run_time=0.4)
    sc.run(GrowArrow(back), FadeIn(lb), run_time=0.4)
    rounds = k.label(t("vòng 1", "round 1"), 26, k.GOLD, bold=True).move_to(UP * 2.4)
    sc.run(FadeIn(rounds), run_time=0.2)
    for n in (2, 3):
        nxt = k.label(t(f"vòng {n}", f"round {n}"), 26, k.GOLD, bold=True).move_to(rounds)
        sc.run(Indicate(fwd, color=k.GOLD), run_time=0.4)
        sc.run(FadeOut(rounds), FadeIn(nxt), Indicate(back, color=k.GOLD), run_time=0.4)
        rounds = nxt
    sc.wait_until(sc.at(3))
    say(t("khi: tiêu chí chấm rõ + sửa nhiều vòng tốt lên thật", "when: a clear grading bar + rounds really help"), k.GREEN)
    sc.wait_until(sc.at(4))
    cap = card(k, t("LUÔN giới hạn số vòng · vd tối đa 3", "ALWAYS cap the rounds · e.g. max 3"), k.GOLD, 24, 40).move_to(DOWN * 1.9)
    ok = VGroup(check(k, 0.4), k.label(t("đạt", "pass"), 22, k.GREEN, bold=True)).arrange(RIGHT, buff=0.15).next_to(ev, DOWN, buff=0.5)
    sc.run(FadeIn(cap, shift=UP * 0.15), FadeIn(ok), run_time=0.5)
    sc.wait_until(sc.at(5))
    say(t("biên tập viên khó tính + không giới hạn → chạy mãi", "picky editor + no cap → runs forever"), k.PINK)


def confusion(sc, s, k, lang="vi"):
    t = _tr(lang)
    heading(sc, k, t("Bẫy kinh điển: song song hay orchestrator?", "Classic trap: parallel or orchestrator?"), 34)
    sc.wait_until(sc.at(1))
    left = _box(k, t("Song song", "Parallelization"), None, k.PURPLE, w=5.6, h=0.8, size=26).move_to(LEFT * 3.4 + UP * 2.2)
    right = _box(k, "Orchestrator–workers", None, k.ORANGE, w=5.6, h=0.8, size=26).move_to(RIGHT * 3.4 + UP * 2.2)
    code = code_card(k, [t('viec = ["huy", "gia"]   # viết sẵn', 'jobs = ["cancel", "rates"]  # fixed')], k.PURPLE, 20)
    code.next_to(left, DOWN, buff=0.3)
    think = bubble(k, t("Claude: đơn này cần những việc gì?", "Claude: what does this order need?"), k.ORANGE, 24, 20)
    think.next_to(right, DOWN, buff=0.3)
    sc.run(FadeIn(left), FadeIn(right), FadeIn(code), FadeIn(think), run_time=0.6)

    def row(x, color):
        ws = VGroup(*[RoundedRectangle(corner_radius=0.1, width=1.2, height=0.6, color=color, stroke_width=3)
                      .set_fill(color, 0.15) for _ in range(3)]).arrange(RIGHT, buff=0.3).move_to(RIGHT * x + DOWN * 0.5)
        return ws

    lw, rw = row(-3.4, k.PURPLE), row(3.4, k.ORANGE)
    same = k.label(t("cả hai: chia việc, làm cùng lúc", "both: split work, run it at once"), 22, k.MUTED).move_to(DOWN * 1.35)
    sc.run(FadeIn(lw), FadeIn(rw), FadeIn(same), run_time=0.5)
    sc.wait_until(sc.at(2))
    ask = k.label(t("AI CHIA VIỆC?", "WHO SPLITS THE WORK?"), 40, k.GOLD, bold=True).move_to(DOWN * 2.3)
    sc.run(FadeOut(same), Write(ask), run_time=0.6)
    sc.wait_until(sc.at(3))
    la = card(k, t("code chia sẵn → song song", "code splits it → parallel"), k.PURPLE, 22, 34).move_to(LEFT * 3.4 + DOWN * 3.2)
    sc.run(FadeIn(la, shift=UP * 0.1), Indicate(code, color=k.PURPLE), run_time=0.5)
    sc.wait_until(sc.at(4))
    ra = card(k, t("Claude chia → orchestrator", "Claude splits it → orchestrator"), k.ORANGE, 22, 34).move_to(RIGHT * 3.4 + DOWN * 3.2)
    sc.run(FadeIn(ra, shift=UP * 0.1), Indicate(think, color=k.ORANGE), run_time=0.5)


# ── Agent ────────────────────────────────────────────────────
def agent_intro(sc, s, k, lang="vi"):
    t = _tr(lang)
    heading(sc, k, t("Bậc 3 · Agent", "Rung 3 · Agent"))
    sc.wait_until(sc.at(1))
    c1 = card(k, t("bài toán mở · không biết trước số bước", "open problem · unknown number of steps"), k.PINK, 22, 40)
    c2 = card(k, t("phản hồi thật từ môi trường", "real feedback from the environment"), k.GREEN, 22, 32)
    VGroup(c1, c2).arrange(RIGHT, buff=0.4).move_to(UP * 2.4)
    sc.run(FadeIn(c1, shift=UP * 0.1), run_time=0.4)
    sc.wait_until(sc.at(2))
    sc.run(FadeIn(c2, shift=UP * 0.1), run_time=0.4)
    sc.wait_until(sc.at(3))
    closed = _box(k, t("Khách sạn A", "Hotel A"), t("đóng cửa vì lũ", "closed by flood"), k.MUTED, w=3.0, h=1.3).move_to(LEFT * 4.6 + UP * 0.2)
    waves = VGroup(*[FunctionGraph(lambda x: 0.09 * np.sin(5 * x), x_range=[-1.5, 1.5], color=k.ACCENT, stroke_width=4)
                     .move_to(closed.get_bottom() + DOWN * (0.25 + 0.2 * i)) for i in range(3)])
    sc.run(FadeIn(closed), Create(waves), run_time=0.7)
    sc.wait_until(sc.at(4))
    guests = card(k, t("38 khách", "38 guests"), k.GOLD, 26, 12).move_to(LEFT * 0.9 + UP * 0.2)
    others = [_box(k, n, t("phòng tương đương + xe", "equal room + transfer"), k.GREEN, w=3.6, h=0.95, size=22, sub_size=16)
              .move_to(RIGHT * 4.3 + UP * y) for n, y in ((t("Khách sạn B", "Hotel B"), 1.3), (t("Khách sạn C", "Hotel C"), 0.1),
                                                           (t("Khách sạn D", "Hotel D"), -1.1))]
    sc.run(GrowArrow(_arr(k, closed.get_right(), guests.get_left(), k.GOLD)), FadeIn(guests), run_time=0.4)
    sc.run(*[GrowArrow(_arr(k, guests.get_right(), o.get_left(), k.GREEN, 3)) for o in others], *[FadeIn(o) for o in others], run_time=0.6)
    sc.wait_until(sc.at(5))
    goal = card(k, t("Một MỤC TIÊU, không phải một kịch bản", "A GOAL, not a script"), k.PINK, 26, 40).move_to(DOWN * 2.6)
    sc.run(FadeIn(goal, shift=UP * 0.15), run_time=0.4)
    sc.wait_until(sc.at(6))
    qs = VGroup(*[k.label("?", 30, k.GOLD, bold=True).next_to(o, RIGHT, buff=0.12) for o in others])
    note = k.label(t("số bước tùy tình trạng phòng, chỉ biết khi làm", "steps depend on availability, known only once you start"),
                   22, k.GOLD).next_to(goal, DOWN, buff=0.2)
    sc.run(FadeIn(qs), FadeIn(note), run_time=0.4)


def agent_loop(sc, s, k, lang="vi"):
    t = _tr(lang)
    heading(sc, k, t("Vòng lặp agent", "The agent loop"))
    goal = k.label(t("Mục tiêu: chuyển 38 khách", "Goal: rebook 38 guests"), 24, k.GOLD, bold=True).move_to(UP * 2.75)
    sc.run(FadeIn(goal), run_time=0.3)
    cx, cy = -2.3, -0.1
    spec = [(t("Lập kế hoạch", "Plan"), t("Claude suy nghĩ", "Claude reasons"), k.ORANGE, (0, 1.55)),
            (t("Hành động", "Act"), t("gọi công cụ", "call a tool"), k.GREEN, (2.35, 0)),
            (t("Quan sát", "Observe"), t("kết quả thật", "real result"), k.ACCENT, (0, -1.55)),
            (t("Xong chưa?", "Done?"), None, k.GOLD, (-2.35, 0))]
    nodes = [_box(k, a, b, c, w=2.6, h=0.95, size=22, sub_size=16).move_to(RIGHT * (cx + dx) + UP * (cy + dy))
             for a, b, c, (dx, dy) in spec]
    plan, act, obs, done_n = nodes
    sc.wait_until(sc.at(1))
    sc.run(FadeIn(plan, scale=0.9), run_time=0.45)
    sc.wait_until(sc.at(2))
    tool_note = k.label(t("tìm phòng trống · giữ phòng", "find free rooms · hold a room"), 20, k.GREEN).move_to(RIGHT * 4.3 + UP * 1.9)
    sc.run(FadeIn(act, scale=0.9), GrowArrow(_arr(k, plan.get_right(), act.get_top(), k.GREEN, 3)), FadeIn(tool_note), run_time=0.45)
    sc.wait_until(sc.at(3))
    sc.run(FadeIn(obs, scale=0.9), GrowArrow(_arr(k, act.get_bottom(), obs.get_right(), k.ACCENT, 3)), run_time=0.45)
    r1 = VGroup(check(k, 0.35), k.label(t("đã giữ phòng", "room held"), 22, k.GREEN, bold=True)).arrange(RIGHT, buff=0.15)
    r2 = VGroup(_xmark(k, 0.3), k.label(t("hết phòng hướng biển", "no sea-view rooms left"), 22, k.PINK, bold=True)).arrange(RIGHT, buff=0.15)
    VGroup(r1, r2).arrange(DOWN, aligned_edge=LEFT, buff=0.25).move_to(RIGHT * 4.3 + UP * 0.6)
    sc.run(FadeIn(r1, shift=LEFT * 0.1), run_time=0.3)
    sc.run(FadeIn(r2, shift=LEFT * 0.1), run_time=0.3)
    sc.wait_until(sc.at(4))
    sc.run(FadeIn(done_n, scale=0.9), GrowArrow(_arr(k, obs.get_left(), done_n.get_bottom() + RIGHT * 0.4, k.GOLD, 3)), run_time=0.45)
    sc.wait_until(sc.at(5))
    again = _arr(k, done_n.get_top(), plan.get_left(), k.ORANGE, 3)
    ag_l = k.label(t("chưa", "no"), 18, k.ORANGE, bold=True).next_to(again.get_center(), LEFT, buff=0.2)
    report = _box(k, t("Báo cáo", "Report"), None, k.GREEN, w=2.0, h=0.75, size=22).move_to(LEFT * 5.7 + DOWN * 2.4)
    done = _arr(k, done_n.get_bottom() + LEFT * 0.8, report.get_top(), k.GREEN, 3)
    dn_l = k.label(t("xong", "yes"), 18, k.GREEN, bold=True).next_to(done.get_center(), RIGHT, buff=0.15)
    sc.run(GrowArrow(again), FadeIn(ag_l), run_time=0.4)
    sc.run(GrowArrow(done), FadeIn(dn_l), FadeIn(report), run_time=0.4)
    sc.wait_until(sc.at(6))
    say = _captioner(sc, k)
    say(t("phản hồi thật từ môi trường giúp agent chạy được", "real feedback from the environment makes it work"), k.GREEN)
    sc.wait_until(sc.at(7))
    say(t("nhưng: lỗi cộng dồn", "but: errors compound"), k.PINK)
    sc.wait_until(sc.at(8))
    err = Circle(radius=0.08, stroke_width=0).set_fill(k.PINK, 0.9).move_to(nodes[0].get_top() + UP * 0.15)
    sc.run(FadeIn(err), run_time=0.2)
    for i, n in enumerate((nodes[1], nodes[2], nodes[3], nodes[0])):
        sc.run(err.animate.move_to(n.get_center()).scale(1.6), run_time=0.4)
    sc.wait_until(sc.at(9))
    brake = card(k, t("phanh = một phần của thiết kế", "brakes = part of the design"), k.GOLD, 24, 30)
    brake.to_edge(RIGHT, buff=0.5).set_y(-1.4)
    sc.run(FadeIn(brake, shift=UP * 0.1), run_time=0.4)


_BRAKES = [("Số vòng tối đa", "Max loops", "dừng dù chưa xong", "stop even if unfinished"),
           ("Ngân sách token", "Token budget", "giới hạn chữ = giới hạn tiền", "cap on text = cap on money"),
           ("Sandbox", "Sandbox", "chạy trên bản sao dữ liệu", "run on a copy of the data"),
           ("Người duyệt", "Human approval", "trước việc tốn kém, không hoàn tác", "before costly, irreversible steps"),
           ("Quyền tối thiểu", "Least privilege", "công cụ chỉ đủ quyền cần", "tools get only what they need"),
           ("Trace đầy đủ", "Full trace", "ghi lại mọi bước", "every step recorded")]


def brakes(sc, s, k, lang="vi"):
    t = _tr(lang)
    heading(sc, k, t("Sáu cái phanh của agent", "Six brakes for an agent"))
    cells = VGroup(*[_box(k, f"{i + 1} · {t(a, b)}", t(c, d), k.GOLD, w=4.1, h=1.3, size=24, sub_size=18)
                     for i, (a, b, c, d) in enumerate(_BRAKES)])
    cells.arrange_in_grid(rows=2, cols=3, buff=(0.35, 0.4)).move_to(UP * 0.6)
    for i, c in enumerate(cells):
        sc.wait_until(sc.at(1 + i))
        sc.run(FadeIn(c, shift=UP * 0.12), run_time=0.35)
    sc.wait_until(sc.at(7))
    sumc = card(k, t("Agent: đổi chi phí + độ dự đoán lấy linh hoạt · lỗi cộng dồn",
                     "Agents trade cost + predictability for flexibility · errors compound"), k.PINK, 22, 70).move_to(DOWN * 1.95)
    sc.run(FadeIn(sumc, shift=UP * 0.12), run_time=0.4)
    sc.wait_until(sc.at(8))
    use = k.label(t("Chỉ dùng khi đáng · thử thật kỹ trước", "Use only when worth it · test thoroughly first"), 26, k.GREEN, bold=True)
    use.move_to(DOWN * 3.05)
    sc.run(FadeIn(use), run_time=0.4)


# ── Chọn mẫu ─────────────────────────────────────────────────
def decision(sc, s, k, lang="vi"):
    t = _tr(lang)
    heading(sc, k, t("Chọn bậc nào, mẫu nào?", "Which rung, which pattern?"), 34)
    sc.wait_until(sc.at(1))
    rule = k.label(t("hỏi theo thứ tự · câu “có” đầu tiên quyết định", "ask in order · the first “yes” decides"), 20, k.MUTED)
    rule.move_to(UP * 3.0)
    sc.run(FadeIn(rule), run_time=0.3)
    ys = [2.2, 1.1, 0.0, -1.1, -2.2]
    qx, rx = -3.7, 2.7
    qtexts = [t("1 lần gọi tốt có đủ?", "Is one good call enough?"), t("Biết trước các bước?", "Steps known in advance?"),
              t("Đầu vào chia loại riêng?", "Separate input types?"), t("Phần độc lập / bỏ phiếu?", "Independent parts / votes?"),
              t("Có chuẩn chất lượng rõ?", "A clear quality bar?")]
    qs = [card(k, x, k.MUTED, 20, 30, min_w=4.6, pad=0.3).move_to(RIGHT * qx + UP * y) for x, y in zip(qtexts, ys)]

    def res(text, color, x=rx, y=0.0, w=4.2):
        return card(k, text, color, 20, 34, min_w=w, pad=0.3).move_to(RIGHT * x + UP * y)

    def yes_arrow(q, r, word="có", color=None):
        a = _arr(k, q.get_right(), r.get_left(), color or k.GREEN, 3)
        lab = k.label(t(word, {"có": "yes", "không": "no"}[word]), 16, color or k.GREEN, bold=True).next_to(a, UP, buff=0.05)
        return VGroup(a, lab)

    def down_arrow(q1_, q2_, word):
        a = _arr(k, q1_.get_bottom(), q2_.get_top(), k.MUTED, 3)
        lab = k.label(t(word, {"có": "yes", "không": "no"}[word]), 16, k.MUTED, bold=True).next_to(a, RIGHT, buff=0.1)
        return VGroup(a, lab)

    sc.wait_until(sc.at(2))
    sc.run(FadeIn(qs[0]), run_time=0.3)
    sc.wait_until(sc.at(3))
    r0 = res("Augmented LLM", k.ACCENT, y=ys[0])
    sc.run(FadeIn(yes_arrow(qs[0], r0)), FadeIn(r0), run_time=0.4)
    sc.wait_until(sc.at(4))
    sc.run(FadeIn(down_arrow(qs[0], qs[1], "không")), FadeIn(qs[1]), run_time=0.4)
    sc.wait_until(sc.at(5))
    r_or = res(t("chia 1 lượt → Orchestrator", "split once → Orchestrator"), k.ORANGE, x=0.9, y=ys[1] + 0.05, w=3.3)
    r_or.scale(0.92).move_to(RIGHT * 1.2 + UP * ys[1])
    sc.run(FadeIn(yes_arrow(qs[1], r_or, "không", k.ORANGE)), FadeIn(r_or), run_time=0.4)
    sc.wait_until(sc.at(6))
    r_ag = res(t("vừa làm vừa xem → Agent", "act and observe → Agent"), k.PINK, w=3.3).scale(0.92)
    r_ag.next_to(r_or, RIGHT, buff=0.25)
    sc.run(FadeIn(r_ag), run_time=0.4)
    sc.wait_until(sc.at(7))
    sc.run(FadeIn(down_arrow(qs[1], qs[2], "có")), run_time=0.3)
    labels = [("Routing", k.GREEN), (t("Song song", "Parallelization"), k.PURPLE), ("Evaluator–optimizer", k.PINK)]
    for i, (name, color) in enumerate(labels):
        sc.wait_until(sc.at(8 + 2 * i))
        anims = [FadeIn(qs[2 + i])]
        if i:
            anims.append(FadeIn(down_arrow(qs[1 + i], qs[2 + i], "không")))
        sc.run(*anims, run_time=0.3)
        sc.wait_until(sc.at(9 + 2 * i))
        r = res(name, color, y=ys[2 + i])
        sc.run(FadeIn(yes_arrow(qs[2 + i], r)), FadeIn(r), run_time=0.4)
    sc.wait_until(sc.at(14))
    last = card(k, "Prompt chaining", k.ACCENT, 20, 30, min_w=4.6, pad=0.3).move_to(RIGHT * qx + DOWN * 3.3)
    sc.run(FadeIn(down_arrow(qs[4], last, "không")), FadeIn(last), run_time=0.4)


def apply_cases(sc, s, k, lang="vi"):
    t = _tr(lang)
    heading(sc, k, t("Thử áp dụng", "Let's try it"))
    cases = [(t("“Có kèm bữa sáng không?” theo chính sách", "“Is breakfast included?” per policy"), "Augmented LLM", k.ACCENT),
             (t("Hoàn tiền + đổi phòng + FAQ chung một hộp thư", "Refunds + room changes + FAQs in one inbox"), "Routing", k.GREEN),
             (t("Gói cưới riêng cho 60 khách", "Custom wedding package, 60 guests"), "Orchestrator–workers", k.ORANGE),
             (t("Chuyển 38 khách sau trận lũ", "Rebook 38 guests after the flood"), "Agent", k.PINK)]
    for i, (text, name, color) in enumerate(cases):
        sc.wait_until(sc.at(1 + i))
        y = 1.7 - i * 1.25
        c = card(k, text, k.MUTED, 22, 44, bold=False, min_w=7.0, pad=0.35).move_to(LEFT * 2.6 + UP * y)
        r = card(k, name, color, 24, 24, min_w=3.6, pad=0.35).move_to(RIGHT * 4.6 + UP * y)
        sc.run(FadeIn(c, shift=RIGHT * 0.1), run_time=0.3)
        sc.run(GrowArrow(_arr(k, c.get_right(), r.get_left(), color, 3)), FadeIn(r), run_time=0.35)


def principles(sc, s, k, lang="vi"):
    t = _tr(lang)
    heading(sc, k, t("Cái giá khi leo bậc", "The price of climbing"))
    cols = ["Augmented", "Workflow", "Agent"]
    rows = [(t("chi phí", "cost"), [1, 3, 5], k.PINK), (t("độ trễ", "latency"), [1, 3, 5], k.ORANGE),
            (t("khó đoán", "unpredictability"), [1, 2, 5], k.GOLD), (t("linh hoạt", "flexibility"), [1, 3, 5], k.GREEN)]
    xs = [-0.8, 2.2, 5.2]
    hdr = VGroup(*[k.label(c, 24, k.INK, bold=True).move_to(RIGHT * x + UP * 2.2) for c, x in zip(cols, xs)])
    sc.run(FadeIn(hdr), run_time=0.3)
    for j, (name, vals, color) in enumerate(rows):
        y = 1.3 - j * 0.85
        lab = k.label(name, 24, color, bold=True).move_to(LEFT * 4.6 + UP * y)
        dots = VGroup()
        for x, v in zip(xs, vals):
            for d in range(5):
                c = Circle(radius=0.11, color=color, stroke_width=2).move_to(RIGHT * (x - 0.56 + d * 0.28) + UP * y)
                if d < v:
                    c.set_fill(color, 1)
                dots.add(c)
        sc.run(FadeIn(lab), FadeIn(dots), run_time=0.3)
    note = k.label(t("thang minh họa, không phải số đo", "illustrative scale, not measurements"), 20, k.MUTED).move_to(DOWN * 2.3)
    sc.run(FadeIn(note), run_time=0.3)
    sc.wait_until(sc.at(1))
    _wipe(sc)
    heading(sc, k, t("Ba nguyên tắc · hướng dẫn agent của Anthropic", "Three principles · Anthropic's agent guide"), 34)
    items = [(t("Giữ đơn giản", "Keep it simple"), t("bắt đầu đơn giản nhất, chỉ thêm phức tạp khi chứng minh được",
                                                      "start simplest, add complexity only when it's proven"), k.GREEN),
             (t("Minh bạch", "Be transparent"), t("cho thấy các bước lập kế hoạch để người theo dõi, sửa được",
                                                  "show planning steps so people can follow and fix"), k.ACCENT),
             (t("Chăm chút công cụ", "Craft your tools"), t("mô tả và kiểm thử công cụ kỹ như viết prompt",
                                                           "document and test tools as carefully as prompts"), k.GOLD)]
    for i, (title, body, color) in enumerate(items):
        sc.wait_until(sc.at(2 + i))
        box = RoundedRectangle(corner_radius=0.2, width=4.0, height=3.2, color=color, stroke_width=3).set_fill(color, 0.1)
        box.move_to(RIGHT * (i - 1) * 4.3 + DOWN * 0.3)
        num = k.label(str(i + 1), 44, color, bold=True).move_to(box.get_top() + DOWN * 0.5)
        tt = k.label(title, 26, k.INK, bold=True, max_width=3.6).next_to(num, DOWN, buff=0.15)
        bd = k.label(body, 20, k.MUTED, width_chars=24, max_width=3.6).next_to(tt, DOWN, buff=0.2)
        sc.run(FadeIn(VGroup(box, num, tt, bd), shift=UP * 0.15), run_time=0.45)


def framework_trap(sc, s, k, lang="vi"):
    t = _tr(lang)
    tag = k.label(t("BẪY TRONG ĐỀ", "EXAM TRAP"), 24, k.PINK, bold=True).to_corner(UP + LEFT, buff=0.5)
    claim = bubble(k, t("“Dùng framework multi-agent để thiết kế khỏi lỗi thời”", "“Use a multi-agent framework so it's future-proof”"),
                   k.MUTED, 44, 26).move_to(UP * 2.3)
    sc.run(FadeIn(tag), FadeIn(claim, shift=UP * 0.15), run_time=0.5)
    sc.wait_until(sc.at(1))
    you = _box(k, t("Code của bạn", "Your code"), None, k.ACCENT, w=3.8, h=0.8, size=22).move_to(LEFT * 3.4 + UP * 0.6)
    fw = _box(k, "Framework", t("thêm một lớp", "an extra layer"), k.MUTED, w=4.6, h=1.0, size=22).move_to(LEFT * 3.4 + DOWN * 0.6)
    raw = _box(k, t("prompt + phản hồi thật", "real prompts + responses"), None, k.ORANGE, w=3.8, h=0.8, size=20)
    raw.move_to(LEFT * 3.4 + DOWN * 1.85)
    sc.run(FadeIn(you), FadeIn(fw), FadeIn(raw), run_time=0.5)
    hide = k.label(t("bị che", "hidden"), 20, k.PINK, bold=True).next_to(raw, RIGHT, buff=0.2)
    sc.run(raw.animate.set_opacity(0.3), FadeIn(hide), run_time=0.5)
    sc.wait_until(sc.at(2))
    when = card(k, t("cần gỡ lỗi · cần kiểm soát", "debugging · control"), k.GOLD, 22, 30).move_to(RIGHT * 3.4 + UP * 0.6)
    code = code_card(k, ["client.messages.create(", "    model=...,", "    system=...,", "    messages=[...])"], k.GREEN, 20)
    code.move_to(RIGHT * 3.4 + DOWN * 1.0)
    lab = k.label(t("→ gọi API trực tiếp", "→ call the API directly"), 24, k.GREEN, bold=True).next_to(code, DOWN, buff=0.25)
    sc.run(FadeIn(when), run_time=0.3)
    sc.run(FadeIn(code, shift=UP * 0.1), FadeIn(lab), run_time=0.5)


def recap(sc, s, k, lang="vi"):
    t = _tr(lang)
    heading(sc, k, t("Tóm lại", "Summary"))
    items = [t("3 bậc: augmented LLM · workflow · agent — ai chọn bước tiếp?", "3 rungs: augmented LLM · workflow · agent — who picks the next step?"),
             t("5 mẫu: nối chuỗi · phân luồng · song song · điều phối · viết–chấm", "5 patterns: chain · route · parallel · orchestrate · write–grade"),
             t("Agent cho bài toán mở · luôn kèm phanh", "Agents for open problems · always with brakes"),
             t("Chỉ leo bậc khi đo được là tốt hơn", "Climb only when you can measure the gain")]
    rows = VGroup(*[VGroup(check(k, 0.4), k.label(x, 26, k.INK, bold=True, max_width=11.8)).arrange(RIGHT, buff=0.35) for x in items])
    rows.arrange(DOWN, aligned_edge=LEFT, buff=0.5).move_to(DOWN * 0.3)
    for i, r in enumerate(rows):
        sc.wait_until(sc.at(i + 1))
        sc.run(Create(r[0]), FadeIn(r[1], shift=RIGHT * 0.1), run_time=0.4)


def practice_intro(sc, s, k, lang="vi"):
    _e1.practice_intro(sc, s, k, lang)


# ── Luyện đề ─────────────────────────────────────────────────
def _notes(sc, k, opts, items, start_at, first_buff=0.35):
    """Lần lượt làm mờ đáp án sai và ghi lý do bên dưới."""
    prev = opts
    for n, (dim, text, color) in enumerate(items):
        sc.wait_until(sc.at(start_at + n))
        note = k.label(text, 22, color, max_width=12.6).next_to(prev, DOWN, buff=first_buff if prev is opts else 0.15)
        note.align_to(opts, LEFT).shift(RIGHT * 0.2)
        sc.run(*[opts[i].animate.set_opacity(0.35) for i in dim], FadeIn(note), run_time=0.4)
        prev = note


def q1(sc, s, k, lang="vi"):
    t = _tr(lang)
    qn, q, opts = _question(sc, k, 1,
        t("Một agent tự chủ tóm tắt mỗi email khiếu nại thành 3 gạch đầu dòng. Nó tốn gấp 5 lần dự kiến, và độ dài bản tóm tắt mỗi lần một khác. Nó chỉ cần đọc đúng email đó. Nên làm gì?",
          "An autonomous agent summarizes each complaint email into 3 bullets. It costs 5× the budget, and summary length varies run to run. It only needs that one email. What should they do?"),
        [t("Thêm agent thứ hai để soát bản tóm tắt", "Add a second agent to review the summaries"),
         t("Thay bằng 1 lần gọi, prompt rõ ràng + vài ví dụ mẫu", "Replace it with one call, a clear prompt + a few examples"),
         t("Đổi sang mô hình lớn nhất", "Switch to the largest model"),
         t("Tăng số vòng tối đa của agent", "Raise the agent's maximum loops")],
        t("MỘT ĐÁP ÁN", "SINGLE ANSWER"))
    sc.run(FadeIn(qn), run_time=0.3)
    sc.wait_until(sc.at(1))
    sc.run(FadeIn(q), run_time=0.5)
    for i, o in enumerate(opts):
        sc.wait_until(sc.at(5 + i))
        sc.run(FadeIn(o, shift=UP * 0.1), run_time=0.3)
    sc.wait_until(sc.at(9))
    _mark(sc, k, opts, [1])
    _notes(sc, k, opts, [([], t("bước đã biết, lần nào cũng giống → tự chủ chỉ thêm chi phí, dao động",
                                "steps known and identical → autonomy only adds cost and variation"), k.GREEN),
                         ([0, 2], t("A, C: tốn thêm, không chạm gốc vấn đề", "A, C: cost more, miss the root cause"), k.PINK),
                         ([3], t("D: agent chạy còn lâu hơn", "D: the agent runs even longer"), k.PINK)], 10)


def q2(sc, s, k, lang="vi"):
    t = _tr(lang)
    qn, q, opts = _question(sc, k, 2,
        t("Mỗi đánh giá mới cần đúng 3 việc: dịch, gắn nhãn chủ đề, chấm mức hài lòng. Ba việc độc lập, cần kết quả nhanh. Mẫu nào phù hợp nhất?",
          "Every new review needs exactly 3 things: translation, a topic label, a satisfaction score. The tasks are independent; results are needed fast. Best pattern?"),
        [t("Nối chuỗi ba bước", "Chain the three steps"),
         t("Chạy song song 3 lần gọi, gộp bằng code", "Run 3 calls in parallel, merge in code"),
         "Orchestrator–workers", "Evaluator–optimizer"],
        t("MỘT ĐÁP ÁN", "SINGLE ANSWER"))
    sc.run(FadeIn(qn), run_time=0.3)
    sc.wait_until(sc.at(1))
    sc.run(FadeIn(q), run_time=0.5)
    for i, o in enumerate(opts):
        sc.wait_until(sc.at(4 + i))
        sc.run(FadeIn(o, shift=UP * 0.1), run_time=0.3)
    sc.wait_until(sc.at(8))
    _mark(sc, k, opts, [1])
    _notes(sc, k, opts, [([], t("việc con biết trước + độc lập → chạy cùng lúc nhanh nhất", "known, independent subtasks → run at once"), k.GREEN),
                         ([2], t("C: bẫy kinh điển · không cần Claude chia việc", "C: the classic trap · no need for Claude to split"), k.PINK),
                         ([0, 3], t("A: đúng nhưng chậm · D: không có vòng chấm sửa", "A: right but slower · D: no grading loop"), k.PINK)], 9)


def q3(sc, s, k, lang="vi"):
    t = _tr(lang)
    qn, q, opts = _question(sc, k, 3,
        t("Một agent tự xếp lại phòng khi hệ thống bị đặt trùng, và có quyền hủy đặt phòng. Hai biện pháp nào quan trọng nhất trước khi chạy thật?",
          "An agent reassigns rooms after double bookings and may cancel bookings. Which two controls matter most before go-live?"),
        [t("Thử kỹ trong sandbox với bản sao dữ liệu", "Test thoroughly in a sandbox with a data copy"),
         t("System prompt dài hơn, dặn thật cẩn thận", "A longer system prompt urging great care"),
         t("Người duyệt trước mọi lệnh hủy thật", "Human approval before any real cancellation"),
         t("Bỏ giới hạn số vòng để xử lý hết mọi ca", "Remove the loop limit to handle every case"),
         t("Cấp quyền quản trị cho mọi công cụ", "Give every tool admin rights")],
        t("CHỌN HAI", "PICK TWO"), size=20)
    sc.run(FadeIn(qn), run_time=0.3)
    sc.wait_until(sc.at(1))
    sc.run(FadeIn(q), run_time=0.5)
    for i, o in enumerate(opts):
        sc.wait_until(sc.at(3 + i))
        sc.run(FadeIn(o, shift=UP * 0.1), run_time=0.3)
    sc.wait_until(sc.at(8))
    _mark(sc, k, opts, [0, 2])
    sc.wait_until(sc.at(10))
    _mark(sc, k, opts, [], [1])
    sc.wait_until(sc.at(11))
    note = k.label(t("B: chỉ là mong đợi · D: gỡ phanh · E: trái quyền tối thiểu",
                     "B: only a hope · D: removes a brake · E: breaks least privilege"), 22, k.PINK).next_to(opts, DOWN, buff=0.3)
    sc.run(opts[3].animate.set_opacity(0.35), opts[4].animate.set_opacity(0.35), FadeIn(note), run_time=0.4)


def q4(sc, s, k, lang="vi"):
    t = _tr(lang)
    qn = k.label(t("Q4 · TÌNH HUỐNG", "Q4 · SCENARIO"), 22, k.GOLD, bold=True).to_corner(UP + LEFT, buff=0.45)
    sc.run(FadeIn(qn), run_time=0.3)
    sc.wait_until(sc.at(1))
    claim = bubble(k, t("“Hệ thống mình gọi công cụ đặt phòng, nên nó là agent”", "“Our system calls the booking tool, so it's an agent”"),
                   k.MUTED, 44, 26).move_to(UP * 2.2)
    sc.run(FadeIn(claim, shift=UP * 0.15), run_time=0.5)
    sc.wait_until(sc.at(3))
    nope = k.label(t("Chưa chắc.", "Not necessarily."), 40, k.PINK, bold=True).move_to(UP * 0.8)
    sc.run(Write(nope), run_time=0.5)
    sc.wait_until(sc.at(4))
    also = VGroup(card(k, t("workflow cũng gọi công cụ", "workflows call tools too"), k.MUTED, 22, 30),
                  card(k, t("cũng dùng nhiều mô hình", "and use several models"), k.MUTED, 22, 30)).arrange(RIGHT, buff=0.4)
    also.move_to(DOWN * 0.3)
    sc.run(FadeIn(also, shift=UP * 0.1), run_time=0.4)
    sc.wait_until(sc.at(5))
    ask = k.label(t("Ai chọn bước tiếp theo?", "Who picks the next step?"), 32, k.GOLD, bold=True).move_to(DOWN * 1.5)
    sc.run(FadeIn(ask), run_time=0.4)
    sc.wait_until(sc.at(6))
    wf = card(k, t("code chọn → workflow", "code picks → workflow"), k.GOLD, 26, 26).move_to(LEFT * 3.2 + DOWN * 2.7)
    sc.run(FadeIn(wf, shift=UP * 0.1), run_time=0.4)
    sc.wait_until(sc.at(7))
    ag = card(k, t("Claude chọn → agent", "Claude picks → agent"), k.PINK, 26, 26).move_to(RIGHT * 3.2 + DOWN * 2.7)
    sc.run(FadeIn(ag, shift=UP * 0.1), run_time=0.4)


def closing(sc, s, k, lang="vi"):
    t = _tr(lang)
    nxt = k.label(t("Tập sau: hệ thống nhiều agent và cách điều phối", "Next: multi-agent systems and orchestration"),
                  38, k.ACCENT, bold=True, max_width=12.8).move_to(UP * 1.8)
    sc.run(FadeIn(nxt, shift=UP * 0.2), run_time=0.5)
    sc.wait_until(sc.at(1))
    cmt = bubble(k, t("Mẫu nào bạn hay nhầm nhất? Để lại bình luận nhé.", "Which pattern do you mix up most? Leave a comment."), k.GOLD, 44, 28)
    cmt.move_to(DOWN * 0.1)
    sc.run(FadeIn(cmt, shift=UP * 0.2), run_time=0.5)
    sc.wait_until(sc.at(2))
    note = k.label(t("Thông tin đề thi có thể đổi — kiểm tra hướng dẫn chính thức trước ngày thi",
                     "Exam details can change — check the official guide before test day"), 22, k.MUTED).to_edge(DOWN, buff=0.5)
    sc.run(FadeIn(note), run_time=0.4)


# ── Thumbnail 1280x720 ───────────────────────────────────────
THUMB_TEXT = {
    "vi": ("ÔN THI CCAR-P  ·  TẬP 3", "LLM, workflow", "hay agent?", "3 bậc · 5 mẫu · 4 câu luyện đề"),
    "en": ("CCAR-P EXAM PREP  ·  EP 3", "LLM, workflow", "or agent?", "3 rungs · 5 patterns · 4 practice Qs"),
}


def thumbnail(sc, k, lang="vi"):
    t = _tr(lang)
    tag_text, line1, line2, sub_text = THUMB_TEXT.get(lang, THUMB_TEXT["vi"])
    tag = k.label(tag_text, 30, k.MUTED, bold=True).to_corner(UP + LEFT, buff=0.6)
    left = VGroup(k.label(line1, 90, k.INK, bold=True), k.label(line2, 90, k.GOLD, bold=True))
    left.arrange(DOWN, aligned_edge=LEFT, buff=0.2).scale_to_fit_width(6.6).to_edge(LEFT, buff=0.75).shift(UP * 0.1)
    sub = k.label(sub_text, 40, k.ACCENT, bold=True).next_to(left, DOWN, aligned_edge=LEFT, buff=0.45)
    if sub.width > 6.6:
        sub.scale_to_fit_width(6.6)
    steps = VGroup()
    for i, (vi, en, _svi, _sen, c) in enumerate(_RUNGS):
        name = t(vi, en).split(" · ")[1]
        b = _box(k, name, None, getattr(k, c), w=3.2, h=1.1, size=30)
        b[0].set_fill(getattr(k, c), 0.3)
        b.move_to(RIGHT * (2.4 + i * 1.75) + DOWN * (1.9 - i * 1.6))
        steps.add(b)
    arrows = VGroup(*[_arr(k, steps[i].get_top() + RIGHT * 0.5, steps[i + 1].get_bottom() + LEFT * 0.5, k.INK, 5) for i in range(2)])
    sc.add(tag, left, sub, steps, arrows)
