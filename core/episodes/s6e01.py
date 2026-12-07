"""
Series "Ôn thi CCAR-P" (Claude Certified Architect – Professional), tập 1:
Mảng 1 · Thiết kế giải pháp — phương pháp P-T-O-B-S đi từ yêu cầu "làm một AI agent" tới bản thiết kế.
Tình huống xuyên suốt: chuỗi khách sạn hư cấu Sen Vàng (bản Anh: Golden Lotus).

Kịch bản: core/episodes/s6e01_vi.txt và s6e01_en.txt (cùng 175 câu, cùng ranh giới đoạn) nên dùng chung BOARD.
Mỗi cảnh là def tên(sc, spec, k, lang="vi"); bản Anh là core/episodes/s6e01_en.py gọi lại với lang="en".
"""
from __future__ import annotations

import sys
from pathlib import Path

from manim import (
    DOWN, LEFT, RIGHT, UP, AnnularSector, Arrow, Circle, Create, DashedLine, FadeIn, FadeOut,
    GrowArrow, GrowFromEdge, Indicate, Line, Rectangle, RoundedRectangle, SurroundingRectangle, Text,
    VGroup, Write,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _kit import PANEL, arrow, bubble, card, check, cross, heading, padlock  # noqa: E402

BOARD = [(0, "series_open"), (5, "vague_request"), (7, "agent_loop"), (10, "ptobs"), (17, "order"),
         (20, "hotel"), (25, "numbers"), (32, "bottleneck"), (34, "problem_gap"), (39, "fence"),
         (48, "vague_statement"), (51, "follow_message"), (54, "five_tasks"), (60, "task_tests"),
         (64, "one_score_trap"), (66, "four_owners"), (68, "owner_flow"), (78, "order_matters"),
         (82, "owner_examples"), (87, "limits"), (92, "three_ways"), (95, "ownership_chart"),
         (103, "managed_caveat"), (107, "constraint_rule"), (108, "funnel"), (115, "deploy_traps"),
         (119, "smart"), (122, "metric_bars"), (126, "rewrite_table"), (135, "one_page"),
         (142, "practice_intro"), (144, "q1"), (157, "q2"), (166, "q3"), (172, "q4"), (178, "closing")]


def _tr(lang):
    return (lambda vi, en: vi) if lang == "vi" else (lambda vi, en: en)


def _wipe(sc, *keep, run_time=0.4):
    mobs = [m for m in sc.mobjects if m not in keep]
    if mobs:
        sc.run(*[FadeOut(m) for m in mobs], run_time=run_time)


def _tag(k, text, color, size=20):
    return k.label(text, size, color, bold=True)


def _box(k, title, sub, color, w=2.6, h=1.3, size=24, sub_size=18):
    rect = RoundedRectangle(corner_radius=0.15, width=w, height=h, color=color, stroke_width=3)
    rect.set_fill(color, opacity=0.12)
    t = k.label(title, size, k.INK, bold=True, max_width=w - 0.3)
    parts = [t]
    if sub:
        parts.append(k.label(sub, sub_size, k.MUTED, max_width=w - 0.3))
    txt = VGroup(*parts).arrange(DOWN, buff=0.12).move_to(rect)
    return VGroup(rect, txt)


def _hotel_name(lang):
    return "Sen Vàng" if lang == "vi" else "Golden Lotus"


# ── Mở đầu ───────────────────────────────────────────────────
def series_open(sc, s, k, lang="vi"):
    t = _tr(lang)
    code = k.label("CCAR-P", 92, k.GOLD, bold=True).move_to(UP * 2.3)
    sub = k.label("Claude Certified Architect – Professional", 30, k.INK).next_to(code, DOWN, buff=0.3)
    sc.run(Write(code), run_time=0.9)
    sc.run(FadeIn(sub), run_time=0.5)
    sc.wait_until(sc.at(1))
    series = k.label(t("Ôn thi · mỗi tập một phần cốt lõi + câu hỏi luyện", "Exam prep · one core idea per episode + practice"),
                     28, k.MUTED).next_to(sub, DOWN, buff=0.35)
    sc.run(FadeIn(series), run_time=0.5)

    sc.wait_until(sc.at(2))
    sc.run(FadeOut(series), code.animate.scale(0.5).to_corner(UP + LEFT, buff=0.5),
           sub.animate.scale(0.7).to_edge(UP, buff=0.6).shift(RIGHT * 1.2), run_time=0.6)
    weights = [18, 13, 21, 17, 16, 7, 8]
    bars = VGroup()
    for i, w in enumerate(weights):
        color = k.GOLD if i == 0 else k.MUTED
        bar = Rectangle(width=0.95, height=w * 0.15, color=color, stroke_width=0).set_fill(color, opacity=0.85 if i == 0 else 0.35)
        bars.add(bar)
    bars.arrange(RIGHT, buff=0.3, aligned_edge=DOWN).move_to(LEFT * 2.8 + DOWN * 0.6)
    nums = VGroup(*[k.label(str(i + 1), 24, k.INK, bold=True).next_to(b, DOWN, buff=0.15) for i, b in enumerate(bars)])
    pct = VGroup(*[k.label(f"{w}%", 20, k.GOLD if i == 0 else k.MUTED).next_to(b, UP, buff=0.1)
                   for i, (w, b) in enumerate(zip(weights, bars))])
    cap = k.label(t("7 mảng kiến thức", "7 domains"), 26, k.MUTED).next_to(nums, DOWN, buff=0.3)
    sc.run(*[GrowFromEdge(b, DOWN) for b in bars], FadeIn(nums), FadeIn(cap), run_time=0.8)
    sc.run(FadeIn(pct), run_time=0.4)

    sc.wait_until(sc.at(3))
    d1 = card(k, t("Mảng 1: Thiết kế giải pháp & kiến trúc", "Domain 1: Solution Design & Architecture"),
              k.GOLD, 24, 22, min_w=4.2).move_to(RIGHT * 3.9 + UP * 0.9)
    sc.run(FadeIn(d1, shift=LEFT * 0.2), Indicate(bars[0], color=k.GOLD), run_time=0.6)

    sc.wait_until(sc.at(4))
    facts = VGroup(*[k.label(x, 26, k.INK) for x in (
        t("120 phút", "120 minutes"),
        t("trắc nghiệm theo tình huống", "scenario-based multiple choice"),
        t("đậu: 720 / 1000", "pass: 720 / 1000"))]).arrange(DOWN, aligned_edge=LEFT, buff=0.3)
    facts.next_to(d1, DOWN, buff=0.6)
    for f in facts:
        sc.run(FadeIn(f, shift=UP * 0.15), run_time=0.3)


def vague_request(sc, s, k, lang="vi"):
    t = _tr(lang)
    req = bubble(k, t("“Làm một AI agent đi!”", "“Build us an AI agent!”"), k.MUTED, 30, 36).move_to(LEFT * 4.2 + UP * 0.6)
    who = k.label(t("hầu như mọi tình huống trong đề", "almost every exam scenario"), 24, k.MUTED).next_to(req, DOWN, buff=0.3)
    sc.run(FadeIn(req, shift=UP * 0.2), FadeIn(who), run_time=0.6)
    sc.wait_until(sc.at(1))
    design = _box(k, t("Bản thiết kế", "A design"), t("đo được · kiểm thử được", "measurable · testable"),
                  k.GREEN, w=3.8, h=1.6, size=30, sub_size=22).move_to(RIGHT * 4.3 + UP * 0.6)
    a = arrow(k, req, design, color=k.ACCENT)
    meth = k.label(t("phương pháp", "method"), 24, k.ACCENT, bold=True).next_to(a, UP, buff=0.15)
    sc.run(GrowArrow(a), FadeIn(meth), run_time=0.5)
    sc.run(FadeIn(design, shift=LEFT * 0.2), run_time=0.5)
    trap = card(k, t("+ những chỗ đề hay gài bẫy", "+ where the exam sets traps"), k.PINK, 26, 30).move_to(DOWN * 2.3)
    sc.run(FadeIn(trap, shift=UP * 0.2), run_time=0.5)


def agent_loop(sc, s, k, lang="vi"):
    t = _tr(lang)
    heading(sc, k, t("Agent là gì?", "What is an agent?"))
    sc.wait_until(sc.at(1))
    labels = [t("đọc tình huống", "read situation"), t("gọi công cụ", "call a tool"),
              t("xem kết quả", "look at result"), t("quyết bước tiếp", "decide next step")]
    colors = [k.ACCENT, k.GOLD, k.GREEN, k.PURPLE]
    pos = [UP * 1.4, RIGHT * 3.6 + DOWN * 0.4, DOWN * 2.2, LEFT * 3.6 + DOWN * 0.4]
    nodes = [card(k, l, c, 24, 16, min_w=2.8).move_to(p + DOWN * 0.2) for l, c, p in zip(labels, colors, pos)]
    center = k.label("Claude", 34, k.INK, bold=True).move_to(DOWN * 0.6)
    sc.run(FadeIn(center), run_time=0.3)
    for i in range(4):
        sc.run(FadeIn(nodes[i], scale=0.9), run_time=0.35)
    links = [Arrow(nodes[i], nodes[(i + 1) % 4], buff=0.12, color=k.MUTED, stroke_width=4,
                   max_tip_length_to_length_ratio=0.12) for i in range(4)]
    sc.run(*[Create(ln) for ln in links], run_time=0.6)
    sc.wait_until(sc.at(2))
    ring = SurroundingRectangle(nodes[0], color=k.GOLD, buff=0.12, corner_radius=0.2, stroke_width=5)
    name = k.label(t("vòng lặp agent", "the agent loop"), 34, k.GOLD, bold=True).to_edge(DOWN, buff=0.25)
    sc.run(Write(name), Create(ring), run_time=0.5)
    for n in nodes[1:] + nodes[:1]:
        sc.run(ring.animate.become(SurroundingRectangle(n, color=k.GOLD, buff=0.12, corner_radius=0.2, stroke_width=5)),
               run_time=0.3)


# ── Phương pháp P-T-O-B-S ────────────────────────────────────
def _ptobs_cards(k, t, active=None):
    letters = "PTOBS"
    names = [t("Bài toán", "Problem"), t("Chia việc", "Tasks"), t("Giao việc", "Owners"),
             t("Triển khai", "Build"), t("Thành công", "Success")]
    cards = VGroup()
    for i, (L, n) in enumerate(zip(letters, names)):
        col = k.GOLD if active == i else k.ACCENT
        rect = RoundedRectangle(corner_radius=0.2, width=2.2, height=2.2, color=col, stroke_width=3)
        rect.set_fill(col, opacity=0.3 if active == i else 0.1)
        big = k.label(L, 64, col, bold=True)
        small = k.label(n, 24, k.INK, bold=True)
        VGroup(big, small).arrange(DOWN, buff=0.15).move_to(rect)
        cards.add(VGroup(rect, big, small))
    return cards.arrange(RIGHT, buff=0.3)


def ptobs(sc, s, k, lang="vi"):
    t = _tr(lang)
    head = heading(sc, k, t("Năm bước: P · T · O · B · S", "Five steps: P · T · O · B · S"))
    cards = _ptobs_cards(k, t).move_to(UP * 0.4)
    for i in range(5):
        sc.wait_until(sc.at(i + 1))
        sc.run(FadeIn(cards[i], shift=UP * 0.2), run_time=0.4)
    sc.wait_until(sc.at(6))
    words = ["Please", "Tell", "Our", "Board", "Something measurable"]
    mn = VGroup(*[k.label(w, 30, k.GOLD if j == 0 else k.INK, bold=True) for j, w in enumerate(words)]).arrange(RIGHT, buff=0.25)
    for w in mn:
        w[0].set_color(k.GOLD)
    mn.move_to(DOWN * 2.0)
    meaning = k.label(t("báo cáo lãnh đạo bằng con số đo được", "report to leadership with measurable numbers"),
                      24, k.MUTED).next_to(mn, DOWN, buff=0.3)
    sc.run(Write(mn), run_time=0.9)
    sc.run(FadeIn(meaning), run_time=0.4)


def order(sc, s, k, lang="vi"):
    t = _tr(lang)
    cards = _ptobs_cards(k, t).scale(0.8).move_to(UP * 1.4)
    sc.run(FadeIn(cards), run_time=0.4)
    arrows = VGroup(*[arrow(k, cards[i], cards[i + 1], color=k.GOLD) for i in range(4)])
    sc.run(*[GrowArrow(a) for a in arrows], run_time=0.6)
    sc.wait_until(sc.at(1))
    funnel = VGroup(*[Rectangle(width=10 - i * 1.8, height=0.35, color=k.ACCENT, stroke_width=0)
                      .set_fill(k.ACCENT, opacity=0.15 + i * 0.12) for i in range(5)]).arrange(DOWN, buff=0.08)
    funnel.move_to(DOWN * 1.2)
    note = k.label(t("mỗi quyết định thu hẹp lựa chọn phía sau", "each decision narrows the next"), 26, k.INK).next_to(funnel, DOWN, buff=0.3)
    sc.run(*[FadeIn(f) for f in funnel], run_time=0.6)
    sc.run(FadeIn(note), run_time=0.4)
    sc.wait_until(sc.at(2))
    sc.run(FadeOut(funnel), FadeOut(note), run_time=0.3)
    p0, p4 = cards[0].get_bottom() + DOWN * 0.1, cards[4].get_bottom() + DOWN * 0.1
    back = VGroup(Line(p4, p4 + DOWN * 1.2, color=k.GREEN, stroke_width=4),
                  Line(p4 + DOWN * 1.2, p0 + DOWN * 1.2, color=k.GREEN, stroke_width=4),
                  Line(p0 + DOWN * 1.2, p0, color=k.GREEN, stroke_width=4).add_tip(tip_length=0.25))
    lbl = k.label(t("so với con số đã ghi ở bước 1", "compare with the numbers from step 1"), 26, k.GREEN, bold=True)
    lbl.next_to(back[1], DOWN, buff=0.3)
    sc.run(*[Create(b) for b in back], run_time=0.8)
    sc.run(FadeIn(lbl), run_time=0.4)


# ── Tình huống Sen Vàng ──────────────────────────────────────
def _building(k, color, h=1.6):
    body = Rectangle(width=0.9, height=h, color=color, stroke_width=3).set_fill(color, opacity=0.15)
    wins = VGroup(*[Rectangle(width=0.18, height=0.18, color=color, stroke_width=0).set_fill(color, opacity=0.7)
                    for _ in range(int(h / 0.4) * 2)]).arrange_in_grid(cols=2, buff=(0.22, 0.2)).move_to(body)
    return VGroup(body, wins)


def hotel(sc, s, k, lang="vi"):
    t = _tr(lang)
    name = k.label(_hotel_name(lang), 54, k.GOLD, bold=True).move_to(UP * 2.9)
    fake = k.label(t("(công ty hư cấu)", "(a made-up company)"), 22, k.MUTED).next_to(name, DOWN, buff=0.15)
    sc.run(Write(name), run_time=0.6)
    sc.wait_until(sc.at(1))
    hs = VGroup(*[_building(k, k.GOLD, 1.2 + 0.4 * ((i * 7) % 3)) for i in range(14)]).arrange(RIGHT, buff=0.12, aligned_edge=DOWN)
    hs.scale_to_fit_width(8.5).move_to(UP * 0.6)
    cnt = k.label(t("14 khách sạn · Việt Nam", "14 hotels · Vietnam"), 26, k.INK).next_to(hs, DOWN, buff=0.25)
    sc.run(FadeIn(fake), *[FadeIn(h, shift=UP * 0.2) for h in hs], run_time=0.8)
    sc.run(FadeIn(cnt), run_time=0.3)
    sc.wait_until(sc.at(2))
    chans = VGroup(*[card(k, c, col, 24, 12, min_w=2.0) for c, col in
                     (("Zalo", k.ACCENT), ("Email", k.PURPLE), ("OTA", k.GREEN))]).arrange(RIGHT, buff=0.5)
    chans.next_to(cnt, DOWN, buff=0.4)
    sc.run(*[FadeIn(c, shift=UP * 0.2) for c in chans], run_time=0.5)

    sc.wait_until(sc.at(3))
    _wipe(sc, name)
    asks = [t("trả lời mọi khách ngay lập tức", "answer every guest instantly"),
            t("tự duyệt hoàn tiền", "approve refunds on its own"),
            t("tự định giá phòng theo thời gian thực", "price rooms in real time")]
    lead = k.label(t("Lãnh đạo yêu cầu một AI agent:", "Leadership wants an AI agent that can:"), 30, k.INK, bold=True).move_to(UP * 1.6)
    sc.run(FadeIn(lead), run_time=0.4)
    rows = VGroup(*[k.label("•  " + a, 28, k.INK) for a in asks]).arrange(DOWN, aligned_edge=LEFT, buff=0.3).next_to(lead, DOWN, buff=0.4)
    for r in rows:
        sc.run(FadeIn(r, shift=RIGHT * 0.2), run_time=0.35)
    sc.wait_until(sc.at(4))
    lock = padlock(k, k.PINK, 0.5)
    rule = k.label(t("Không bên ngoài nào được lưu hộ chiếu", "No outside vendor may store passports"), 28, k.PINK, bold=True)
    grp = VGroup(lock, rule).arrange(RIGHT, buff=0.3).next_to(rows, DOWN, buff=0.6)
    sc.run(FadeIn(grp, shift=UP * 0.2), run_time=0.5)


def numbers(sc, s, k, lang="vi"):
    t = _tr(lang)
    head = heading(sc, k, t("Nhìn số liệu trước", "Look at the numbers first"))
    sc.wait_until(sc.at(2))
    shares = [(52, k.ACCENT, t("Việt", "Vietnamese")), (24, k.PURPLE, t("Anh", "English")),
              (14, k.GREEN, t("Hàn", "Korean")), (10, k.ORANGE, t("Trung", "Chinese"))]
    center = LEFT * 4.2 + UP * 0.1
    ring, ang = VGroup(), 1.5708
    for p, col, _ in shares:
        sweep = -6.2832 * p / 100
        ring.add(AnnularSector(inner_radius=1.1, outer_radius=1.7, angle=sweep, start_angle=ang, color=col,
                               fill_opacity=0.85, stroke_width=0).move_arc_center_to(center))
        ang += sweep
    total = VGroup(k.label("4.200" if lang == "vi" else "4,200", 36, k.INK, bold=True),
                   k.label(t("tin/ngày", "msgs/day"), 20, k.MUTED)).arrange(DOWN, buff=0.08).move_to(center)
    legend = VGroup(*[VGroup(Rectangle(width=0.25, height=0.25, color=c, stroke_width=0).set_fill(c, 1),
                             k.label(f"{n} {p}%", 20, k.INK)).arrange(RIGHT, buff=0.15) for p, c, n in shares])
    legend.arrange_in_grid(rows=2, cols=2, buff=(0.4, 0.15), col_alignments="ll").next_to(ring, DOWN, buff=0.35)
    sc.run(*[Create(r) for r in ring], FadeIn(total), run_time=0.8)
    sc.run(FadeIn(legend), run_time=0.4)

    sc.wait_until(sc.at(3))
    wait = k.label(t("Khách chờ ~7 giờ cho câu trả lời đầu", "Guests wait ~7 h for a first reply"), 28, k.GOLD, bold=True)
    wait.move_to(RIGHT * 2.4 + UP * 1.7)
    sc.run(FadeIn(wait), run_time=0.4)
    rows = [(t("Nằm chờ trong hộp thư chung", "Sitting in shared inbox"), 4.6, k.PINK),
            (t("Chuyển nhầm bộ phận (23%)", "Routed to wrong team (23%)"), 1.8, k.ORANGE),
            (t("Tra cứu đặt phòng", "Booking lookup"), 0.4, k.MUTED),
            (t("Viết câu trả lời", "Writing the reply"), 0.2, k.MUTED)]
    y = UP * 0.8
    sc.wait_until(sc.at(5))
    for i, (name, h, col) in enumerate(rows):
        if i == 2:
            sc.wait_until(sc.at(6))
        lab = k.label(name, 22, k.INK).move_to(RIGHT * 0.3 + y, aligned_edge=LEFT)
        bar = Rectangle(width=max(0.12, h * 1.1), height=0.3, color=col, stroke_width=0).set_fill(col, 0.9)
        bar.next_to(lab, DOWN, buff=0.1, aligned_edge=LEFT)
        val = k.label(f"{h}h", 20, col, bold=True).next_to(bar, RIGHT, buff=0.15)
        sc.run(FadeIn(lab), GrowFromEdge(bar, LEFT), FadeIn(val), run_time=0.4)
        y = y + DOWN * 0.85


def bottleneck(sc, s, k, lang="vi"):
    t = _tr(lang)
    stages = [(t("Hộp thư chung", "Shared inbox"), k.PINK), (t("Phân loại & chuyển", "Triage & routing"), k.PINK),
              (t("Tra cứu", "Lookup"), k.MUTED), (t("Viết", "Writing"), k.MUTED)]
    boxes = VGroup(*[card(k, n, c, 24, 14, min_w=2.6) for n, c in stages]).arrange(RIGHT, buff=0.55).move_to(UP * 0.8)
    links = VGroup(*[arrow(k, boxes[i], boxes[i + 1]) for i in range(3)])
    sc.run(FadeIn(boxes), FadeIn(links), run_time=0.6)
    neck = SurroundingRectangle(VGroup(boxes[0], boxes[1]), color=k.GOLD, buff=0.2, corner_radius=0.2)
    lbl = k.label(t("chỗ tắc thật", "the real bottleneck"), 30, k.GOLD, bold=True).next_to(neck, UP, buff=0.2)
    sc.run(Create(neck), FadeIn(lbl), run_time=0.6)
    sc.wait_until(sc.at(1))
    bot = card(k, t("Bot viết thư thật hay", "A bot that writes beautiful replies"), k.PINK, 28, 30).move_to(DOWN * 1.9)
    sc.run(FadeIn(bot, shift=UP * 0.2), run_time=0.4)
    wrong = k.label(t("= giải sai bài toán", "= wrong problem solved"), 30, k.PINK, bold=True).next_to(bot, DOWN, buff=0.3)
    sc.run(Create(cross(k, bot)), FadeIn(wrong), run_time=0.5)


# ── Bước 1: bài toán ─────────────────────────────────────────
def _step_badge(k, n, text):
    num = k.label(str(n), 30, k.GOLD, bold=True)
    circle = Circle(radius=0.32, color=k.GOLD, stroke_width=3).set_fill(k.GOLD, 0.15)
    num.move_to(circle)
    txt = k.label(text, 34, k.INK, bold=True)
    return VGroup(VGroup(circle, num), txt).arrange(RIGHT, buff=0.3).to_edge(UP, buff=0.45)


def _gap_core(k, t):
    left = _box(k, t("Số liệu hôm nay", "Baseline today"), t("7 h · 23% chuyển nhầm", "7 h · 23% misrouted"), k.PINK, 3.6, 1.6, 28, 22)
    right = _box(k, t("Mục tiêu", "Target"), t("≤15 phút · <5%", "≤15 min · <5%"), k.GREEN, 3.6, 1.6, 28, 22)
    VGroup(left, right).arrange(RIGHT, buff=3.4)
    gap = arrow(k, left, right, color=k.ACCENT)
    gl = k.label(t("KHOẢNG CÁCH", "THE GAP"), 24, k.ACCENT, bold=True).next_to(gap, UP, buff=0.15)
    return left, right, gap, gl


def problem_gap(sc, s, k, lang="vi"):
    t = _tr(lang)
    badge = _step_badge(k, 1, t("Viết ra bài toán — chưa bàn giải pháp", "Write the problem — not the solution"))
    sc.run(FadeIn(badge), run_time=0.5)
    sc.wait_until(sc.at(1))
    parts = VGroup(card(k, t("1 · khoảng cách", "1 · the gap"), k.ACCENT, 28, 16, min_w=3.4),
                   card(k, t("2 · hàng rào", "2 · the fence"), k.GOLD, 28, 16, min_w=3.4)).arrange(RIGHT, buff=1.0).move_to(UP * 1.3)
    sc.run(FadeIn(parts), run_time=0.5)
    sc.wait_until(sc.at(2))
    left, right, gap, gl = _gap_core(k, t)
    VGroup(left, right, gap, gl).move_to(DOWN * 1.2)
    for m in (left[1][1], right[1][1]):
        m.set_opacity(0)
    sc.run(Indicate(parts[0], color=k.ACCENT), FadeIn(left[0]), FadeIn(left[1][0]), run_time=0.5)
    sc.run(GrowArrow(gap), FadeIn(right[0]), FadeIn(right[1][0]), run_time=0.5)
    sc.run(FadeIn(gl), run_time=0.3)
    sc.wait_until(sc.at(3))
    sc.run(left[1][1].animate.set_opacity(1), run_time=0.5)
    sc.wait_until(sc.at(4))
    sc.run(right[1][1].animate.set_opacity(1), run_time=0.5)


def fence(sc, s, k, lang="vi"):
    t = _tr(lang)
    left, right, gap, gl = _gap_core(k, t)
    core = VGroup(left, right, gap, gl).scale(0.85).move_to(DOWN * 0.1)
    sc.run(FadeIn(core), run_time=0.4)
    border = RoundedRectangle(corner_radius=0.3, width=12.6, height=5.6, color=k.GOLD, stroke_width=3).move_to(DOWN * 0.3)
    border.set_stroke(opacity=0)
    dashed = VGroup(*[DashedLine(a, b, color=k.GOLD, dash_length=0.18) for a, b in (
        (border.get_corner(UP + LEFT), border.get_corner(UP + RIGHT)),
        (border.get_corner(UP + RIGHT), border.get_corner(DOWN + RIGHT)),
        (border.get_corner(DOWN + RIGHT), border.get_corner(DOWN + LEFT)),
        (border.get_corner(DOWN + LEFT), border.get_corner(UP + LEFT)))])
    title = k.label(t("Hàng rào = ràng buộc + phạm vi", "The fence = constraints + scope"), 32, k.GOLD, bold=True).to_edge(UP, buff=0.35)
    sc.run(*[Create(d) for d in dashed], Write(title), run_time=0.8)
    sc.wait_until(sc.at(2))
    c1 = VGroup(padlock(k, k.GOLD, 0.35), k.label(t("Hoàn tiền đúng chính sách đã công bố", "Refunds follow the published policy"), 22, k.INK)).arrange(RIGHT, buff=0.2)
    c2 = VGroup(padlock(k, k.GOLD, 0.35), k.label(t("Không bên thứ ba nào lưu hộ chiếu", "No third party stores passports"), 22, k.INK)).arrange(RIGHT, buff=0.2)
    c1.next_to(core, UP, buff=0.45)
    c2.next_to(core, DOWN, buff=0.45)
    sc.run(FadeIn(c1, shift=DOWN * 0.2), run_time=0.4)
    sc.run(FadeIn(c2, shift=UP * 0.2), run_time=0.4)
    sc.wait_until(sc.at(4))
    scope_in = k.label(t("LÀM: tin nhắn của khách", "IN: guest messages"), 22, k.GREEN, bold=True)
    scope_out = k.label(t("KHÔNG LÀM: định giá phòng", "OUT: room pricing"), 22, k.PINK, bold=True)
    scope = VGroup(scope_in, scope_out).arrange(RIGHT, buff=0.8).next_to(border, DOWN, buff=0.15)
    sc.run(FadeIn(scope_in), run_time=0.4)
    sc.wait_until(sc.at(5))
    sc.run(FadeIn(scope_out), run_time=0.4)
    sc.wait_until(sc.at(8))
    keep = card(k, t("Đang chạy tốt? Cứ để yên.", "Already works well? Leave it alone."), k.GREEN, 22, 40, pad=0.3)
    keep.next_to(c2, DOWN, buff=0.3)
    sc.run(FadeIn(keep, shift=UP * 0.15), Indicate(scope_out, color=k.PINK), run_time=0.5)


def vague_statement(sc, s, k, lang="vi"):
    t = _tr(lang)
    q = bubble(k, t("“Dùng AI để nâng cao chất lượng phục vụ.”", "“Use AI to improve service quality.”"), k.MUTED, 40, 32).move_to(UP * 1.6)
    sc.run(FadeIn(q, shift=UP * 0.2), run_time=0.5)
    sc.wait_until(sc.at(1))
    misses = VGroup(*[card(k, m, k.PINK, 26, 14, min_w=3.2) for m in
                      (t("không con số", "no numbers"), t("không ràng buộc", "no constraints"), t("không phạm vi", "no scope"))])
    misses.arrange(RIGHT, buff=0.4).move_to(DOWN * 0.3)
    for m in misses:
        sc.run(FadeIn(m, shift=UP * 0.2), run_time=0.3)
    sc.wait_until(sc.at(2))
    note = k.label(t("thiết kế nào cũng “đạt” → không định hướng được gì", "any design “meets” it → no direction"), 28, k.GOLD, bold=True)
    note.move_to(DOWN * 2.2)
    sc.run(Write(note), Create(cross(k, q)), run_time=0.8)


# ── Bước 2: chia việc ────────────────────────────────────────
def _task_nodes(k, t):
    msg = _box(k, t("Tin của khách", "Guest message"), "Zalo · email · OTA", k.MUTED, 2.6, 1.2, 22, 16)
    n1 = _box(k, t("1 · Phân loại & chuyển", "1 · Classify & route"), "Claude", k.ACCENT, 3.0, 1.2, 20, 18)
    n2 = _box(k, t("2 · Tra cứu đặt phòng", "2 · Booking lookup"), "Tool / API", k.MUTED, 3.0, 1.2, 20, 18)
    n3 = _box(k, t("3 · Soạn trả lời", "3 · Draft reply"), "Claude", k.ACCENT, 3.0, 1.2, 20, 18)
    n4 = _box(k, t("4 · Tính tiền hoàn", "4 · Calculate refund"), t("Code + người duyệt", "Code + human approval"), k.GOLD, 3.4, 1.2, 20, 18)
    n5 = _box(k, t("5 · Chuyển cho người", "5 · Escalate"), t("khiếu nại · VIP · pháp lý", "complaint · VIP · legal"), k.PINK, 3.4, 1.2, 20, 18)
    row = VGroup(msg, n1, n2, n3).arrange(RIGHT, buff=0.45).move_to(DOWN * 0.1)
    row.scale_to_fit_width(13.2)
    n5.next_to(n1, UP, buff=0.8).shift(RIGHT * 1.0)
    n4.next_to(n2, DOWN, buff=0.8).shift(LEFT * 0.2)
    links = [arrow(k, msg, n1), arrow(k, n1, n2), arrow(k, n2, n3),
             arrow(k, n1, n5, vertical=False), arrow(k, n2, n4, vertical=True)]
    links[3] = Line(n1.get_top(), n5.get_left(), color=k.MUTED, stroke_width=3).add_tip(tip_length=0.2)
    return msg, [n1, n2, n3, n4, n5], links


def follow_message(sc, s, k, lang="vi"):
    t = _tr(lang)
    badge = _step_badge(k, 2, t("Tách chữ “agent” thành việc nhỏ", "Break “agent” into small tasks"))
    sc.run(FadeIn(badge), run_time=0.5)
    sc.wait_until(sc.at(1))
    word = k.label("AI agent", 72, k.MUTED, bold=True).move_to(UP * 0.4)
    sc.run(FadeIn(word), run_time=0.4)
    env = RoundedRectangle(corner_radius=0.1, width=0.8, height=0.55, color=k.GOLD, stroke_width=3).set_fill(k.GOLD, 0.3)
    env.move_to(LEFT * 5.5 + DOWN * 1.8)
    track = Line(LEFT * 5.5 + DOWN * 1.8, RIGHT * 5.5 + DOWN * 1.8, color=k.MUTED, stroke_width=2)
    ticks = VGroup(*[Line(UP * 0.25, DOWN * 0.25, color=k.ACCENT, stroke_width=4).move_to(RIGHT * x + DOWN * 1.8) for x in (-3, -0.5, 2, 4.5)])
    sc.run(Create(track), FadeIn(env), run_time=0.4)
    sc.wait_until(sc.at(2))
    note = k.label(t("mỗi lần đổi khâu = một việc riêng", "each hand-off = a separate task"), 28, k.ACCENT, bold=True).move_to(DOWN * 2.9)
    sc.run(FadeIn(note), run_time=0.3)
    for tk in ticks:
        sc.run(env.animate.move_to(tk), FadeIn(tk), run_time=0.35)
    sc.run(word.animate.set_opacity(0.25), run_time=0.3)


def five_tasks(sc, s, k, lang="vi"):
    t = _tr(lang)
    msg, nodes, links = _task_nodes(k, t)
    sc.run(FadeIn(msg), run_time=0.3)
    order_ = [(0, 0), (1, 1), (2, 2), (3, 4), (4, 3)]
    for j, (ni, li) in enumerate(order_):
        sc.wait_until(sc.at(j + 1))
        sc.run(Create(links[li]), FadeIn(nodes[ni], shift=UP * 0.15), run_time=0.45)


def task_tests(sc, s, k, lang="vi"):
    t = _tr(lang)
    heading(sc, k, t("Mỗi việc: đầu vào · bên đảm nhận · cách kiểm thử riêng", "Each task: own input · owner · test"), 32)
    rows = [(t("Phân loại", "Classification"), t("độ chính xác", "accuracy"), k.ACCENT),
            (t("Tra cứu", "Lookup"), t("lấy đúng bản ghi?", "right record fetched?"), k.MUTED),
            (t("Soạn thư", "Drafting"), t("giọng văn + đúng dữ kiện", "tone + correct facts"), k.ACCENT)]
    mobs = []
    for name, test, col in rows:
        a = card(k, name, col, 26, 16, min_w=3.4)
        b = card(k, test, k.GREEN, 26, 26, min_w=5.0, bold=False)
        r = VGroup(a, b).arrange(RIGHT, buff=1.0)
        mobs.append(VGroup(r, arrow(k, a, b, color=k.GREEN)))
    VGroup(*mobs).arrange(DOWN, buff=0.45).move_to(DOWN * 0.4)
    for i, m in enumerate(mobs):
        sc.wait_until(sc.at(i + 1))
        sc.run(FadeIn(m[0][0]), GrowArrow(m[1]), FadeIn(m[0][1]), run_time=0.5)


def one_score_trap(sc, s, k, lang="vi"):
    t = _tr(lang)
    trap = _tag(k, t("BẪY TRONG ĐỀ", "EXAM TRAP"), k.PINK, 28).to_edge(UP, buff=0.5)
    sc.run(FadeIn(trap), run_time=0.3)
    one = card(k, t("“Agent đạt 90%”", "“The agent is 90% accurate”"), k.PINK, 40, 30).move_to(UP * 1.2)
    sc.run(FadeIn(one, scale=0.9), run_time=0.5)
    sc.run(Create(cross(k, one)), run_time=0.4)
    sc.wait_until(sc.at(1))
    scores = VGroup(*[card(k, f"{n} · {v}", c, 22, 12, min_w=2.2) for n, v, c in (
        ("1", "95%", k.ACCENT), ("2", t("đúng bản ghi", "right record"), k.MUTED), ("3", t("giọng 4.2", "tone 4.2"), k.ACCENT),
        ("4", t("đúng từng đồng", "exact amount"), k.GOLD), ("5", t("chuyển kịp", "escalated fast"), k.PINK))])
    scores.arrange(RIGHT, buff=0.3).move_to(DOWN * 1.4)
    sc.run(*[FadeIn(x, shift=UP * 0.2) for x in scores], run_time=0.6)
    cap = k.label(t("năm việc → năm bài kiểm thử", "five tasks → five tests"), 28, k.GREEN, bold=True).next_to(scores, DOWN, buff=0.4)
    sc.run(FadeIn(cap), run_time=0.3)


# ── Bước 3: giao việc ────────────────────────────────────────
def _owners(k, t):
    return [(t("Code / quy tắc", "Code / rules"), t("chính xác · rẻ · kiểm thử được", "exact · cheap · testable"), k.GOLD),
            (t("Hệ thống chuyên dụng", "Specialized system"), t("định giá · chỉ mục tìm kiếm", "pricing · search index"), k.MUTED),
            (t("Con người", "Human"), t("quyết định · chịu trách nhiệm", "decides · accountable"), k.PINK),
            ("Claude", t("văn bản tự do · đa ngôn ngữ · soạn thảo", "free text · multilingual · drafting"), k.PURPLE)]


def four_owners(sc, s, k, lang="vi"):
    t = _tr(lang)
    badge = _step_badge(k, 3, t("Giao việc nào cho ai", "Decide who owns each task"))
    sc.run(FadeIn(badge), run_time=0.5)
    sc.wait_until(sc.at(1))
    boxes = VGroup(*[_box(k, n, d, c, 5.6, 1.7, 32, 22) for n, d, c in _owners(k, t)])
    boxes.arrange_in_grid(rows=2, cols=2, buff=(0.4, 0.35)).move_to(DOWN * 0.5)
    for b in boxes:
        sc.run(FadeIn(b, shift=UP * 0.2), run_time=0.3)


def _flowchart(k, t):
    qs = [t("Cần chính xác tuyệt đối?", "Must be exactly right?"), t("Mili giây, quy mô lớn?", "Milliseconds, huge scale?"),
          t("Cần người chịu trách nhiệm?", "Someone accountable?"), t("Việc ngôn ngữ?", "A language task?")]
    qboxes = VGroup(*[_box(k, q, f"Q{i + 1}", k.MUTED, 4.4, 1.0, 22, 16) for i, q in enumerate(qs)]).arrange(DOWN, buff=0.45)
    qboxes.move_to(LEFT * 3.6 + DOWN * 0.35)
    owners = _owners(k, t)
    oboxes = VGroup(*[_box(k, n, None, c, 3.6, 0.85, 24) for n, d, c in owners])
    for q, o in zip(qboxes, oboxes):
        o.move_to(RIGHT * 3.8 + UP * q.get_center()[1])
    yes = [Line(q.get_right(), o.get_left(), color=k.MUTED, stroke_width=3).add_tip(tip_length=0.2) for q, o in zip(qboxes, oboxes)]
    no = [Line(qboxes[i].get_bottom(), qboxes[i + 1].get_top(), color=k.MUTED, stroke_width=3).add_tip(tip_length=0.15) for i in range(3)]
    return qboxes, oboxes, yes, no


def owner_flow(sc, s, k, lang="vi"):
    t = _tr(lang)
    head = k.label(t("Bốn câu hỏi — đúng thứ tự", "Four questions — in this order"), 32, k.INK, bold=True).to_edge(UP, buff=0.35)
    qboxes, oboxes, yes, no = _flowchart(k, t)
    sc.run(FadeIn(head), run_time=0.4)
    # câu (0-based trong cảnh): Q1=1, code=2..3, Q2=4, hệ thống=5, Q3=6, người=7, Q4=8, Claude=9
    plan = [(1, 2, 0), (4, 5, 1), (6, 7, 2), (8, 9, 3)]
    for qi, oi, i in plan:
        sc.wait_until(sc.at(qi))
        anims = [FadeIn(qboxes[i], shift=DOWN * 0.15)]
        if i:
            anims.append(Create(no[i - 1]))
        sc.run(*anims, run_time=0.4)
        sc.wait_until(sc.at(oi))
        yl = k.label(t("có", "yes"), 18, k.GREEN).next_to(yes[i], UP, buff=0.05)
        sc.run(Create(yes[i]), FadeIn(yl), FadeIn(oboxes[i], shift=LEFT * 0.2), run_time=0.45)


def order_matters(sc, s, k, lang="vi"):
    t = _tr(lang)
    qboxes, oboxes, yes, no = _flowchart(k, t)
    grp = VGroup(qboxes, oboxes, *yes, *no)
    sc.run(FadeIn(grp), run_time=0.4)
    sc.wait_until(sc.at(1))
    first = SurroundingRectangle(VGroup(qboxes[0], qboxes[2]), color=k.GOLD, buff=0.15, corner_radius=0.15)
    first_l = k.label(t("hỏi TRƯỚC", "asked FIRST"), 24, k.GOLD, bold=True).next_to(first, UP, buff=0.12)
    sc.run(Indicate(qboxes[0], color=k.GOLD), Indicate(qboxes[2], color=k.GOLD), Create(first), FadeIn(first_l), run_time=0.7)
    sc.wait_until(sc.at(2))
    sc.run(FadeOut(grp), FadeOut(first), FadeOut(first_l), run_time=0.4)
    req = bubble(k, t("“Tôi muốn hoàn tiền phòng đã hủy…”", "“I'd like a refund for my cancelled room…”"), k.PURPLE, 36, 26).move_to(UP * 1.6)
    words = k.label(t("viết bằng lời → Claude đọc", "written in words → Claude reads it"), 26, k.PURPLE).next_to(req, DOWN, buff=0.3)
    money = card(k, t("Số tiền hoàn → code tính", "Refund amount → computed by code"), k.GOLD, 30, 40).move_to(DOWN * 1.5)
    sc.run(FadeIn(req), FadeIn(words), run_time=0.5)
    sc.run(FadeIn(money, shift=UP * 0.2), run_time=0.5)


def owner_examples(sc, s, k, lang="vi"):
    t = _tr(lang)
    heading(sc, k, t("Thử vài ví dụ", "A few examples"))
    ex = [(t("Ý định trong khiếu nại tiếng Hàn", "Intent in a Korean complaint"), "Claude", k.PURPLE),
          (t("Tiền hoàn theo 5 bậc chính sách", "Refund under a 5-tier policy"), "Code", k.GOLD),
          (t("Định giá lại phòng mỗi vài giây", "Repricing rooms every few seconds"), t("Hệ thống chuyên dụng", "Specialized system"), k.MUTED),
          (t("Duyệt đền bù thiện chí 40 triệu đồng", "Approve a 40M dong goodwill payout"), t("Con người", "Human"), k.PINK)]
    mobs = []
    for job, owner, col in ex:
        a = card(k, job, k.MUTED, 24, 40, min_w=6.6, bold=False)
        b = card(k, owner, col, 24, 20, min_w=3.6)
        r = VGroup(a, b).arrange(RIGHT, buff=0.9)
        mobs.append(VGroup(r, arrow(k, a, b, color=col)))
    VGroup(*mobs).arrange(DOWN, buff=0.3).move_to(DOWN * 0.45)
    for i, m in enumerate(mobs):
        sc.wait_until(sc.at(i + 1))
        sc.run(FadeIn(m[0][0]), run_time=0.3)
        sc.run(GrowArrow(m[1]), FadeIn(m[0][1], shift=LEFT * 0.2), run_time=0.4)


def limits(sc, s, k, lang="vi"):
    t = _tr(lang)
    heading(sc, k, t("Giới hạn của Claude → cách thiết kế bù lại", "Claude's limits → the design fix"), 34)
    hl = k.label(t("GIỚI HẠN", "LIMIT"), 22, k.PINK, bold=True).move_to(LEFT * 3.4 + UP * 2.2)
    hr = k.label(t("CÁCH XỬ LÝ", "FIX"), 22, k.GREEN, bold=True).move_to(RIGHT * 3.4 + UP * 2.2)
    sc.run(FadeIn(hl), FadeIn(hr), run_time=0.3)
    pairs = [(t("Kiến thức chỉ tới một mốc thời gian", "Knowledge stops at a cutoff date"), t("Cấp dữ liệu qua tool / truy xuất", "Supply data via tools / retrieval")),
             (t("Nói sai mà vẫn rất trôi chảy", "Wrong but fluent"), t("Trích nguồn · kiểm bằng code", "Cite sources · check with code")),
             (t("Không nhớ giữa các phiên", "No memory between sessions"), t("Hệ thống tự lưu trạng thái", "Your system keeps the state")),
             (t("Đúng từng chữ nhưng sai ý", "Follows words, misses intent"), t("Chỉ dẫn rõ ràng + bộ eval", "Clear instructions + evals"))]
    mobs = []
    for a, b in pairs:
        l = card(k, a, k.PINK, 22, 40, min_w=5.4, bold=False)
        r = card(k, b, k.GREEN, 22, 34, min_w=5.4, bold=False)
        mobs.append(VGroup(l, r).arrange(RIGHT, buff=1.2))
    VGroup(*mobs).arrange(DOWN, buff=0.3).move_to(DOWN * 0.6)
    beats = [1, 2, 3, 4]
    for b, m in zip(beats, mobs):
        sc.wait_until(sc.at(b))
        ar = arrow(k, m[0], m[1], color=k.GREEN)
        sc.run(FadeIn(m[0]), run_time=0.25)
        sc.run(GrowArrow(ar), FadeIn(m[1], shift=LEFT * 0.2), run_time=0.35)


# ── Bước 4: cách triển khai ──────────────────────────────────
def three_ways(sc, s, k, lang="vi"):
    t = _tr(lang)
    badge = _step_badge(k, 4, t("Chọn cách triển khai", "Choose how to build"))
    sc.run(FadeIn(badge), run_time=0.5)
    sc.wait_until(sc.at(1))
    ways = VGroup(*[card(k, w, c, 30, 18, min_w=3.8) for w, c in
                    (("Messages API", k.ACCENT), ("Agent SDK", k.GREEN), ("Managed Agents", k.PURPLE))]).arrange(RIGHT, buff=0.4)
    ways.move_to(UP * 0.6)
    sc.run(*[FadeIn(w, shift=UP * 0.2) for w in ways], run_time=0.6)
    sc.wait_until(sc.at(2))
    qs = VGroup(card(k, t("Ai chạy vòng lặp agent?", "Who runs the agent loop?"), k.GOLD, 28, 30),
                card(k, t("Dữ liệu lưu ở đâu?", "Where is the data stored?"), k.GOLD, 28, 30)).arrange(RIGHT, buff=0.6).move_to(DOWN * 1.7)
    sc.run(FadeIn(qs[0], shift=UP * 0.2), run_time=0.4)
    sc.run(FadeIn(qs[1], shift=UP * 0.2), run_time=0.4)


def ownership_chart(sc, s, k, lang="vi"):
    t = _tr(lang)
    rows = [t("Mô hình (Claude)", "Model (Claude)"), t("Vòng lặp agent", "Agent loop"), t("Chạy tool", "Tool execution"),
            t("Sandbox / môi trường", "Sandbox / runtime"), t("Trạng thái phiên", "Session state")]
    A, Y, S = "Anthropic", t("Bạn", "You"), t("SDK, trong app", "SDK, in your app")
    infra = t("Hạ tầng của bạn", "Your infra")
    cols = [("Messages API", [A, Y, Y, Y, Y]),
            ("Agent SDK", [A, S, infra, infra, t("Máy của bạn", "Your machines")]),
            ("Managed Agents (beta)", [A, A, A, t("Anthropic / tự host", "Anthropic / self-host"), t("Lưu tới khi xóa", "Kept until deleted")])]
    x0, cw, rh = -1.75, 3.1, 0.78
    top = 2.4
    rlabels = VGroup(*[k.label(r, 22, k.INK, bold=True, max_width=3.3).move_to(LEFT * 4.9 + UP * (top - 0.8 - i * rh), aligned_edge=LEFT)
                       for i, r in enumerate(rows)])
    for m in rlabels:
        m.align_to(LEFT * 6.7, LEFT)
    sc.run(FadeIn(rlabels), run_time=0.4)

    def cell(text, j, i):
        col = k.PURPLE if text == A or text.startswith("Lưu") or text.startswith("Kept") or text.startswith("Anthropic /") else (
            k.GREEN if text == S else k.MUTED)
        r = RoundedRectangle(corner_radius=0.1, width=cw - 0.15, height=rh - 0.14, color=col, stroke_width=0)
        r.set_fill(col, opacity=0.55 if col != k.MUTED else 0.3)
        r.move_to(RIGHT * (x0 + j * cw) + UP * (top - 0.8 - i * rh))
        return VGroup(r, k.label(text, 18, k.INK, bold=True, max_width=cw - 0.3).move_to(r))

    beats = {0: 0, 1: 4, 2: 6}
    for j, (name, vals) in enumerate(cols):
        sc.wait_until(sc.at(beats[j]))
        h = k.label(name, 22, k.GOLD if j == 2 else k.ACCENT, bold=True, max_width=cw - 0.1).move_to(RIGHT * (x0 + j * cw) + UP * top)
        cells = VGroup(*[cell(v, j, i) for i, v in enumerate(vals)])
        sc.run(FadeIn(h), run_time=0.3)
        sc.run(*[FadeIn(c, shift=DOWN * 0.1) for c in cells], run_time=0.6)
        if j == 0:
            sc.wait_until(sc.at(3))
            note = k.label(t("tốn công nhất · kiểm soát từng bước", "most work · full control"), 22, k.ACCENT).move_to(DOWN * 2.6)
            sc.run(FadeIn(note), run_time=0.3)
        if j == 1:
            sc.run(FadeOut(note), run_time=0.2)
            note = k.label(t("khung agent có sẵn · chạy trên hạ tầng của bạn", "ready-made agent loop · runs on your infra"), 22, k.GREEN).move_to(DOWN * 2.6)
            sc.run(FadeIn(note), run_time=0.3)
        if j == 2:
            sc.run(FadeOut(note), run_time=0.2)
            sc.wait_until(sc.at(7))
            note = k.label(t("hợp việc chạy lâu, không đồng bộ", "fits long-running, async work"), 22, k.PURPLE).move_to(DOWN * 2.6)
            sc.run(FadeIn(note), run_time=0.3)


def managed_caveat(sc, s, k, lang="vi"):
    t = _tr(lang)
    name = card(k, "Managed Agents", k.PURPLE, 40, 20).move_to(UP * 2.2)
    beta = card(k, "BETA", k.GOLD, 24, 6, pad=0.3).next_to(name, RIGHT, buff=0.3)
    sc.run(FadeIn(name), FadeIn(beta), run_time=0.5)
    items = [(t("Chưa hỗ trợ Zero Data Retention (ZDR)", "Not eligible for Zero Data Retention (ZDR)"), 1),
             (t("Chưa có HIPAA BAA (hồ sơ y tế ở Mỹ)", "No HIPAA BAA (US medical records)"), 2),
             (t("Lịch sử lưu bên Anthropic tới khi bạn xóa", "History kept by Anthropic until you delete it"), 3)]
    rows = VGroup()
    for text, _ in items:
        x = k.label("×", 40, k.PINK, bold=True)
        rows.add(VGroup(x, k.label(text, 30, k.INK)).arrange(RIGHT, buff=0.35))
    rows.arrange(DOWN, aligned_edge=LEFT, buff=0.5).move_to(DOWN * 0.6)
    for (text, b), r in zip(items, rows):
        sc.wait_until(sc.at(b))
        sc.run(FadeIn(r, shift=RIGHT * 0.2), run_time=0.4)


def constraint_rule(sc, s, k, lang="vi"):
    t = _tr(lang)
    tag = _tag(k, t("QUY TẮC ĐỀ HỎI NHIỀU NHẤT", "THE MOST-TESTED RULE"), k.GOLD, 30).move_to(UP * 2.4)
    sc.run(FadeIn(tag), run_time=0.4)
    a = card(k, t("1. Loại theo ràng buộc cứng", "1. Eliminate by hard constraints"), k.PINK, 32, 40, min_w=7.0).move_to(UP * 0.6)
    b = card(k, t("2. Rồi mới so chi phí, tiện lợi", "2. Then compare cost, convenience"), k.GREEN, 32, 40, min_w=7.0).move_to(DOWN * 1.4)
    sc.run(FadeIn(a, shift=DOWN * 0.2), run_time=0.5)
    sc.run(GrowArrow(arrow(k, a, b, vertical=True)), FadeIn(b, shift=DOWN * 0.2), run_time=0.6)


def funnel(sc, s, k, lang="vi"):
    t = _tr(lang)
    head = k.label(t("Phễu lọc cho", "Filter funnel for") + " " + _hotel_name(lang), 32, k.INK, bold=True).to_edge(UP, buff=0.35)
    sc.run(FadeIn(head), run_time=0.4)
    opts = VGroup(*[card(k, n, c, 24, 16, min_w=3.0) for n, c in
                    (("Messages API", k.ACCENT), ("Agent SDK", k.GREEN), ("Managed Agents", k.PURPLE))]).arrange(DOWN, buff=0.5)
    opts.move_to(LEFT * 5.0 + DOWN * 0.6)
    sc.run(FadeIn(opts), run_time=0.4)
    gx1, gx2, gy = -2.7, 1.9, -0.6
    g1 = Rectangle(width=0.25, height=3.6, color=k.GOLD, stroke_width=0).set_fill(k.GOLD, 0.6).move_to(RIGHT * gx1 + UP * gy)
    g2 = Rectangle(width=0.25, height=3.6, color=k.ACCENT, stroke_width=0).set_fill(k.ACCENT, 0.6).move_to(RIGHT * gx2 + UP * gy)
    sc.wait_until(sc.at(1))
    g1l = k.label(t("CỔNG 1", "GATE 1"), 20, k.GOLD, bold=True).next_to(g1, DOWN, buff=0.15)
    c1 = k.label(t("Ràng buộc: không bên ngoài giữ hộ chiếu", "Constraint: no outside party keeps passports"), 22, k.GOLD,
                 bold=True, width_chars=22).next_to(g1, UP, buff=0.2)
    sc.run(GrowFromEdge(g1, DOWN), FadeIn(g1l), FadeIn(c1), run_time=0.6)
    sc.wait_until(sc.at(2))
    sc.run(Create(cross(k, opts[2])), opts[2].animate.set_opacity(0.4), run_time=0.4)
    out = k.label(t("bị loại: lưu lịch sử phía Anthropic", "out: history stored by Anthropic"), 20, k.PINK,
                  width_chars=20).next_to(opts[2], DOWN, buff=0.2)
    sc.run(FadeIn(out), run_time=0.3)
    sc.run(opts[0].animate.move_to(RIGHT * (gx1 + gx2) / 2 + UP * (gy + 0.6)),
           opts[1].animate.move_to(RIGHT * (gx1 + gx2) / 2 + UP * (gy - 0.6)), run_time=0.6)
    sc.wait_until(sc.at(3))
    g2l = k.label(t("CỔNG 2", "GATE 2"), 20, k.ACCENT, bold=True).next_to(g2, DOWN, buff=0.15)
    c2 = k.label(t("Kiểm soát: người duyệt hoàn tiền, che hộ chiếu", "Control: human refund approval, mask passports"), 22,
                 k.ACCENT, bold=True, width_chars=24).next_to(g2, UP, buff=0.2)
    sc.run(GrowFromEdge(g2, DOWN), FadeIn(g2l), FadeIn(c2), run_time=0.6)
    sc.wait_until(sc.at(4))
    win = VGroup(check(k, 0.4), k.label("Messages API", 26, k.INK, bold=True)).arrange(RIGHT, buff=0.2)
    win_box = SurroundingRectangle(win, color=k.ACCENT, buff=0.2, corner_radius=0.15).set_fill(k.ACCENT, 0.15)
    winner = VGroup(win_box, win).move_to(RIGHT * 4.6 + UP * (gy + 0.6))
    sc.run(opts[0].animate.set_opacity(0.3), FadeIn(winner, shift=RIGHT * 0.2), run_time=0.5)
    sc.wait_until(sc.at(5))
    ok = card(k, t("Agent SDK: vẫn dùng được", "Agent SDK: still works"), k.GREEN, 22, 24).move_to(RIGHT * 4.6 + UP * (gy - 0.6))
    sc.run(opts[1].animate.set_opacity(0.3), FadeIn(ok, shift=RIGHT * 0.2), run_time=0.4)
    sc.wait_until(sc.at(6))
    cost = k.label(t("Giờ mới so chi phí", "Only now compare cost"), 28, k.GOLD, bold=True).to_edge(DOWN, buff=0.25)
    sc.run(Write(cost), run_time=0.5)


def deploy_traps(sc, s, k, lang="vi"):
    t = _tr(lang)
    tag = _tag(k, t("HAI BẪY Ở BƯỚC 4", "TWO TRAPS IN STEP 4"), k.PINK, 30).to_edge(UP, buff=0.5)
    sc.run(FadeIn(tag), run_time=0.3)
    sc.wait_until(sc.at(1))
    t1 = card(k, t("Rẻ hơn, tiện hơn…\nnhưng vi phạm tuân thủ", "Cheaper, easier…\nbut breaks compliance"), k.PINK, 28, 26, min_w=5.4).move_to(LEFT * 3.2 + UP * 0.3)
    sc.run(FadeIn(t1, shift=UP * 0.2), run_time=0.5)
    sc.wait_until(sc.at(2))
    t2 = card(k, t("Chạy Claude Code CLI\ntrên server như “sản phẩm”", "Running Claude Code CLI\non a server as a “product”"), k.PINK, 28, 26, min_w=5.4).move_to(RIGHT * 3.2 + UP * 0.3)
    sc.run(FadeIn(t2, shift=UP * 0.2), run_time=0.5)
    sc.wait_until(sc.at(3))
    note = k.label(t("Claude Code = công cụ cho kỹ sư, không phải hệ thống phục vụ khách",
                     "Claude Code = an engineer's tool, not a customer-facing system"), 26, k.GOLD, bold=True).move_to(DOWN * 2.0)
    sc.run(Write(note), run_time=0.8)


# ── Bước 5: tiêu chí thành công ──────────────────────────────
def smart(sc, s, k, lang="vi"):
    t = _tr(lang)
    badge = _step_badge(k, 5, t("Tiêu chí thành công phải kiểm chứng được", "Success criteria must be verifiable"))
    sc.run(FadeIn(badge), run_time=0.5)
    sc.wait_until(sc.at(1))
    words = [("S", "Specific", t("cụ thể", "specific")), ("M", "Measurable", t("đo được", "measurable")),
             ("A", "Achievable", t("khả thi", "achievable")), ("R", "Relevant", t("phù hợp", "relevant"))]
    cols = VGroup()
    for L, en, vi in words:
        big = k.label(L, 80, k.GOLD, bold=True)
        w = k.label(en, 26, k.INK, bold=True)
        cols.add(VGroup(big, w, k.label(vi, 22, k.MUTED) if lang == "vi" else VGroup()).arrange(DOWN, buff=0.15))
    cols.arrange(RIGHT, buff=1.1).move_to(UP * 0.4)
    for c in cols:
        sc.run(FadeIn(c, shift=UP * 0.2), run_time=0.3)
    sc.wait_until(sc.at(2))
    rules = VGroup(card(k, t("riêng cho từng việc", "per task"), k.ACCENT, 26, 20, min_w=3.6),
                   card(k, t("đo mốc ban đầu TRƯỚC khi xây", "measure the baseline BEFORE building"), k.GREEN, 26, 34)).arrange(RIGHT, buff=0.5)
    rules.move_to(DOWN * 2.2)
    sc.run(*[FadeIn(r, shift=UP * 0.2) for r in rules], run_time=0.5)


def metric_bars(sc, s, k, lang="vi"):
    t = _tr(lang)
    head = k.label(t("Hiện tại  vs  mục tiêu, theo từng việc", "Baseline  vs  target, per task"), 32, k.INK, bold=True).to_edge(UP, buff=0.4)
    sc.run(FadeIn(head), run_time=0.3)
    rows = [(t("Độ chính xác phân loại", "Classification accuracy"), 0.77, 0.95, "77%", "95%"),
            (t("Phản hồi đầu (trung vị)", "First reply (median)"), 1.0, 0.04, "7h", "15m"),
            (t("Giọng văn (thang 1–5)", "Tone (1–5 scale)"), 0.68, 0.84, "3.4", "4.2"),
            (t("Hộ chiếu trong log", "Passports in logs"), None, 0.0, "?", "0")]
    full = 6.8
    y = 1.9
    for i, (name, cur, tgt, cl, tl) in enumerate(rows):
        sc.wait_until(sc.at(i))
        lab = k.label(name, 24, k.INK, bold=True).move_to(LEFT * 6.6 + UP * y, aligned_edge=LEFT)
        x0 = LEFT * 1.6 + UP * y
        bg = Rectangle(width=max(0.08, (cur if cur is not None else 1.0) * full), height=0.32,
                       color=k.MUTED, stroke_width=0).set_fill(k.MUTED, 0.45 if cur is not None else 0.15)
        bg.move_to(x0 + UP * 0.2, aligned_edge=LEFT)
        fg = Rectangle(width=max(0.08, tgt * full), height=0.32, color=k.ACCENT, stroke_width=0).set_fill(k.ACCENT, 0.9)
        fg.move_to(x0 + DOWN * 0.2, aligned_edge=LEFT)
        lc = k.label(cl, 20, k.MUTED).next_to(bg, RIGHT, buff=0.15)
        lt = k.label(tl, 20, k.ACCENT, bold=True).next_to(fg, RIGHT, buff=0.15)
        sc.run(FadeIn(lab), GrowFromEdge(bg, LEFT), FadeIn(lc), run_time=0.4)
        sc.run(GrowFromEdge(fg, LEFT), FadeIn(lt), run_time=0.4)
        y -= 1.25
    legend = VGroup(VGroup(Rectangle(width=0.3, height=0.2, color=k.MUTED, stroke_width=0).set_fill(k.MUTED, 0.45),
                           k.label(t("hiện tại", "baseline"), 20, k.MUTED)).arrange(RIGHT, buff=0.15),
                    VGroup(Rectangle(width=0.3, height=0.2, color=k.ACCENT, stroke_width=0).set_fill(k.ACCENT, 0.9),
                           k.label(t("mục tiêu", "target"), 20, k.ACCENT)).arrange(RIGHT, buff=0.15)).arrange(RIGHT, buff=0.6)
    legend.to_edge(DOWN, buff=0.3)
    sc.run(FadeIn(legend), run_time=0.3)


def rewrite_table(sc, s, k, lang="vi"):
    t = _tr(lang)
    hdr = VGroup(k.label(t("× Không kiểm chứng được", "× Not verifiable"), 22, k.PINK, bold=True),
                 k.label(t("Thiếu", "Missing"), 22, k.GOLD, bold=True),
                 k.label(t("✓ Kiểm chứng được", "✓ Verifiable"), 22, k.GREEN, bold=True))
    xs = [-4.6, -1.3, 3.2]
    for h, x in zip(hdr, xs):
        h.move_to(RIGHT * x + UP * 3.1)
    sc.run(FadeIn(hdr), run_time=0.3)
    rows = [(t("“Khách hài lòng hơn nhiều”", "“Customers much happier”"), t("con số", "a number"),
             t("CSAT ≥ 4,3/5 (hiện 3,8)", "CSAT ≥ 4.3/5 (now 3.8)"), 1, 2),
            (t("“Agent đạt 90%”", "“The agent is 90%”"), t("tách theo việc", "split by task"),
             t("Phân loại đúng ≥ 95% trên 1.000 tin đã gán nhãn", "≥ 95% correct on 1,000 labeled messages"), 3, 4),
            (t("“Claude không bao giờ sai”", "“Claude is never wrong”"), t("khả thi", "achievable"),
             t("≤ 1% bản nháp sai thông tin đặt phòng", "≤ 1% of drafts with wrong booking details"), 5, 6),
            (t("“Rẻ hơn hiện tại”", "“Cheaper than today”"), t("đơn vị, ngân sách", "unit, budget"),
             t("Chi phí TB / hội thoại ≤ ngân sách đã chốt", "Avg cost / conversation ≤ agreed budget"), 7, 8)]
    y = 2.1
    for bad, miss, good, b1, b2 in rows:
        sc.wait_until(sc.at(b1))
        a = k.label(bad, 22, k.INK, max_width=3.4).move_to(RIGHT * xs[0] + UP * y)
        m = k.label(miss, 22, k.GOLD, max_width=2.4).move_to(RIGHT * xs[1] + UP * y)
        sc.run(FadeIn(a), FadeIn(m), run_time=0.35)
        sc.wait_until(sc.at(b2))
        g = card(k, good, k.GREEN, 20, 30, min_w=5.4, bold=False, pad=0.3).move_to(RIGHT * xs[2] + UP * y)
        sc.run(FadeIn(g, shift=LEFT * 0.2), run_time=0.4)
        y -= 1.45


# ── Tóm tắt ──────────────────────────────────────────────────
def one_page(sc, s, k, lang="vi"):
    t = _tr(lang)
    head = k.label(t("Cả bài trong một trang", "The whole lesson on one page"), 34, k.INK, bold=True).to_edge(UP, buff=0.35)
    sc.run(FadeIn(head), run_time=0.3)
    cards = _ptobs_cards(k, t).scale(0.95).move_to(UP * 1.3)
    subs = [t("khoảng cách + hàng rào", "gap + fence"), t("mỗi việc một phép đo", "one metric per task"),
            t("4 câu hỏi", "4 questions"), t("ràng buộc trước", "constraints first"), t("SMART + mốc ban đầu", "SMART + baseline")]
    traps = [t("thiết kế theo yêu cầu", "design from the request"), t("một điểm cho tất cả", "one score for all"),
             t("tính toán trong prompt", "math in the prompt"), t("chi phí trước tuân thủ", "cost before compliance"),
             t("“tốt hơn”, “rẻ hơn”", "“better”, “cheaper”")]
    sub_m = VGroup(*[k.label(x, 18, k.MUTED, max_width=2.2).next_to(c, DOWN, buff=0.15) for x, c in zip(subs, cards)])
    trap_m = VGroup(*[card(k, t("BẪY", "TRAP") + "\n" + x, k.PINK, 17, 14, min_w=2.2, bold=False).next_to(c, DOWN, buff=0.8)
                      for x, c in zip(traps, cards)])
    for i in range(5):
        sc.wait_until(sc.at(i + 1))
        sc.run(FadeIn(cards[i], shift=UP * 0.15), FadeIn(sub_m[i]), run_time=0.35)
    sc.wait_until(sc.at(6))
    for tm in trap_m:
        sc.run(FadeIn(tm, shift=UP * 0.15), run_time=0.3)


# ── Luyện đề ─────────────────────────────────────────────────
def practice_intro(sc, s, k, lang="vi"):
    t = _tr(lang)
    title = k.label(t("Luyện câu hỏi kiểu đề thi", "Exam-style practice"), 54, k.GOLD, bold=True).move_to(UP * 0.6)
    sc.run(Write(title), run_time=0.8)
    sc.wait_until(sc.at(1))
    pause = VGroup(Rectangle(width=0.25, height=0.9, color=k.INK, stroke_width=0).set_fill(k.INK, 1),
                   Rectangle(width=0.25, height=0.9, color=k.INK, stroke_width=0).set_fill(k.INK, 1)).arrange(RIGHT, buff=0.2)
    ring = Circle(radius=0.8, color=k.INK, stroke_width=4)
    p = VGroup(ring, pause.move_to(ring)).move_to(DOWN * 1.6 + LEFT * 2.2)
    txt = k.label(t("dừng video, tự trả lời trước", "pause and answer first"), 30, k.INK).next_to(p, RIGHT, buff=0.4)
    sc.run(FadeIn(p), FadeIn(txt), run_time=0.5)


def _question(sc, k, num, text, options, kind, size=22, width=12.6, x=0.0):
    qn = k.label(f"Q{num} · {kind}", 22, k.GOLD, bold=True).to_corner(UP + LEFT, buff=0.45)
    q = k.label(text, 26, k.INK, bold=True, width_chars=70, max_width=12.8).next_to(qn, DOWN, buff=0.25, aligned_edge=LEFT)
    opts = VGroup(*[card(k, f"{chr(65 + i)}.  {o}", k.MUTED, size, 80, min_w=width, bold=False, pad=0.35)
                    for i, o in enumerate(options)])
    for o in opts:
        o[1].align_to(o[0], LEFT).shift(RIGHT * 0.3)
    opts.arrange(DOWN, buff=0.18).next_to(q, DOWN, buff=0.4).set_x(x)
    return qn, q, opts


def _mark(sc, k, opts, right, wrong=()):
    anims = []
    for i in right:
        anims += [opts[i][0].animate.set_stroke(k.GREEN, width=4).set_fill(k.GREEN, 0.2)]
    for i in wrong:
        anims += [opts[i].animate.set_opacity(0.35)]
    sc.run(*anims, run_time=0.5)


def q1(sc, s, k, lang="vi"):
    t = _tr(lang)
    qn, q, opts = _question(sc, k, 1,
        t("Chính sách hoàn tiền của Sen Vàng có năm bậc, tùy thời gian báo hủy và loại phòng. Lãnh đạo muốn tự động hóa việc hoàn tiền. Thiết kế nào phù hợp nhất?",
          "Golden Lotus's refund policy has five tiers, by cancellation time and room type. Leadership wants to automate refunds. Which design fits best?"),
        [t("Đưa bảng chính sách vào prompt, để Claude tự tính tiền", "Put the policy table in the prompt; Claude calculates the amount"),
         t("Claude lấy dữ kiện, code tính tiền, khoản lớn do người duyệt", "Claude extracts facts, code calculates, large amounts go to a human"),
         t("Fine-tune một mô hình trên dữ liệu hoàn tiền cũ", "Fine-tune a model on past refund data"),
         t("Managed Agent tự hoàn mọi khoản, không cần duyệt", "A Managed Agent refunds everything, no approval")],
        t("MỘT ĐÁP ÁN", "SINGLE ANSWER"))
    sc.run(FadeIn(qn), FadeIn(q), run_time=0.5)
    sc.wait_until(sc.at(4))
    for i, o in enumerate(opts):
        sc.wait_until(sc.at(4 + i))
        sc.run(FadeIn(o, shift=UP * 0.1), run_time=0.3)
    sc.wait_until(sc.at(8))
    _mark(sc, k, opts, [1], [2, 3])
    sc.wait_until(sc.at(9))
    why = VGroup(*[k.label(x, 20, c, bold=True) for x, c in (
        (t("đọc yêu cầu → Claude", "read request → Claude"), k.PURPLE),
        (t("tính tiền → code", "calculate → code"), k.GOLD),
        (t("khoản lớn → người", "large amount → human"), k.PINK))]).arrange(RIGHT, buff=0.6).to_edge(DOWN, buff=0.25)
    for i, w in enumerate(why):
        sc.wait_until(sc.at(9 + i))
        sc.run(FadeIn(w), run_time=0.3)
    sc.wait_until(sc.at(12))
    sc.run(Create(cross(k, opts[0][1])), run_time=0.4)


def q2(sc, s, k, lang="vi"):
    t = _tr(lang)
    qn, q, opts = _question(sc, k, 2,
        t("Chuỗi phòng khám cần agent đọc/ghi file và chạy lệnh để xử lý tài liệu qua đêm. Có hồ sơ bệnh nhân, bắt buộc HIPAA BAA. Nhóm không muốn tự viết vòng lặp agent. Chọn cách nào?",
          "A clinic chain needs an agent that reads/writes files and runs commands overnight. Patient records, HIPAA BAA required. The team won't write its own agent loop. Which option?"),
        [t("Managed Agents — Anthropic chạy vòng lặp, hợp việc chạy lâu", "Managed Agents — Anthropic runs the loop, good for long tasks"),
         t("Claude Code CLI chạy theo lịch trên server", "Claude Code CLI on a server schedule"),
         t("Agent SDK trên hạ tầng của phòng khám, theo thiết lập tuân thủ sẵn có", "Agent SDK on the clinic's infrastructure, under existing compliance"),
         t("Tự viết vòng lặp trên Messages API", "Write your own loop on the Messages API")],
        t("MỘT ĐÁP ÁN", "SINGLE ANSWER"))
    sc.run(FadeIn(qn), FadeIn(q), run_time=0.5)
    sc.run(*[FadeIn(o, shift=UP * 0.1) for o in opts], run_time=0.6)
    for b, i in ((5, 0), (6, 1), (7, 3)):
        sc.wait_until(sc.at(b))
        sc.run(Create(cross(k, opts[i][1])), opts[i].animate.set_opacity(0.4), run_time=0.4)
    sc.wait_until(sc.at(8))
    _mark(sc, k, opts, [2])


def q3(sc, s, k, lang="vi"):
    t = _tr(lang)
    qn, q, opts = _question(sc, k, 3,
        t("Lãnh đạo yêu cầu “một AI agent làm được mọi việc”. Việc đầu tiên kiến trúc sư nên làm là gì?",
          "Leadership asks for “an AI agent that does everything”. What should the architect do first?"),
        [t("So giá các dòng mô hình để ngân sách được duyệt nhanh", "Compare model prices to get budget approved fast"),
         t("Làm nhanh một agent mẫu cho người dùng tự thấy nhu cầu", "Quickly build a prototype so users discover their needs"),
         t("Chọn một framework multi-agent vì “mọi việc”", "Pick a multi-agent framework, since it's “everything”"),
         t("Đo số liệu hiện tại, viết bài toán kèm mục tiêu và ràng buộc", "Measure today's numbers; write the problem with target and constraints")],
        t("MỘT ĐÁP ÁN", "SINGLE ANSWER"))
    sc.run(FadeIn(qn), FadeIn(q), run_time=0.5)
    sc.run(*[FadeIn(o, shift=UP * 0.1) for o in opts], run_time=0.6)
    sc.wait_until(sc.at(3))
    sc.run(*[opts[i].animate.set_opacity(0.35) for i in range(3)], run_time=0.6)
    sc.wait_until(sc.at(4))
    _mark(sc, k, opts, [3])
    sc.wait_until(sc.at(5))
    p = k.label(t("= bước P", "= step P"), 36, k.GOLD, bold=True).to_edge(DOWN, buff=0.3)
    sc.run(FadeIn(p, scale=0.8), run_time=0.4)


def q4(sc, s, k, lang="vi"):
    t = _tr(lang)
    qn, q, opts = _question(sc, k, 4,
        t("Hai việc nào KHÔNG nên giao cho Claude làm thành phần chính?", "Which TWO tasks should NOT have Claude as the main component?"),
        [t("Chấm gian lận 5.000 giao dịch thẻ/giây, mỗi giao dịch < 20 ms", "Fraud scoring 5,000 card transactions/sec, each < 20 ms"),
         t("Phân loại khiếu nại tiếng Hàn, Trung, Việt", "Classify complaints in Korean, Chinese, Vietnamese"),
         t("Soạn nháp trả lời khiếu nại để nhân viên duyệt", "Draft complaint replies for staff to review"),
         t("Trích điều khoản hủy từ 40 hợp đồng OTA dài", "Extract cancellation clauses from 40 long OTA contracts"),
         t("Tính VAT, phí dịch vụ từng dòng hóa đơn, chính xác tới từng đồng", "Compute VAT and fees per invoice line, exact to the dong")],
        t("CHỌN HAI", "CHOOSE TWO"), size=20, width=10.0, x=-1.4)
    sc.run(FadeIn(qn), FadeIn(q), run_time=0.5)
    sc.run(*[FadeIn(o, shift=UP * 0.1) for o in opts], run_time=0.6)
    sc.wait_until(sc.at(2))
    _mark(sc, k, opts, [0])
    w0 = k.label(t("hệ thống chuyên dụng", "specialized system"), 18, k.GREEN, bold=True)
    w0.next_to(opts[0], RIGHT, buff=0.2)
    sc.run(FadeIn(w0), run_time=0.3)
    sc.wait_until(sc.at(3))
    _mark(sc, k, opts, [4])
    w4 = k.label("code", 18, k.GREEN, bold=True).next_to(opts[4], RIGHT, buff=0.2)
    sc.run(FadeIn(w4), run_time=0.3)
    sc.wait_until(sc.at(4))
    sc.run(*[opts[i][0].animate.set_stroke(k.PURPLE, width=3) for i in (1, 2, 3)], run_time=0.5)
    cl = k.label(t("việc ngôn ngữ → đúng sở trường của Claude", "language tasks → Claude's strengths"), 24, k.PURPLE, bold=True)
    cl.to_edge(DOWN, buff=0.2)
    sc.run(FadeIn(cl), run_time=0.3)


def closing(sc, s, k, lang="vi"):
    t = _tr(lang)
    nxt = k.label(t("Tập sau: tiếp mảng Thiết kế giải pháp", "Next: more Solution Design"), 40, k.ACCENT, bold=True).move_to(UP * 1.8)
    sc.run(FadeIn(nxt, shift=UP * 0.2), run_time=0.5)
    sc.wait_until(sc.at(1))
    cmt = bubble(k, t("Phần nào bạn thấy khó? Để lại bình luận nhé.", "Which part is hardest for you? Leave a comment."), k.GOLD, 44, 28)
    cmt.move_to(DOWN * 0.1)
    sc.run(FadeIn(cmt, shift=UP * 0.2), run_time=0.5)
    sc.wait_until(sc.at(2))
    note = k.label(t("Thông tin đề thi có thể đổi — kiểm tra hướng dẫn chính thức trước ngày thi",
                     "Exam details can change — check the official guide before test day"), 22, k.MUTED).to_edge(DOWN, buff=0.5)
    sc.run(FadeIn(note), run_time=0.4)


# ── Thumbnail 1280x720 ───────────────────────────────────────
THUMB_TEXT = {
    "vi": ("ÔN THI CCAR-P  ·  TẬP 1", "Từ “làm AI agent”", "tới bản thiết kế", "5 bước + 4 câu luyện đề"),
    "en": ("CCAR-P EXAM PREP  ·  EP 1", "From “build an agent”", "to a real design", "5 steps + 4 practice questions"),
}


def thumbnail(sc, k, lang="vi"):
    tag_text, line1, line2, sub_text = THUMB_TEXT.get(lang, THUMB_TEXT["vi"])
    tag = k.label(tag_text, 30, k.MUTED, bold=True).to_corner(UP + LEFT, buff=0.6)
    left = VGroup(k.label(line1, 90, k.INK, bold=True), k.label(line2, 90, k.GOLD, bold=True))
    left.arrange(DOWN, aligned_edge=LEFT, buff=0.2).scale_to_fit_width(7.4).to_edge(LEFT, buff=0.75).shift(UP * 0.1)
    sub = k.label(sub_text, 40, k.ACCENT, bold=True).next_to(left, DOWN, aligned_edge=LEFT, buff=0.45)
    letters = VGroup(*[k.label(L, 64, k.GOLD if L == "P" else k.INK, bold=True) for L in "PTOBS"])
    boxes = VGroup(*[VGroup(RoundedRectangle(corner_radius=0.15, width=1.3, height=1.0, color=k.GOLD if L.text == "P" else k.ACCENT,
                                             stroke_width=4).set_fill(k.ACCENT, 0.12), L) for L in letters])
    for b in boxes:
        b[1].move_to(b[0])
    boxes.arrange(DOWN, buff=0.18).scale_to_fit_height(6.4).to_edge(RIGHT, buff=0.9)
    sc.add(tag, left, sub, boxes)
