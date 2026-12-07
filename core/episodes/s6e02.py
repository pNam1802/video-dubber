"""
Series "Ôn thi CCAR-P", tập 2: Mảng 1 · Thiết kế kiến trúc đầu cuối —
sáu khối của một hệ thống dùng Claude, lần theo một yêu cầu, ba nhịp xử lý, yêu cầu → cơ chế,
ngân sách độ trễ và đường xử lý khi lỗi. Tình huống xuyên suốt: khách sạn Sen Vàng (bản Anh: Golden Lotus).

Kịch bản: s6e02_vi.txt và s6e02_en.txt cùng 152 câu, cùng ranh giới đoạn nên dùng chung BOARD.
Bản Anh: s6e02_en.py gọi lại từng cảnh với lang="en". Dùng lại vài hàm phụ của s6e01.
"""
from __future__ import annotations

import sys
from pathlib import Path

from manim import (
    DOWN, LEFT, RIGHT, UP, Arrow, Circle, Create, DashedLine, FadeIn, FadeOut, GrowArrow, GrowFromEdge,
    Indicate, Line, Rectangle, RoundedRectangle, SurroundingRectangle, Triangle, VGroup, Write,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _kit import arrow, bubble, card, check, cross, database, heading, padlock  # noqa: E402
import s6e01 as _e1  # noqa: E402

_tr, _box, _question, _mark = _e1._tr, _e1._box, _e1._question, _e1._mark

BOARD = [(0, "series_open"), (2, "whole_system"), (5, "p95"), (10, "six_blocks"), (13, "architecture"),
         (39, "creds_trap"), (45, "trace_intro"), (48, "sequence"), (60, "pattern"), (64, "cadence_rule"),
         (67, "three_cadences"), (76, "cadence_examples"), (80, "mechanisms_intro"), (83, "mechanisms"),
         (89, "idempotent"), (94, "latency_budget"), (101, "failure_paths"), (110, "recap"),
         (116, "practice_intro"), (119, "q1"), (131, "q2"), (138, "q3"), (144, "q4"), (149, "closing")]


def _arr(k, a, b, color=None, width=4):
    return Arrow(a, b, buff=0.08, color=color or k.MUTED, stroke_width=width, max_tip_length_to_length_ratio=0.15)


# ── Mở đầu ───────────────────────────────────────────────────
def series_open(sc, s, k, lang="vi"):
    t = _tr(lang)
    code = k.label("CCAR-P", 84, k.GOLD, bold=True).move_to(UP * 2.2)
    ep = k.label(t("Tập 2 · Thiết kế kiến trúc đầu cuối", "Episode 2 · End-to-end architecture"), 34, k.INK).next_to(code, DOWN, buff=0.35)
    sc.run(Write(code), FadeIn(ep), run_time=0.9)
    sc.wait_until(sc.at(1))
    words = [t("bài toán", "problem"), t("chia việc", "tasks"), t("giao việc", "owners"),
             t("triển khai", "build"), t("tiêu chí", "success")]
    steps = VGroup(*[card(k, f"{L} · {w}", k.MUTED, 22, 14, min_w=2.2) for L, w in zip("PTOBS", words)])
    steps.arrange(RIGHT, buff=0.2).move_to(DOWN * 0.9)
    cap = k.label(t("Tập 1: quyết định xây cái gì", "Episode 1: deciding what to build"), 26, k.MUTED).next_to(steps, DOWN, buff=0.4)
    sc.run(*[FadeIn(x, shift=UP * 0.1) for x in steps], FadeIn(cap), run_time=0.7)
    ticks = VGroup(*[check(k, 0.35).next_to(x, UP, buff=0.12) for x in steps])
    sc.run(*[Create(x) for x in ticks], run_time=0.5)


def whole_system(sc, s, k, lang="vi"):
    t = _tr(lang)
    heading(sc, k, t("Tập này: vẽ toàn bộ hệ thống", "This time: draw the whole system"))
    boxes = VGroup(*[RoundedRectangle(corner_radius=0.15, width=1.6, height=1.0, color=k.MUTED, stroke_width=3)
                     for _ in range(5)]).arrange(RIGHT, buff=0.7).move_to(UP * 0.7)
    qs = VGroup(*[k.label("?", 40, k.MUTED, bold=True).move_to(b) for b in boxes])
    links = VGroup(*[_arr(k, boxes[i].get_right(), boxes[i + 1].get_left()) for i in range(4)])
    sc.run(FadeIn(boxes), FadeIn(qs), FadeIn(links), run_time=0.6)
    sc.wait_until(sc.at(1))
    dot = Circle(radius=0.16, color=k.GOLD, stroke_width=0).set_fill(k.GOLD, 1).next_to(boxes[0], LEFT, buff=0.3)
    sc.run(FadeIn(dot), run_time=0.2)
    sc.run(dot.animate.next_to(boxes[4], RIGHT, buff=0.3), run_time=1.2)
    items = VGroup(*[k.label(x, 26, c, bold=True) for x, c in (
        (t("đi qua những khối nào?", "which boxes?"), k.ACCENT),
        (t("mỗi khối lo việc gì?", "who does what?"), k.GOLD),
        (t("một khối hỏng thì sao?", "what if one breaks?"), k.PINK))]).arrange(RIGHT, buff=0.8).move_to(DOWN * 1.2)
    for it in items:
        sc.run(FadeIn(it, shift=UP * 0.15), run_time=0.35)
    sc.wait_until(sc.at(2))
    tag = card(k, t("Mảng 1 · Thiết kế giải pháp & kiến trúc", "Domain 1 · Solution Design & Architecture"), k.GOLD, 24, 40)
    tag.move_to(DOWN * 2.8)
    sc.run(FadeIn(tag, shift=UP * 0.2), run_time=0.5)


def p95(sc, s, k, lang="vi"):
    t = _tr(lang)
    req = card(k, t("“p95 dưới 8 giây”", "“p95 under 8 seconds”"), k.GOLD, 40, 30).move_to(UP * 2.4)
    sc.run(FadeIn(req, scale=0.9), run_time=0.5)
    sc.wait_until(sc.at(1))
    what = k.label(t("p95 là gì?", "what is p95?"), 30, k.MUTED).next_to(req, DOWN, buff=0.25)
    sc.run(FadeIn(what), run_time=0.3)

    sc.wait_until(sc.at(2))
    unit = 0.36
    secs = [1.5 + 6.1 * (i / 94) ** 2 for i in range(95)] + [8.6 + 0.7 * j for j in range(5)]
    base_y = -3.0
    bars = VGroup(*[Rectangle(width=0.1, height=v * unit, stroke_width=0).set_fill(k.ACCENT, 0.8) for v in secs])
    bars.arrange(RIGHT, buff=0.022, aligned_edge=DOWN).move_to(DOWN * 1.0)
    bars.shift(UP * (base_y - bars.get_bottom()[1]))
    axis = Line(bars.get_left() + LEFT * 0.1, bars.get_right() + RIGHT * 0.1, color=k.MUTED, stroke_width=2).align_to(bars, DOWN)
    lbl = k.label(t("100 tin nhắn · xếp nhanh → chậm", "100 messages · sorted fast to slow"), 22, k.MUTED).next_to(axis, DOWN, buff=0.15)
    sc.run(FadeOut(what), Create(axis), FadeIn(lbl), run_time=0.4)
    sc.run(*[GrowFromEdge(b, DOWN) for b in bars], run_time=1.2)

    sc.wait_until(sc.at(3))
    b95 = bars[94]
    tag = k.label(t("tin thứ 95 = p95", "#95 = p95"), 24, k.GOLD, bold=True).next_to(b95, UP, buff=0.5).shift(LEFT * 1.2)
    pointer = _arr(k, tag.get_bottom() + RIGHT * 0.6, b95.get_top() + UP * 0.05, k.GOLD, 3)
    sc.run(b95.animate.set_fill(k.GOLD, 1), FadeIn(tag), GrowArrow(pointer), run_time=0.5)

    sc.wait_until(sc.at(4))
    y8 = base_y + 8 * unit
    line8 = DashedLine(axis.get_left() + UP * (y8 - axis.get_y()), axis.get_right() + UP * (y8 - axis.get_y()),
                       color=k.PINK, stroke_width=3)
    l8 = k.label(t("8 giây", "8 s"), 22, k.PINK, bold=True).next_to(line8, UP, buff=0.05).align_to(line8, LEFT)
    sc.run(Create(line8), FadeIn(l8), run_time=0.5)
    sc.run(*[b.animate.set_fill(k.GREEN, 0.85) for b in bars[:94]], *[b.animate.set_fill(k.PINK, 0.9) for b in bars[95:]], run_time=0.5)
    ok = k.label(t("95% khách: trả lời trong 8 giây", "95% of guests: reply within 8 s"), 24, k.GREEN, bold=True)
    ok.move_to(LEFT * 3.4 + UP * 0.9)
    late = k.label(t("số ít chậm hơn", "a few are slower"), 22, k.PINK).next_to(bars[99], UP, buff=0.15).shift(LEFT * 0.9)
    sc.run(FadeIn(ok), FadeIn(late), run_time=0.4)


# ── Sáu khối ─────────────────────────────────────────────────
_BLOCKS = [  # (vi, en, màu, ẩn dụ vi, ẩn dụ en)
    ("Gateway", "Gateway", "ACCENT", "lễ tân", "front desk"),
    ("Orchestrator", "Orchestrator", "GOLD", "bếp trưởng", "head chef"),
    ("Dựng ngữ cảnh", "Context builder", "PURPLE", "sơ chế", "prep cook"),
    ("Claude", "Claude", "ORANGE", "đầu bếp", "the cook"),
    ("Công cụ", "Tools", "GREEN", "kho · thu ngân", "storeroom · till"),
    ("Kiểm đầu ra", "Output check", "PINK", "kiểm món", "dish inspector"),
]


def six_blocks(sc, s, k, lang="vi"):
    t = _tr(lang)
    heading(sc, k, t("Bộ khung chung: sáu khối", "The shared skeleton: six boxes"))
    cells = VGroup(*[_box(k, f"{i + 1} · {t(vi, en)}", None, k.MUTED, w=3.6, h=1.2, size=26)
                     for i, (vi, en, *_r) in enumerate(_BLOCKS)])
    cells.arrange_in_grid(rows=2, cols=3, buff=(0.5, 0.8)).move_to(DOWN * 0.2)
    sc.run(*[FadeIn(c, shift=UP * 0.1) for c in cells], run_time=0.7)
    sc.wait_until(sc.at(1))
    subs = VGroup(*[k.label(t(r[3], r[4]), 22, getattr(k, r[2])).next_to(c, DOWN, buff=0.12) for c, r in zip(cells, _BLOCKS)])
    shop = k.label(t("hình dung: một nhà hàng", "picture a restaurant"), 26, k.MUTED).to_edge(DOWN, buff=0.35)
    sc.run(*[c[0].animate.set_stroke(getattr(k, r[2])) for c, r in zip(cells, _BLOCKS)], FadeIn(subs), FadeIn(shop), run_time=0.6)
    sc.wait_until(sc.at(2))
    others = [c for i, c in enumerate(cells) if i != 3]
    sc.run(*[c.animate.set_opacity(0.35) for c in others], *[subs[i].animate.set_opacity(0.35) for i in range(6) if i != 3],
           cells[3][0].animate.set_fill(k.ORANGE, 0.3), run_time=0.5)
    note = card(k, t("khối duy nhất bạn KHÔNG tự xây", "the only box you do NOT build"), k.ORANGE, 24, 30)
    note.move_to(shop)
    sc.run(FadeOut(shop), FadeIn(note, shift=UP * 0.2), Indicate(cells[3], color=k.ORANGE), run_time=0.6)


def architecture(sc, s, k, lang="vi"):
    t = _tr(lang)
    col = lambda i: getattr(k, _BLOCKS[i][2])  # noqa: E731

    def blk(i, x, y, w=2.5, h=1.3):
        vi, en, _c, avi, aen = _BLOCKS[i]
        return _box(k, t(vi, en), t(avi, aen), col(i), w=w, h=h, size=24, sub_size=18).move_to(RIGHT * x + UP * y)

    caption = [None]

    def say(text, color=None):
        new = k.label(text, 26, color or k.INK, bold=True, max_width=12.8).move_to(DOWN * 3.35)
        anims = [FadeIn(new, shift=UP * 0.1)]
        if caption[0] is not None:
            anims.append(FadeOut(caption[0]))
        sc.run(*anims, run_time=0.4)
        caption[0] = new

    # 1 · Gateway (câu 0-2)
    chans = VGroup(*[card(k, c, k.MUTED, 18, 8, bold=False, pad=0.3, min_w=1.2)
                     for c in (t("Zalo", "Chat"), "Email", "OTA")]).arrange(DOWN, buff=0.2).move_to(LEFT * 6.15 + UP * 0.3)
    gw = blk(0, -4.05, 0.3, w=2.2, h=1.6)
    sc.run(FadeIn(gw), run_time=0.5)
    say(t("1 · cửa vào duy nhất", "1 · one front door"), k.ACCENT)
    sc.wait_until(sc.at(1))
    c_arrows = VGroup(*[_arr(k, c.get_right(), gw[0].get_left() + UP * (c.get_y() - gw.get_y()) * 0.5, width=3) for c in chans])
    sc.run(FadeIn(chans), *[GrowArrow(a) for a in c_arrows], run_time=0.6)
    sc.wait_until(sc.at(2))
    say(t("xác thực · chặn gửi quá nhiều · che dữ liệu cá nhân", "authenticate · rate limit · mask personal data"), k.ACCENT)

    # 2 · Orchestrator (câu 3-7)
    sc.wait_until(sc.at(3))
    orch = blk(1, -1.2, 0.3, w=2.8, h=1.8)
    a1 = _arr(k, gw.get_right(), orch.get_left())
    sc.run(GrowArrow(a1), FadeIn(orch), run_time=0.5)
    say(t("2 · code của bạn = trung tâm thiết kế", "2 · your code = the center of the design"), k.GOLD)
    sc.wait_until(sc.at(5))
    say(t("bước · trạng thái · thử lại · chờ người duyệt", "steps · state · retries · approval pauses"), k.GOLD)
    sc.wait_until(sc.at(6))
    say(t("Claude không nhớ gì giữa các lần gọi", "Claude remembers nothing between calls"), k.PINK)
    sc.wait_until(sc.at(7))
    mem = k.label(t("trí nhớ ở đây", "memory lives here"), 20, k.GOLD, bold=True).next_to(orch, DOWN, buff=0.12).shift(LEFT * 0.0)
    sc.run(Indicate(orch, color=k.GOLD), FadeIn(mem), run_time=0.6)

    # 3 · Context builder (câu 8-10)
    sc.wait_until(sc.at(8))
    ctx = blk(2, -1.2, 2.35, w=2.8, h=1.0)
    a2 = _arr(k, ctx.get_bottom(), orch.get_top())
    sc.run(FadeIn(ctx), GrowArrow(a2), run_time=0.5)
    say(t("3 · gom đúng thứ Claude cần đọc", "3 · gather exactly what Claude needs"), k.PURPLE)
    sc.wait_until(sc.at(9))
    say(t("lời dặn hệ thống · đoạn chính sách · lịch sử khách", "system instructions · policy passages · guest history"), k.PURPLE)
    sc.wait_until(sc.at(10))
    say(t("thiếu hoặc thừa nguyên liệu → lỗi chất lượng", "too little or too much → quality problems"), k.PINK)

    # 4 · Claude (câu 11-14)
    sc.wait_until(sc.at(11))
    mdl = blk(3, 1.95, 0.3, w=2.2, h=1.6)
    a3 = _arr(k, orch.get_right(), mdl.get_left(), k.ORANGE)
    api = k.label("API", 18, k.ORANGE, bold=True).next_to(a3, UP, buff=0.08)
    sc.run(GrowArrow(a3), FadeIn(api), FadeIn(mdl), run_time=0.5)
    say(t("4 · Claude, gọi qua API", "4 · Claude, called through the API"), k.ORANGE)
    sc.wait_until(sc.at(12))
    say(t("mỗi bước một mô hình phù hợp", "each step can use a different model"), k.ORANGE)
    sc.wait_until(sc.at(13))
    small = card(k, t("nhỏ · phân loại", "small · classify"), k.ORANGE, 18, 22, bold=False, pad=0.3).move_to(RIGHT * 1.95 + DOWN * 1.35)
    sc.run(FadeIn(small, shift=UP * 0.1), run_time=0.3)
    sc.wait_until(sc.at(14))
    big = card(k, t("mạnh · soạn thư", "strong · write"), k.ORANGE, 18, 22, pad=0.3).next_to(small, DOWN, buff=0.15)
    sc.run(FadeIn(big, shift=UP * 0.1), run_time=0.3)

    # 5 · Tools (câu 15-17)
    sc.wait_until(sc.at(15))
    tools = blk(4, -1.2, -2.0, w=2.8, h=1.0)
    a4 = _arr(k, orch.get_bottom() + DOWN * 0.3, tools.get_top(), k.GREEN)
    sc.run(FadeOut(mem), FadeIn(tools), GrowArrow(a4), run_time=0.5)
    say(t("5 · nối vào hệ thống gốc", "5 · connect to systems of record"), k.GREEN)
    sc.wait_until(sc.at(16))
    say(t("đặt phòng · khách hàng · thanh toán", "bookings · customers · payments"), k.GREEN)
    sc.wait_until(sc.at(17))
    lock = padlock(k, k.GREEN, 0.45).next_to(tools, LEFT, buff=0.25)
    sc.run(FadeIn(lock), run_time=0.3)
    say(t("Claude chỉ XIN gọi · code của bạn mới bấm nút", "Claude only ASKS · your code presses the button"), k.GREEN)

    # 6 · Output check (câu 18-20)
    sc.wait_until(sc.at(18))
    out = blk(5, 5.15, 0.3, w=2.6, h=1.6)
    a5 = _arr(k, mdl.get_right(), out.get_left(), k.PINK)
    sc.run(GrowArrow(a5), FadeIn(out), run_time=0.5)
    say(t("6 · kiểm trước khi tới tay khách", "6 · checked before the guest sees it"), k.PINK)
    sc.wait_until(sc.at(19))
    say(t("khớp dữ liệu đặt phòng · đúng chính sách", "matches booking data · follows policy"), k.PINK)
    sc.wait_until(sc.at(20))
    guest = card(k, t("khách", "guest"), k.GREEN, 20, 8, pad=0.3, min_w=1.3).move_to(RIGHT * 4.35 + DOWN * 1.75)
    staff = card(k, t("nhân viên", "staff"), k.ORANGE, 20, 10, pad=0.3, min_w=1.3).move_to(RIGHT * 6.0 + DOWN * 1.75)
    g_ar = _arr(k, out.get_bottom() + LEFT * 0.6, guest.get_top(), k.GREEN, 3)
    s_ar = _arr(k, out.get_bottom() + RIGHT * 0.6, staff.get_top(), k.ORANGE, 3)
    ok = k.label(t("đạt", "pass"), 16, k.GREEN).next_to(guest, DOWN, buff=0.08)
    bad = k.label(t("không đạt", "fail"), 16, k.ORANGE).next_to(staff, DOWN, buff=0.08)
    sc.run(GrowArrow(g_ar), GrowArrow(s_ar), FadeIn(guest), FadeIn(staff), FadeIn(ok), FadeIn(bad), run_time=0.5)

    # Giám sát (câu 21-25)
    sc.wait_until(sc.at(21))
    band = RoundedRectangle(corner_radius=0.15, width=13.6, height=0.6, color=k.ACCENT, stroke_width=2).set_fill(k.ACCENT, 0.1)
    band.move_to(UP * 3.55)
    band_t = k.label(t("GIÁM SÁT · phủ lên mọi khối", "OBSERVABILITY · across every box"), 20, k.ACCENT, bold=True).move_to(band)
    sc.run(FadeIn(band), FadeIn(band_t), run_time=0.5)
    say(t("không phải khối cuối · như camera phủ cả nhà hàng", "not a box at the end · cameras over the whole restaurant"), k.ACCENT)
    sc.wait_until(sc.at(22))
    say(t("đầu vào · đầu ra · mất bao lâu · tốn bao nhiêu", "input · output · how long · how much"), k.ACCENT)
    sc.wait_until(sc.at(23))
    say(t("bản ghi đó = trace", "that record = a trace"), k.GOLD)
    sc.wait_until(sc.at(24))
    say(t("không trace → không tìm lỗi · không đo chi phí · không chấm điểm",
          "no trace → no debugging · no cost · no scoring"), k.PINK)


def creds_trap(sc, s, k, lang="vi"):
    t = _tr(lang)
    head = k.label(t("Bẫy hay gặp", "A common trap"), 40, k.PINK, bold=True).to_edge(UP, buff=0.5)
    sc.run(Write(head), run_time=0.5)
    sc.wait_until(sc.at(1))
    wrong = bubble(k, t("“Đưa Claude mật khẩu cơ sở dữ liệu để nó tự tra đặt phòng”",
                        "“Give Claude the database password so it can look up bookings”"), k.MUTED, 40, 28).move_to(UP * 1.4)
    sc.run(FadeIn(wrong, shift=UP * 0.2), run_time=0.5)
    sc.wait_until(sc.at(2))
    x = cross(k, wrong)
    sc.run(Create(x), run_time=0.4)
    sc.wait_until(sc.at(3))
    sc.run(VGroup(wrong, x).animate.scale(0.6).set_opacity(0.4).next_to(head, DOWN, buff=0.5), run_time=0.5)
    claude = _box(k, "Claude", None, k.ORANGE, w=2.4, h=1.2, size=28).move_to(LEFT * 4.6 + DOWN * 0.9)
    tool = _box(k, t("Công cụ", "Tool"), t("giữ mật khẩu", "holds the password"), k.GREEN, w=2.8, h=1.4).move_to(DOWN * 0.9)
    db = database(k, k.PURPLE, 1.5, 1.1).move_to(RIGHT * 4.6 + DOWN * 0.7)
    lock = padlock(k, k.GOLD, 0.5).next_to(tool, UP, buff=0.15)
    sc.run(FadeIn(claude), run_time=0.4)
    sc.wait_until(sc.at(4))
    a1 = _arr(k, claude.get_right() + UP * 0.25, tool.get_left() + UP * 0.25)
    a2 = _arr(k, tool.get_right(), db.get_left())
    dbl = k.label(t("cơ sở dữ liệu", "database"), 20, k.PURPLE).next_to(db, DOWN, buff=0.15)
    least = k.label(t("quyền tối thiểu", "least privilege"), 22, k.GOLD).next_to(lock, UP, buff=0.1)
    sc.run(FadeIn(tool), GrowArrow(a1), GrowArrow(a2), FadeIn(db), FadeIn(dbl), FadeIn(lock), FadeIn(least), run_time=0.6)
    sc.wait_until(sc.at(5))
    back = _arr(k, tool.get_left() + DOWN * 0.25, claude.get_right() + DOWN * 0.25, k.GREEN)
    res = k.label(t("chỉ thấy kết quả", "sees only the result"), 22, k.GREEN, bold=True).next_to(VGroup(claude, tool), DOWN, buff=0.4)
    sc.run(GrowArrow(back), FadeIn(res), run_time=0.5)


# ── Lần theo một yêu cầu ─────────────────────────────────────
def trace_intro(sc, s, k, lang="vi"):
    t = _tr(lang)
    heading(sc, k, t("Lần theo một yêu cầu", "Follow one request"))
    sc.wait_until(sc.at(1))
    msg = bubble(k, t("“Chuyến bay bị hủy, cho tôi xin hoàn tiền một đêm…” (tiếng Trung)",
                      "“My flight was cancelled, please refund one night…” (in Chinese)"), k.ACCENT, 40, 28).move_to(UP * 0.5)
    sc.run(FadeIn(msg, shift=UP * 0.2), run_time=0.5)
    sc.wait_until(sc.at(2))
    rule = card(k, t("mỗi mũi tên = một lần gọi riêng = một chỗ có thể hỏng",
                     "every arrow = a separate call = a separate place to break"), k.PINK, 24, 60).move_to(DOWN * 2.0)
    sc.run(FadeIn(rule, shift=UP * 0.2), run_time=0.5)


def sequence(sc, s, k, lang="vi"):
    t = _tr(lang)
    names = [(t("Khách", "Guest"), k.INK), ("Gateway", k.ACCENT), ("Orchestrator", k.GOLD), ("Claude", k.ORANGE),
             (t("Hệ thống đặt phòng", "Booking system"), k.GREEN), (t("Nhân viên", "Staff"), k.PURPLE)]
    xs = [-5.75, -3.45, -1.15, 1.15, 3.45, 5.75]
    heads = VGroup(*[card(k, n, c, 19, 14, pad=0.28, min_w=2.0).move_to(RIGHT * x + UP * 3.5) for (n, c), x in zip(names, xs)])
    lanes = VGroup(*[DashedLine(RIGHT * x + UP * 3.1, RIGHT * x + DOWN * 3.7, color=k.MUTED, stroke_width=1.5, dash_length=0.1)
                     for x in xs])
    sc.run(FadeIn(heads), Create(lanes), run_time=0.6)
    row = [2.6]

    def msg(a, b, text, color=k.MUTED):
        y = row[0]
        length = abs(xs[b] - xs[a])
        ar = Arrow(RIGHT * xs[a] + UP * y, RIGHT * xs[b] + UP * y, buff=0.05, color=color, stroke_width=3,
                   max_tip_length_to_length_ratio=0.2 / length)
        lbl = k.label(text, 17, color, max_width=4.4).next_to(ar, UP, buff=0.04)
        sc.run(GrowArrow(ar), FadeIn(lbl), run_time=0.45)
        row[0] -= 0.48
        return ar

    def note(lane, text, color, side=RIGHT):
        y = row[0]
        lbl = k.label(text, 16, color, bold=True, max_width=2.1)
        box = RoundedRectangle(corner_radius=0.1, width=lbl.width + 0.2, height=lbl.height + 0.16, color=color, stroke_width=2)
        box.set_fill("#0f1117", 1)
        g = VGroup(box, lbl.move_to(box)).move_to(RIGHT * xs[lane] + UP * (y + 0.12))
        sc.run(FadeIn(g, scale=0.9), run_time=0.35)
        row[0] -= 0.48
        return g

    msg(0, 1, t("tin nhắn + số hộ chiếu", "message + passport no."), k.INK)
    sc.wait_until(sc.at(1))
    msg(1, 2, t("đã che · gắn mã khách", "masked · guest ID"), k.ACCENT)
    sc.wait_until(sc.at(2))
    nothing = k.label(t("chưa tới Claude", "nothing at Claude yet"), 16, k.MUTED).move_to(RIGHT * xs[3] + UP * 2.32)
    sc.run(FadeIn(nothing), run_time=0.3)
    sc.wait_until(sc.at(3))
    sc.run(FadeOut(nothing), run_time=0.2)
    msg(2, 3, t("#1 phân loại (model nhỏ)", "#1 classify (small model)"), k.ORANGE)
    sc.wait_until(sc.at(4))
    msg(3, 2, t("hoàn tiền · gấp · tiếng Trung", "refund · urgent · Chinese"), k.ORANGE)
    sc.wait_until(sc.at(5))
    msg(2, 4, t("lấy đặt phòng", "get booking"), k.GREEN)
    msg(4, 2, t("bản ghi thật", "the real record"), k.GREEN)
    sc.wait_until(sc.at(7))
    note(2, t("code tính số tiền", "code: amount"), k.GOLD)
    sc.wait_until(sc.at(8))
    msg(2, 3, t("#2 soạn thư tiếng Trung", "#2 write reply in Chinese"), k.ORANGE)
    msg(3, 2, t("bản nháp + dữ kiện đã dùng", "draft + facts used"), k.ORANGE)
    sc.wait_until(sc.at(9))
    msg(2, 5, t("số tiền > ngưỡng · duyệt?", "amount > threshold · approve?"), k.PURPLE)
    sc.wait_until(sc.at(10))
    note(2, t("tạm dừng · giữ trạng thái", "paused · state kept"), k.GOLD)
    sc.wait_until(sc.at(11))
    msg(5, 2, t("duyệt", "approved"), k.PURPLE)
    msg(2, 0, t("gửi trả lời", "reply sent"), k.GREEN)
    tr = card(k, t("cả hành trình → 1 trace", "whole journey → 1 trace"), k.ACCENT, 18, 24, pad=0.3)
    tr.move_to(RIGHT * 3.4 + UP * (row[0] + 0.48))
    sc.run(FadeIn(tr, shift=UP * 0.1), run_time=0.4)


def pattern(sc, s, k, lang="vi"):
    t = _tr(lang)
    heading(sc, k, t("Mẫu thiết kế đáng nhớ", "A pattern worth remembering"))
    sc.wait_until(sc.at(1))
    c1 = card(k, t("gọi 1: phân loại", "call 1: classify"), k.ORANGE, 24, 18, min_w=3.2)
    chk = card(k, t("kiểm", "check"), k.PINK, 24, 8, min_w=1.6)
    c2 = card(k, t("gọi 2: soạn thư", "call 2: write"), k.ORANGE, 24, 18, min_w=3.2)
    row = VGroup(c1, chk, c2).arrange(RIGHT, buff=0.9).move_to(UP * 1.2)
    ar = VGroup(arrow(k, c1, chk), arrow(k, chk, c2))
    sc.run(FadeIn(c1), run_time=0.3)
    sc.run(GrowArrow(ar[0]), FadeIn(chk), GrowArrow(ar[1]), FadeIn(c2), run_time=0.6)
    sc.wait_until(sc.at(2))
    bar = RoundedRectangle(corner_radius=0.15, width=row.width + 0.4, height=0.7, color=k.GOLD, stroke_width=3).set_fill(k.GOLD, 0.12)
    bar.next_to(row, DOWN, buff=0.4)
    bt = k.label(t("orchestrator giữ trạng thái giữa các lần gọi", "the orchestrator holds state between calls"), 22, k.GOLD, bold=True).move_to(bar)
    sc.run(FadeIn(bar), FadeIn(bt), run_time=0.5)
    sc.wait_until(sc.at(3))
    good = k.label(t("2 lần gọi nhỏ + kiểm ở giữa", "2 small calls + a check"), 26, k.GREEN, bold=True).move_to(LEFT * 3.3 + DOWN * 2.3)
    mono = card(k, t("1 lần gọi ôm hết mọi thứ", "1 call doing everything"), k.MUTED, 24, 24).move_to(RIGHT * 3.3 + DOWN * 2.3)
    gt = k.label(">", 44, k.INK, bold=True).move_to(DOWN * 2.3)
    sc.run(FadeIn(good), FadeIn(gt), FadeIn(mono), run_time=0.5)
    sc.run(Create(cross(k, mono)), run_time=0.4)


# ── Ba nhịp ──────────────────────────────────────────────────
def cadence_rule(sc, s, k, lang="vi"):
    t = _tr(lang)
    heading(sc, k, t("Ba nhịp gọi mô hình", "Three rhythms for calling the model"))
    sc.wait_until(sc.at(1))
    tags = VGroup(*[card(k, x, c, 28, 16, min_w=3.4) for x, c in (
        (t("thời gian thực", "real time"), k.ACCENT), (t("hàng đợi", "queue"), k.GOLD), (t("theo lô", "batch"), k.GREEN))])
    tags.arrange(RIGHT, buff=0.6).move_to(UP * 0.5)
    sc.run(*[FadeIn(x, shift=UP * 0.15) for x in tags], run_time=0.6)
    sc.wait_until(sc.at(2))
    q = k.label(t("Ai đang chờ câu trả lời?", "Who is waiting for the answer?"), 44, k.INK, bold=True).move_to(DOWN * 1.8)
    sc.run(Write(q), run_time=0.7)


def three_cadences(sc, s, k, lang="vi"):
    t = _tr(lang)
    cols = [
        (t("THỜI GIAN THỰC", "REAL TIME"), k.ACCENT, t("có người đang nhìn", "someone is watching"),
         [t("streaming: chữ hiện dần", "streaming: words appear live"), t("dùng model nhỏ khi được", "small models where possible")],
         t("chat với khách", "guest chat")),
        (t("HÀNG ĐỢI", "QUEUE"), k.GOLD, t("chậm vài phút cũng được", "minutes are fine"),
         [t("kích hoạt bởi sự kiện", "triggered by an event"), t("thử lại không ai hay", "retries nobody notices"),
          t("san đều lúc dồn dập", "smooths bursts")],
         t("trả lời review mới", "reply to new reviews")),
        (t("THEO LÔ (BATCH)", "BATCH"), k.GREEN, t("không ai đang chờ", "nobody is waiting"),
         [t("Message Batches API", "Message Batches API"), t("khoảng ½ giá", "about ½ the price"),
          t("kết quả trong ≤ 24 giờ", "results within 24 h")],
         t("báo cáo hằng đêm", "nightly reports")),
    ]
    beats = [(0, [1, 2]), (3, [4, 5, 5]), (6, [8, 8, 8])]
    for i, ((title, color, who, bullets, ex), (start, bbeats)) in enumerate(zip(cols, beats)):
        sc.wait_until(sc.at(start))
        x = (i - 1) * 4.4
        frame = RoundedRectangle(corner_radius=0.2, width=4.1, height=6.6, color=color, stroke_width=3).set_fill(color, 0.07)
        frame.move_to(RIGHT * x + DOWN * 0.2)
        hd = k.label(title, 26, color, bold=True, max_width=3.8).move_to(frame.get_top() + DOWN * 0.45)
        wh = k.label(who, 22, k.INK, bold=True, max_width=3.8).next_to(hd, DOWN, buff=0.3)
        sc.run(FadeIn(frame), FadeIn(hd), FadeIn(wh), run_time=0.5)
        prev = wh
        for j, (b, beat) in enumerate(zip(bullets, bbeats)):
            sc.wait_until(sc.at(beat))
            lb = k.label("• " + b, 21, k.INK, width_chars=28, max_width=3.6).next_to(prev, DOWN, buff=0.35 if j == 0 else 0.22)
            lb.align_to(frame, LEFT).shift(RIGHT * 0.3)
            sc.run(FadeIn(lb, shift=UP * 0.1), run_time=0.3)
            prev = lb
        exl = card(k, ex, color, 20, 26, bold=False, pad=0.3).move_to(frame.get_bottom() + UP * 0.6)
        sc.run(FadeIn(exl), run_time=0.3)


def cadence_examples(sc, s, k, lang="vi"):
    t = _tr(lang)
    heading(sc, k, t("Thử vài ví dụ", "A few examples"))
    rows = [(t("Gợi ý câu trả lời cho nhân viên đang nghe điện thoại", "Suggest replies to staff on a phone call"),
             t("thời gian thực", "real time"), k.ACCENT),
            (t("Email cảm ơn sau khi khách trả phòng", "Thank-you email after check-out"), t("hàng đợi", "queue"), k.GOLD),
            (t("Phân loại lại 200.000 đánh giá cũ", "Re-label 200,000 old reviews"), t("theo lô", "batch"), k.GREEN)]
    for i, (task, tag, color) in enumerate(rows):
        sc.wait_until(sc.at(i + 1))
        y = 1.3 - i * 1.6
        tk = card(k, task, k.MUTED, 24, 50, bold=False, min_w=7.6).move_to(LEFT * 2.2 + UP * y)
        tg = card(k, tag, color, 26, 14, min_w=3.0).move_to(RIGHT * 4.6 + UP * y)
        a = arrow(k, tk, tg, color)
        sc.run(FadeIn(tk), run_time=0.3)
        sc.run(GrowArrow(a), FadeIn(tg, shift=LEFT * 0.1), run_time=0.4)


# ── Yêu cầu → cơ chế ────────────────────────────────────────
def mechanisms_intro(sc, s, k, lang="vi"):
    t = _tr(lang)
    heading(sc, k, t("Biến yêu cầu thành cơ chế", "Turn requirements into mechanisms"))
    sc.wait_until(sc.at(1))
    vague = VGroup(*[card(k, x, k.MUTED, 28, 16) for x in (t("“tối ưu hơn”", "“make it faster”"), t("“bảo mật hơn”", "“more secure”"))])
    vague.arrange(RIGHT, buff=0.8).move_to(UP * 0.6)
    sc.run(FadeIn(vague), run_time=0.4)
    sc.run(*[Create(cross(k, v)) for v in vague], run_time=0.4)
    zero = k.label(t("0 điểm", "0 points"), 26, k.PINK, bold=True).next_to(vague, DOWN, buff=0.3)
    sc.run(FadeIn(zero), run_time=0.3)
    sc.wait_until(sc.at(2))
    good = card(k, t("cơ chế cụ thể", "a specific mechanism"), k.GREEN, 34, 24).move_to(DOWN * 2.2)
    ck = check(k, 0.5).next_to(good, LEFT, buff=0.3)
    sc.run(FadeIn(good, shift=UP * 0.2), Create(ck), run_time=0.5)


def mechanisms(sc, s, k, lang="vi"):
    t = _tr(lang)
    head = k.label(t("Yêu cầu → cơ chế", "Requirement → mechanism"), 34, k.INK, bold=True).to_edge(UP, buff=0.35)
    sc.run(FadeIn(head), run_time=0.3)
    rows = [
        (t("Độ trễ", "Latency"), k.ACCENT, t("streaming · model nhỏ để phân loại · prompt caching", "streaming · small model to classify · prompt caching")),
        (t("Chi phí", "Cost"), k.GOLD, t("model theo từng bước · caching · batch cho việc không gấp", "model per step · caching · batch for non-urgent work")),
        (t("Độ tin cậy", "Reliability"), k.GREEN, t("timeout · thử lại giãn cách · phương án dự phòng", "timeouts · retries with backoff · fallback")),
        (t("Bảo mật", "Security"), k.PINK, t("công cụ quyền tối thiểu · mật khẩu ngoài prompt", "least-privilege tools · secrets outside prompts")),
        (t("Tuân thủ", "Compliance"), k.PURPLE, t("che dữ liệu cá nhân trước · thời gian lưu · nhật ký", "mask personal data first · retention · audit log")),
        (t("Chất lượng", "Quality"), k.ORANGE, t("kiểm đầu ra · bộ test mỗi lần sửa · người duyệt ca rủi ro", "output checks · tests on every change · human review")),
    ]
    for i, (req, color, mech) in enumerate(rows):
        sc.wait_until(sc.at(i))
        y = 2.35 - i * 1.0
        rq = card(k, req, color, 24, 12, min_w=2.9, pad=0.35).move_to(LEFT * 4.9 + UP * y)
        mc = k.label(mech, 22, k.INK, max_width=8.9).move_to(RIGHT * 1.6 + UP * y)
        mc.align_to(RIGHT * -2.9, LEFT)
        if i == 1:
            sc.run(FadeOut(note), run_time=0.2)
        sc.run(FadeIn(rq, shift=RIGHT * 0.1), FadeIn(mc, shift=RIGHT * 0.1), run_time=0.45)
        if i == 0:
            note = k.label(t("caching = lưu sẵn phần đầu prompt dài", "caching = save the long start of a prompt"), 18, k.MUTED)
            note.next_to(mc, DOWN, buff=0.06).align_to(mc, LEFT)
            sc.run(FadeIn(note), run_time=0.3)


def idempotent(sc, s, k, lang="vi"):
    t = _tr(lang)
    word = k.label("idempotent", 56, k.GOLD, bold=True).move_to(UP * 2.9)
    sc.run(Write(word), run_time=0.7)
    sc.wait_until(sc.at(1))
    btn = VGroup(Circle(radius=0.55, color=k.INK, stroke_width=4),
                 Triangle(color=k.GOLD, stroke_width=0).set_fill(k.GOLD, 1).scale(0.25))
    btn.move_to(LEFT * 4.6 + UP * 0.9)
    x1 = k.label("× 1", 30, k.INK, bold=True).next_to(btn, RIGHT, buff=0.3)
    x10 = k.label("× 10", 30, k.INK, bold=True).next_to(x1, RIGHT, buff=0.6)
    same = card(k, t("= vẫn một thang máy tới", "= still one elevator comes"), k.GREEN, 26, 24).next_to(x10, RIGHT, buff=0.5)
    sc.run(FadeIn(btn), run_time=0.3)
    sc.run(Indicate(btn, color=k.GOLD), FadeIn(x1), run_time=0.4)
    sc.run(Indicate(btn, color=k.GOLD), FadeIn(x10), run_time=0.4)
    sc.run(FadeIn(same, shift=LEFT * 0.1), run_time=0.4)
    sc.wait_until(sc.at(2))
    sc.run(VGroup(btn, x1, x10, same).animate.scale(0.7).move_to(UP * 1.9), run_time=0.5)
    life = k.label(t("với công cụ hoàn tiền: chuyện sống còn", "for a refund tool: life or death"), 26, k.PINK, bold=True).move_to(UP * 0.9)
    sc.run(FadeIn(life), run_time=0.3)

    sc.wait_until(sc.at(3))
    orch = _box(k, "Orchestrator", None, k.GOLD, w=2.8, h=1.0, size=22).move_to(LEFT * 4.6 + DOWN * 1.2)
    pay = _box(k, t("Bên thanh toán", "Payment provider"), None, k.GREEN, w=3.2, h=1.0, size=22).move_to(RIGHT * 4.4 + DOWN * 1.2)
    a1 = _arr(k, orch.get_right() + UP * 0.25, pay.get_left() + UP * 0.25, k.INK)
    l1 = k.label(t("hoàn 1 triệu", "refund $40"), 20, k.INK).next_to(a1, UP, buff=0.05)
    sc.run(FadeIn(orch), FadeIn(pay), GrowArrow(a1), FadeIn(l1), run_time=0.6)
    sent = k.label(t("đã chuyển tiền", "money sent"), 20, k.GREEN, bold=True).next_to(pay, DOWN, buff=0.15)
    to = k.label(t("quá giờ!", "timeout!"), 22, k.PINK, bold=True).next_to(orch, DOWN, buff=0.15)
    sc.run(FadeIn(sent), FadeIn(to), run_time=0.4)
    a2 = _arr(k, orch.get_right() + DOWN * 0.25, pay.get_left() + DOWN * 0.25, k.PINK)
    l2 = k.label(t("thử lại", "retry"), 20, k.PINK).next_to(a2, DOWN, buff=0.05)
    sc.run(GrowArrow(a2), FadeIn(l2), run_time=0.4)
    twice = k.label(t("chuyển 2 lần?!", "paid twice?!"), 24, k.PINK, bold=True).next_to(sent, DOWN, buff=0.12)
    sc.run(FadeIn(twice), run_time=0.3)

    sc.wait_until(sc.at(4))
    key = card(k, t("mã yêu cầu: hoan-123", "key: refund-123"), k.GOLD, 20, 22, pad=0.3).move_to(DOWN * 3.2)
    ign = k.label(t("trùng mã → bỏ qua", "same key → ignored"), 22, k.GREEN, bold=True).move_to(twice)
    sc.run(FadeIn(key, shift=UP * 0.1), run_time=0.4)
    sc.run(FadeOut(twice), FadeIn(ign), l2.animate.set_color(k.GREEN), a2.animate.set_color(k.GREEN), run_time=0.5)


def latency_budget(sc, s, k, lang="vi"):
    t = _tr(lang)
    heading(sc, k, t("Ngân sách độ trễ", "A latency budget"))
    sc.wait_until(sc.at(1))
    unit = 1.5
    frame = Rectangle(width=8 * unit, height=1.0, color=k.MUTED, stroke_width=2).move_to(UP * 0.4)
    goal = k.label(t("p95 · 8 giây", "p95 · 8 seconds"), 28, k.GOLD, bold=True).next_to(frame, UP, buff=0.3)
    sc.run(Create(frame), FadeIn(goal), run_time=0.5)
    sc.wait_until(sc.at(2))
    money = k.label(t("coi 8 giây như một khoản tiền", "spend 8 seconds like money"), 24, k.MUTED).next_to(frame, DOWN, buff=0.3)
    sc.run(FadeIn(money), run_time=0.3)

    sc.wait_until(sc.at(3))
    sc.run(FadeOut(money), run_time=0.2)
    segs = [("gateway", "gateway", 0.3, k.ACCENT), (t("tra cứu", "retrieval"), "", 0.7, k.PURPLE),
            (t("phân loại", "classify"), "", 0.6, k.ORANGE), (t("đặt phòng", "booking"), "", 1.2, k.GREEN),
            (t("soạn thư", "draft reply"), "", 4.0, k.GOLD), (t("kiểm", "checks"), "", 0.4, k.PINK),
            (t("dự phòng", "reserve"), "", 0.8, k.MUTED)]
    x = frame.get_left()[0]
    rects, labels = [], []
    for i, (name, _x, sec, color) in enumerate(segs):
        r = Rectangle(width=sec * unit, height=1.0, stroke_width=1.5, color="#0f1117").set_fill(color, 0.75)
        r.move_to(frame).set_x(x + sec * unit / 2)
        x += sec * unit
        num = k.label(f"{sec:.1f}".replace(".", "," if lang == "vi" else "."), 18, "#0f1117", bold=True, max_width=r.width - 0.05).move_to(r)
        side = DOWN if i % 2 == 0 else UP
        nm = k.label(name, 20, color, bold=True).next_to(r, side, buff=0.15 if side is DOWN else 0.15)
        if i == 4:
            nm = k.label(name, 24, color, bold=True).next_to(r, DOWN, buff=0.15)
        rects.append(VGroup(r, num))
        labels.append(nm)
    sc.run(FadeOut(goal), run_time=0.2)
    goal.next_to(frame, UP, buff=0.9)
    for i in (0, 1, 2, 3, 5, 6):
        sc.run(FadeIn(rects[i]), FadeIn(labels[i]), run_time=0.3)
    sc.run(FadeIn(goal), run_time=0.2)

    sc.wait_until(sc.at(4))
    sc.run(GrowFromEdge(rects[4], LEFT), FadeIn(labels[4]), run_time=0.7)
    half = k.label(t("≈ một nửa ngân sách", "≈ half the budget"), 24, k.GOLD, bold=True).next_to(labels[4], DOWN, buff=0.2)
    sc.run(FadeIn(half), run_time=0.3)
    sc.wait_until(sc.at(5))
    fix = card(k, t("tối ưu ở đây trước: streaming + caching", "optimize here first: streaming + caching"), k.GOLD, 24, 44).move_to(DOWN * 2.6)
    sc.run(FadeIn(fix, shift=UP * 0.15), Indicate(rects[4], color=k.GOLD), run_time=0.6)
    sc.wait_until(sc.at(6))
    gw_note = k.label(t("cắt ở gateway ≈ chẳng đổi gì", "trimming the gateway ≈ nothing"), 22, k.MUTED).next_to(fix, DOWN, buff=0.25)
    sc.run(Indicate(rects[0], color=k.PINK), FadeIn(gw_note), run_time=0.6)


def failure_paths(sc, s, k, lang="vi"):
    t = _tr(lang)
    heading(sc, k, t("Đường đi khi có lỗi", "Paths for failures"))
    names = [(t("Yêu cầu", "Request"), k.INK), (t("Gọi Claude", "Call Claude"), k.ORANGE), (t("Gọi công cụ", "Call tool"), k.GREEN),
             (t("Kiểm đầu ra", "Check output"), k.PINK), (t("Trả lời", "Reply"), k.GREEN)]
    boxes = VGroup(*[_box(k, n, None, c, w=2.2, h=0.9, size=22).move_to(RIGHT * (i - 2) * 2.65 + UP * 1.6)
                     for i, (n, c) in enumerate(names)])
    links = VGroup(*[_arr(k, boxes[i].get_right(), boxes[i + 1].get_left()) for i in range(4)])
    sc.run(FadeIn(boxes), FadeIn(links), run_time=0.6)
    sc.wait_until(sc.at(1))
    bad = k.label(t("kiến trúc tốt được chấm vào ngày xấu", "a good architecture is judged on bad days"), 24, k.MUTED).move_to(UP * 0.4)
    sc.run(FadeIn(bad), run_time=0.3)
    sc.wait_until(sc.at(3))
    nowhere = card(k, t("hỏng → “không đi đâu cả”", "broken → “nowhere”"), k.PINK, 26, 30).move_to(DOWN * 1.2)
    nx = cross(k, nowhere)
    sc.run(FadeIn(nowhere), run_time=0.3)
    sc.run(Create(nx), run_time=0.4)

    def branch(i, text, color):
        b = card(k, text, color, 18, 15, bold=False, pad=0.3, min_w=2.4).move_to(RIGHT * (i - 2) * 2.65 + DOWN * 0.6)
        a = _arr(k, boxes[i].get_bottom(), b.get_top(), color, 3)
        sc.run(GrowArrow(a), FadeIn(b), run_time=0.4)
        return b

    sc.wait_until(sc.at(4))
    sc.run(FadeOut(bad), FadeOut(nowhere), FadeOut(nx), run_time=0.3)
    b1 = branch(1, t("timeout / quá tải: thử lại giãn cách, tối đa ×3", "timeout / overload: retry with backoff, max ×3"), k.ORANGE)
    sc.wait_until(sc.at(5))
    b2 = branch(2, t("công cụ lỗi: trả lỗi về cho Claude", "tool error: return it to Claude"), k.GREEN)
    sc.wait_until(sc.at(6))
    b3 = branch(3, t("không đạt: KHÔNG gửi khách", "fails: NEVER send to guest"), k.PINK)
    sc.wait_until(sc.at(7))
    safe = card(k, t("Hàng chờ nhân viên · tin báo đã nhận · giữ trạng thái", "Staff queue · “we got your message” · state kept"),
                k.GOLD, 24, 60).move_to(DOWN * 2.5)
    arrs = [_arr(k, b.get_bottom(), safe.get_top() + RIGHT * (b.get_x() * 0.6), k.GOLD, 3) for b in (b1, b2, b3)]
    sc.run(*[GrowArrow(a) for a in arrs], FadeIn(safe), run_time=0.6)
    sc.wait_until(sc.at(8))
    never = k.label(t("= không bao giờ mất yêu cầu hoàn tiền", "= never lose a refund request"), 24, k.GREEN, bold=True)
    never.next_to(safe, DOWN, buff=0.2)
    sc.run(FadeIn(never), run_time=0.4)


def recap(sc, s, k, lang="vi"):
    t = _tr(lang)
    heading(sc, k, t("Tóm lại", "Summary"))
    items = [t("Sáu khối + lớp giám sát phủ lên tất cả", "Six boxes + observability over all of them"),
             t("Mỗi lần gọi Claude ngắn · orchestrator giữ trạng thái", "Short Claude calls · orchestrator holds state"),
             t("Chọn nhịp: ai đang chờ?", "Pick the rhythm: who is waiting?"),
             t("Mỗi yêu cầu → một cơ chế cụ thể", "Every requirement → a specific mechanism"),
             t("Mọi lỗi đều có chỗ đáp an toàn", "Every failure lands somewhere safe")]
    rows = VGroup()
    for x in items:
        r = VGroup(check(k, 0.4), k.label(x, 28, k.INK, bold=True)).arrange(RIGHT, buff=0.35)
        rows.add(r)
    rows.arrange(DOWN, aligned_edge=LEFT, buff=0.42).move_to(DOWN * 0.3)
    for i, r in enumerate(rows):
        sc.wait_until(sc.at(i + 1))
        sc.run(Create(r[0]), FadeIn(r[1], shift=RIGHT * 0.1), run_time=0.4)


def practice_intro(sc, s, k, lang="vi"):
    _e1.practice_intro(sc, s, k, lang)


# ── Luyện đề ─────────────────────────────────────────────────
def q1(sc, s, k, lang="vi"):
    t = _tr(lang)
    qn, q, opts = _question(sc, k, 1,
        t("Công cụ đặt phòng thỉnh thoảng bị quá giờ dù phòng đã được giữ. Orchestrator thử lại, vài khách bị giữ hai phòng. Cách sửa tốt nhất?",
          "The booking tool sometimes times out even though the room was reserved. The orchestrator retries; some guests get two rooms. Best fix?"),
        [t("Bỏ hẳn việc thử lại ở bước đặt phòng", "Remove retries from the booking step"),
         t("Dặn Claude trong prompt: đừng bao giờ đặt hai lần", "Tell Claude in the prompt to never book twice"),
         t("Gắn mã duy nhất cho mỗi yêu cầu để hệ thống nhận ra trùng", "Give each request a unique key so duplicates are recognized"),
         t("Tăng thời gian chờ lên vài phút", "Raise the timeout to several minutes")],
        t("MỘT ĐÁP ÁN", "SINGLE ANSWER"))
    sc.run(FadeIn(qn), run_time=0.3)
    sc.wait_until(sc.at(1))
    sc.run(FadeIn(q), run_time=0.5)
    for i, o in enumerate(opts):
        sc.wait_until(sc.at(4 + i))
        sc.run(FadeIn(o, shift=UP * 0.1), run_time=0.3)
    sc.wait_until(sc.at(8))
    _mark(sc, k, opts, [2])
    tag = k.label("idempotent", 22, k.GREEN, bold=True).move_to(opts[2]).align_to(opts[2][0], RIGHT).shift(LEFT * 0.3)
    sc.run(FadeIn(tag), run_time=0.3)
    prev = opts
    why = {0: t("mất yêu cầu khi lỗi thật", "loses requests on real errors"),
           1: t("thử lại là do code, không phải Claude", "retries are code, not Claude"),
           3: t("chỉ hiếm hơn và chậm hơn", "only rarer and slower")}
    for n, (i, text) in enumerate(why.items()):
        sc.wait_until(sc.at(9 + n))
        note = k.label(f"{chr(65 + i)}: {text}", 22, k.PINK).next_to(prev, DOWN, buff=0.35 if prev is opts else 0.15)
        note.align_to(opts, LEFT).shift(RIGHT * 0.2)
        sc.run(opts[i].animate.set_opacity(0.35), FadeIn(note), run_time=0.4)
        prev = note


def q2(sc, s, k, lang="vi"):
    t = _tr(lang)
    qn, q, opts = _question(sc, k, 2,
        t("Mỗi tuần, gắn nhãn chủ đề cho ~200.000 đánh giá cũ để báo cáo sáng thứ Hai. Chi phí rất quan trọng. Chọn nhịp nào?",
          "Every week, label ~200,000 old reviews for a Monday-morning board report. Cost matters a lot. Which rhythm?"),
        [t("Thời gian thực, streaming từng đánh giá", "Real time, streaming each review"),
         t("Hàng đợi, xử lý ngay khi có đánh giá", "Queue, process each review as it arrives"),
         t("Theo lô qua Message Batches API", "Batch via the Message Batches API")],
        t("MỘT ĐÁP ÁN", "SINGLE ANSWER"))
    sc.run(FadeIn(qn), run_time=0.3)
    sc.wait_until(sc.at(1))
    sc.run(FadeIn(q), run_time=0.5)
    sc.wait_until(sc.at(3))
    sc.run(*[FadeIn(o, shift=UP * 0.1) for o in opts], run_time=0.5)
    sc.wait_until(sc.at(4))
    _mark(sc, k, opts, [2], [1])
    sc.wait_until(sc.at(5))
    why = VGroup(*[k.label(x, 24, c, bold=True) for x, c in (
        (t("không ai chờ từng kết quả", "nobody waits on each result"), k.GREEN),
        (t("giá khoảng một nửa", "about half the price"), k.GREEN))]).arrange(RIGHT, buff=0.8)
    why.next_to(opts, DOWN, buff=0.5)
    sc.run(FadeIn(why), run_time=0.4)
    sc.wait_until(sc.at(6))
    note = k.label(t("A: streaming = trả tiền cho tốc độ không ai cần", "A: streaming = paying for speed nobody needs"), 22, k.PINK)
    note.next_to(why, DOWN, buff=0.3)
    sc.run(opts[0].animate.set_opacity(0.35), FadeIn(note), run_time=0.4)


def q3(sc, s, k, lang="vi"):
    t = _tr(lang)
    qn, q, opts = _question(sc, k, 3,
        t("Chat trả lời mất 12 giây ở p95, mục tiêu 8 giây. Phần lớn thời gian ở bước soạn thư, dùng một system prompt rất dài, lần nào cũng giống hệt. Hai thay đổi nào hiệu quả nhất?",
          "Chat replies take 12 s at p95; the target is 8 s. Most time is in the reply-writing step, which uses a very long, identical system prompt. Which two changes help most?"),
        [t("Chuyển gateway sang máy chủ gần hơn", "Move the gateway to a closer server"),
         t("Prompt caching cho phần lời dặn dài", "Prompt caching for the long instructions"),
         t("Thêm một lần gọi để viết lại bản nháp", "Add a second call to rewrite the draft"),
         t("Streaming bản nháp khi đang sinh", "Stream the draft as it is generated"),
         t("Tăng số lần thử lại ở bước phân loại", "More retries in the classify step")],
        t("CHỌN HAI", "PICK TWO"), size=20)
    sc.run(FadeIn(qn), run_time=0.3)
    sc.wait_until(sc.at(1))
    sc.run(FadeIn(q), run_time=0.5)
    sc.wait_until(sc.at(3))
    sc.run(*[FadeIn(o, shift=UP * 0.1) for o in opts], run_time=0.5)
    sc.wait_until(sc.at(4))
    _mark(sc, k, opts, [1, 3])
    sc.wait_until(sc.at(5))
    _mark(sc, k, opts, [], [0, 2, 4])
    slow = k.label(t("không đụng tới chỗ đang chậm", "doesn't touch the slow part"), 22, k.PINK, bold=True).next_to(opts, DOWN, buff=0.3)
    sc.run(FadeIn(slow), run_time=0.3)


def q4(sc, s, k, lang="vi"):
    t = _tr(lang)
    qn = k.label(t("Q4 · TÌNH HUỐNG", "Q4 · SCENARIO"), 22, k.GOLD, bold=True).to_corner(UP + LEFT, buff=0.45)
    sc.run(FadeIn(qn), run_time=0.3)
    sc.wait_until(sc.at(1))
    prop = bubble(k, t("“Đưa mật khẩu DB vào prompt để Claude tự viết truy vấn cho nhanh”",
                       "“Put the DB password in the prompt so Claude can write its own queries”"), k.MUTED, 44, 26).move_to(UP * 2.0)
    sc.run(FadeIn(prop, shift=UP * 0.2), run_time=0.5)
    sc.wait_until(sc.at(2))
    sc.run(Create(cross(k, prop)), run_time=0.4)
    sc.wait_until(sc.at(3))
    claude = _box(k, "Claude", None, k.ORANGE, w=2.2, h=1.1, size=26).move_to(LEFT * 4.8 + DOWN * 0.9)
    tool = _box(k, t("Công cụ định sẵn", "Predefined tools"), t("chỉ đọc · đúng bảng cần", "read-only · needed tables"),
                k.GREEN, w=3.4, h=1.4).move_to(DOWN * 0.9)
    lock = padlock(k, k.GOLD, 0.45).next_to(tool, UP, buff=0.12)
    db = database(k, k.PURPLE, 1.4, 1.0).move_to(RIGHT * 4.8 + DOWN * 0.7)
    a2 = _arr(k, tool.get_right(), db.get_left())
    sc.run(FadeIn(tool), FadeIn(lock), FadeIn(db), GrowArrow(a2), run_time=0.6)
    sc.wait_until(sc.at(4))
    a1 = _arr(k, claude.get_right() + UP * 0.25, tool.get_left() + UP * 0.25, k.ORANGE)
    back = _arr(k, tool.get_left() + DOWN * 0.25, claude.get_right() + DOWN * 0.25, k.GREEN)
    res = k.label(t("chỉ thấy kết quả", "sees only results"), 22, k.GREEN, bold=True).next_to(VGroup(claude, tool), DOWN, buff=0.4)
    sc.run(FadeIn(claude), GrowArrow(a1), GrowArrow(back), FadeIn(res), run_time=0.6)


def closing(sc, s, k, lang="vi"):
    t = _tr(lang)
    nxt = k.label(t("Tập sau: LLM + công cụ, quy trình cố định hay agent?", "Next: model + tools, fixed workflow, or agent?"),
                  38, k.ACCENT, bold=True, max_width=12.8).move_to(UP * 1.8)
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
    "vi": ("ÔN THI CCAR-P  ·  TẬP 2", "Vẽ kiến trúc", "hệ thống Claude", "6 khối + 4 câu luyện đề"),
    "en": ("CCAR-P EXAM PREP  ·  EP 2", "Architect a", "Claude system", "6 boxes + 4 practice questions"),
}


def thumbnail(sc, k, lang="vi"):
    t = _tr(lang)
    tag_text, line1, line2, sub_text = THUMB_TEXT.get(lang, THUMB_TEXT["vi"])
    tag = k.label(tag_text, 30, k.MUTED, bold=True).to_corner(UP + LEFT, buff=0.6)
    left = VGroup(k.label(line1, 90, k.INK, bold=True), k.label(line2, 90, k.GOLD, bold=True))
    left.arrange(DOWN, aligned_edge=LEFT, buff=0.2).scale_to_fit_width(7.2).to_edge(LEFT, buff=0.75).shift(UP * 0.1)
    sub = k.label(sub_text, 40, k.ACCENT, bold=True).next_to(left, DOWN, aligned_edge=LEFT, buff=0.45)
    stack = VGroup(*[_box(k, t(vi, en), None, getattr(k, c), w=3.6, h=0.85, size=30)
                     for vi, en, c, *_r in _BLOCKS]).arrange(DOWN, buff=0.15)
    stack[3][0].set_fill(k.ORANGE, 0.4)
    stack.scale_to_fit_height(6.6).to_edge(RIGHT, buff=0.8)
    sc.add(tag, left, sub, stack)
