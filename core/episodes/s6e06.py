"""
Series "Ôn thi CCAR-P", tập 6: Mảng 1 · Gắn giải pháp với giá trị kinh doanh — năm trụ cột
(hiệu quả, năng suất, chuyển đổi trên nền chi phí giải pháp + SLA hiệu năng), cây giá trị,
ước tính giá trị ròng, kéo các đòn bẩy chi phí theo thứ tự, SLA có ngưỡng chất lượng và câu
chuyện giá trị. Tình huống xuyên suốt: trợ lý chat của Sen Vàng (bản Anh: Golden Lotus).

Kịch bản: s6e06_vi.txt và s6e06_en.txt cùng 126 câu, cùng ranh giới đoạn nên dùng chung BOARD.
Bản Anh: s6e06_en.py gọi lại từng cảnh với lang="en". Dùng lại hàm phụ của s6e01 và s6e03.
Số liệu là số hư cấu của bài học: 120.000 chat, 40% tự động, 6 phút, 120.000 đ/giờ,
900 đ AI/chat, 60 tr cố định → giá trị 576 tr, chi phí 168 tr, ròng 408 tr; hòa vốn ≈ 12%.
"""
from __future__ import annotations

import sys
from pathlib import Path

from manim import (
    DOWN, LEFT, RIGHT, UP, Create, DashedLine, FadeIn, FadeOut, GrowArrow, GrowFromEdge, Indicate, Line,
    Rectangle, RoundedRectangle, VGroup, Write,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _kit import bubble, card, check, heading, strike  # noqa: E402
import s6e01 as _e1  # noqa: E402
import s6e03 as _e3  # noqa: E402

_tr, _box, _question, _mark = _e1._tr, _e1._box, _e1._question, _e1._mark
_arr, _xmark, _captioner, _notes = _e3._arr, _e3._xmark, _e3._captioner, _e3._notes

BOARD = [(0, "series_open"), (2, "the_question"), (6, "pillars"), (18, "value_tree"), (29, "net_value"),
         (40, "cost_levers"), (49, "sla"), (58, "story"), (67, "drill"), (74, "recap"), (81, "q1"),
         (93, "q2"), (104, "q3"), (115, "q4"), (123, "closing")]


def _mil(lang, n):
    """Số triệu đồng: "576 tr" / "576M"."""
    return f"{n} tr" if lang == "vi" else f"{n}M"


# ── Mở đầu ───────────────────────────────────────────────────
def series_open(sc, s, k, lang="vi"):
    t = _tr(lang)
    code = k.label("CCAR-P", 84, k.GOLD, bold=True).move_to(UP * 2.2)
    ep = k.label(t("Tập 6 · Gắn giải pháp với giá trị kinh doanh", "Episode 6 · Tying solutions to business value"), 34,
                 k.INK, max_width=12.6)
    ep.next_to(code, DOWN, buff=0.35)
    sc.run(Write(code), FadeIn(ep), run_time=0.9)
    sc.wait_until(sc.at(1))
    big = _box(k, t("MỘT PROMPT", "ONE PROMPT"), None, k.PINK, w=2.8, h=0.75, size=22).move_to(LEFT * 3.2 + DOWN * 0.6)
    steps = VGroup(*[_box(k, x, None, c, w=1.35, h=0.65, size=18) for x, c in
                     [(t("trích", "extract"), k.ACCENT), (t("chuẩn", "norm"), k.GOLD), (t("so", "compare"), k.ACCENT),
                      (t("chấm", "score"), k.GOLD)]]).arrange(RIGHT, buff=0.2)
    steps.move_to(RIGHT * 2.6 + DOWN * 0.6)
    cut = _arr(k, big.get_right(), steps.get_left(), k.MUTED, 4)
    cap = k.label(t("Tập 5: chia nhỏ bài toán · cắt ở đâu?", "Episode 5: decomposition · where to cut?"), 24, k.MUTED)
    cap.move_to(DOWN * 2.2)
    sc.run(FadeIn(big), GrowArrow(cut), FadeIn(steps), FadeIn(cap), run_time=0.8)


def the_question(sc, s, k, lang="vi"):
    t = _tr(lang)
    heading(sc, k, t("Gắn giải pháp với giá trị kinh doanh", "Tying solutions to business value"))
    q = k.label(t("Thiết kế này đáng giá bao nhiêu?", "What is this design worth?"), 34, k.GOLD, bold=True).move_to(UP * 2.0)
    sc.run(Write(q), run_time=0.6)
    sc.wait_until(sc.at(1))
    val = _box(k, t("giá trị tạo ra", "value created"), None, k.GREEN, w=3.8, h=1.1, size=26).move_to(LEFT * 3.2 + UP * 0.5)
    cost = _box(k, t("chi phí vận hành", "cost to run"), None, k.PINK, w=3.8, h=1.1, size=26).move_to(RIGHT * 3.2 + UP * 0.5)
    vs = k.label("−", 60, k.INK, bold=True).move_to(UP * 0.5)
    sc.run(FadeIn(val, shift=RIGHT * 0.1), FadeIn(vs), FadeIn(cost, shift=LEFT * 0.1), run_time=0.6)
    sc.wait_until(sc.at(2))
    five = card(k, t("5 trụ cột giá trị", "5 value pillars"), k.GOLD, 32, 30, pad=0.45).move_to(DOWN * 1.1)
    sc.run(FadeIn(five, shift=UP * 0.1), run_time=0.5)
    sc.wait_until(sc.at(3))
    asks = [t("đo cái gì?", "what it measures"), t("đòn bẩy nào?", "which lever"), t("trình bày ra sao?", "how to present it")]
    chips = VGroup(*[card(k, a, k.ACCENT, 22, 24, bold=False, pad=0.35, min_w=3.6) for a in asks]).arrange(RIGHT, buff=0.4)
    chips.move_to(DOWN * 2.6)
    sc.run(*[FadeIn(c, shift=UP * 0.1) for c in chips], run_time=0.5)


# ── Năm trụ cột ──────────────────────────────────────────────
def _pillar(k, title, sub, color, x):
    box = RoundedRectangle(corner_radius=0.18, width=3.9, height=2.45, color=color, stroke_width=3).set_fill(color, 0.08)
    box.move_to(RIGHT * x + UP * 0.95)
    ttl = k.label(title, 24, color, bold=True, max_width=3.6).move_to(box.get_top() + DOWN * 0.38)
    sub = k.label(sub, 19, k.INK, bold=True, width_chars=22, max_width=3.6).next_to(ttl, DOWN, buff=0.18)
    return box, ttl, sub


def pillars(sc, s, k, lang="vi"):
    t = _tr(lang)
    heading(sc, k, t("Năm trụ cột giá trị", "The five value pillars"))
    xs = [-4.35, 0.0, 4.35]
    top = k.label(t("GIÁ TRỊ TẠO RA", "VALUE CREATED"), 20, k.MUTED, bold=True).move_to(UP * 2.55)
    sc.run(FadeIn(top), run_time=0.3)
    specs = [(1, 2, t("1 · HIỆU QUẢ", "1 · EFFICIENCY"), t("cùng việc, ít nguồn lực hơn", "same work, less input"),
              t("chi phí mỗi ca xử lý xong", "cost per resolved case"), k.GREEN),
             (3, 4, t("2 · NĂNG SUẤT", "2 · PRODUCTIVITY"), t("mỗi người làm được nhiều hơn", "more output per person"),
              t("số ca / người / ngày · tuần để thành thạo", "cases per person per day · weeks to proficiency"), k.ACCENT),
             (5, 6, t("3 · CHUYỂN ĐỔI", "3 · TRANSFORMATION"), t("làm được điều mới", "something new is possible"),
              t("lớn nhất · khó chứng minh trước nhất", "biggest · hardest to prove upfront"), k.PURPLE)]
    for (a, b, title, sub, metric, color), x in zip(specs, xs):
        sc.wait_until(sc.at(a))
        box, ttl, sb = _pillar(k, title, sub, color, x)
        sc.run(FadeIn(box), FadeIn(ttl), FadeIn(sb), run_time=0.45)
        sc.wait_until(sc.at(b))
        m = k.label(metric, 17, color, width_chars=26, max_width=3.6).move_to(box.get_bottom() + UP * 0.5)
        sc.run(FadeIn(m, shift=UP * 0.1), run_time=0.35)
    base = [(7, 8, t("4 · CHI PHÍ GIẢI PHÁP", "4 · SOLUTION COST"),
             t("token · hạ tầng · xây dựng · giám sát · người duyệt", "tokens · infra · build · monitoring · human review"),
             k.GOLD, -3.27),
            (9, 10, t("5 · SLA HIỆU NĂNG", "5 · PERFORMANCE SLA"),
             t("độ trễ · độ sẵn sàng · ngưỡng chất lượng", "latency · availability · quality floor"), k.PINK, 3.27)]
    for a, b, title, sub, color, x in base:
        sc.wait_until(sc.at(a))
        slab = RoundedRectangle(corner_radius=0.18, width=6.3, height=1.3, color=color, stroke_width=3).set_fill(color, 0.12)
        slab.move_to(RIGHT * x + DOWN * 1.15)
        ttl = k.label(title, 22, color, bold=True, max_width=5.9).move_to(slab.get_top() + DOWN * 0.35)
        sb = k.label(sub, 17, k.INK, max_width=5.9).next_to(ttl, DOWN, buff=0.18)
        sc.run(FadeIn(slab), FadeIn(ttl), FadeIn(sb), run_time=0.45)
    sc.wait_until(sc.at(10))
    warn = k.label(t("không đạt SLA → coi như chưa giao giá trị", "misses the SLA → value not delivered"), 22, k.PINK, bold=True)
    warn.move_to(DOWN * 2.3)
    sc.run(FadeIn(warn), run_time=0.4)
    sc.wait_until(sc.at(11))
    say = _captioner(sc, k)
    say(t("E · P · T trên nền C + S — “Every Project Transforms, if Cost and SLA hold”",
          "E · P · T on C + S — “Every Project Transforms, if Cost and SLA hold”"), k.GOLD)


# ── Cây giá trị ──────────────────────────────────────────────
def value_tree(sc, s, k, lang="vi"):
    t = _tr(lang)
    heading(sc, k, t("Cây giá trị: từ mục tiêu tới đòn bẩy", "The value tree: from goals to levers"), 36)
    xs = {"goal": -5.45, "pillar": -2.75, "kpi": 0.65, "lever": 4.8}
    heads = {c: k.label(h, 18, k.MUTED, bold=True).move_to(RIGHT * xs[c] + UP * 2.4) for c, h in
             [("goal", t("MỤC TIÊU", "GOAL")), ("pillar", t("TRỤ CỘT", "PILLAR")), ("kpi", "KPI"),
              ("lever", t("ĐÒN BẨY THIẾT KẾ", "DESIGN LEVER"))]}
    say = _captioner(sc, k)
    sc.run(FadeIn(heads["goal"]), FadeIn(heads["lever"]), run_time=0.4)
    say(t("lãnh đạo nói bằng mục tiêu · kiến trúc sư quyết định đòn bẩy", "leaders speak in goals · architects pick levers"),
        k.INK)
    sc.wait_until(sc.at(1))
    sc.run(FadeIn(heads["pillar"]), FadeIn(heads["kpi"]), run_time=0.4)
    say(t("mỗi lựa chọn thiết kế truy về một con số kinh doanh", "every design choice traces back to a business number"),
        k.GOLD)
    sc.wait_until(sc.at(2))
    say(t("Sen Vàng: trợ lý chat cho khách", "Golden Lotus: a chat assistant for guests"), k.ACCENT)
    sc.wait_until(sc.at(3))
    ys = [1.0, -1.3]
    goals = VGroup(
        _box(k, t("Giảm chi phí phục vụ", "Cut service cost"), t("giám đốc tài chính", "finance director"), k.GREEN,
             w=2.6, h=1.35, size=19, sub_size=16).move_to(RIGHT * xs["goal"] + UP * ys[0]),
        _box(k, t("Tăng đặt phòng trực tiếp", "More direct bookings"), t("giám đốc thương mại", "commercial director"),
             k.PURPLE, w=2.6, h=1.35, size=19, sub_size=16).move_to(RIGHT * xs["goal"] + UP * ys[1]))
    sc.run(*[FadeIn(g, shift=RIGHT * 0.1) for g in goals], run_time=0.5)
    sc.wait_until(sc.at(4))
    sc.run(*[Indicate(g, color=k.GOLD) for g in goals], run_time=0.6)
    sc.wait_until(sc.at(5))
    pills = VGroup(
        _box(k, t("Hiệu quả", "Efficiency"), None, k.GREEN, w=2.0, h=0.75, size=20).move_to(RIGHT * xs["pillar"] + UP * ys[0]),
        _box(k, t("Chuyển đổi", "Transformation"), None, k.PURPLE, w=2.0, h=0.75, size=18).move_to(RIGHT * xs["pillar"] + UP * ys[1]))
    links = [_arr(k, g.get_right(), p.get_left(), k.MUTED, 3) for g, p in zip(goals, pills)]
    sc.run(*[GrowArrow(a) for a in links], *[FadeIn(p) for p in pills], run_time=0.5)
    say(t("cùng một chatbot, biện minh khác nhau với từng người", "one chatbot, justified differently to each leader"), k.GOLD)
    sc.wait_until(sc.at(6))
    sc.run(Indicate(heads["kpi"], color=k.GOLD, scale_factor=1.4), run_time=0.5)
    say(t("KPI có số liệu hiện tại (tập 1) · báo cáo hằng tháng", "KPIs with a baseline (episode 1) · reported monthly"),
        k.INK)
    kpi_text = [[t("chi phí / chat xử lý xong", "cost per resolved chat"), t("tỷ lệ tự động hóa", "automation rate")],
                [t("đặt phòng đêm (Hàn / Trung)", "night bookings (KO / ZH)"), t("tỷ lệ bán thêm thành công", "upsell success rate")]]
    lever_text = [[t("model nhỏ để phân loại", "small model for triage"), t("tool đặt phòng + bước kiểm", "booking tool + check step")],
                  [t("chat 24/7 đa ngôn ngữ", "24/7 multilingual chat"), t("gợi ý từ lịch sử khách", "suggestions from guest history")]]
    kpis = []
    for row in range(2):
        sc.wait_until(sc.at(7 + row))
        color = k.GREEN if row == 0 else k.PURPLE
        boxes = VGroup(*[_box(k, txt, None, color, w=3.1, h=0.7, size=16).move_to(RIGHT * xs["kpi"] + UP * (ys[row] + dy))
                         for txt, dy in zip(kpi_text[row], (0.5, -0.5))])
        arrows = [_arr(k, pills[row].get_right(), b.get_left(), k.MUTED, 2) for b in boxes]
        sc.run(*[GrowArrow(a) for a in arrows], *[FadeIn(b) for b in boxes], run_time=0.5)
        kpis.append(boxes)
    sc.wait_until(sc.at(9))
    anims = []
    for row in range(2):
        for i, dy in enumerate((0.5, -0.5)):
            lv = _box(k, lever_text[row][i], None, k.GOLD, w=3.5, h=0.7, size=16).move_to(RIGHT * xs["lever"] + UP * (ys[row] + dy))
            anims += [GrowArrow(_arr(k, kpis[row][i].get_right(), lv.get_left(), k.MUTED, 2)), FadeIn(lv)]
    sc.run(*anims, run_time=0.6)
    say(t("đòn bẩy tác động lên KPI", "each lever moves a KPI"), k.GOLD)
    sc.wait_until(sc.at(10))
    say(t("không truy được về KPI nào → hỏi lại: sao nó có trong thiết kế?",
          "traces to no KPI → ask why it is in the design at all"), k.PINK)


# ── Giá trị ròng ─────────────────────────────────────────────
def net_value(sc, s, k, lang="vi"):
    t = _tr(lang)
    heading(sc, k, t("Ước tính giá trị ròng", "Estimating net value"))
    f = k.label(t("giá trị ròng = giá trị − chi phí giải pháp", "net value = value − solution cost"), 28, k.GOLD, bold=True)
    f.move_to(UP * 2.4)
    sc.run(Write(f), run_time=0.6)
    sc.wait_until(sc.at(1))
    tag = k.label(t("số liệu hư cấu · đồng / tháng", "made-up numbers · VND per month"), 18, k.MUTED).move_to(UP * 1.85)
    sc.run(FadeIn(tag), run_time=0.3)
    rows_txt = [(2, t("120.000 cuộc chat", "120,000 chats"), k.INK),
                (2, t("40% tự động hoàn toàn", "40% fully automated"), k.INK),
                (3, t("6 phút tiết kiệm / chat tự động", "6 minutes saved per automated chat"), k.INK),
                (3, t("120.000 đ / giờ công", "120,000 VND per staff hour"), k.INK),
                (5, t("900 đ tiền AI / chat", "900 VND of AI per chat"), k.PINK),
                (5, t("60 tr chi phí cố định", "60M fixed running cost"), k.PINK)]
    rows = []
    for i, (at, text, color) in enumerate(rows_txt):
        r = k.label(text, 21, color, bold=True, max_width=6.0).move_to(UP * (1.25 - i * 0.6))
        r.to_edge(LEFT, buff=0.7)
        rows.append(r)
    sc.wait_until(sc.at(2))
    sc.run(FadeIn(rows[0]), FadeIn(rows[1]), run_time=0.4)
    sc.wait_until(sc.at(3))
    sc.run(FadeIn(rows[2]), FadeIn(rows[3]), run_time=0.4)
    scale, x0 = 5.2 / 576, 1.0
    say = _captioner(sc, k)

    def bar(value, color, y, text):
        b = Rectangle(width=value * scale, height=0.55, color=color, stroke_width=2).set_fill(color, 0.45)
        b.move_to(RIGHT * (x0 + value * scale / 2) + UP * y)
        lab = k.label(text, 20, k.INK, bold=True).next_to(b, UP, buff=0.1, aligned_edge=LEFT)
        return b, lab

    sc.wait_until(sc.at(4))
    vb, vl = bar(576, k.GREEN, 0.9, t(f"giá trị hiệu quả: {_mil(lang, 576)}", f"efficiency value: {_mil(lang, 576)}"))
    sc.run(GrowFromEdge(vb, LEFT), FadeIn(vl), run_time=0.6)
    say(t("120.000 × 40% × 6 phút × 2.000 đ/phút = 576 tr", "120,000 × 40% × 6 min × 2,000 VND/min = 576M"), k.GREEN)
    sc.wait_until(sc.at(5))
    sc.run(FadeIn(rows[4]), FadeIn(rows[5]), run_time=0.4)
    cb, cl = bar(168, k.PINK, -0.35, t(f"chi phí: {_mil(lang, 168)}", f"cost: {_mil(lang, 168)}"))
    sc.run(GrowFromEdge(cb, LEFT), FadeIn(cl), run_time=0.5)
    say(t("120.000 × 900 đ = 108 tr · + 60 tr cố định", "120,000 × 900 VND = 108M · + 60M fixed"), k.PINK)
    sc.wait_until(sc.at(6))
    nb, nl = bar(408, k.GOLD, -1.6, t(f"giá trị ròng ≈ {_mil(lang, 408)} / tháng", f"net value ≈ {_mil(lang, 408)} / month"))
    sc.run(GrowFromEdge(nb, LEFT), FadeIn(nl), run_time=0.6)
    sc.wait_until(sc.at(7))
    say(t("kết quả nhạy nhất với giả định nào?", "which assumption is it most sensitive to?"), k.INK)
    sc.wait_until(sc.at(8))
    sens = k.label(t("±10 điểm tự động hóa ↔ ±144 tr", "±10 points of automation ↔ ±144M"), 22, k.GOLD, bold=True)
    sens.move_to(RIGHT * 3.6 + DOWN * 2.5)
    sc.run(Indicate(rows[1], color=k.GOLD, scale_factor=1.15), FadeIn(sens), run_time=0.6)
    sc.wait_until(sc.at(9))
    say(t("đây mới chỉ là giá trị hiệu quả", "this is only the efficiency value"), k.INK)
    sc.wait_until(sc.at(10))
    say(t("chuyển đổi (đặt phòng đêm, bán thêm): cộng thêm, trình bày riêng",
          "transformation (night bookings, upsell): on top, presented separately"), k.PURPLE)


# ── Đòn bẩy chi phí ──────────────────────────────────────────
def cost_levers(sc, s, k, lang="vi"):
    t = _tr(lang)
    heading(sc, k, t("Kéo các đòn bẩy chi phí theo thứ tự", "Pull the cost levers in order"), 36)
    say = _captioner(sc, k)
    say(t("chi phí giải pháp là kết quả của thiết kế, không phải giá cố định",
          "solution cost is an outcome of the design, not a fixed price"), k.INK)
    sc.wait_until(sc.at(1))
    sub = k.label(t("chi phí mỗi cuộc chat (minh họa, đồng)", "cost per chat (illustrative, VND)"), 20, k.MUTED)
    sub.move_to(RIGHT * 2.6 + UP * 2.5)
    base_y, unit = -1.75, 3.6 / 2400
    axis = Line(LEFT * 6.6 + UP * base_y, RIGHT * 6.6 + UP * base_y, color=k.MUTED, stroke_width=2)
    sc.run(FadeIn(sub), Create(axis), run_time=0.5)
    xs = [-5.3, -2.65, 0.0, 2.65, 5.3]

    def col(x, lo, hi, color, value, name, fill=0.45):
        b = Rectangle(width=1.7, height=max((hi - lo) * unit, 0.06), color=color, stroke_width=2).set_fill(color, fill)
        b.move_to(RIGHT * x + UP * (base_y + (lo + hi) / 2 * unit))
        v = k.label(value, 22, color, bold=True).next_to(b, UP, buff=0.1)
        n = k.label(name, 16, k.INK, width_chars=16, max_width=2.4).move_to(RIGHT * x + UP * (base_y - 0.45))
        return VGroup(b, v, n)

    steps = [(2, 0, 2400, k.PINK, "2.400" if lang == "vi" else "2,400", t("model lớn cho mọi việc", "large model for everything")),
             (3, 1300, 2400, k.GREEN, "−1.100" if lang == "vi" else "−1,100", t("chat dễ → model nhỏ", "easy chats → small model")),
             (4, 950, 1300, k.GREEN, "−350", t("cache system prompt dài", "cache the long system prompt")),
             (5, 900, 950, k.GREEN, "−50", t("tóm tắt đêm chạy theo lô", "nightly summaries as a batch"))]
    cols = []
    for (at, lo, hi, color, value, name), x in zip(steps, xs):
        sc.wait_until(sc.at(at))
        c = col(x, lo, hi, color, value, name)
        anims = [GrowFromEdge(c[0], UP if lo else DOWN), FadeIn(c[1]), FadeIn(c[2])]
        if cols:
            top = c[0].get_top()[1]  # bước giảm bắt đầu từ mức của cột trước
            anims.append(Create(DashedLine(RIGHT * cols[-1][0].get_right()[0] + UP * top, RIGHT * c[0].get_left()[0] + UP * top,
                                           color=k.MUTED, stroke_width=2)))
        sc.run(*anims, run_time=0.5)
        cols.append(c)
    final = col(xs[4], 0, 900, k.GOLD, "900", t("còn lại", "what is left"), fill=0.55)
    sc.run(GrowFromEdge(final[0], DOWN), FadeIn(final[1]), FadeIn(final[2]), run_time=0.5)
    say(t("900 đ: đúng con số trong phép tính giá trị ròng", "900 VND: the number used in the net value estimate"), k.GOLD)
    sc.wait_until(sc.at(6))
    order = VGroup(*[k.label(n, 26, k.GOLD, bold=True).next_to(cols[i + 1][1], UP, buff=0.1) for i, n in enumerate("123")])
    sc.run(*[FadeIn(o, shift=DOWN * 0.1) for o in order], run_time=0.4)
    say(t("thứ tự thường gặp: chọn model → cache → batch", "usual order: model choice → caching → batching"), k.GOLD)
    sc.wait_until(sc.at(7))
    checks = VGroup(*[check(k, 0.32).next_to(cols[i + 1][0], RIGHT, buff=0.08) for i in range(3)])
    sc.run(*[Create(c) for c in checks], run_time=0.4)
    say(t("sau mỗi đòn bẩy: kiểm tra lại chất lượng", "after every lever: check quality again"), k.GREEN)
    sc.wait_until(sc.at(8))
    say(t("rẻ hơn mà trượt SLA thì không thật sự rẻ hơn", "cheaper but missing the SLA is not really cheaper"), k.PINK)


# ── SLA có ngưỡng chất lượng ─────────────────────────────────
def sla(sc, s, k, lang="vi"):
    t = _tr(lang)
    heading(sc, k, t("Viết SLA có tính đến chất lượng", "Writing an SLA that includes quality"), 36)
    say = _captioner(sc, k)
    cx = [-5.25, -1.15, 3.85]
    ws = [2.7, 4.9, 5.0]
    hdr = VGroup(*[k.label(h, 18, k.MUTED, bold=True).move_to(RIGHT * x + UP * 2.35) for h, x in
                   zip([t("TIÊU CHÍ", "CRITERION"), t("MỤC TIÊU · CÁCH ĐO", "TARGET · HOW MEASURED"),
                        t("NẾU KHÔNG ĐẠT", "IF MISSED")], cx)])
    sc.run(FadeIn(hdr), run_time=0.4)
    say(t("SLA truyền thống: tốc độ + thời gian hoạt động", "a traditional SLA: speed + uptime"), k.INK)
    sc.wait_until(sc.at(1))
    say(t("hệ thống AI: + ngưỡng chất lượng + cách xử lý đã định", "an AI system: + a quality floor + a planned response"), k.GOLD)
    rows = [(t("Tốc độ", "Speed"), t("trả lời đầu ≤ 8 giây ở p95 · trace theo kênh", "first reply ≤ 8 s at p95 · traces per channel"),
             t("tin giữ chỗ, rồi chuyển người", "holding message, then a person"), k.ACCENT),
            (t("Độ sẵn sàng", "Availability"), t("99,5% / tháng · kiểm tra mỗi phút", "99.5% / month · checked every minute"),
             t("mọi chat sang hàng chờ nhân viên", "all chats to the staff queue"), k.ACCENT),
            (t("Ngưỡng chất lượng", "Quality floor"),
             t("≥ 95% phân loại đúng · ≤ 1% sai dữ kiện · eval hằng tuần", "≥ 95% correct triage · ≤ 1% factual errors · weekly eval"),
             t("quay lui thay đổi gần nhất", "roll back the latest change"), k.GOLD),
            (t("Chuyển cấp", "Escalation"), t("khiếu nại tới người ≤ 10 phút", "complaints reach a person ≤ 10 min"),
             t("gọi quản lý ca trực", "call the shift manager"), k.ACCENT)]
    made = []
    for i, (name, target, miss, color) in enumerate(rows):
        sc.wait_until(sc.at(2 + i))
        y = 1.6 - i * 0.95
        cells = VGroup(*[card(k, txt, color, 17, w_chars, bold=(j == 0), pad=0.3, min_w=w).move_to(RIGHT * x + UP * y)
                         for j, (txt, x, w, w_chars) in enumerate(zip([name, target, miss], cx, ws, [16, 34, 32]))])
        for c, w in zip(cells, ws):
            if c.width > w + 0.05:
                c.scale_to_fit_width(w)
        sc.run(*[FadeIn(c, shift=UP * 0.08) for c in cells], run_time=0.4)
        made.append(cells)
    sc.wait_until(sc.at(6))
    trap = card(k, t("“SLA: trợ lý luôn trả lời đúng”", "“SLA: the assistant is always right”"), k.PINK, 22, 50, pad=0.35)
    trap.move_to(DOWN * 2.45)
    tl = k.label(t("bẫy trong đề", "exam trap"), 18, k.PINK, bold=True).next_to(trap, LEFT, buff=0.3)
    sc.run(FadeIn(trap, shift=UP * 0.1), FadeIn(tl), run_time=0.4)
    sc.wait_until(sc.at(7))
    sc.run(Create(strike(k, trap[1])), run_time=0.4)
    say(t("không ai hứa model ngôn ngữ đúng 100%", "nobody promises a language model is 100% right"), k.PINK)
    sc.wait_until(sc.at(8))
    sc.run(Indicate(made[2], color=k.GOLD, scale_factor=1.04), run_time=0.5)
    say(t("cam kết: ngưỡng đo được + quy trình rà soát + việc làm khi trượt",
          "commit to: a measurable floor + a review process + what happens on a miss"), k.GREEN)


# ── Câu chuyện giá trị ───────────────────────────────────────
def story(sc, s, k, lang="vi"):
    t = _tr(lang)
    heading(sc, k, t("Kể câu chuyện giá trị", "Telling the value story"))
    sc.wait_until(sc.at(1))
    lx, rx = -3.5, 3.4
    lh = VGroup(_xmark(k, 0.3), k.label(t("câu chuyện công nghệ", "a technology story"), 24, k.PINK, bold=True)).arrange(RIGHT, buff=0.2)
    rh = VGroup(check(k, 0.35), k.label(t("câu chuyện giá trị", "a value story"), 24, k.GREEN, bold=True)).arrange(RIGHT, buff=0.2)
    lh.move_to(RIGHT * lx + UP * 2.3)
    rh.move_to(RIGHT * rx + UP * 2.3)
    sc.run(FadeIn(lh), FadeIn(rh), run_time=0.4)
    sc.wait_until(sc.at(2))
    tech = card(k, t("“Chúng tôi sẽ triển khai kiến trúc multi-agent hiện đại nhất, với RAG và model Claude mới nhất.”",
                     "“We will deploy a state-of-the-art multi-agent architecture, with RAG and the latest Claude model.”"),
                k.PINK, 19, 34, bold=False, pad=0.4, min_w=6.0).move_to(RIGHT * lx + UP * 0.95)
    sc.run(FadeIn(tech, shift=UP * 0.1), run_time=0.5)
    sc.wait_until(sc.at(3))
    hears = k.label(t("CFO chỉ nghe: chi phí + rủi ro → không có gì để duyệt", "the CFO hears: cost + risk → nothing to approve"),
                    19, k.PINK, bold=True, width_chars=30, max_width=6.0).next_to(tech, DOWN, buff=0.35)
    sc.run(FadeIn(hears), run_time=0.4)
    items = [(4, t("hiện tại: khách chờ 7 giờ · 18.000 đ tiền công / chat", "today: guests wait 7 hours · 18,000 VND of staff time / chat")),
             (5, t("3 tháng: 15 phút · 4 thứ tiếng · tự động 40% · ròng ≈ 400 tr / tháng",
                   "in 3 months: 15 min · 4 languages · 40% automated · ≈ 400M / month net")),
             (6, t("hoàn tiền vượt chính sách: người duyệt · đặt phòng đêm: đo riêng",
                   "refunds beyond policy: a person approves · night bookings: measured separately"))]
    prev = None
    for at, text in items:
        sc.wait_until(sc.at(at))
        c = card(k, text, k.GREEN, 18, 36, bold=False, pad=0.3, min_w=6.2)
        if prev is None:
            c.move_to(RIGHT * rx + UP * 1.35)
        else:
            c.next_to(prev, DOWN, buff=0.18)
        sc.run(FadeIn(c, shift=UP * 0.1), run_time=0.4)
        prev = c
    sc.wait_until(sc.at(7))
    names = [t("số liệu hiện tại", "baseline"), t("mục tiêu", "target"), t("giá trị ròng", "net value"),
             t("biện pháp an toàn", "safeguards"), t("lợi ích thêm (đo riêng)", "upside (measured apart)")]
    chips = VGroup(*[card(k, n, k.GOLD, 17, 14, pad=0.28, min_w=2.2) for n in names]).arrange(RIGHT, buff=0.35)
    if chips.width > 13.0:
        chips.scale_to_fit_width(13.0)
    chips.move_to(DOWN * 2.85)
    arrows = [_arr(k, chips[i].get_right(), chips[i + 1].get_left(), k.GOLD, 3) for i in range(4)]
    sc.wait_until(sc.at(8))
    sc.run(*[FadeIn(c, shift=UP * 0.1) for c in chips], *[GrowArrow(a) for a in arrows], run_time=0.7)


def drill(sc, s, k, lang="vi"):
    t = _tr(lang)
    heading(sc, k, t("Luyện nhanh: chỉ số thuộc trụ cột nào?", "Quick drill: which pillar is this metric?"), 34)
    pil = {"E": (t("Hiệu quả", "Efficiency"), k.GREEN), "P": (t("Năng suất", "Productivity"), k.ACCENT),
           "T": (t("Chuyển đổi", "Transformation"), k.PURPLE), "C": (t("Chi phí giải pháp", "Solution cost"), k.GOLD),
           "S": (t("SLA hiệu năng", "Performance SLA"), k.PINK)}
    items = [("E", t("Chi phí mỗi cuộc chat xử lý xong", "Cost per resolved chat")),
             ("P", t("Số review mỗi nhân viên trả lời / ngày", "Reviews answered per staff member per day")),
             ("T", t("Đặt phòng tiếng Hàn từ 23:00 đến 06:00", "Korean bookings between 23:00 and 06:00")),
             ("C", t("Token hằng tháng + giờ công rà soát", "Monthly tokens + review hours")),
             ("S", t("Độ trễ trả lời đầu tiên ở p95", "First-reply latency at p95")),
             ("P", t("Số tuần để nhân viên mới tự làm được", "Weeks until a new hire works alone"))]
    for i, (p, text) in enumerate(items):
        sc.wait_until(sc.at(1 + i))
        y = 2.0 - i * 0.82
        q = k.label(text, 22, k.INK, bold=True, max_width=7.6).move_to(UP * y).to_edge(LEFT, buff=0.8)
        name, color = pil[p]
        tag = card(k, name, color, 20, 24, pad=0.3, min_w=3.2).move_to(RIGHT * 4.9 + UP * y)
        a = _arr(k, RIGHT * 1.6 + UP * y, tag.get_left(), color, 3)
        sc.run(FadeIn(q, shift=RIGHT * 0.1), run_time=0.3)
        sc.run(GrowArrow(a), FadeIn(tag), run_time=0.35)


def recap(sc, s, k, lang="vi"):
    t = _tr(lang)
    heading(sc, k, t("Tóm lại", "Summary"))
    items = [t("5 trụ cột: hiệu quả · năng suất · chuyển đổi, trên nền chi phí + SLA",
               "5 pillars: efficiency · productivity · transformation, on cost + SLA"),
             t("Cây giá trị: mục tiêu → trụ cột → KPI → đòn bẩy", "Value tree: goal → pillar → KPI → lever"),
             t("Giá trị ròng + giả định nhạy nhất · đòn bẩy: model → cache → batch",
               "Net value + the most sensitive assumption · levers: model → cache → batch"),
             t("SLA có ngưỡng chất lượng · lợi ích chuyển đổi trình bày riêng",
               "An SLA with a quality floor · transformation upside shown apart")]
    rows = VGroup(*[VGroup(check(k, 0.4), k.label(x, 24, k.INK, bold=True, max_width=11.8)).arrange(RIGHT, buff=0.35) for x in items])
    rows.arrange(DOWN, aligned_edge=LEFT, buff=0.45).move_to(UP * 0.3)
    for i, r in enumerate(rows):
        sc.wait_until(sc.at(i + 1))
        sc.run(Create(r[0]), FadeIn(r[1], shift=RIGHT * 0.1), run_time=0.4)
    sc.wait_until(sc.at(5))
    nxt = card(k, t("Luyện đề · dừng video, tự trả lời trước", "Practice · pause and answer first"), k.GOLD, 26, 44).move_to(DOWN * 2.9)
    sc.run(FadeIn(nxt, shift=UP * 0.15), run_time=0.5)


# ── Luyện đề ─────────────────────────────────────────────────
def q1(sc, s, k, lang="vi"):
    t = _tr(lang)
    qn, q, opts = _question(sc, k, 1,
        t("Thí điểm giảm 30% thời gian xử lý, nhưng giải pháp tốn hơn số tiết kiệm được: chat nào cũng dùng model lớn nhất với system prompt 20.000 token. Đề xuất gì trước?",
          "A pilot cut handling time by 30%, but costs more than it saves: every chat uses the largest model with a 20,000-token system prompt. What first?"),
        [t("Hủy dự án: hiệu quả không bao giờ bù được chi phí AI", "Cancel: efficiency never covers AI costs"),
         t("Chat đơn giản sang model nhỏ hơn + cache system prompt dài", "Route simple chats to a smaller model + cache the long prompt"),
         t("Rút ngắn system prompt: bỏ hết quy tắc chính sách và ví dụ", "Shorten the prompt: drop all policy rules and examples"),
         t("Chuyển mọi chat sang Message Batches API để giảm nửa giá", "Move every chat to the Message Batches API for half price")],
        t("MỘT ĐÁP ÁN", "SINGLE ANSWER"))
    sc.run(FadeIn(qn), run_time=0.3)
    sc.wait_until(sc.at(1))
    sc.run(FadeIn(q), run_time=0.5)
    for i, o in enumerate(opts):
        sc.wait_until(sc.at(4 + i))
        sc.run(FadeIn(o, shift=UP * 0.1), run_time=0.3)
    sc.wait_until(sc.at(8))
    _mark(sc, k, opts, [1])
    _notes(sc, k, opts, [([], t("xử lý đúng hai nguồn tốn kém, không giảm chất lượng",
                                "fixes exactly the two cost drivers, without hurting quality"), k.GREEN),
                         ([0, 2, 3], t("A: tuyệt đối · C: hỏng chất lượng · D: khách chat đang chờ",
                                       "A: absolute · C: breaks quality · D: live chat guests are waiting"), k.PINK)], 9)


def q2(sc, s, k, lang="vi"):
    t = _tr(lang)
    qn, q, opts = _question(sc, k, 2,
        t("Trợ lý mới giúp Sen Vàng bán gói spa bằng tiếng Trung vào ban đêm, điều chưa từng làm. Trụ cột nào, trình bày thế nào?",
          "The assistant lets Golden Lotus sell spa packages in Chinese at night, never done before. Which pillar, and how to present it?"),
        [t("Hiệu quả: cộng chung với tiết kiệm giờ công thành một tổng", "Efficiency: added to labour savings as one total"),
         t("SLA hiệu năng: cam kết một mức doanh thu spa hằng tháng", "Performance SLA: commit to monthly spa revenue"),
         t("Chuyển đổi: trình bày riêng, có số liệu hiện tại và cách đo riêng", "Transformation: separately, with its own baseline and measure"),
         t("Năng suất: thêm đầu ra cho mỗi nhân viên chăm sóc khách", "Productivity: more output per care agent")],
        t("MỘT ĐÁP ÁN", "SINGLE ANSWER"))
    sc.run(FadeIn(qn), run_time=0.3)
    sc.wait_until(sc.at(1))
    sc.run(FadeIn(q), run_time=0.5)
    for i, o in enumerate(opts):
        sc.wait_until(sc.at(3 + i))
        sc.run(FadeIn(o, shift=UP * 0.1), run_time=0.3)
    sc.wait_until(sc.at(7))
    _mark(sc, k, opts, [2])
    _notes(sc, k, opts, [([], t("năng lực mới = chuyển đổi · kém chắc chắn hơn → báo cáo riêng",
                                "a new capability = transformation · less certain → report it apart"), k.GREEN),
                         ([0, 1, 3], t("A: gộp một tổng · B: SLA ≠ doanh thu · D: trước đây không ai làm",
                                       "A: one merged total · B: SLA ≠ revenue · D: nobody did it before"), k.PINK)], 8)


def q3(sc, s, k, lang="vi"):
    t = _tr(lang)
    qn, q, opts = _question(sc, k, 3,
        t("Hai nội dung nào nên có trong SLA của một trợ lý Claude phục vụ khách hàng?",
          "Which two items belong in the SLA of a customer-facing Claude assistant?"),
        [t("Ngưỡng chất lượng đo được, kèm việc làm khi không đạt", "A measurable quality floor, with what happens on a miss"),
         t("Cam kết câu trả lời của trợ lý luôn đúng", "A promise that answers are always correct"),
         t("Độ trễ theo phân vị: trả lời đầu trong 8 giây ở p95", "Percentile latency: first reply within 8 s at p95"),
         t("Phiên bản model Claude cụ thể dùng bên trong", "The specific Claude model version used inside"),
         t("Chỉ nêu độ trễ trung bình vì phân vị khó giải thích", "Only average latency, since percentiles are hard to explain")],
        t("CHỌN HAI", "PICK TWO"), size=20)
    sc.run(FadeIn(qn), run_time=0.3)
    sc.wait_until(sc.at(1))
    sc.run(FadeIn(q), run_time=0.5)
    for i, o in enumerate(opts):
        sc.wait_until(sc.at(2 + i))
        sc.run(FadeIn(o, shift=UP * 0.1), run_time=0.3)
    sc.wait_until(sc.at(7))
    _mark(sc, k, opts, [0, 2])
    _notes(sc, k, opts, [([], t("ngưỡng chất lượng + cách xử lý · độ trễ theo phân vị",
                                "a quality floor + planned response · percentile latency"), k.GREEN),
                         ([1, 3, 4], t("B: không thể hứa · D: chi tiết triển khai · E: che phần đuôi chậm",
                                       "B: can't be promised · D: an implementation detail · E: hides the slow tail"), k.PINK)], 8)


def q4(sc, s, k, lang="vi"):
    t = _tr(lang)
    qn = k.label(t("Q4 · TÌNH HUỐNG", "Q4 · SCENARIO"), 22, k.GOLD, bold=True).to_corner(UP + LEFT, buff=0.45)
    sc.run(FadeIn(qn), run_time=0.3)
    sc.wait_until(sc.at(1))
    claim = card(k, t("Ròng ≈ 408 tr / tháng", "Net ≈ 408M / month"), k.GOLD, 26, 30, pad=0.4).move_to(LEFT * 3.6 + UP * 2.4)
    sc.run(FadeIn(claim, shift=UP * 0.1), run_time=0.4)
    sc.wait_until(sc.at(2))
    ask = bubble(k, t("CFO: “Nếu tự động hóa chỉ 25% thì sao?”", "CFO: “What if automation is only 25%?”"), k.PINK, 30, 22)
    ask.move_to(RIGHT * 3.4 + UP * 2.4)
    sc.run(FadeIn(ask, shift=LEFT * 0.1), run_time=0.4)
    sc.wait_until(sc.at(4))
    lines = [(t("giá trị: 120.000 × 25% × 6 phút × 2.000 đ = 360 tr", "value: 120,000 × 25% × 6 min × 2,000 VND = 360M"), k.GREEN),
             (t("chi phí: vẫn 168 tr", "cost: still 168M"), k.PINK),
             (t("ròng: 192 tr > 0", "net: 192M > 0"), k.GOLD)]
    calc = VGroup(*[k.label(x, 22, c, bold=True, max_width=12.0) for x, c in lines]).arrange(DOWN, aligned_edge=LEFT, buff=0.2)
    calc.move_to(UP * 0.75).to_edge(LEFT, buff=0.8)
    sc.run(*[FadeIn(x, shift=RIGHT * 0.1) for x in calc], run_time=0.6)
    sc.wait_until(sc.at(5))
    y, x_of = -1.15, (lambda pct: -5.5 + pct * 11 / 50)
    line = Line(RIGHT * x_of(0) + UP * y, RIGHT * x_of(50) + UP * y, color=k.MUTED, stroke_width=3)
    ticks = VGroup(*[VGroup(Line(RIGHT * x_of(p) + UP * (y + 0.1), RIGHT * x_of(p) + UP * (y - 0.1), color=k.MUTED, stroke_width=2),
                            k.label(f"{p}%", 16, k.MUTED).move_to(RIGHT * x_of(p) + UP * (y - 0.35))) for p in range(0, 51, 10)])
    axis_lab = k.label(t("tỷ lệ tự động hóa", "automation rate"), 16, k.MUTED).next_to(line, RIGHT, buff=0.15)
    sc.run(Create(line), FadeIn(ticks), FadeIn(axis_lab), run_time=0.5)
    marks = [(12, t("hòa vốn ≈ 12%", "break-even ≈ 12%"), k.PINK), (25, "+192", k.GOLD), (40, "+408", k.GREEN)]
    dots = []
    for p, text, c in marks:
        dot = RoundedRectangle(corner_radius=0.1, width=0.2, height=0.2, color=c).set_fill(c, 1).move_to(RIGHT * x_of(p) + UP * y)
        lab = k.label(text, 18, c, bold=True).move_to(RIGHT * x_of(p) + UP * (y + 0.42))
        dots.append(VGroup(dot, lab))
    sc.run(FadeIn(dots[0]), run_time=0.4)
    sc.run(FadeIn(dots[1]), FadeIn(dots[2]), run_time=0.4)
    sc.wait_until(sc.at(6))
    rng = k.label(t("trình bày một khoảng: 192 – 408 tr · nêu rõ giả định nhạy nhất",
                    "present a range: 192 – 408M · name the most sensitive assumption"), 22, k.GOLD, bold=True, max_width=12.6)
    rng.move_to(DOWN * 2.35)
    sc.run(FadeIn(rng), run_time=0.4)
    sc.wait_until(sc.at(7))
    commit = card(k, t("đo tỷ lệ tự động hằng tháng · mốc dừng / điều chỉnh nếu dưới hòa vốn",
                       "track automation monthly · a checkpoint to stop or adjust below break-even"), k.GREEN, 20, 70, pad=0.3)
    commit.move_to(DOWN * 3.2)
    sc.run(FadeIn(commit, shift=UP * 0.1), run_time=0.4)


def closing(sc, s, k, lang="vi"):
    t = _tr(lang)
    nxt = k.label(t("Tập sau: mảng 2 · chọn model Claude theo đánh đổi", "Next: domain 2 · choosing a Claude model by trade-offs"),
                  36, k.ACCENT, bold=True, max_width=12.8).move_to(UP * 1.8)
    sc.run(FadeIn(nxt, shift=UP * 0.2), run_time=0.5)
    sc.wait_until(sc.at(1))
    cmt = bubble(k, t("Dự án của bạn mạnh nhất ở trụ cột nào? Để lại bình luận nhé.",
                      "Which pillar is your project strongest on? Leave a comment."), k.GOLD, 44, 28)
    cmt.move_to(DOWN * 0.1)
    sc.run(FadeIn(cmt, shift=UP * 0.2), run_time=0.5)
    sc.wait_until(sc.at(2))
    note = k.label(t("Thông tin đề thi có thể đổi — kiểm tra hướng dẫn chính thức trước ngày thi",
                     "Exam details can change — check the official guide before test day"), 22, k.MUTED).to_edge(DOWN, buff=0.5)
    sc.run(FadeIn(note), run_time=0.4)


# ── Thumbnail 1280x720 ───────────────────────────────────────
THUMB_TEXT = {
    "vi": ("ÔN THI CCAR-P  ·  TẬP 6", "Giá trị", "kinh doanh", "5 trụ cột · giá trị ròng · SLA"),
    "en": ("CCAR-P EXAM PREP  ·  EP 6", "Business", "value", "5 pillars · net value · SLA"),
}


def thumbnail(sc, k, lang="vi"):
    t = _tr(lang)
    tag_text, line1, line2, sub_text = THUMB_TEXT.get(lang, THUMB_TEXT["vi"])
    tag = k.label(tag_text, 30, k.MUTED, bold=True).to_corner(UP + LEFT, buff=0.6)
    left = VGroup(k.label(line1, 90, k.INK, bold=True), k.label(line2, 90, k.GOLD, bold=True))
    left.arrange(DOWN, aligned_edge=LEFT, buff=0.2).scale_to_fit_width(6.2).to_edge(LEFT, buff=0.75).shift(UP * 0.1)
    sub = k.label(sub_text, 40, k.ACCENT, bold=True).next_to(left, DOWN, aligned_edge=LEFT, buff=0.45)
    if sub.width > 6.4:
        sub.scale_to_fit_width(6.4)
    cols = VGroup(*[_box(k, x, None, c, w=1.6, h=2.6, size=40) for x, c in
                    [("E", k.GREEN), ("P", k.ACCENT), ("T", k.PURPLE)]]).arrange(RIGHT, buff=0.25)
    cols.move_to(RIGHT * 3.9 + UP * 0.9)
    base = VGroup(*[_box(k, x, None, c, w=2.55, h=0.95, size=34) for x, c in [("C", k.GOLD), ("S", k.PINK)]]).arrange(RIGHT, buff=0.2)
    base.next_to(cols, DOWN, buff=0.2)
    for x in [*cols, *base]:
        x[0].set_fill(x[0].get_color(), 0.3)
    sc.add(tag, left, sub, cols, base)
