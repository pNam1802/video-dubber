"""
Series "Ôn thi CCAR-P", tập 7: Mảng 2 · Chọn model Claude dựa trên đánh đổi — tam giác năng lực /
tốc độ / chi phí, bốn tầng model (Haiku · Sonnet · Opus · Fable), phương pháp "bắt đầu mạnh, hạ dần"
bằng eval, effort là núm điều chỉnh thứ hai, kết hợp model theo từng bước và hóa đơn của Sen Vàng
(bản Anh: Golden Lotus).

Kịch bản: s6e07_vi.txt và s6e07_en.txt cùng 113 câu, cùng ranh giới đoạn nên dùng chung BOARD.
Bản Anh: s6e07_en.py gọi lại từng cảnh với lang="en". Dùng lại hàm phụ của s6e01 và s6e03.
Giá niêm yết theo bài học (11/2026), USD / triệu token vào / ra: Fable 10/50, Opus 4/20, Sonnet 2/10,
Haiku từ 0,10/0,50. Hóa đơn: 120.000 tin, định tuyến 800 vào / 30 ra, soạn 6.000 vào / 250 ra →
Opus + Opus ≈ 3.936 $, Haiku + Opus ≈ 3.491 $, Haiku + Sonnet ≈ 1.751 $.
"""
from __future__ import annotations

import sys
from pathlib import Path

from manim import (
    DOWN, LEFT, RIGHT, UP, Create, DashedLine, Dot, FadeIn, FadeOut, GrowArrow, GrowFromEdge, Indicate,
    Polygon, Rectangle, VGroup, Write,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _kit import bubble, card, check, heading, strike  # noqa: E402
import s6e01 as _e1  # noqa: E402
import s6e03 as _e3  # noqa: E402

_tr, _box, _question, _mark = _e1._tr, _e1._box, _e1._question, _e1._mark
_arr, _xmark, _captioner, _notes = _e3._arr, _e3._xmark, _e3._captioner, _e3._notes

BOARD = [(0, "series_open"), (2, "the_question"), (6, "triangle"), (16, "tiers"), (22, "method"), (33, "effort"),
         (44, "bill"), (55, "drill"), (63, "recap"), (69, "q1"), (80, "q2"), (91, "q3"), (102, "q4"),
         (110, "closing")]


def _tier_colors(k):
    return {"Haiku": k.GREEN, "Sonnet": k.ACCENT, "Opus": k.GOLD, "Fable": k.PURPLE}


def _usd(lang, n):
    """3936 → "3.936 $" / "$3,936"."""
    return f"{n:,}".replace(",", ".") + " $" if lang == "vi" else f"${n:,}"


# ── Mở đầu ───────────────────────────────────────────────────
def series_open(sc, s, k, lang="vi"):
    t = _tr(lang)
    code = k.label("CCAR-P", 84, k.GOLD, bold=True).move_to(UP * 2.2)
    ep = k.label(t("Tập 7 · Chọn model Claude dựa trên đánh đổi", "Episode 7 · Choosing a Claude model by trade-offs"), 34,
                 k.INK, max_width=12.6)
    ep.next_to(code, DOWN, buff=0.35)
    sc.run(Write(code), FadeIn(ep), run_time=0.9)
    sc.wait_until(sc.at(1))
    parts = VGroup(_box(k, t("giá trị", "value"), None, k.GREEN, w=2.4, h=0.8, size=24),
                   k.label("−", 48, k.INK, bold=True),
                   _box(k, t("chi phí", "cost"), None, k.PINK, w=2.4, h=0.8, size=24),
                   k.label("=", 48, k.INK, bold=True),
                   _box(k, t("ròng", "net"), None, k.GOLD, w=2.4, h=0.8, size=24)).arrange(RIGHT, buff=0.35)
    parts.move_to(DOWN * 0.7)
    lever = k.label(t("đòn bẩy lớn: chọn model", "a big lever: model choice"), 24, k.PINK, bold=True)
    lever.next_to(parts[2], DOWN, buff=0.3)
    cap = k.label(t("Tập 6: gắn giải pháp với giá trị kinh doanh", "Episode 6: tying solutions to business value"), 22, k.MUTED)
    cap.move_to(DOWN * 2.9)
    sc.run(FadeIn(parts), FadeIn(cap), run_time=0.6)
    sc.run(FadeIn(lever, shift=UP * 0.1), Indicate(parts[2], color=k.PINK), run_time=0.6)


def the_question(sc, s, k, lang="vi"):
    t = _tr(lang)
    heading(sc, k, t("Chọn model Claude dựa trên đánh đổi", "Choosing a Claude model by trade-offs"))
    q = k.label(t("Nên dùng model Claude nào?", "Which Claude model should you use?"), 36, k.GOLD, bold=True).move_to(UP * 2.0)
    sc.run(Write(q), run_time=0.6)
    sc.wait_until(sc.at(1))
    bad = k.label(t("model tốt nhất", "the best model"), 30, k.MUTED, bold=True).move_to(LEFT * 3.3 + UP * 0.7)
    good = k.label(t("model tốt nhất cho một bước", "the best model for one step"), 30, k.GREEN, bold=True)
    good.move_to(RIGHT * 2.6 + UP * 0.7)
    sc.run(FadeIn(bad), run_time=0.3)
    sc.run(Create(strike(k, bad)), GrowArrow(_arr(k, bad.get_right() + RIGHT * 0.2, good.get_left() + LEFT * 0.2, k.MUTED, 4)),
           FadeIn(good), run_time=0.6)
    sc.wait_until(sc.at(2))
    asks = [t("yêu cầu chất lượng", "quality bar"), t("ngân sách độ trễ", "latency budget"), t("khối lượng", "volume")]
    chips = VGroup(*[card(k, a, k.ACCENT, 22, 22, pad=0.35, min_w=3.4) for a in asks]).arrange(RIGHT, buff=0.4)
    chips.move_to(DOWN * 0.6)
    sc.run(*[FadeIn(c, shift=UP * 0.1) for c in chips], run_time=0.5)
    sc.wait_until(sc.at(3))
    flow = VGroup(*[card(k, x, c, 20, 22, pad=0.3, min_w=3.2) for x, c in
                    [(t("chứng minh trên model mạnh", "prove on a capable model"), k.GOLD),
                     (t("đo bằng eval", "measure with evals"), k.ACCENT),
                     (t("hạ tầng ở bước giữ được", "step down where it holds"), k.GREEN)]]).arrange(RIGHT, buff=0.7)
    if flow.width > 13.0:
        flow.scale_to_fit_width(13.0)
    flow.move_to(DOWN * 2.3)
    arrows = [_arr(k, flow[i].get_right(), flow[i + 1].get_left(), k.MUTED, 3) for i in range(2)]
    sc.run(*[FadeIn(f) for f in flow], *[GrowArrow(a) for a in arrows], run_time=0.6)


# ── Tam giác + bốn tầng ──────────────────────────────────────
def triangle(sc, s, k, lang="vi"):
    t = _tr(lang)
    heading(sc, k, t("Tam giác năng lực · tốc độ · chi phí", "The capability · speed · cost triangle"), 36)
    say = _captioner(sc, k)
    top, bl, br = LEFT * 3.4 + UP * 1.75, LEFT * 6.1 + DOWN * 2.15, LEFT * 0.7 + DOWN * 2.15
    tri = Polygon(top, bl, br, color=k.MUTED, stroke_width=3).set_fill(k.MUTED, 0.05)
    labs = VGroup(k.label(t("NĂNG LỰC", "CAPABILITY"), 20, k.PURPLE, bold=True).next_to(top, UP, buff=0.12),
                  k.label(t("TỐC ĐỘ", "SPEED"), 20, k.ACCENT, bold=True).next_to(bl, DOWN, buff=0.12),
                  k.label(t("CHI PHÍ THẤP", "LOW COST"), 20, k.GREEN, bold=True).next_to(br, DOWN, buff=0.12))
    sc.run(Create(tri), FadeIn(labs), run_time=0.7)
    sc.wait_until(sc.at(1))
    say(t("tiến về một góc → xa hai góc còn lại", "move toward one corner → away from the other two"), k.INK)
    sc.wait_until(sc.at(2))
    say(t("bốn tầng model, mỗi tầng một vị trí", "four model tiers, each in its own spot"), k.GOLD)
    col = _tier_colors(k)
    spots = {"Haiku": LEFT * 3.6 + DOWN * 1.8, "Sonnet": LEFT * 4.6 + DOWN * 1.0, "Opus": LEFT * 3.3 + DOWN * 0.3,
             "Fable": LEFT * 3.4 + UP * 0.8}
    cards = {"Haiku": (3, 4, t("nhanh nhất · rẻ nhất", "fastest · cheapest"),
                       t("khối lượng lớn: phân loại · trích xuất · định tuyến", "high volume: classify · extract · route")),
             "Sonnet": (5, 5, t("cân bằng tốc độ + trí tuệ", "best speed + intelligence balance"),
                        t("tương tác trực tiếp với người dùng", "live interaction with users")),
             "Opus": (6, 6, t("mặc định được khuyến nghị", "the recommended default"),
                      t("agent chạy lâu · công việc tri thức", "long-running agents · knowledge work")),
             "Fable": (7, 8, t("tầng cao nhất · suy luận khó", "top tier · hard reasoning"),
                       t("khi eval trên Opus (effort cao) chưa đạt", "when evals on Opus (high effort) fall short"))}
    ys = {"Haiku": -1.85, "Sonnet": -0.6, "Opus": 0.65, "Fable": 1.9}
    for name in ["Haiku", "Sonnet", "Opus", "Fable"]:
        a, b, title, sub = cards[name]
        sc.wait_until(sc.at(a))
        c = col[name]
        dot = Dot(spots[name], radius=0.13, color=c)
        tag = k.label(name, 20, c, bold=True).next_to(dot, LEFT if name == "Fable" else RIGHT, buff=0.12)
        box = _box(k, f"{name} · {title}", None, c, w=6.4, h=1.05, size=21).move_to(RIGHT * 3.6 + UP * ys[name])
        box[1].align_to(box[0], UP).shift(DOWN * 0.15)
        sc.run(FadeIn(dot, scale=0.5), FadeIn(tag), FadeIn(box, shift=LEFT * 0.1), run_time=0.45)
        sc.wait_until(sc.at(b))
        sb = k.label(sub, 17, k.INK, max_width=6.2).move_to(box[0].get_bottom() + UP * 0.28)
        sc.run(FadeIn(sb, shift=UP * 0.05), run_time=0.35)
    sc.wait_until(sc.at(9))
    say(t("Fable: chậm hơn · đắt nhất", "Fable: slower · most expensive"), k.PURPLE)


def tiers(sc, s, k, lang="vi"):
    t = _tr(lang)
    heading(sc, k, t("Bốn tầng model (theo bài học, 11/2026)", "The four tiers (per the lesson, Nov 2026)"), 36)
    say = _captioner(sc, k)
    cx, ws = [-5.35, -1.75, 2.45, 5.6], [2.6, 4.4, 3.8, 2.4]
    hdr = VGroup(*[k.label(h, 17, k.MUTED, bold=True, max_width=w).move_to(RIGHT * x + UP * 2.35) for h, x, w in
                   zip([t("MODEL", "MODEL"), t("HỢP NHẤT CHO", "BEST FOR"), t("$ / 1 TRIỆU TOKEN VÀO · RA", "$ / 1M TOKENS IN · OUT"),
                        t("ĐỘ TRỄ", "LATENCY")], cx, ws)])
    col = _tier_colors(k)
    rows = [("Fable 5.1", "Fable", t("suy luận khó · agent dài hơi", "hard reasoning · long agents"), "$10 · $50", t("chậm hơn", "slower")),
            ("Opus 5.5", "Opus", t("mặc định · lập trình · tri thức", "default · coding · knowledge"), "$4 · $20", t("trung bình", "moderate")),
            ("Sonnet 5.5", "Sonnet", t("cân bằng tốc độ + trí tuệ", "speed + intelligence"), "$2 · $10", t("nhanh", "fast")),
            ("Haiku 5.5", "Haiku", t("phân loại · trích xuất · định tuyến", "classify · extract · route"),
             t("từ $0,10 · $0,50", "from $0.10 · $0.50"), t("nhanh nhất", "fastest"))]
    cells, prices = [], []
    for i, (name, key, fit, price, lat) in enumerate(rows):
        y = 1.55 - i * 0.85
        c = col[key]
        row = VGroup(card(k, name, c, 19, 14, pad=0.28, min_w=ws[0]).move_to(RIGHT * cx[0] + UP * y),
                     card(k, fit, c, 17, 30, bold=False, pad=0.28, min_w=ws[1]).move_to(RIGHT * cx[1] + UP * y),
                     card(k, lat, c, 17, 12, bold=False, pad=0.28, min_w=ws[3]).move_to(RIGHT * cx[3] + UP * y))
        pr = card(k, price, c, 19, 22, pad=0.28, min_w=ws[2]).move_to(RIGHT * cx[2] + UP * y)
        for m, w in [(row[0], ws[0]), (row[1], ws[1]), (row[2], ws[3]), (pr, ws[2])]:
            if m.width > w + 0.05:
                m.scale_to_fit_width(w)
        cells.append(row)
        prices.append(pr)
    sc.run(FadeIn(hdr), *[FadeIn(r) for r in cells], run_time=0.6)
    sc.wait_until(sc.at(1))
    sc.run(FadeIn(prices[0], shift=LEFT * 0.1), FadeIn(prices[1], shift=LEFT * 0.1), run_time=0.4)
    sc.wait_until(sc.at(2))
    sc.run(FadeIn(prices[2], shift=LEFT * 0.1), FadeIn(prices[3], shift=LEFT * 0.1), run_time=0.4)
    sc.wait_until(sc.at(3))
    say(t("tầng cao nhất ≈ 100 × tầng thấp nhất", "top tier ≈ 100 × the bottom tier"), k.PINK)
    sc.run(Indicate(prices[0], color=k.PINK, scale_factor=1.06), Indicate(prices[3], color=k.PINK, scale_factor=1.06),
           run_time=0.6)
    sc.wait_until(sc.at(4))
    common = card(k, t("cả bốn: ngữ cảnh 1 triệu token · tối đa 128K token ra · hình ảnh · tool",
                       "all four: 1M-token context · up to 128K output · images · tools"), k.ACCENT, 20, 70, pad=0.3)
    common.move_to(DOWN * 2.3)
    sc.run(FadeIn(common, shift=UP * 0.1), run_time=0.4)
    sc.wait_until(sc.at(5))
    say(t("tên + giá sẽ đổi → nắm các tầng và phương pháp", "names + prices change → learn the tiers and the method"),
        k.GOLD)


# ── Bắt đầu mạnh, hạ dần ─────────────────────────────────────
def method(sc, s, k, lang="vi"):
    t = _tr(lang)
    heading(sc, k, t("Phương pháp: bắt đầu mạnh, hạ dần", "The method: start strong, step down"))
    say = _captioner(sc, k)
    sc.wait_until(sc.at(1))
    wrong = card(k, t("rẻ nhất trước → nâng cấp nếu cần", "cheapest first → upgrade if needed"), k.PINK, 22, 40, pad=0.32)
    wrong.move_to(UP * 2.05)
    xm = _xmark(k, 0.32).next_to(wrong, LEFT, buff=0.25)
    sc.run(FadeIn(wrong, shift=UP * 0.1), run_time=0.4)
    sc.wait_until(sc.at(2))
    sc.run(Create(xm), run_time=0.3)
    say(t("kết quả kém: lỗi do prompt hay do model?", "poor results: is it the prompt or the model?"), k.PINK)
    sc.wait_until(sc.at(3))
    say(t("làm ngược lại: năm bước", "do the opposite: five steps"), k.GREEN)
    xs = [-5.5, -2.75, 0.0, 2.75, 5.5]
    specs = [(4, t("1 · Bộ eval", "1 · Eval set"), t("theo từng việc", "per task"), k.ACCENT),
             (5, t("2 · Model mạnh", "2 · Capable model"), t("prompt chạy tốt", "prompt works"), k.GOLD),
             (7, t("3 · Hạ một bậc", "3 · One tier down"), t("cho từng bước", "for each step"), k.GREEN),
             (8, t("4 · Còn đạt?", "4 · Still passes?"), t("so với ngưỡng", "against the bar"), k.PURPLE),
             (9, t("5 · Effort", "5 · Effort"), t("rồi chạy lại eval", "then re-run evals"), k.ACCENT)]
    boxes = []
    for (at, title, sub, color), x in zip(specs, xs):
        sc.wait_until(sc.at(at))
        b = _box(k, title, sub, color, w=2.3, h=1.25, size=19, sub_size=16).move_to(RIGHT * x + UP * 0.45)
        anims = [FadeIn(b, shift=UP * 0.1)]
        if boxes:
            anims.append(GrowArrow(_arr(k, boxes[-1].get_right(), b.get_left(), k.MUTED, 3)))
        sc.run(*anims, run_time=0.45)
        boxes.append(b)
        if at == 5:
            sc.wait_until(sc.at(6))
            say(t("lỗi còn lại → nằm ở prompt, không ở model", "remaining errors → the prompt, not the model"), k.GOLD)
        if at == 8:
            yes = k.label(t("có → giữ tầng rẻ", "yes → keep the cheaper tier"), 18, k.GREEN, bold=True)
            no = k.label(t("không → giữ model mạnh", "no → keep the stronger model"), 18, k.PINK, bold=True)
            VGroup(yes, no).arrange(DOWN, aligned_edge=LEFT, buff=0.15).next_to(b, DOWN, buff=0.3)
            sc.run(FadeIn(yes), FadeIn(no), run_time=0.4)
    sc.wait_until(sc.at(10))
    mix = VGroup(*[card(k, x, c, 19, 22, pad=0.28, min_w=3.6) for x, c in
                   [(t("định tuyến: Haiku", "routing: Haiku"), k.GREEN), (t("soạn trả lời: Sonnet", "drafting: Sonnet"), k.ACCENT),
                    (t("agent đêm: Opus", "night agent: Opus"), k.GOLD)]]).arrange(RIGHT, buff=0.35)
    mix.move_to(DOWN * 2.3)
    say(t("kết quả: nhiều model cho nhiều bước", "the result: many models across steps"), k.GOLD)
    sc.run(*[FadeIn(m, shift=UP * 0.1) for m in mix], run_time=0.5)


# ── Effort ───────────────────────────────────────────────────
def effort(sc, s, k, lang="vi"):
    t = _tr(lang)
    heading(sc, k, t("Núm điều chỉnh thứ hai: effort", "The second dial: effort"))
    say = _captioner(sc, k)
    sc.wait_until(sc.at(1))
    d = card(k, t("effort = số token cho một câu trả lời: suy nghĩ + gọi tool + văn bản",
                  "effort = tokens spent on a response: thinking + tool calls + text"), k.GOLD, 21, 70, pad=0.32)
    d.move_to(UP * 2.15)
    sc.run(FadeIn(d, shift=UP * 0.1), run_time=0.4)
    sc.wait_until(sc.at(2))
    say(t("tín hiệu định hướng, không phải giới hạn cứng", "a behavioural signal, not a hard limit"), k.INK)
    sc.wait_until(sc.at(3))
    xs = [-5.4, -2.7, 0.0, 2.7, 5.4]
    levels = [("low", k.GREEN), ("medium", k.ACCENT), ("high", k.GOLD), ("xhigh", k.PURPLE), ("max", k.PINK)]
    lv = [_box(k, n, None, c, w=2.3, h=0.8, size=24).move_to(RIGHT * x + UP * 0.55) for (n, c), x in zip(levels, xs)]
    scale = k.label(t("← ít token · nhanh · rẻ          nhiều token · chậm · đắt →",
                      "← fewer tokens · faster · cheaper          more tokens · slower · pricier →"), 18, k.MUTED)
    scale.move_to(DOWN * 1.45)
    sc.run(*[FadeIn(b, shift=UP * 0.1) for b in lv], FadeIn(scale), run_time=0.6)
    descs = [(4, [0], [t("việc đơn giản · subagent", "simple, fast · subagents")]),
             (5, [1, 2], [t("cân bằng tốc độ · chi phí", "balances speed · cost"),
                          t("suy luận phức tạp · agent", "complex reasoning · agents")]),
             (6, [3, 4], [t("agent dài hơi (> 30 phút)", "long-horizon agents (30+ min)"),
                          t("chỉ bài toán khó nhất", "hardest problems only")])]
    for at, idx, texts in descs:
        sc.wait_until(sc.at(at))
        labs = [k.label(x, 16, k.INK, width_chars=18, max_width=2.5).next_to(lv[i], DOWN, buff=0.18) for i, x in zip(idx, texts)]
        sc.run(*[FadeIn(lb, shift=UP * 0.05) for lb in labs], run_time=0.4)
    sc.wait_until(sc.at(7))
    m1 = k.label(t("mặc định: Opus · Haiku 5.5", "default: Opus · Haiku 5.5"), 16, k.ACCENT, bold=True).next_to(lv[1], UP, buff=0.15)
    m2 = k.label(t("mặc định: đa số model", "default: most models"), 16, k.GOLD, bold=True).next_to(lv[2], UP, buff=0.15)
    m2.shift(RIGHT * 0.35)
    sc.run(FadeIn(m1), FadeIn(m2), run_time=0.4)
    sc.wait_until(sc.at(8))
    sc.run(Indicate(lv[4], color=k.PINK), run_time=0.5)
    say(t("max: tốn nhiều, lợi ít · đặt effort rõ ràng rồi kiểm thử", "max: costly, small gain · set effort explicitly and test"),
        k.PINK)
    sc.wait_until(sc.at(9))
    trap = card(k, t("“suy luận nông → viết lại prompt thành kế hoạch 12 bước”", "“shallow reasoning → rewrite the prompt as a 12-step plan”"),
                k.PINK, 20, 60, pad=0.3)
    trap.move_to(DOWN * 2.35)
    tl = k.label(t("bẫy trong đề", "exam trap"), 18, k.PINK, bold=True).next_to(trap, LEFT, buff=0.25)
    sc.run(FadeIn(trap, shift=UP * 0.1), FadeIn(tl), run_time=0.4)
    sc.wait_until(sc.at(10))
    sc.run(Create(strike(k, trap[1])), run_time=0.4)
    say(t("tăng effort / tầng trước · “hãy suy nghĩ kỹ” > kế hoạch viết tay",
          "raise effort / tier first · “think carefully” > a hand-written plan"), k.GREEN)


# ── Hóa đơn theo từng bước ───────────────────────────────────
def bill(sc, s, k, lang="vi"):
    t = _tr(lang)
    heading(sc, k, t("Kết hợp model theo bước — xem hóa đơn", "Mixing models per step — check the bill"), 36)
    say = _captioner(sc, k)
    sc.wait_until(sc.at(1))
    msg = _box(k, t("tin nhắn", "message"), None, k.MUTED, w=2.2, h=0.8, size=20).move_to(LEFT * 4.6 + UP * 2.0)
    route = _box(k, t("định tuyến", "routing"), None, k.GREEN, w=2.6, h=0.8, size=20).move_to(LEFT * 0.9 + UP * 2.0)
    draft = _box(k, t("soạn trả lời", "drafting"), None, k.ACCENT, w=2.6, h=0.8, size=20).move_to(RIGHT * 3.4 + UP * 2.0)
    sc.run(FadeIn(msg), GrowArrow(_arr(k, msg.get_right(), route.get_left(), k.MUTED, 3)), FadeIn(route),
           GrowArrow(_arr(k, route.get_right(), draft.get_left(), k.MUTED, 3)), FadeIn(draft), run_time=0.6)
    sc.wait_until(sc.at(2))
    vol = k.label(t("120.000 tin / tháng", "120,000 messages / month"), 18, k.MUTED, bold=True).next_to(msg, DOWN, buff=0.15)
    sc.run(FadeIn(vol), run_time=0.3)
    sc.wait_until(sc.at(3))
    tr = k.label(t("800 vào · 30 ra", "800 in · 30 out"), 18, k.GREEN, bold=True).next_to(route, DOWN, buff=0.15)
    td = k.label(t("6.000 vào · 250 ra", "6,000 in · 250 out"), 18, k.ACCENT, bold=True).next_to(draft, DOWN, buff=0.15)
    sc.run(FadeIn(tr), FadeIn(td), run_time=0.4)
    x0, unit = -3.0, 8.0 / 3936

    def row(y, name, parts, total, color):
        lab = k.label(name, 19, k.INK, bold=True, max_width=3.4).move_to(RIGHT * -5.2 + UP * y)
        segs, x = [], x0
        for v, c in parts:
            w = max(v * unit, 0.05)
            r = Rectangle(width=w, height=0.55, color=c, stroke_width=2).set_fill(c, 0.45)
            r.move_to(RIGHT * (x + w / 2) + UP * y)
            segs.append(r)
            x += w
        tot = k.label(_usd(lang, total), 20, color, bold=True).next_to(segs[-1], RIGHT, buff=0.15)
        return lab, segs, tot

    rows = []
    specs = [(4, 0.35, "Opus + Opus", [(456, k.GREEN), (3480, k.ACCENT)], 3936, k.INK),
             (5, -0.75, "Haiku + Opus", [(11, k.GREEN), (3480, k.ACCENT)], 3491, k.INK),
             (7, -1.85, "Haiku + Sonnet", [(11, k.GREEN), (1740, k.ACCENT)], 1751, k.GOLD)]
    for at, y, name, parts, total, color in specs:
        sc.wait_until(sc.at(at))
        lab, segs, tot = row(y, name, parts, total, color)
        sc.run(FadeIn(lab), *[GrowFromEdge(r, LEFT) for r in segs], FadeIn(tot), run_time=0.6)
        rows.append((lab, segs, tot))
        if at == 4:
            say(t("định tuyến 456 $ + soạn 3.480 $ mỗi tháng", "routing $456 + drafting $3,480 a month"), k.INK)
        if at == 5:
            say(t("định tuyến: 456 $ → 11 $", "routing: $456 → $11"), k.GREEN)
            sc.wait_until(sc.at(6))
            sc.run(Indicate(rows[1][1][1], color=k.GOLD, scale_factor=1.03), run_time=0.5)
            say(t("phần lớn chi phí nằm ở bước soạn", "most of the cost sits in drafting"), k.GOLD)
        if at == 7:
            say(t("nếu eval cho thấy Sonnet vẫn đạt ngưỡng", "if evals show Sonnet still clears the bar"), k.ACCENT)
    sc.wait_until(sc.at(8))
    half = k.label(t("< 1/2 ban đầu", "< 1/2 of the start"), 22, k.GOLD, bold=True).next_to(rows[2][2], RIGHT, buff=0.3)
    sc.run(FadeIn(half, shift=LEFT * 0.1), run_time=0.4)
    sc.wait_until(sc.at(9))
    sc.run(Indicate(td, color=k.GOLD, scale_factor=1.2), run_time=0.5)
    say(t("tìm bước token dồn nhiều nhất → chọn model ở đó trước", "find where tokens pile up → choose the model there first"),
        k.GOLD)
    sc.wait_until(sc.at(10))
    say(t("giá niêm yết · chưa tính cache hay batch", "list prices · before caching or batch discounts"), k.MUTED)


def drill(sc, s, k, lang="vi"):
    t = _tr(lang)
    heading(sc, k, t("Luyện nhanh: việc này dùng tầng nào?", "Quick drill: which tier for this task?"), 34)
    col = _tier_colors(k)
    items = [("Haiku", t("Nhận diện ngôn ngữ + ý định mỗi tin nhắn", "Language + intent of every message")),
             ("Haiku", t("Gắn chủ đề cho 50.000 review", "Tag topics on 50,000 reviews")),
             ("Sonnet", t("Soạn trả lời live chat cho khách", "Draft live chat replies to guests")),
             ("Sonnet", t("Gợi ý câu trả lời khi nhân viên đang gọi", "Suggest replies during a staff phone call")),
             ("Opus", t("Agent qua đêm đối soát 14 khách sạn", "Overnight agent reconciling 14 hotels")),
             ("Opus", t("Agent soạn báo cáo tháng cho HĐQT", "Agent preparing the monthly board report")),
             ("Fable", t("Mô hình đầu tư nhiều tuần, Opus chưa đạt", "Multi-week investment model, Opus falls short"))]
    for i, (tier, text) in enumerate(items):
        sc.wait_until(sc.at(1 + i))
        y = 2.2 - i * 0.78
        q = k.label(text, 21, k.INK, bold=True, max_width=7.8).move_to(UP * y).to_edge(LEFT, buff=0.8)
        c = col[tier]
        tag = card(k, tier, c, 20, 12, pad=0.26, min_w=2.6).move_to(RIGHT * 5.0 + UP * y)
        a = _arr(k, RIGHT * 2.1 + UP * y, tag.get_left(), c, 3)
        sc.run(FadeIn(q, shift=RIGHT * 0.1), run_time=0.3)
        sc.run(GrowArrow(a), FadeIn(tag), run_time=0.35)


def recap(sc, s, k, lang="vi"):
    t = _tr(lang)
    heading(sc, k, t("Tóm lại", "Summary"))
    items = [t("Không có model tốt nhất: năng lực · tốc độ · chi phí, bốn tầng Haiku → Fable",
               "No best model: capability · speed · cost, four tiers Haiku → Fable"),
             t("Bắt đầu mạnh, hạ dần · mọi quyết định dựa trên eval", "Start strong, step down · every decision backed by evals"),
             t("Effort là núm thứ hai · tăng effort trước khi viết kế hoạch cứng",
               "Effort is the second dial · raise it before writing a rigid plan"),
             t("Kết hợp model theo bước · tối ưu trước ở bước nhiều token nhất",
               "Mix models per step · optimise first where tokens pile up")]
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
        t("Một nhóm xây trợ lý hỗ trợ khách trên model nhỏ nhất để tiết kiệm. Chất lượng kém và họ không biết lỗi do prompt hay do model. Kiến trúc sư nên đề xuất gì?",
          "A team builds a support assistant on the smallest model to save money. Quality is poor and they can't tell if the prompt or the model is at fault. What should the architect recommend?"),
        [t("Giữ model nhỏ và thêm thật nhiều chỉ dẫn vào prompt", "Keep the small model and pile instructions into the prompt"),
         t("Chuyển hẳn mọi bước sang model đắt nhất hiện có", "Move every step to the most expensive model available"),
         t("Chứng minh prompt trên model mạnh bằng eval, rồi hạ dần theo từng bước", "Prove the prompt on a capable model with evals, then step down per step"),
         t("Fine-tune model nhỏ trên hội thoại cũ trước khi đổi gì khác", "Fine-tune the small model on past chats before changing anything else")],
        t("MỘT ĐÁP ÁN", "SINGLE ANSWER"))
    sc.run(FadeIn(qn), run_time=0.3)
    sc.wait_until(sc.at(1))
    sc.run(FadeIn(q), run_time=0.5)
    for i, o in enumerate(opts):
        sc.wait_until(sc.at(4 + i))
        sc.run(FadeIn(o, shift=UP * 0.1), run_time=0.3)
    sc.wait_until(sc.at(8))
    _mark(sc, k, opts, [2])
    _notes(sc, k, opts, [([], t("mốc chuẩn trên model mạnh tách lỗi prompt khỏi giới hạn model",
                                "a capable-model baseline separates prompt issues from model limits"), k.GREEN),
                         ([0, 1, 3], t("A: đoán mò · B: bỏ qua chi phí · D: tốn kém, quá sớm",
                                       "A: guesswork · B: ignores cost · D: costly and premature"), k.PINK)], 9)


def q2(sc, s, k, lang="vi"):
    t = _tr(lang)
    qn, q, opts = _question(sc, k, 2,
        t("Bước phân loại xử lý 2 triệu tin / tháng, ngân sách 300 ms. Eval: tầng nhỏ nhất 97%, tầng mặc định 98%. Lựa chọn tốt nhất?",
          "A classifier handles 2M messages a month with a 300 ms budget. Evals: smallest tier 97%, default tier 98%. Best choice?"),
        [t("Tầng nhỏ nhất, ca độ tin cậy thấp chuyển sang model mạnh hơn", "Smallest tier, escalating low-confidence cases to a stronger model"),
         t("Tầng mặc định, vì điểm eval cao hơn một điểm", "Default tier, because it scores one point higher"),
         t("Tầng cao nhất ở effort max, để loại nốt các lỗi còn lại", "Top tier at max effort, to remove the remaining errors"),
         t("Bộ phân loại chỉ dùng quy tắc, vì model quá chậm cho 300 ms", "A rules-only classifier, since models are too slow for 300 ms")],
        t("MỘT ĐÁP ÁN", "SINGLE ANSWER"))
    sc.run(FadeIn(qn), run_time=0.3)
    sc.wait_until(sc.at(1))
    sc.run(FadeIn(q), run_time=0.5)
    for i, o in enumerate(opts):
        sc.wait_until(sc.at(4 + i))
        sc.run(FadeIn(o, shift=UP * 0.1), run_time=0.3)
    sc.wait_until(sc.at(8))
    _mark(sc, k, opts, [0])
    _notes(sc, k, opts, [([1], t("1 điểm không đáng chi phí + độ trễ · đường dự phòng lấy lại phần lớn chênh lệch",
                                 "1 point isn't worth the cost + latency · the fallback wins back most of it"), k.GREEN),
                         ([2, 3], t("C: phá ngân sách độ trễ · D: tuyệt đối, eval đã bác bỏ",
                                    "C: breaks the latency budget · D: absolute, the evals disprove it"), k.PINK)], 9)


def q3(sc, s, k, lang="vi"):
    t = _tr(lang)
    qn, q, opts = _question(sc, k, 3,
        t("Agent trên model mặc định phân tích nông với câu hỏi tài chính phức tạp. HAI việc nào nên làm trước?",
          "An agent on the default model gives shallow analysis of complex financial questions. Which TWO things first?"),
        [t("Thay prompt bằng quy trình suy luận cứng nhắc 15 bước", "Replace the prompt with a rigid 15-step reasoning procedure"),
         t("Tăng mức effort và so sánh điểm eval", "Raise the effort level and compare eval scores"),
         t("Chuyển sang tầng nhanh nhất để thử lại nhiều hơn", "Move to the fastest tier to retry more often"),
         t("Thử tầng cao hơn trên cùng bộ eval nếu effort chưa đủ", "Try a higher tier on the same evals if effort is not enough"),
         t("Giảm max_tokens để buộc trả lời ngắn gọn", "Lower max_tokens to force shorter answers")],
        t("CHỌN HAI", "PICK TWO"), size=20)
    sc.run(FadeIn(qn), run_time=0.3)
    sc.wait_until(sc.at(1))
    sc.run(FadeIn(q), run_time=0.5)
    for i, o in enumerate(opts):
        sc.wait_until(sc.at(3 + i))
        sc.run(FadeIn(o, shift=UP * 0.1), run_time=0.3)
    sc.wait_until(sc.at(8))
    _mark(sc, k, opts, [1, 3])
    _notes(sc, k, opts, [([], t("effort là núm đầu tiên · tầng cao hơn là bước sau · cùng một bộ eval",
                                "effort is the first dial · a higher tier is next · same eval set"), k.GREEN),
                         ([0, 2, 4], t("A: kém hơn chỉ dẫn chung · C, E: càng nông thêm",
                                       "A: worse than a general instruction · C, E: even shallower"), k.PINK)], 9)


def q4(sc, s, k, lang="vi"):
    t = _tr(lang)
    qn = k.label(t("Q4 · TÌNH HUỐNG", "Q4 · SCENARIO"), 22, k.GOLD, bold=True).to_corner(UP + LEFT, buff=0.45)
    sc.run(FadeIn(qn), run_time=0.3)
    sc.wait_until(sc.at(1))
    head = k.label(t("Soạn trả lời: Opus → Sonnet · eval tổng 96% (ngưỡng 95%)",
                     "Drafting: Opus → Sonnet · overall eval 96% (bar 95%)"), 24, k.INK, bold=True, max_width=12.6)
    head.move_to(UP * 2.75)
    x_of = (lambda p: -3.6 + (p - 80) * 4.0 / 20)

    def bar(y, name, pct, color):
        lab = k.label(name, 19, k.INK, bold=True, max_width=2.4).move_to(RIGHT * -5.6 + UP * y)
        r = Rectangle(width=x_of(pct) - x_of(80), height=0.5, color=color, stroke_width=2).set_fill(color, 0.45)
        r.move_to(RIGHT * (x_of(80) + r.width / 2) + UP * y)
        v = k.label(f"{pct}%", 19, color, bold=True).next_to(r, RIGHT, buff=0.12)
        return VGroup(lab, r, v)

    total = bar(1.75, t("tổng", "overall"), 96, k.GREEN)
    line = DashedLine(RIGHT * x_of(95) + UP * 2.15, RIGHT * x_of(95) + DOWN * 0.75, color=k.GOLD, stroke_width=3)
    bar_lab = k.label("95%", 16, k.GOLD, bold=True).next_to(line, DOWN, buff=0.08)
    sc.run(FadeIn(head), FadeIn(total), Create(line), FadeIn(bar_lab), run_time=0.6)
    sc.wait_until(sc.at(2))
    groups = [bar(0.95, t("đặt phòng", "bookings"), 97, k.GREEN), bar(0.25, t("hỏi đáp", "questions"), 97, k.GREEN),
              bar(-0.45, t("khiếu nại", "complaints"), 88, k.PINK)]
    sc.run(*[FadeIn(g, shift=RIGHT * 0.1) for g in groups], run_time=0.5)
    sc.run(Indicate(groups[2], color=k.PINK, scale_factor=1.05), run_time=0.5)
    sc.wait_until(sc.at(3))
    ask = bubble(k, t("Bạn sẽ làm gì?", "What do you do?"), k.GOLD, 20, 22).move_to(RIGHT * 4.3 + UP * 1.75)
    sc.run(FadeIn(ask, shift=LEFT * 0.1), run_time=0.4)
    sc.wait_until(sc.at(4))
    per = card(k, t("ngưỡng riêng cho từng nhóm tin", "a bar per message group"), k.GOLD, 20, 30, pad=0.3)
    per.move_to(RIGHT * 4.3 + UP * 1.75)
    sc.run(FadeOut(ask), FadeIn(per, shift=UP * 0.1), run_time=0.4)
    sc.wait_until(sc.at(5))
    router = _box(k, t("định tuyến", "routing"), None, k.GREEN, w=2.0, h=0.75, size=19).move_to(RIGHT * 2.3 + UP * 0.1)
    son = _box(k, "Sonnet", t("đặt phòng · hỏi đáp", "bookings · questions"), k.ACCENT, w=2.9, h=0.95, size=19, sub_size=15)
    son.move_to(RIGHT * 5.4 + UP * 0.7)
    opu = _box(k, "Opus", t("khiếu nại", "complaints"), k.GOLD, w=2.9, h=0.95, size=19, sub_size=15).move_to(RIGHT * 5.4 + DOWN * 0.55)
    sc.run(FadeIn(router), GrowArrow(_arr(k, router.get_right(), son.get_left(), k.MUTED, 3)), FadeIn(son),
           GrowArrow(_arr(k, router.get_right(), opu.get_left(), k.MUTED, 3)), FadeIn(opu), run_time=0.6)
    sc.wait_until(sc.at(6))
    cost = k.label(t("khiếu nại ≈ 1/10 lượng tin → chi phí soạn chỉ +≈10%", "complaints ≈ 1/10 of traffic → drafting cost only +≈10%"),
                   22, k.GOLD, bold=True, max_width=12.6).move_to(DOWN * 1.75)
    sc.run(FadeIn(cost), run_time=0.4)
    sc.wait_until(sc.at(7))
    fin = card(k, t("thử effort cao hơn cho Sonnet ở nhóm khiếu nại · đổi model hay prompt → chạy lại eval",
                    "try higher effort for Sonnet on complaints · model or prompt changes → re-run evals"), k.GREEN, 20, 70, pad=0.3)
    fin.move_to(DOWN * 2.7)
    sc.run(FadeIn(fin, shift=UP * 0.1), run_time=0.4)


def closing(sc, s, k, lang="vi"):
    t = _tr(lang)
    nxt = k.label(t("Tập sau: bài 2.2 · system prompt, template và rào chắn",
                    "Next: lesson 2.2 · system prompts, templates and guardrails"),
                  36, k.ACCENT, bold=True, max_width=12.8).move_to(UP * 1.8)
    sc.run(FadeIn(nxt, shift=UP * 0.2), run_time=0.5)
    sc.wait_until(sc.at(1))
    cmt = bubble(k, t("Bạn sẽ hạ tầng model ở bước nào trước? Để lại bình luận nhé.",
                      "Which step would you step down first? Leave a comment."), k.GOLD, 44, 28)
    cmt.move_to(DOWN * 0.1)
    sc.run(FadeIn(cmt, shift=UP * 0.2), run_time=0.5)
    sc.wait_until(sc.at(2))
    note = k.label(t("Đề thi, tên model và giá có thể đổi — kiểm tra hướng dẫn chính thức trước ngày thi",
                     "Exam details, model names and prices can change — check the official guide first"), 22, k.MUTED,
                   max_width=12.8).to_edge(DOWN, buff=0.5)
    sc.run(FadeIn(note), run_time=0.4)


# ── Thumbnail 1280x720 ───────────────────────────────────────
THUMB_TEXT = {
    "vi": ("ÔN THI CCAR-P  ·  TẬP 7", "Chọn model", "Claude", "bắt đầu mạnh · hạ dần"),
    "en": ("CCAR-P EXAM PREP  ·  EP 7", "Choosing", "a model", "start strong · step down"),
}


def thumbnail(sc, k, lang="vi"):
    tag_text, line1, line2, sub_text = THUMB_TEXT.get(lang, THUMB_TEXT["vi"])
    tag = k.label(tag_text, 30, k.MUTED, bold=True).to_corner(UP + LEFT, buff=0.6)
    left = VGroup(k.label(line1, 90, k.INK, bold=True), k.label(line2, 90, k.GOLD, bold=True))
    left.arrange(DOWN, aligned_edge=LEFT, buff=0.2).scale_to_fit_width(6.2).to_edge(LEFT, buff=0.75).shift(UP * 0.1)
    sub = k.label(sub_text, 40, k.ACCENT, bold=True).next_to(left, DOWN, aligned_edge=LEFT, buff=0.45)
    if sub.width > 6.4:
        sub.scale_to_fit_width(6.4)
    col = _tier_colors(k)
    bars = VGroup()
    for i, name in enumerate(["Haiku", "Sonnet", "Opus", "Fable"]):
        h = 1.4 + i * 0.85
        b = Rectangle(width=1.25, height=h, color=col[name], stroke_width=3).set_fill(col[name], 0.35)
        lab = k.label(name, 26, col[name], bold=True).next_to(b, DOWN, buff=0.15)
        bars.add(VGroup(b, lab))
    bars.arrange(RIGHT, buff=0.3, aligned_edge=DOWN).move_to(RIGHT * 3.9 + DOWN * 0.2)
    sc.add(tag, left, sub, bars)
