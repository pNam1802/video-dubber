"""
Series "Ôn thi CCAR-P", tập 5: Mảng 1 · Chia nhỏ bài toán phức tạp — một prompt khổng lồ
so với pipeline năm bước, ba đường cắt (giai đoạn / phần dữ liệu / năng lực), mỗi bước là
một hợp đồng bốn dòng, đầu ra có cấu trúc, đồ thị phụ thuộc và đường găng, mức chia nhỏ
và hai cái bẫy. Tình huống xuyên suốt: Sen Vàng rà 40 hợp đồng OTA (bản Anh: Golden Lotus).

Kịch bản: s6e05_vi.txt và s6e05_en.txt cùng 135 câu, cùng ranh giới đoạn nên dùng chung BOARD.
Bản Anh: s6e05_en.py gọi lại từng cảnh với lang="en". Dùng lại hàm phụ của s6e01 và s6e03.
Mỗi cảnh ít nhất ba câu dài: cảnh ngắn hơn tổng thời lượng / 81 thì cảnh SAU nó bị gộp mất.
"""
from __future__ import annotations

import sys
from pathlib import Path

from manim import (
    DOWN, LEFT, RIGHT, UP, Create, DashedLine, FadeIn, FadeOut, GrowArrow, Indicate, Line,
    RoundedRectangle, VGroup, VMobject, Write,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _kit import bubble, card, check, code_card, heading  # noqa: E402
import s6e01 as _e1  # noqa: E402
import s6e03 as _e3  # noqa: E402

_tr, _box, _question, _mark, _wipe = _e1._tr, _e1._box, _e1._question, _e1._mark, _e1._wipe
_arr, _xmark, _captioner, _notes = _e3._arr, _e3._xmark, _e3._captioner, _e3._notes

BOARD = [(0, "series_open"), (2, "the_question"), (6, "monolith"), (15, "pipeline"), (26, "three_cuts"),
         (38, "contract"), (46, "structured"), (50, "dag"), (63, "granularity"), (68, "traps"),
         (73, "drill"), (80, "recap"), (87, "q1"), (99, "q2"), (110, "q3"), (122, "q4"), (132, "closing")]


def _hotel(lang):
    return "Sen Vàng" if lang == "vi" else "Golden Lotus"


# ── Mở đầu ───────────────────────────────────────────────────
def series_open(sc, s, k, lang="vi"):
    t = _tr(lang)
    code = k.label("CCAR-P", 84, k.GOLD, bold=True).move_to(UP * 2.2)
    ep = k.label(t("Tập 5 · Chia nhỏ bài toán phức tạp", "Episode 5 · Breaking down complex problems"), 34, k.INK,
                 max_width=12.6)
    ep.next_to(code, DOWN, buff=0.35)
    sc.run(Write(code), FadeIn(ep), run_time=0.9)
    sc.wait_until(sc.at(1))
    lead = _box(k, t("Agent dẫn", "Lead agent"), None, k.ORANGE, w=2.6, h=0.75, size=22).move_to(UP * 0.0)
    subs = VGroup(*[_box(k, f"Sub {i + 1}", None, k.PURPLE, w=1.5, h=0.65, size=20) for i in range(3)]).arrange(RIGHT, buff=0.35)
    subs.move_to(DOWN * 1.45)
    links = VGroup(*[_arr(k, lead.get_bottom(), x.get_top(), k.MUTED, 3) for x in subs])
    cap = k.label(t("Tập 4: nhiều agent · ≈ 15× token", "Episode 4: many agents · ≈ 15× tokens"), 24, k.MUTED).move_to(DOWN * 2.6)
    sc.run(FadeIn(lead), *[GrowArrow(a) for a in links], FadeIn(subs), FadeIn(cap), run_time=0.8)


def the_question(sc, s, k, lang="vi"):
    t = _tr(lang)
    heading(sc, k, t("Chia nhỏ bài toán phức tạp", "Breaking down complex problems"))
    sc.wait_until(sc.at(1))
    big = RoundedRectangle(corner_radius=0.2, width=4.6, height=2.9, color=k.PINK, stroke_width=4).set_fill(k.PINK, 0.12)
    big.move_to(LEFT * 3.9 + DOWN * 0.1)
    big_t = VGroup(k.label(t("MỘT PROMPT", "ONE GIANT"), 30, k.INK, bold=True),
                   k.label(t("KHỔNG LỒ", "PROMPT"), 30, k.INK, bold=True)).arrange(DOWN, buff=0.15).move_to(big)
    some = k.label(t("→ chỉ đúng đôi khi", "→ works only sometimes"), 22, k.PINK, bold=True).next_to(big, DOWN, buff=0.2)
    sc.run(FadeIn(big), Write(big_t), run_time=0.6)
    sc.run(FadeIn(some), run_time=0.3)
    sc.wait_until(sc.at(2))
    names = [t("kiểm thử", "test"), "cache", t("song song", "parallel"), t("model rẻ hơn", "cheaper model")]
    parts = VGroup(*[_box(k, n, None, k.GREEN, w=2.5, h=1.0, size=22) for n in names]).arrange_in_grid(rows=2, cols=2, buff=0.3)
    parts.move_to(RIGHT * 3.6 + DOWN * 0.1)
    mid = _arr(k, big.get_right() + RIGHT * 0.15, parts.get_left() + LEFT * 0.15, k.MUTED, 5)
    ok = k.label(t("→ chạy ổn định", "→ works reliably"), 22, k.GREEN, bold=True).next_to(parts, DOWN, buff=0.2)
    sc.run(GrowArrow(mid), *[FadeIn(p, shift=UP * 0.1) for p in parts], run_time=0.7)
    sc.run(FadeIn(ok), run_time=0.3)
    sc.wait_until(sc.at(3))
    q = k.label(t("Nên cắt ở đâu?", "Where do you cut?"), 44, k.GOLD, bold=True).move_to(DOWN * 3.05)
    sc.run(Write(q), run_time=0.6)


# ── Tình huống: một khối lớn ─────────────────────────────────
def monolith(sc, s, k, lang="vi"):
    t = _tr(lang)
    heading(sc, k, t("Tình huống: 40 hợp đồng OTA", "The case: 40 OTA contracts"), 36)
    sc.wait_until(sc.at(1))
    docs = VGroup(*[RoundedRectangle(corner_radius=0.04, width=0.32, height=0.42, color=k.INK, stroke_width=2).set_fill(k.INK, 0.08)
                    for _ in range(40)]).arrange_in_grid(rows=5, cols=8, buff=0.12)
    docs.move_to(LEFT * 4.4 + UP * 0.7)
    d_lab = k.label(t("40 hợp đồng OTA / tháng", "40 OTA contracts / month"), 22, k.INK, bold=True).next_to(docs, DOWN, buff=0.25)
    d_goal = k.label(t("tìm điều khoản hủy phòng trái chính sách", "find cancellation terms that break policy"), 18, k.MUTED,
                     max_width=5.4).next_to(d_lab, DOWN, buff=0.12)
    sc.run(*[FadeIn(d) for d in docs], run_time=0.6)
    sc.run(FadeIn(d_lab), FadeIn(d_goal), run_time=0.3)
    sc.wait_until(sc.at(2))
    prompt = card(k, t("MỘT PROMPT: “Đọc cả 40 hợp đồng, tìm điều khoản xấu, chấm rủi ro, viết báo cáo”",
                       "ONE PROMPT: “Read all 40 contracts, find bad clauses, score risk, write a report”"),
                  k.PINK, 22, 26, pad=0.45).move_to(RIGHT * 3.0 + UP * 0.7)
    into = _arr(k, docs.get_right() + RIGHT * 0.1, prompt.get_left() + LEFT * 0.1, k.MUTED, 4)
    sc.run(GrowArrow(into), FadeIn(prompt, shift=LEFT * 0.1), run_time=0.6)
    sc.wait_until(sc.at(3))
    sc.run(FadeOut(docs), FadeOut(d_lab), FadeOut(d_goal), FadeOut(into),
           prompt.animate.move_to(LEFT * 3.7 + UP * 0.25), run_time=0.6)
    probs = [t("sót điều khoản trong hợp đồng dài", "misses clauses in long contracts"),
             t("báo cáo sai: không biết lỗi ở khâu nào", "a wrong report: no idea which part failed"),
             t("sửa gì cũng phải chạy lại hết", "any fix means re-running everything"),
             t("điểm rủi ro đổi sau mỗi lần chạy", "risk scores change from run to run")]
    for i, text in enumerate(probs):
        sc.wait_until(sc.at(4 + i))
        row = VGroup(_xmark(k, 0.3), card(k, text, k.PINK, 20, 30, bold=False, min_w=5.6, pad=0.3)).arrange(RIGHT, buff=0.25)
        row.move_to(RIGHT * 3.4 + UP * (1.85 - i * 1.1))
        sc.run(FadeIn(row, shift=RIGHT * 0.1), run_time=0.4)
    sc.wait_until(sc.at(8))
    say = _captioner(sc, k)
    sc.run(Indicate(prompt, color=k.PINK), run_time=0.6)
    say(t("gốc chung: một khối trộn năm việc với nhau", "one root cause: a monolith mixing five jobs"), k.PINK)


# ── Pipeline năm bước ────────────────────────────────────────
_STEPS = [  # (vi, en, ai làm vi, en, màu)
    ("Trích ×40", "Extract ×40", "Claude", "Claude", "ACCENT"),
    ("Chuẩn hóa", "Normalize", "code", "code", "GOLD"),
    ("So sánh", "Compare", "Claude", "Claude", "ACCENT"),
    ("Chấm điểm", "Score", "code", "code", "GOLD"),
    ("Rà soát", "Review", "người", "person", "PINK"),
]


def pipeline(sc, s, k, lang="vi"):
    t = _tr(lang)
    heading(sc, k, t("Cách thứ hai: pipeline năm bước", "Attempt two: a five-step pipeline"), 34)
    xs = [-5.3, -2.65, 0.0, 2.65, 5.3]
    boxes = []
    for i, ((nv, ne, wv, we, c), x) in enumerate(zip(_STEPS, xs)):
        sc.wait_until(sc.at(1 + i))
        b = _box(k, t(nv, ne), t(wv, we), getattr(k, c), w=2.2, h=1.2, size=22, sub_size=18).move_to(RIGHT * x + UP * 1.1)
        anims = [FadeIn(b, shift=UP * 0.1)]
        if boxes:
            anims.insert(0, GrowArrow(_arr(k, boxes[-1].get_right(), b.get_left(), k.MUTED, 3)))
        sc.run(*anims, run_time=0.45)
        if i == 0:
            each = k.label(t("mỗi hợp đồng 1 lần gọi", "one call per contract"), 16, k.ACCENT, max_width=2.5)
            each.next_to(b, DOWN, buff=0.12)
            sc.run(FadeIn(each), run_time=0.3)
        boxes.append(b)
    goods = [t("mỗi việc: 1 bên đảm nhận · 1 đầu vào · 1 bài kiểm thử", "each job: one owner · one input · one test"),
             t("sửa bước nào → chỉ chạy lại bước đó", "fix a step → re-run only that step"),
             t("chấm điểm bằng code → cùng đầu vào, cùng điểm", "scoring is code → same input, same score")]
    for i, text in enumerate(goods):
        sc.wait_until(sc.at(6 + i))
        row = VGroup(check(k, 0.35), k.label(text, 24, k.INK, bold=True, max_width=11.6)).arrange(RIGHT, buff=0.3)
        row.move_to(UP * (-0.65 - i * 0.75)).to_edge(LEFT, buff=0.9)
        sc.run(Create(row[0]), FadeIn(row[1], shift=RIGHT * 0.1), run_time=0.4)
    sc.wait_until(sc.at(9))
    legend = VGroup(k.label(t("xanh = Claude", "blue = Claude"), 22, k.ACCENT, bold=True),
                    k.label(t("vàng = code", "amber = code"), 22, k.GOLD, bold=True),
                    k.label(t("đỏ = người", "red = person"), 22, k.PINK, bold=True)).arrange(RIGHT, buff=0.6)
    legend.move_to(UP * 2.55)
    sc.run(FadeIn(legend), *[Indicate(b, color=b[0].get_color()) for b in boxes], run_time=0.7)
    sc.wait_until(sc.at(10))
    say = _captioner(sc, k)
    say(t("chia nhỏ = đưa bớt việc ra khỏi model (tập 1)", "decomposing = moving work out of the model (episode 1)"), k.GOLD)


# ── Ba đường cắt ─────────────────────────────────────────────
def three_cuts(sc, s, k, lang="vi"):
    t = _tr(lang)
    heading(sc, k, t("Ba đường cắt", "Three cutting lines"))
    sc.wait_until(sc.at(1))
    sub = k.label(t("mỗi đường ↔ một mẫu workflow ở tập 3", "each line ↔ a workflow pattern from episode 3"), 20, k.MUTED)
    sub.move_to(UP * 2.55)
    sc.run(FadeIn(sub), run_time=0.3)
    xs = [-4.5, 0.0, 4.5]

    def panel(x, title, color):
        box = RoundedRectangle(corner_radius=0.2, width=4.1, height=4.6, color=color, stroke_width=3).set_fill(color, 0.06)
        box.move_to(RIGHT * x + DOWN * 0.3)
        ttl = k.label(title, 20, color, bold=True, max_width=3.8).move_to(box.get_top() + DOWN * 0.35)
        return box, ttl

    def node(text, color, pos, w=1.6, size=18):
        return _box(k, text, None, color, w=w, h=0.55, size=size).move_to(pos)

    def use(x, text):
        return k.label(text, 18, k.INK, width_chars=22, max_width=3.8).move_to(RIGHT * x + DOWN * 1.45)

    def tag(x, text, color):
        return card(k, text, color, 20, 22, pad=0.3).move_to(RIGHT * x + DOWN * 2.15)

    # 1 · theo giai đoạn
    sc.wait_until(sc.at(2))
    b1, t1 = panel(xs[0], t("THEO GIAI ĐOẠN", "BY STAGE"), k.GOLD)
    chain = VGroup(*[node(x, k.GOLD, RIGHT * xs[0] + UP * (1.05 - i * 0.8), 1.9)
                     for i, x in enumerate([t("trích", "extract"), t("so sánh", "compare"), t("viết", "write")])])
    car = VGroup(*[_arr(k, chain[i].get_bottom(), chain[i + 1].get_top(), k.GOLD, 3) for i in range(2)])
    sc.run(Create(b1), FadeIn(t1), FadeIn(chain), *[GrowArrow(a) for a in car], run_time=0.7)
    sc.wait_until(sc.at(3))
    sc.run(FadeIn(use(xs[0], t("bước sau cần đầu ra của bước trước", "each step needs the previous output"))), run_time=0.3)
    sc.wait_until(sc.at(4))
    sc.run(FadeIn(tag(xs[0], "prompt chaining", k.GOLD), shift=UP * 0.1), run_time=0.3)
    # 2 · theo phần dữ liệu
    sc.wait_until(sc.at(5))
    b2, t2 = panel(xs[1], t("THEO PHẦN DỮ LIỆU", "BY SECTION / DATA"), k.GREEN)
    src = k.label(t("40 hợp đồng", "40 contracts"), 18, k.INK, bold=True).move_to(RIGHT * xs[1] + UP * 1.05)
    parts = VGroup(*[node(x, k.GREEN, RIGHT * (xs[1] + (i - 1.5) * 0.95) + DOWN * 0.05, 0.82, 16)
                     for i, x in enumerate(["#1", "#2", "…", "#40"])])
    fan = VGroup(*[_arr(k, src.get_bottom(), p.get_top(), k.GREEN, 2) for p in parts])
    sc.run(Create(b2), FadeIn(t2), FadeIn(src), *[GrowArrow(a) for a in fan], FadeIn(parts), run_time=0.7)
    sc.wait_until(sc.at(6))
    sc.run(FadeIn(use(xs[1], t("các phần không phụ thuộc nhau", "the pieces don't depend on each other"))), run_time=0.3)
    sc.wait_until(sc.at(7))
    sc.run(FadeIn(tag(xs[1], t("song song hóa", "parallelization"), k.GREEN), shift=UP * 0.1), run_time=0.3)
    # 3 · theo năng lực
    sc.wait_until(sc.at(8))
    b3, t3 = panel(xs[2], t("THEO NĂNG LỰC", "BY CAPABILITY"), k.PURPLE)
    root = node(t("việc con", "sub-jobs"), k.PURPLE, RIGHT * xs[2] + UP * 1.05, 1.9)
    skills = VGroup(*[node(x, k.PURPLE, RIGHT * (xs[2] + (i - 1) * 1.28) + DOWN * 0.05, 1.2, 15)
                      for i, x in enumerate([t("pháp lý", "legal"), t("tài chính", "finance"), t("tính toán", "maths")])])
    spl = VGroup(*[_arr(k, root.get_bottom(), x.get_top(), k.PURPLE, 2) for x in skills])
    sc.run(Create(b3), FadeIn(t3), FadeIn(root), *[GrowArrow(a) for a in spl], FadeIn(skills), run_time=0.7)
    sc.wait_until(sc.at(9))
    sc.run(FadeIn(use(xs[2], t("việc con cần kỹ năng khác nhau", "sub-jobs need different skills"))), run_time=0.3)
    sc.wait_until(sc.at(10))
    sc.run(FadeIn(tag(xs[2], t("định tuyến", "routing"), k.PURPLE), shift=UP * 0.1), run_time=0.3)
    sc.wait_until(sc.at(11))
    say = _captioner(sc, k, y=-3.4, size=24)
    say(t(f"{_hotel(lang)}: theo phần (40 lần trích) → rồi theo giai đoạn",
          f"{_hotel(lang)}: by section (40 extractions) → then by stage"), k.INK)
    sc.run(b2.animate.set_stroke(width=6), b1.animate.set_stroke(width=6), run_time=0.4)


# ── Mỗi bước là một hợp đồng ─────────────────────────────────
def contract(sc, s, k, lang="vi"):
    t = _tr(lang)
    heading(sc, k, t("Mỗi bước là một hợp đồng", "Every step is a contract"))
    sc.wait_until(sc.at(1))
    crit = card(k, t("người khác tự xây + tự kiểm thử được · không cần hỏi lại bạn",
                     "someone else can build + test it alone · without asking you"), k.GREEN, 22, 64, pad=0.35)
    crit.move_to(UP * 2.3)
    sc.run(FadeIn(crit, shift=UP * 0.1), run_time=0.4)
    sc.wait_until(sc.at(2))
    frame = RoundedRectangle(corner_radius=0.2, width=12.8, height=4.3, color=k.ACCENT, stroke_width=3).set_fill(k.ACCENT, 0.05)
    frame.move_to(DOWN * 0.55)
    four = k.label(t("4 dòng", "4 lines"), 20, k.ACCENT, bold=True).next_to(frame, UP, buff=0.08).align_to(frame, RIGHT)
    sc.run(Create(frame), FadeIn(four), run_time=0.5)
    rows = [(t("BƯỚC", "STEP"), "extract_cancellation_terms", k.ACCENT),
            (t("ĐẦU VÀO", "INPUT"), t("1 hợp đồng (văn bản) + contract_id", "one contract (text) + contract_id"), k.INK),
            (t("ĐẦU RA", "OUTPUT"), "JSON {contract_id, notice_days, fee_pct, clause_quote, page}", k.INK),
            (t("KIỂM THỬ", "TEST"), t("≥ 95% đúng từng trường · 30 hợp đồng gán nhãn tay",
                                      "≥ 95% per-field accuracy · 30 hand-labelled contracts"), k.GREEN)]
    for i, (key, val, color) in enumerate(rows):
        sc.wait_until(sc.at(3 + i))
        y = 0.95 - i * 1.0
        kl = k.label(key, 22, k.GOLD, bold=True).move_to(UP * y).align_to(LEFT * 6.0, LEFT)
        vl = k.label(val, 22, color, bold=(i == 0), max_width=9.4).move_to(UP * y).align_to(LEFT * 3.2, LEFT)
        sc.run(FadeIn(kl), FadeIn(vl, shift=RIGHT * 0.1), run_time=0.4)
    sc.wait_until(sc.at(7))
    say = _captioner(sc, k)
    say(t("không điền được một dòng → đang cắt sai chỗ", "can't fill in a line → you're cutting in the wrong place"), k.PINK)


def structured(sc, s, k, lang="vi"):
    t = _tr(lang)
    heading(sc, k, t("Đầu ra có cấu trúc giữa các bước", "Structured output between steps"), 34)
    sc.wait_until(sc.at(1))
    y = 1.35
    a = _box(k, t("Bước trích", "Extract"), "Claude", k.ACCENT, w=2.3, h=1.0, size=20, sub_size=16).move_to(RIGHT * -5.6 + UP * y)
    js = code_card(k, ['{"notice_days": 7,', ' "fee_pct": 100}'], k.ACCENT, size=18).move_to(RIGHT * -2.25 + UP * y)
    val = _box(k, t("kiểm schema ✓", "validate ✓"), "code", k.GOLD, w=2.3, h=1.0, size=20, sub_size=16).move_to(RIGHT * 1.15 + UP * y)
    nxt = _box(k, t("Bước sau", "Next step"), None, k.GREEN, w=2.1, h=1.0, size=20).move_to(RIGHT * 4.3 + UP * y)
    arrs = [_arr(k, a.get_right(), js.get_left(), k.MUTED, 3), _arr(k, js.get_right(), val.get_left(), k.MUTED, 3),
            _arr(k, val.get_right(), nxt.get_left(), k.GREEN, 3)]
    sc.run(FadeIn(a), GrowArrow(arrs[0]), FadeIn(js), run_time=0.5)
    sc.run(GrowArrow(arrs[1]), FadeIn(val), GrowArrow(arrs[2]), FadeIn(nxt), run_time=0.5)
    sc.wait_until(sc.at(2))
    y2 = -0.65
    a2 = _box(k, t("Bước trích", "Extract"), "Claude", k.MUTED, w=2.3, h=1.0, size=20, sub_size=16).move_to(RIGHT * -5.45 + UP * y2)
    prose = bubble(k, t("“Hợp đồng này có vẻ cho hủy trong khoảng một tuần…”", "“This contract seems to allow cancelling within about a week…”"),
                   k.PINK, 24, 18).move_to(RIGHT * -1.2 + UP * y2)
    n2 = _box(k, t("Bước sau ?", "Next step ?"), None, k.PINK, w=2.3, h=1.0, size=20).move_to(RIGHT * 4.3 + UP * y2)
    guess = k.label(t("phải đoán", "has to guess"), 20, k.PINK, bold=True).next_to(n2, DOWN, buff=0.12)
    sc.run(FadeIn(a2), GrowArrow(_arr(k, a2.get_right(), prose.get_left(), k.MUTED, 3)), FadeIn(prose), run_time=0.5)
    sc.run(GrowArrow(_arr(k, prose.get_right(), n2.get_left(), k.PINK, 3)), FadeIn(n2), FadeIn(guess), run_time=0.5)
    sc.wait_until(sc.at(3))
    q = card(k, t("clause_quote → người rà đối chiếu đúng câu đó trong vài giây",
                  "clause_quote → a reviewer checks that exact sentence in seconds"), k.GREEN, 22, 60, pad=0.35)
    q.move_to(DOWN * 2.7)
    sc.run(FadeIn(q, shift=UP * 0.1), run_time=0.4)


# ── Đồ thị phụ thuộc và đường găng ───────────────────────────
def dag(sc, s, k, lang="vi"):
    t = _tr(lang)
    heading(sc, k, t("Đồ thị phụ thuộc", "The dependency graph"))
    y0 = 0.15
    pdf = _box(k, t("40 PDF", "40 PDFs"), "OTA", k.MUTED, w=1.3, h=1.0, size=18, sub_size=15).move_to(RIGHT * -6.0 + UP * y0)
    ext = VGroup(*[_box(k, x, None, k.ACCENT, w=1.7, h=0.5, size=16).move_to(RIGHT * -3.9 + UP * yy)
                   for x, yy in zip([t("trích #1", "extract #1"), t("trích #2", "extract #2"), "…", t("trích #40", "extract #40")],
                                    [1.2, 0.5, -0.2, -0.9])])
    sc.run(FadeIn(pdf), *[FadeIn(e, shift=RIGHT * 0.1) for e in ext], run_time=0.6)
    sc.wait_until(sc.at(1))
    rule = k.label(t("không có mũi tên nối nhau → chạy cùng lúc", "no arrow between them → run at the same time"), 22,
                   k.GOLD, bold=True).move_to(UP * 2.55)
    sc.run(FadeIn(rule), run_time=0.3)
    sc.wait_until(sc.at(2))
    fan = VGroup(*[_arr(k, pdf.get_right(), e.get_left(), k.MUTED, 2) for e in ext])
    par = k.label(t("song song", "in parallel"), 20, k.ACCENT, bold=True).move_to(RIGHT * -3.9 + DOWN * 1.5)
    sc.run(*[GrowArrow(a) for a in fan], *[Indicate(e, color=k.ACCENT) for e in ext], FadeIn(par), run_time=0.7)
    sc.wait_until(sc.at(3))
    bat = k.label(t("+ batch (tập 2): rẻ hơn", "+ batch (episode 2): cheaper"), 18, k.MUTED).move_to(RIGHT * -3.9 + DOWN * 1.92)
    sc.run(FadeIn(bat), run_time=0.3)
    sc.wait_until(sc.at(4))
    norm = _box(k, t("Chuẩn hóa", "Normalize"), "code", k.GOLD, w=2.1, h=1.2, size=20, sub_size=16).move_to(RIGHT * -1.3 + UP * y0)
    join = VGroup(*[_arr(k, e.get_right(), norm.get_left(), k.MUTED, 2) for e in ext])
    sc.run(*[GrowArrow(a) for a in join], FadeIn(norm), run_time=0.6)
    sc.wait_until(sc.at(5))
    nnote = k.label(t("ngày · tiền tệ · loại JSON sai schema", "dates · currencies · reject bad JSON"), 16, k.GOLD,
                    width_chars=16, max_width=2.4).next_to(norm, DOWN, buff=0.15)
    sc.run(FadeIn(nnote), run_time=0.3)
    sc.wait_until(sc.at(6))
    comp = _box(k, t("So sánh", "Compare"), "Claude", k.ACCENT, w=2.1, h=1.2, size=20, sub_size=16).move_to(RIGHT * 1.3 + UP * y0)
    sc.run(GrowArrow(_arr(k, norm.get_right(), comp.get_left(), k.MUTED, 3)), FadeIn(comp), run_time=0.5)
    sc.wait_until(sc.at(7))
    pol = _box(k, t("chính sách", "policy text"), t("(truy xuất)", "(retrieved)"), k.PURPLE, w=2.2, h=0.85, size=18,
               sub_size=15).move_to(RIGHT * 1.3 + UP * 1.75)
    cnote = k.label(t("dựa trên văn bản, không dựa trí nhớ", "grounded in text, not memory"), 16, k.PURPLE,
                    width_chars=16, max_width=2.4).next_to(comp, DOWN, buff=0.15)
    sc.run(FadeIn(pol), GrowArrow(_arr(k, pol.get_bottom(), comp.get_top(), k.PURPLE, 3)), FadeIn(cnote), run_time=0.5)
    sc.wait_until(sc.at(8))
    score = _box(k, t("Chấm điểm", "Score"), t("quy tắc", "rules"), k.GOLD, w=1.9, h=1.2, size=20, sub_size=16)
    score.move_to(RIGHT * 3.75 + UP * y0)
    rev = _box(k, t("Rà soát", "Review"), t("bị gắn cờ", "flagged"), k.PINK, w=1.7, h=1.2, size=20, sub_size=16)
    rev.move_to(RIGHT * 5.95 + UP * y0)
    a3, a4 = _arr(k, comp.get_right(), score.get_left(), k.MUTED, 3), _arr(k, score.get_right(), rev.get_left(), k.MUTED, 3)
    rnote = k.label(t("không phải cả 40", "not all 40"), 16, k.PINK, max_width=2.0).next_to(rev, DOWN, buff=0.15)
    sc.run(GrowArrow(a3), FadeIn(score), run_time=0.4)
    sc.run(GrowArrow(a4), FadeIn(rev), FadeIn(rnote), run_time=0.4)
    # đường găng
    sc.wait_until(sc.at(9))
    sc.run(FadeOut(rule), FadeOut(par), FadeOut(bat), FadeOut(nnote), FadeOut(cnote), FadeOut(rnote), run_time=0.4)
    total = k.label(t("tổng thời gian = ?", "total time = ?"), 24, k.GOLD, bold=True).move_to(UP * 2.55)
    sc.run(FadeIn(total), run_time=0.3)
    sc.wait_until(sc.at(10))
    path = [ext[3], norm, comp, score, rev]
    crit = k.label(t("ĐƯỜNG GĂNG = lần trích chậm nhất + 4 bước", "CRITICAL PATH = slowest extract + 4 steps"), 24,
                   k.ORANGE, bold=True).move_to(DOWN * 2.3)
    sc.run(*[m[0].animate.set_stroke(k.ORANGE, width=7) for m in path], FadeIn(crit), FadeOut(total), run_time=0.7)
    sc.wait_until(sc.at(11))
    say = _captioner(sc, k)
    say(t("giảm độ trễ = tối ưu đường găng", "cutting latency = optimizing the critical path"), k.ORANGE)
    sc.wait_until(sc.at(12))
    sc.run(ext[0].animate.set_opacity(0.4), run_time=0.3)
    off = k.label(t("ngoài đường găng → 0 giây", "off the path → 0 s saved"), 18, k.PINK, bold=True)
    off.next_to(ext[0], UP, buff=0.12)
    sc.run(FadeIn(off), run_time=0.3)
    say(t("tăng tốc bước ngoài đường găng: không tiết kiệm được gì", "speeding up a step off the path saves nothing"), k.PINK)


# ── Chia nhỏ đến mức nào ─────────────────────────────────────
def granularity(sc, s, k, lang="vi"):
    t = _tr(lang)
    heading(sc, k, t("Nên chia nhỏ đến mức nào?", "How fine should you cut?"))
    x0, x1, y0, y1 = -5.6, 1.4, -2.3, 1.8

    def pt(n, v):  # n = số bước 1..10, v = 0..1
        return RIGHT * (x0 + (n - 1) / 9 * (x1 - x0)) + UP * (y0 + v * (y1 - y0))

    def curve(fn, color):
        m = VMobject(color=color, stroke_width=6)
        m.set_points_smoothly([pt(n, fn(n)) for n in range(1, 11)])
        return m

    ax = VGroup(Line(pt(1, 0) + LEFT * 0.2, pt(10, 0) + RIGHT * 0.3, color=k.MUTED, stroke_width=3),
                Line(pt(1, 0) + DOWN * 0.1, pt(1, 1.05), color=k.MUTED, stroke_width=3))
    xl = k.label(t("số bước →", "number of steps →"), 20, k.MUTED).next_to(ax[0], DOWN, buff=0.15).align_to(ax[0], RIGHT)
    sc.run(Create(ax), FadeIn(xl), run_time=0.5)
    legend_x = 2.3

    def legend(text, color, y):
        return VGroup(Line(LEFT * 0.25, RIGHT * 0.25, color=color, stroke_width=6),
                      k.label(text, 22, color, bold=True, max_width=3.8)).arrange(RIGHT, buff=0.2).move_to(
            RIGHT * legend_x + UP * y, aligned_edge=LEFT)

    sc.wait_until(sc.at(1))
    debug = curve(lambda n: 0.15 + 0.75 * (1 - 0.72 ** (n - 1)), k.GREEN)
    sc.run(Create(debug), FadeIn(legend(t("dễ làm · dễ debug", "easier · easier to debug"), k.GREEN, 1.5)), run_time=0.8)
    sc.wait_until(sc.at(2))
    lat = curve(lambda n: 0.06 + 0.085 * (n - 1), k.PINK)
    risk = curve(lambda n: 0.03 + 0.06 * (n - 1), k.ORANGE)
    sc.run(Create(lat), FadeIn(legend(t("độ trễ (tuần tự)", "latency (sequential)"), k.PINK, 0.8)), run_time=0.7)
    sc.run(Create(risk), FadeIn(legend(t("rủi ro chuyển giao", "handoff risk"), k.ORANGE, 0.1)), run_time=0.7)
    sc.wait_until(sc.at(3))
    acc = curve(lambda n: 0.35 + 0.5 * (1 - ((n - 5) / 5) ** 2), k.ACCENT)
    sc.run(Create(acc), FadeIn(legend(t("chính xác toàn trình", "end-to-end accuracy"), k.ACCENT, -0.6)), run_time=0.8)
    tip = k.label(t("mô hình minh họa · không phải số liệu đo", "teaching model · not measured data"), 20, k.MUTED)
    tip.move_to(UP * 2.55)
    sc.run(FadeIn(tip), run_time=0.3)
    sc.wait_until(sc.at(4))
    stop = DashedLine(pt(5, 0), pt(5, 1.0), color=k.GOLD, stroke_width=4)
    sc.run(Create(stop), run_time=0.4)
    say = _captioner(sc, k)
    say(t("eval: chia tới khi mỗi bước qua kiểm thử · dừng khi hết cải thiện",
          "evals: split until each step passes · stop when it stops helping"), k.GOLD)


def traps(sc, s, k, lang="vi"):
    t = _tr(lang)
    heading(sc, k, t("Hai cái bẫy ngược nhau", "Two opposite traps"))

    def panel(x, title):
        box = RoundedRectangle(corner_radius=0.2, width=6.3, height=4.4, color=k.PINK, stroke_width=3).set_fill(k.PINK, 0.05)
        box.move_to(RIGHT * x + DOWN * 0.15)
        ttl = k.label(title, 22, k.PINK, bold=True, max_width=6.0).move_to(box.get_top() + DOWN * 0.4)
        return box, ttl

    sc.wait_until(sc.at(1))
    b1, t1 = panel(-3.45, t("BẪY 1 · một lần gọi làm 5 việc", "TRAP 1 · one call, five jobs"))
    blob = RoundedRectangle(corner_radius=0.2, width=4.6, height=2.0, color=k.PINK, stroke_width=3).set_fill(k.PINK, 0.12)
    blob.move_to(RIGHT * -3.45 + UP * 0.1)
    jobs = VGroup(*[k.label(x, 18, k.INK, bold=True) for x in
                    [t("trích", "extract"), t("chuẩn hóa", "normalize"), t("so sánh", "compare"), t("chấm", "score"),
                     t("viết", "write")]]).arrange_in_grid(rows=2, cols=3, buff=(0.35, 0.3)).move_to(blob)
    no_test = k.label(t("→ không kiểm thử được", "→ untestable"), 22, k.PINK, bold=True).next_to(blob, DOWN, buff=0.3)
    sc.run(Create(b1), FadeIn(t1), FadeIn(blob), FadeIn(jobs), run_time=0.6)
    sc.run(FadeIn(no_test), run_time=0.3)
    sc.wait_until(sc.at(2))
    b2, t2 = panel(3.45, t("BẪY 2 · xẻ một phán đoán", "TRAP 2 · splitting one judgement"))
    desc = k.label(t("không lần gọi nào đủ ngữ cảnh để quyết định", "no call has enough context to decide"), 18, k.INK,
                   max_width=5.8).next_to(t2, DOWN, buff=0.2)
    sc.run(Create(b2), FadeIn(t2), FadeIn(desc), run_time=0.5)
    sc.wait_until(sc.at(3))
    r1 = _box(k, t("đọc điều khoản", "reads clause"), None, k.ACCENT, w=2.5, h=0.7, size=18).move_to(RIGHT * 1.85 + UP * 0.2)
    r2 = _box(k, t("đọc chính sách", "reads policy"), None, k.ACCENT, w=2.5, h=0.7, size=18).move_to(RIGHT * 5.05 + UP * 0.2)
    judge = _box(k, t("phán xử ?", "rules ?"), None, k.PINK, w=2.6, h=0.75, size=20).move_to(RIGHT * 3.45 + DOWN * 1.35)
    gap1 = DashedLine(r1.get_bottom(), judge.get_top() + LEFT * 0.4, color=k.MUTED, stroke_width=3)
    gap2 = DashedLine(r2.get_bottom(), judge.get_top() + RIGHT * 0.4, color=k.MUTED, stroke_width=3)
    blind = k.label(t("không thấy cả hai văn bản", "sees neither text"), 18, k.PINK).next_to(judge, DOWN, buff=0.12)
    sc.run(FadeIn(r1), FadeIn(r2), run_time=0.4)
    sc.run(Create(gap1), Create(gap2), FadeIn(judge), FadeIn(blind), run_time=0.5)
    sc.wait_until(sc.at(4))
    rule = card(k, t("cắt GIỮA các việc · đừng cắt NGANG một việc", "cut BETWEEN jobs · never THROUGH one"), k.GREEN, 26, 50, pad=0.4)
    rule.move_to(DOWN * 3.15)
    sc.run(FadeIn(rule, shift=UP * 0.1), run_time=0.4)


def drill(sc, s, k, lang="vi"):
    t = _tr(lang)
    heading(sc, k, t("Luyện nhanh: dùng đường cắt nào?", "Quick drill: which cutting line?"), 34)
    xs = [-4.45, 0.0, 4.45]
    cols = [(t("THEO GIAI ĐOẠN", "BY STAGE"), k.GOLD), (t("THEO PHẦN", "BY SECTION"), k.GREEN),
            (t("THEO NĂNG LỰC", "BY CAPABILITY"), k.PURPLE)]
    heads = VGroup(*[card(k, h, c, 22, 20, pad=0.3, min_w=3.9).move_to(RIGHT * x + UP * 2.3) for (h, c), x in zip(cols, xs)])
    sc.run(*[FadeIn(h, shift=DOWN * 0.1) for h in heads], run_time=0.5)
    items = [(1, 0, 1.05, t("Thu thập dữ kiện → dàn ý → viết thông cáo báo chí", "Gather facts → outline → draft a press release")),
             (2, 0, -0.55, t("Soạn trả lời → kiểm tra → dịch", "Draft a reply → check it → translate it")),
             (3, 1, 1.05, t("Gắn nhãn cảm xúc 2.000 review", "Tag sentiment in 2,000 reviews")),
             (4, 1, -0.55, t("Tóm tắt phản hồi tháng cho từng KS trong 14 KS", "Monthly feedback summary for each of 14 hotels")),
             (5, 2, 1.05, t("Hợp đồng: thuật ngữ pháp lý + tính thuế", "Contract question: legal terms + tax maths")),
             (6, 2, -0.55, t("Khiếu nại: ảnh hư hỏng + đoạn văn dài", "Complaint: damage photo + long text"))]
    for at, col, y, text in items:
        sc.wait_until(sc.at(at))
        c = card(k, text, cols[col][1], 20, 22, bold=False, pad=0.35, min_w=3.9).move_to(RIGHT * xs[col] + UP * y)
        sc.run(FadeIn(c, shift=DOWN * 0.1), run_time=0.4)
    sc.wait_until(sc.at(6))
    say = _captioner(sc, k, y=-2.75, size=22)
    say(t("phụ thuộc → giai đoạn · độc lập → phần · khác kỹ năng → năng lực",
          "dependent → stage · independent → section · different skills → capability"), k.INK)


def recap(sc, s, k, lang="vi"):
    t = _tr(lang)
    heading(sc, k, t("Tóm lại", "Summary"))
    items = [t("Chia nhỏ để kiểm thử, chạy lại, chạy song song, giao đúng model hoặc code",
               "Decompose to test, re-run, parallelize, and pick the right model or code"),
             t("Ba đường cắt: giai đoạn · phần dữ liệu · năng lực", "Three cutting lines: stage · section · capability"),
             t("Mỗi bước: hợp đồng 4 dòng + đầu ra có cấu trúc", "Every step: a 4-line contract + structured output"),
             t("Tối ưu đường găng · chia tới mức eval còn thấy tốt lên", "Optimize the critical path · split while evals improve")]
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
        t("Một prompt vừa trích điều khoản, vừa đánh giá tuân thủ, vừa viết tóm tắt. Độ chính xác 71%, nhóm không biết phần nào sai. Kiến trúc sư nên làm gì trước?",
          "One prompt extracts contract terms, judges compliance and writes a summary. Accuracy is 71%, and nobody can tell which part fails. What should the architect do first?"),
        [t("Đổi sang model lớn hơn, chạy lại cùng prompt", "Switch to a larger model, run the same prompt"),
         t("Thêm ví dụ tóm tắt tốt vào prompt hiện có", "Add examples of good summaries to the prompt"),
         t("Tách thành các bước có đầu ra có cấu trúc, kiểm thử từng bước", "Split into steps with structured outputs, test each one"),
         t("Yêu cầu Claude giải thích lập luận ở cuối mỗi câu trả lời", "Ask Claude to explain its reasoning after every answer")],
        t("MỘT ĐÁP ÁN", "SINGLE ANSWER"))
    sc.run(FadeIn(qn), run_time=0.3)
    sc.wait_until(sc.at(1))
    sc.run(FadeIn(q), run_time=0.5)
    for i, o in enumerate(opts):
        sc.wait_until(sc.at(4 + i))
        sc.run(FadeIn(o, shift=UP * 0.1), run_time=0.3)
    sc.wait_until(sc.at(8))
    _mark(sc, k, opts, [2])
    _notes(sc, k, opts, [([], t("bước tách riêng + kiểm thử riêng → thấy chính xác chỗ mất điểm",
                                "separate steps + separate tests → see exactly where accuracy is lost"), k.GREEN),
                         ([0, 1, 3], t("A, B: đổi mù quáng · D: vẫn trộn 3 việc trong 1 điểm số",
                                       "A, B: blind changes · D: still 3 jobs in one score"), k.PINK)], 9)


def q2(sc, s, k, lang="vi"):
    t = _tr(lang)
    qn, q, opts = _question(sc, k, 2,
        t("Pipeline 5 bước: nhóm tăng tốc bước chuẩn hóa từ 3 s xuống 0,5 s, nhưng tổng thời gian không đổi. Vì sao?",
          "A 5-step pipeline: the team speeds normalization up from 3 s to 0.5 s, but end-to-end time doesn't change. Why?"),
        [t("Lẽ ra phải đưa bước chuẩn hóa vào lần gọi Claude", "Normalization should have moved into the Claude call"),
         t("Bước đó chạy song song với bước chậm hơn, ngoài đường găng", "It runs in parallel with a slower step, off the critical path"),
         t("Pipeline quá ít bước nên thay đổi khó thấy", "Too few steps for any change to show"),
         t("Độ trễ luôn do thời gian mạng quyết định", "Latency is always dominated by the network")],
        t("MỘT ĐÁP ÁN", "SINGLE ANSWER"))
    sc.run(FadeIn(qn), run_time=0.3)
    sc.wait_until(sc.at(1))
    sc.run(FadeIn(q), run_time=0.5)
    for i, o in enumerate(opts):
        sc.wait_until(sc.at(3 + i))
        sc.run(FadeIn(o, shift=UP * 0.1), run_time=0.3)
    sc.wait_until(sc.at(7))
    _mark(sc, k, opts, [1])
    _notes(sc, k, opts, [([], t("tổng thời gian đi theo chuỗi phụ thuộc dài nhất", "total time follows the longest dependency chain"),
                          k.GREEN),
                         ([0, 2, 3], t("A: đưa việc cố định vào model · C, D: khẳng định tuyệt đối",
                                       "A: deterministic work into the model · C, D: absolute claims"), k.PINK)], 8)


def q3(sc, s, k, lang="vi"):
    t = _tr(lang)
    qn, q, opts = _question(sc, k, 3,
        t("Hai điều nào làm cho một bước trong pipeline Claude được định nghĩa tốt?",
          "Which two things make a step in a Claude pipeline well defined?"),
        [t("Schema đầu ra có cấu trúc mà bước sau kiểm tra hợp lệ", "A structured output schema the next step validates"),
         t("Truy cập toàn bộ lịch sử hội thoại của mọi bước trước", "Access to the full history of every earlier step"),
         t("Dùng cùng model với mọi bước khác cho thống nhất", "The same model as every other step, for consistency"),
         t("Bộ kiểm thử và ngưỡng đạt riêng, tách biệt các bước khác", "Its own test set and pass threshold"),
         t("Chỉ dẫn bao quát càng nhiều việc khác càng tốt", "Instructions covering as many other jobs as possible")],
        t("CHỌN HAI", "PICK TWO"), size=20)
    sc.run(FadeIn(qn), run_time=0.3)
    sc.wait_until(sc.at(1))
    sc.run(FadeIn(q), run_time=0.5)
    for i, o in enumerate(opts):
        sc.wait_until(sc.at(2 + i))
        sc.run(FadeIn(o, shift=UP * 0.1), run_time=0.3)
    sc.wait_until(sc.at(7))
    _mark(sc, k, opts, [0, 3])
    _notes(sc, k, opts, [([], t("hợp đồng đầu ra rõ + kiểm thử riêng → bước độc lập",
                                "a clear output contract + its own test → an independent step"), k.GREEN),
                         ([1, 2, 4], t("B: ngữ cảnh thừa · C: mất lợi ích chọn model · E: lại thành khối lớn",
                                       "B: irrelevant context · C: loses per-step models · E: a monolith again"), k.PINK)], 8)


def q4(sc, s, k, lang="vi"):
    t = _tr(lang)
    qn = k.label(t("Q4 · TÌNH HUỐNG", "Q4 · SCENARIO"), 22, k.GOLD, bold=True).to_corner(UP + LEFT, buff=0.45)
    sc.run(FadeIn(qn), run_time=0.3)
    sc.wait_until(sc.at(1))
    twelve = VGroup(*[_box(k, "", None, k.ACCENT, w=0.6, h=0.45) for _ in range(12)]).arrange(RIGHT, buff=0.15)
    twelve.move_to(UP * 2.45 + RIGHT * 1.0)
    tl = k.label(t("12 bước rất nhỏ", "12 tiny steps"), 20, k.ACCENT, bold=True).next_to(twelve, DOWN, buff=0.12)
    sc.run(*[FadeIn(x, shift=DOWN * 0.1) for x in twelve], FadeIn(tl), run_time=0.6)
    sc.wait_until(sc.at(2))
    y = 0.55
    r1 = _box(k, t("đọc số ngày", "reads notice days"), None, k.ACCENT, w=2.9, h=0.7, size=18).move_to(RIGHT * -4.3 + UP * 1.05)
    r2 = _box(k, t("đọc mức phí", "reads the fee"), None, k.ACCENT, w=2.9, h=0.7, size=18).move_to(RIGHT * -4.3 + UP * 0.05)
    dec = _box(k, t("quyết định vi phạm?", "breaks policy?"), None, k.PINK, w=3.0, h=0.8, size=18).move_to(RIGHT * 1.6 + UP * y)
    n1 = k.label("7", 22, k.GOLD, bold=True)
    n2 = k.label("100%", 22, k.GOLD, bold=True)
    a1 = _arr(k, r1.get_right(), dec.get_left() + UP * 0.15, k.GOLD, 3)
    a2 = _arr(k, r2.get_right(), dec.get_left() + DOWN * 0.15, k.GOLD, 3)
    n1.next_to(a1.get_center(), UP, buff=0.12)
    n2.next_to(a2.get_center(), DOWN, buff=0.12)
    only = k.label(t("chỉ nhận 2 con số", "gets just 2 numbers"), 18, k.PINK).next_to(dec, UP, buff=0.12)
    sc.run(FadeIn(r1), FadeIn(r2), FadeIn(dec), run_time=0.4)
    sc.run(GrowArrow(a1), GrowArrow(a2), FadeIn(n1), FadeIn(n2), FadeIn(only), run_time=0.5)
    sc.wait_until(sc.at(3))
    worse = k.label(t("kết quả tệ hơn ↓", "worse results ↓"), 24, k.PINK, bold=True, max_width=2.8).move_to(RIGHT * 5.35 + UP * y)
    sc.run(FadeIn(worse), run_time=0.3)
    sc.wait_until(sc.at(4))
    sc.run(Indicate(dec, color=k.GOLD), run_time=0.5)
    sc.wait_until(sc.at(5))
    why = k.label(t("bẫy 2: phán đoán bị xẻ → không thấy câu điều khoản gốc",
                    "trap 2: a split judgement → never sees the original clause"), 22, k.PINK, bold=True, max_width=12.6)
    why.move_to(DOWN * 0.7)
    sc.run(FadeIn(why), run_time=0.4)
    sc.wait_until(sc.at(6))
    two = k.label(t("Sửa:", "Fix:"), 26, k.GOLD, bold=True).move_to(LEFT * 6.0 + DOWN * 1.6)
    sc.run(FadeIn(two), run_time=0.3)
    sc.wait_until(sc.at(7))
    f1 = card(k, t("1 bước trích / hợp đồng: đủ các trường + câu trích nguyên văn",
                   "1 extract step per contract: all fields + the exact clause quote"), k.GREEN, 20, 56, pad=0.3)
    f1.move_to(RIGHT * 0.5 + DOWN * 1.6)
    sc.run(FadeIn(f1, shift=UP * 0.1), run_time=0.4)
    sc.wait_until(sc.at(8))
    f2 = card(k, t("bước so sánh thấy câu trích + văn bản chính sách", "compare step sees the quote + the policy text"),
              k.GREEN, 20, 56, pad=0.3).next_to(f1, DOWN, buff=0.2)
    sc.run(FadeIn(f2, shift=UP * 0.1), run_time=0.4)
    sc.wait_until(sc.at(9))
    ev = k.label(t("chỉ chia thêm khi eval cho thấy kết quả cuối tốt lên", "split further only when evals show a better end result"),
                 22, k.GOLD, bold=True, max_width=12.6).next_to(f2, DOWN, buff=0.3)
    sc.run(FadeIn(ev), run_time=0.3)


def closing(sc, s, k, lang="vi"):
    t = _tr(lang)
    nxt = k.label(t("Tập sau: gắn giải pháp với giá trị kinh doanh — 5 trụ cột", "Next: tying solutions to business value — 5 pillars"),
                  36, k.ACCENT, bold=True, max_width=12.8).move_to(UP * 1.8)
    sc.run(FadeIn(nxt, shift=UP * 0.2), run_time=0.5)
    sc.wait_until(sc.at(1))
    cmt = bubble(k, t("Bạn hay cắt bài toán theo đường nào? Để lại bình luận nhé.",
                      "Which cutting line do you use most? Leave a comment."), k.GOLD, 44, 28)
    cmt.move_to(DOWN * 0.1)
    sc.run(FadeIn(cmt, shift=UP * 0.2), run_time=0.5)
    sc.wait_until(sc.at(2))
    note = k.label(t("Thông tin đề thi có thể đổi — kiểm tra hướng dẫn chính thức trước ngày thi",
                     "Exam details can change — check the official guide before test day"), 22, k.MUTED).to_edge(DOWN, buff=0.5)
    sc.run(FadeIn(note), run_time=0.4)


# ── Thumbnail 1280x720 ───────────────────────────────────────
THUMB_TEXT = {
    "vi": ("ÔN THI CCAR-P  ·  TẬP 5", "Chia nhỏ:", "cắt ở đâu?", "3 đường cắt · hợp đồng 4 dòng"),
    "en": ("CCAR-P EXAM PREP  ·  EP 5", "Decompose:", "where to cut?", "3 cutting lines · 4-line contracts"),
}


def thumbnail(sc, k, lang="vi"):
    t = _tr(lang)
    tag_text, line1, line2, sub_text = THUMB_TEXT.get(lang, THUMB_TEXT["vi"])
    tag = k.label(tag_text, 30, k.MUTED, bold=True).to_corner(UP + LEFT, buff=0.6)
    left = VGroup(k.label(line1, 90, k.INK, bold=True), k.label(line2, 90, k.GOLD, bold=True))
    left.arrange(DOWN, aligned_edge=LEFT, buff=0.2).scale_to_fit_width(6.4).to_edge(LEFT, buff=0.75).shift(UP * 0.1)
    sub = k.label(sub_text, 40, k.ACCENT, bold=True).next_to(left, DOWN, aligned_edge=LEFT, buff=0.45)
    if sub.width > 6.4:
        sub.scale_to_fit_width(6.4)
    big = _box(k, t("MỘT PROMPT", "ONE PROMPT"), None, k.PINK, w=3.4, h=1.1, size=32).move_to(RIGHT * 3.9 + UP * 1.6)
    big[0].set_fill(k.PINK, 0.3)
    steps = VGroup(*[_box(k, x, None, c, w=1.5, h=0.9, size=22) for x, c in
                     [(t("trích", "extract"), k.ACCENT), (t("chuẩn", "norm"), k.GOLD), (t("so", "compare"), k.ACCENT),
                      (t("chấm", "score"), k.GOLD)]]).arrange(RIGHT, buff=0.2)
    steps.move_to(RIGHT * 3.9 + DOWN * 0.9)
    for x in steps:
        x[0].set_fill(x[0].get_color(), 0.3)
    cut = _arr(k, big.get_bottom(), steps.get_top(), k.INK, 6)
    sc.add(tag, left, sub, big, steps, cut)
