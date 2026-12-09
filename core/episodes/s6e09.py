"""
Series "Ôn thi CCAR-P", tập 9: Mảng 2 · Zero-shot, few-shot và chain-of-thought — ba kỹ thuật đặt cạnh
nhau, ví dụ hẹp so với ví dụ đa dạng, quy tắc R·D·S·3–5, bốn quy tắc cho thinking, bẫy prefill (lỗi 400
từ Claude 4.6), cây chọn kỹ thuật. Tình huống: Sen Vàng (bản Anh: Golden Lotus).

Kịch bản: s6e09_vi.txt và s6e09_en.txt cùng 107 câu, cùng ranh giới đoạn nên dùng chung BOARD.
Bản Anh: s6e09_en.py gọi lại từng cảnh với lang="en". Dùng lại hàm phụ của s6e01, s6e03 và s6e08.
Q1–Q3 theo bài 2.3 (đáp án B, C, A+D); Q4 tự viết: bậc hoàn tiền khi thinking bị tắt.
"""
from __future__ import annotations

import sys
from pathlib import Path

from manim import (
    DOWN, LEFT, RIGHT, UP, Create, FadeIn, GrowArrow, Indicate, RoundedRectangle, VGroup, Write,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _kit import bubble, card, check, code_card, heading, strike  # noqa: E402
import s6e01 as _e1  # noqa: E402
import s6e03 as _e3  # noqa: E402
import s6e08 as _e8  # noqa: E402

_tr, _box, _question, _mark = _e1._tr, _e1._box, _e1._question, _e1._mark
_arr, _xmark, _captioner, _notes = _e3._arr, _e3._xmark, _e3._captioner, _e3._notes
_mono, _fit = _e8._mono, _e8._fit

BOARD = [(0, "series_open"), (2, "the_question"), (6, "three"), (14, "diverse"), (23, "rds"), (28, "thinking_rules"),
         (36, "prefill"), (41, "choose"), (50, "drill"), (56, "recap"), (62, "q1"), (73, "q2"), (84, "q3"), (95, "q4"),
         (104, "closing")]


def _pill(k, text, color, w, h=0.46, size=17, fill=0.12):
    r = RoundedRectangle(corner_radius=0.1, width=w, height=h, color=color, stroke_width=2).set_fill(color, fill)
    lab = k.label(text, size, k.INK, bold=True, max_width=w - 0.25).move_to(r)
    return VGroup(r, lab)


# ── Mở đầu ───────────────────────────────────────────────────
def series_open(sc, s, k, lang="vi"):
    t = _tr(lang)
    code = k.label("CCAR-P", 84, k.GOLD, bold=True).move_to(UP * 2.2)
    ep = k.label(t("Tập 9 · Zero-shot, few-shot và chain-of-thought", "Episode 9 · Zero-shot, few-shot and chain-of-thought"), 34,
                 k.INK, max_width=12.6)
    ep.next_to(code, DOWN, buff=0.35)
    sc.run(Write(code), FadeIn(ep), run_time=0.9)
    sc.wait_until(sc.at(1))
    names = ["<role>", "<instructions>", "{{message}}", t("5 lớp rào chắn", "5 guardrail layers")]
    cols = [k.ACCENT, k.GOLD, k.PURPLE, k.GREEN]
    row = VGroup(*[_pill(k, n, c, 2.9, h=0.7, size=20) for n, c in zip(names, cols)]).arrange(RIGHT, buff=0.3)
    row.move_to(DOWN * 0.7)
    cap = k.label(t("Tập 8: system prompt · template · rào chắn", "Episode 8: system prompts · templates · guardrails"), 24, k.MUTED)
    cap.move_to(DOWN * 2.2)
    sc.run(*[FadeIn(x, shift=UP * 0.1) for x in row], FadeIn(cap), run_time=0.8)


def the_question(sc, s, k, lang="vi"):
    t = _tr(lang)
    heading(sc, k, t("Ba kỹ thuật, ba công dụng", "Three techniques, three jobs"))
    say = _captioner(sc, k)
    sc.wait_until(sc.at(1))
    specs = [("Zero-shot", t("dựa vào chỉ dẫn", "relies on instructions"), k.ACCENT),
             ("Few-shot", t("cho xem mẫu", "shows a pattern"), k.GREEN),
             ("Thinking", t("chỗ để suy luận", "room to reason"), k.PURPLE)]
    boxes = VGroup(*[_box(k, n, sub, c, w=3.6, h=1.5, size=30, sub_size=20) for n, sub, c in specs]).arrange(RIGHT, buff=0.6)
    boxes.move_to(UP * 0.8)
    sc.run(*[FadeIn(b, shift=UP * 0.1) for b in boxes], run_time=0.6)
    sc.wait_until(sc.at(2))
    for b in boxes:
        sc.run(Indicate(b, scale_factor=1.06, color=k.GOLD), run_time=0.45)
    sc.wait_until(sc.at(3))
    costs = [t("rẻ nhất", "cheapest"), t("+ token đầu vào", "+ input tokens"), t("+ token đầu ra · độ trễ", "+ output tokens · latency")]
    labs = [k.label(c, 20, k.GOLD, bold=True, max_width=3.5).next_to(b, DOWN, buff=0.3) for c, b in zip(costs, boxes)]
    sc.run(*[FadeIn(x) for x in labs], run_time=0.4)
    say(t("đề thi: chọn đúng kỹ thuật + biết cái giá của nó", "the exam: pick the right technique + know its cost"), k.GOLD)


# ── Ba kỹ thuật cạnh nhau ────────────────────────────────────
def three(sc, s, k, lang="vi"):
    t = _tr(lang)
    heading(sc, k, t("Mỗi kỹ thuật thêm vào điều gì", "What each technique adds"))
    say = _captioner(sc, k)
    xs = [-4.6, 0.0, 4.6]
    w = 3.8

    def column(x, title, color, items):
        head = k.label(title, 26, color, bold=True).move_to(RIGHT * x + UP * 2.3)
        pills = VGroup(*[_pill(k, text, c, w, fill=f) for text, c, f in items]).arrange(DOWN, buff=0.1)
        pills.move_to(RIGHT * x).align_to(UP * 1.85, UP)
        return head, pills

    ins, inp, ans = t("chỉ dẫn", "instructions"), t("đầu vào", "input"), t("câu trả lời", "answer")
    sc.wait_until(sc.at(1))
    h0, p0 = column(xs[0], "ZERO-SHOT", k.ACCENT, [(ins, k.ACCENT, 0.12), (inp, k.MUTED, 0.08), (ans, k.GOLD, 0.2)])
    sc.run(FadeIn(h0), *[FadeIn(p, shift=DOWN * 0.1) for p in p0], run_time=0.6)
    sc.wait_until(sc.at(2))
    f0 = k.label(t("rẻ nhất · việc rõ ràng\nbắt đầu từ đây", "cheapest · clear tasks\nstart here"), 18, k.ACCENT, bold=True)
    f0.move_to(RIGHT * xs[0] + DOWN * 2.3)
    sc.run(FadeIn(f0), run_time=0.4)
    sc.wait_until(sc.at(3))
    h1, p1 = column(xs[1], "FEW-SHOT", k.GREEN, [(ins, k.ACCENT, 0.12), (t("ví dụ 1", "ex 1"), k.GREEN, 0.2),
                                                 (t("ví dụ 2", "ex 2"), k.GREEN, 0.2), (t("ví dụ 3", "ex 3"), k.GREEN, 0.2),
                                                 (inp, k.MUTED, 0.08), (t("trả lời theo mẫu", "answer in the pattern"), k.GOLD, 0.2)])
    sc.run(FadeIn(h1), *[FadeIn(p, shift=DOWN * 0.1) for p in p1], run_time=0.6)
    sc.wait_until(sc.at(4))
    f1 = k.label(t("định dạng · giọng văn · ca khó", "format · tone · edge cases"), 18, k.GREEN, bold=True).move_to(RIGHT * xs[1] + DOWN * 2.3)
    sc.run(FadeIn(f1), run_time=0.4)
    sc.wait_until(sc.at(5))
    h2 = k.label("THINKING", 26, k.PURPLE, bold=True).move_to(RIGHT * xs[2] + UP * 2.3)
    p2 = VGroup(_pill(k, t("chỉ dẫn + đầu vào", "instructions + input"), k.ACCENT, w),
                _pill(k, t("khối suy luận", "reasoning block"), k.PURPLE, w, h=1.3, fill=0.3),
                _pill(k, ans, k.GOLD, w, fill=0.2)).arrange(DOWN, buff=0.1)
    p2.move_to(RIGHT * xs[2]).align_to(UP * 1.85, UP)
    p2[1][1].shift(UP * 0.2)
    sc.run(FadeIn(h2), *[FadeIn(p, shift=DOWN * 0.1) for p in p2], run_time=0.6)
    sc.wait_until(sc.at(6))
    f2 = k.label(t("suy luận nhiều bước", "multi-step reasoning"), 18, k.PURPLE, bold=True).move_to(RIGHT * xs[2] + DOWN * 2.3)
    sc.run(FadeIn(f2), run_time=0.4)
    sc.wait_until(sc.at(7))
    bill = k.label(t("tính tiền như token đầu ra", "billed as output tokens"), 16, k.PINK, bold=True)
    bill.move_to(p2[1][0]).shift(DOWN * 0.3)
    sc.run(FadeIn(bill), Indicate(p2[1], color=k.PINK, scale_factor=1.05), run_time=0.5)
    say(t("thinking: + chi phí · + độ trễ", "thinking: + cost · + latency"), k.PINK)


# ── Ví dụ đa dạng ────────────────────────────────────────────
def diverse(sc, s, k, lang="vi"):
    t = _tr(lang)
    heading(sc, k, t("Ví dụ tốt là ví dụ đa dạng", "Good examples are diverse examples"))
    say = _captioner(sc, k)
    sc.wait_until(sc.at(1))
    say(t("Claude bắt chước MỌI điểm chung của các ví dụ", "Claude copies EVERYTHING the examples share"), k.GOLD)
    lx, rx, w = -3.55, 3.55, 6.6

    def row(x, y, left, right, color):
        r = RoundedRectangle(corner_radius=0.1, width=w, height=0.5, color=color, stroke_width=2).set_fill(color, 0.08)
        r.move_to(RIGHT * x + UP * y)
        a = _mono(k, left, 16, color).move_to(r).align_to(r, LEFT).shift(RIGHT * 0.2)
        b = k.label(right, 16, k.INK, bold=True, max_width=3.0).move_to(r).align_to(r, RIGHT).shift(LEFT * 0.2)
        _fit(a, 3.2)
        return VGroup(r, a, b)

    sc.wait_until(sc.at(2))
    lh = VGroup(_xmark(k, 0.3), k.label(t("bộ ví dụ hẹp", "a narrow set"), 24, k.PINK, bold=True)).arrange(RIGHT, buff=0.2)
    lh.move_to(RIGHT * lx + UP * 2.35)
    sc.run(FadeIn(lh), run_time=0.3)
    narrow = [row(lx, 1.7 - i * 0.6, "EN · refund · angry", t("trả lời: 2 câu", "reply: 2 sentences"), k.PINK) for i in range(3)]
    sc.run(*[FadeIn(n, shift=DOWN * 0.1) for n in narrow], run_time=0.5)
    sc.wait_until(sc.at(3))
    sc.run(*[Indicate(n, color=k.PINK, scale_factor=1.03) for n in narrow], run_time=0.6)
    sc.wait_until(sc.at(4))
    learned = card(k, t("Vô tình học được:\n• trả lời tiếng Anh cả với khách Hàn\n• tin nào cũng là hoàn tiền\n• luôn 2 câu, kể cả mất hộ chiếu",
                        "Learned by accident:\n• English even to Korean guests\n• every message is a refund\n• always 2 sentences, even a lost passport"),
                   k.PINK, 17, 0, bold=False, pad=0.3)
    _fit(learned, w).move_to(RIGHT * lx + DOWN * 1.15)
    sc.run(FadeIn(learned, shift=UP * 0.1), run_time=0.5)
    sc.wait_until(sc.at(5))
    rh = VGroup(check(k, 0.35), k.label(t("bộ ví dụ đa dạng", "a diverse set"), 24, k.GREEN, bold=True)).arrange(RIGHT, buff=0.2)
    rh.move_to(RIGHT * rx + UP * 2.35)
    good = [("KO · refund · upset", t("xin lỗi trước · 3 câu", "apology first · 3 sent.")),
            ("VI · spa · happy", t("ấm áp, đề xuất giờ · 2 câu", "warm, a slot · 2 sent.")),
            ("EN · lost item · calm", t("các bước + liên hệ · 5 câu", "steps + contact · 5 sent.")),
            ("ZH · unclear ask", t("hỏi lại một câu · 1 câu", "one question · 1 sent."))]
    rows = [row(rx, 1.7 - i * 0.6, a, b, k.GREEN) for i, (a, b) in enumerate(good)]
    sc.run(FadeIn(rh), FadeIn(rows[0], shift=DOWN * 0.1), run_time=0.5)
    sc.wait_until(sc.at(6))
    sc.run(FadeIn(rows[1], shift=DOWN * 0.1), run_time=0.4)
    sc.wait_until(sc.at(7))
    sc.run(FadeIn(rows[2], shift=DOWN * 0.1), FadeIn(rows[3], shift=DOWN * 0.1), run_time=0.5)
    sc.wait_until(sc.at(8))
    shared = card(k, t("Chỉ mẫu mong muốn là điểm chung:\nngôn ngữ của khách · giọng hợp tâm trạng\nđộ dài vừa nhu cầu · một bước tiếp theo rõ",
                       "Only the intended pattern is shared:\nguest's language · tone fits the mood\nlength fits the need · one clear next step"),
                  k.GREEN, 17, 0, bold=False, pad=0.3)
    _fit(shared, w).move_to(RIGHT * rx).align_to(learned, UP)
    sc.run(FadeIn(shared, shift=UP * 0.1), run_time=0.5)


def rds(sc, s, k, lang="vi"):
    t = _tr(lang)
    heading(sc, k, t("Ví dụ tốt: R · D · S · 3–5", "Good examples: R · D · S · 3–5"))
    specs = [(1, "R", "Relevant", t("giống đầu vào thật", "like real inputs"), k.ACCENT),
             (2, "D", "Diverse", t("thay đổi mọi thứ\nkhông muốn bị chép", "vary everything\nyou don't want copied"), k.GREEN),
             (3, "S", "Structured", t("mỗi ví dụ một thẻ\n<example>", "one <example>\ntag each"), k.PURPLE),
             (4, "3–5", t("ví dụ", "examples"), t("thường tốt nhất", "usually best"), k.GOLD)]
    xs = [-4.95, -1.65, 1.65, 4.95]
    for (at, big, word, sub, color), x in zip(specs, xs):
        sc.wait_until(sc.at(at))
        r = RoundedRectangle(corner_radius=0.18, width=3.0, height=2.6, color=color, stroke_width=3).set_fill(color, 0.1)
        r.move_to(RIGHT * x + UP * 0.9)
        g = VGroup(k.label(big, 56, color, bold=True), k.label(word, 22, k.INK, bold=True, max_width=2.7),
                   k.label(sub, 17, k.MUTED, max_width=2.7)).arrange(DOWN, buff=0.14).move_to(r)
        sc.run(FadeIn(r, shift=UP * 0.1), FadeIn(g, shift=UP * 0.1), run_time=0.45)
        if at == 3:
            ex = code_card(k, ["<examples>", "  <example>…</example>", "  <example>…</example>", "</examples>"], k.PURPLE, 18)
            ex.move_to(DOWN * 1.85)
            sc.run(FadeIn(ex, shift=UP * 0.1), run_time=0.4)


# ── Thinking ─────────────────────────────────────────────────
def thinking_rules(sc, s, k, lang="vi"):
    t = _tr(lang)
    heading(sc, k, t("Thinking: cho model chỗ để suy luận", "Thinking: room for the model to reason"), 36)
    say = _captioner(sc, k)
    sc.wait_until(sc.at(1))
    lab = k.label(t("thích ứng · Claude tự quyết nghĩ bao nhiêu · bạn chỉnh effort (bài 2.1):",
                    "adaptive · Claude decides how much · you tune effort (lesson 2.1):"), 18, k.MUTED, bold=True, max_width=7.6)
    lv = VGroup(*[_pill(k, n, k.PURPLE, 1.0, h=0.4, size=15, fill=0.05 + 0.08 * i)
                  for i, n in enumerate(["low", "medium", "high", "xhigh", "max"])]).arrange(RIGHT, buff=0.08)
    top = VGroup(lab, lv).arrange(RIGHT, buff=0.3).move_to(UP * 2.35)
    _fit(top, 12.9)
    sc.run(FadeIn(top), run_time=0.5)
    sc.wait_until(sc.at(2))
    say(t("cách viết prompt vẫn quan trọng · bốn quy tắc", "how you write the prompt still matters · four rules"), k.GOLD)
    rules = [(3, t("1 · Chỉ dẫn chung", "1 · General guidance"),
              t("“hãy suy nghĩ kỹ” > danh sách 10 bước viết tay", "“think thoroughly” > a hand-written 10-step list"), k.ACCENT),
             (4, t("2 · Yêu cầu tự kiểm", "2 · Ask for a self-check"),
              t("“Trước khi hoàn tất, đối chiếu bậc hoàn tiền với bảng chính sách”",
                "“Before you finish, verify the refund tier against the policy table”"), k.GREEN),
             (6, t("3 · Việc đơn giản", "3 · Simple tasks"),
              t("hạ effort · thinking tốn token đầu ra + ngữ cảnh", "lower effort · thinking costs output tokens + context"), k.GOLD),
             (7, t("4 · Thinking tắt?", "4 · Thinking off?"),
              t("suy luận trước · câu trả lời cuối trong <answer>", "reason first · final answer in <answer>"), k.PURPLE)]
    for i, (at, name, ex, color) in enumerate(rules):
        sc.wait_until(sc.at(at))
        y = 1.35 - i * 1.0
        a = _fit(card(k, name, color, 19, 30, pad=0.26, min_w=3.9), 4.0).move_to(RIGHT * -4.75 + UP * y)
        b = _fit(card(k, ex, color, 17, 70, bold=False, pad=0.26, min_w=8.6), 8.7).move_to(RIGHT * 2.3 + UP * y)
        sc.run(FadeIn(a, shift=RIGHT * 0.1), FadeIn(b, shift=LEFT * 0.1), run_time=0.4)
        if at == 4:
            sc.wait_until(sc.at(5))
            say(t("vài model có thể kiểm quá mức → thử trên eval", "some models over-check → test it on evals"), k.GREEN)
        if at == 6:
            say(t("ví dụ: bước định tuyến tin nhắn", "e.g. a message-routing step"), k.GOLD)
        if at == 7:
            say(t("code chỉ lấy phần trong <answer>", "code extracts only the <answer> part"), k.PURPLE)


def prefill(sc, s, k, lang="vi"):
    t = _tr(lang)
    heading(sc, k, t("Bẫy trong đề: prefill", "Exam trap: prefill"))
    say = _captioner(sc, k)
    say(t("prefill = điền sẵn lượt assistant", "prefill = pre-filling the assistant turn"), k.INK)
    sc.wait_until(sc.at(1))
    old = code_card(k, [t("HƯỚNG DẪN CŨ", "OLD GUIDE"), t("user: “Trả về JSON…”", "user: “Return JSON…”"), "assistant: {"], k.PINK, 22)
    _fit(old, 5.8).move_to(LEFT * 3.5 + UP * 0.9)
    sc.run(FadeIn(old, shift=RIGHT * 0.1), run_time=0.5)
    sc.wait_until(sc.at(2))
    err = card(k, t("Claude 4.6+ → lỗi 400", "Claude 4.6+ → 400 error"), k.PINK, 24, 30, pad=0.3)
    err.next_to(old, DOWN, buff=0.4)
    sc.run(Create(strike(k, old[1][2])), FadeIn(err, shift=UP * 0.1), run_time=0.5)
    sc.wait_until(sc.at(3))
    new = code_card(k, ["structured outputs", "schema: {", '  "tier": "A" | "B" | "C",', '  "reason": string', "}"], k.GREEN, 20)
    _fit(new, 5.8).move_to(RIGHT * 3.5 + UP * 0.6)
    tick = check(k, 0.45).next_to(new, UP, buff=0.2)
    sc.run(FadeIn(new, shift=LEFT * 0.1), Create(tick), run_time=0.5)
    sc.wait_until(sc.at(4))
    say(t("đáp án dùng prefill để ép định dạng → loại trước", "an option that prefills to force a format → rule it out"), k.GOLD)


# ── Chọn kỹ thuật ────────────────────────────────────────────
def choose(sc, s, k, lang="vi"):
    t = _tr(lang)
    heading(sc, k, t("Chọn kỹ thuật", "Choosing a technique"))
    yes, no = t("có", "yes"), t("không", "no")

    def yn(text, a, b):
        m = k.label(text, 16, k.MUTED, bold=True)
        m.move_to((a + b) / 2).shift((LEFT if b[0] < a[0] else RIGHT) * (0.25 + m.width / 2 + 0.15) + UP * 0.12)
        return m

    sc.wait_until(sc.at(1))
    q1 = _box(k, t("Suy luận nhiều bước?", "Multi-step reasoning?"), None, k.GOLD, w=3.6, h=0.8, size=20).move_to(LEFT * 2.0 + UP * 2.2)
    sc.run(FadeIn(q1, shift=DOWN * 0.1), run_time=0.4)
    sc.wait_until(sc.at(2))
    q2 = _box(k, t("Có thinking?", "Thinking available?"), None, k.GOLD, w=2.7, h=0.75, size=18).move_to(LEFT * 4.7 + UP * 0.75)
    leaf_t = _pill(k, "Thinking", k.PURPLE, 2.0, h=0.7, size=20, fill=0.25).move_to(LEFT * 5.85 + DOWN * 0.9)
    leaf_c = _pill(k, t("CoT thủ công", "Manual CoT"), k.PURPLE, 2.2, h=0.7, size=18, fill=0.12).move_to(LEFT * 3.5 + DOWN * 0.9)
    a1 = _arr(k, q1.get_bottom() + LEFT * 1.0, q2.get_top(), k.MUTED, 3)
    a2 = _arr(k, q2.get_bottom() + LEFT * 0.5, leaf_t.get_top(), k.MUTED, 3)
    a3 = _arr(k, q2.get_bottom() + RIGHT * 0.5, leaf_c.get_top(), k.MUTED, 3)
    sc.run(GrowArrow(a1), FadeIn(yn(yes, q1.get_bottom(), q2.get_top())), FadeIn(q2), run_time=0.4)
    sc.run(GrowArrow(a2), GrowArrow(a3), FadeIn(leaf_t), FadeIn(leaf_c),
           FadeIn(yn(yes, q2.get_bottom(), leaf_t.get_top())), FadeIn(yn(no, q2.get_bottom(), leaf_c.get_top())), run_time=0.5)
    sc.wait_until(sc.at(3))
    q3 = _box(k, t("Dễ cho xem hơn mô tả?", "Easier to show?"), None, k.GOLD, w=2.9, h=0.75, size=18).move_to(RIGHT * 1.0 + UP * 0.75)
    a4 = _arr(k, q1.get_bottom() + RIGHT * 1.0, q3.get_top(), k.MUTED, 3)
    sc.run(GrowArrow(a4), FadeIn(yn(no, q1.get_bottom(), q3.get_top())), FadeIn(q3), run_time=0.4)
    sc.wait_until(sc.at(4))
    leaf_f = _pill(k, "Few-shot", k.GREEN, 2.0, h=0.7, size=20, fill=0.25).move_to(RIGHT * 0.0 + DOWN * 0.9)
    leaf_z = _pill(k, "Zero-shot", k.ACCENT, 2.0, h=0.7, size=20, fill=0.25).move_to(RIGHT * 2.3 + DOWN * 0.9)
    a5 = _arr(k, q3.get_bottom() + LEFT * 0.5, leaf_f.get_top(), k.MUTED, 3)
    a6 = _arr(k, q3.get_bottom() + RIGHT * 0.5, leaf_z.get_top(), k.MUTED, 3)
    sc.run(GrowArrow(a5), GrowArrow(a6), FadeIn(leaf_f), FadeIn(leaf_z),
           FadeIn(yn(yes, q3.get_bottom(), leaf_f.get_top())), FadeIn(yn(no, q3.get_bottom(), leaf_z.get_top())), run_time=0.5)
    tasks = [(5, t("Dịch thông báo cố định sang tiếng Hàn", "Translate a fixed notice into Korean"), leaf_z, k.ACCENT),
             (6, t("Trả lời bằng giọng văn thương hiệu", "Reply in the brand's signature voice"), leaf_f, k.GREEN),
             (7, t("Bậc hoàn tiền từ 3 chính sách chồng chéo", "Refund tier from 3 overlapping policies"), leaf_t, k.PURPLE)]
    for i, (at, text, leaf, color) in enumerate(tasks):
        sc.wait_until(sc.at(at))
        c = _fit(card(k, text, color, 16, 22, bold=False, pad=0.24, min_w=3.2), 3.3).move_to(RIGHT * 5.4 + UP * (1.9 - i * 1.3))
        sc.run(FadeIn(c, shift=LEFT * 0.1), run_time=0.35)
        sc.run(Indicate(leaf, color=color, scale_factor=1.15), run_time=0.6)
    sc.wait_until(sc.at(8))
    combo = card(k, t("Kết hợp được: few-shot + thinking — cho xem bài toán, phương pháp, đáp án → Claude dùng phương pháp đó khi suy luận",
                      "They combine: few-shot + thinking — show a problem, the method, the answer → Claude reasons with that method"),
                 k.GOLD, 18, 80, pad=0.3)
    _fit(combo, 12.8).move_to(DOWN * 2.45)
    sc.run(FadeIn(combo, shift=UP * 0.1), run_time=0.5)


def drill(sc, s, k, lang="vi"):
    t = _tr(lang)
    heading(sc, k, t("Luyện nhanh: việc này dùng kỹ thuật nào?", "Quick drill: which technique fits?"), 34)
    kinds = {"Z": ("Zero-shot", k.ACCENT), "F": ("Few-shot", k.GREEN), "T": ("Thinking", k.PURPLE)}
    items = [("Z", t("Tóm tắt một review trong một câu", "Summarise a review in one sentence")),
             ("F", t("Ghi chú bàn giao theo mẫu cố định của ca đêm", "Handover note in the night shift's fixed format")),
             ("F", t("Gắn nhãn đúng cho review mỉa mai", "Label sarcastic reviews correctly")),
             ("T", t("Lịch trình 3 khách sạn trong ngân sách và thời gian di chuyển", "3-hotel itinerary within budget and travel time")),
             ("T", t("Chính sách nào áp dụng khi hai chính sách mâu thuẫn", "Which policy applies when two conflict"))]
    for i, (kd, text) in enumerate(items):
        sc.wait_until(sc.at(1 + i))
        y = 2.0 - i * 0.95
        q = k.label(text, 21, k.INK, bold=True, max_width=7.6).move_to(UP * y).to_edge(LEFT, buff=0.7)
        name, color = kinds[kd]
        tag = _fit(card(k, name, color, 20, 20, pad=0.26, min_w=3.2), 3.4).move_to(RIGHT * 5.0 + UP * y)
        a = _arr(k, RIGHT * 1.6 + UP * y, tag.get_left(), color, 3)
        sc.run(FadeIn(q, shift=RIGHT * 0.1), run_time=0.3)
        sc.run(GrowArrow(a), FadeIn(tag), run_time=0.35)


def recap(sc, s, k, lang="vi"):
    t = _tr(lang)
    heading(sc, k, t("Tóm lại", "Summary"))
    items = [t("Bắt đầu zero-shot · few-shot khi dễ cho xem · thinking cho việc nhiều bước",
               "Start zero-shot · few-shot when easier to show · thinking for multi-step"),
             t("Ví dụ: sát thực tế · đa dạng · trong thẻ · 3–5 cái", "Examples: relevant · diverse · in tags · 3–5 of them"),
             t("Thinking: chỉ dẫn chung · tự kiểm · hạ effort · CoT thủ công khi tắt",
               "Thinking: general guidance · self-check · lower effort · manual CoT when off"),
             t("Không prefill để ép JSON → structured outputs", "No prefill to force JSON → structured outputs")]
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
        t("Prompt few-shot có 4 ví dụ, đều là câu trả lời ngắn bằng tiếng Anh. Giờ trợ lý trả lời cả khách Hàn bằng tiếng Anh. Cách sửa tốt nhất?",
          "A few-shot prompt has 4 examples, all short English replies. Now the assistant answers Korean guests in English. What is the best fix?"),
        [t("Bỏ hết ví dụ, từ nay chỉ dựa vào chỉ dẫn", "Drop all examples and rely on instructions only"),
         t("Đa dạng hóa ví dụ về ngôn ngữ, ý định và độ dài", "Diversify the examples across language, intent and length"),
         t("Thêm mười ví dụ tiếng Anh nữa để mẫu rõ hơn", "Add ten more English examples to clarify the pattern"),
         t("Đổi sang model lớn hơn, vì model này bỏ qua ngôn ngữ của ví dụ", "Switch to a larger model; this one ignores the examples' language")],
        t("MỘT ĐÁP ÁN", "SINGLE ANSWER"))
    sc.run(FadeIn(qn), run_time=0.3)
    sc.wait_until(sc.at(1))
    sc.run(FadeIn(q), run_time=0.5)
    for i, o in enumerate(opts):
        sc.wait_until(sc.at(4 + i))
        sc.run(FadeIn(o, shift=UP * 0.1), run_time=0.3)
    sc.wait_until(sc.at(8))
    _mark(sc, k, opts, [1])
    _notes(sc, k, opts, [([], t("bắt chước điểm chung vô tình · đa dạng giữ lại mẫu mong muốn",
                                "copied an accidental trait · diversity keeps the intended pattern"), k.GREEN),
                         ([0, 2, 3], t("A: bỏ kỹ thuật hữu ích · C: củng cố mẫu sai · D: không cơ sở",
                                       "A: drops a useful tool · C: reinforces it · D: unfounded"), k.PINK)], 9)


def q2(sc, s, k, lang="vi"):
    t = _tr(lang)
    qn, q, opts = _question(sc, k, 2,
        t("Chuyển sang model Claude mới hơn thì gặp lỗi 400. Code thêm tin nhắn assistant cuối chứa “{” để ép ra JSON. Họ nên làm gì?",
          "After moving to a newer Claude model they get a 400 error. Their code adds a final assistant message “{” to force JSON. What should they do?"),
        [t("Gửi lại cùng yêu cầu cho tới khi thành công", "Resend the same request until it succeeds"),
         t("Điền sẵn chữ json mở khối code, thay cho dấu ngoặc nhọn", "Prefill an opening json code block instead of the brace"),
         t("Bỏ phần điền sẵn, dùng structured outputs với schema", "Remove the prefill, use structured outputs with a schema"),
         t("Quay lại hẳn model cũ để giữ được prefill", "Go back to the old model for good to keep prefill")],
        t("MỘT ĐÁP ÁN", "SINGLE ANSWER"))
    sc.run(FadeIn(qn), run_time=0.3)
    sc.wait_until(sc.at(1))
    sc.run(FadeIn(q), run_time=0.5)
    for i, o in enumerate(opts):
        sc.wait_until(sc.at(4 + i))
        sc.run(FadeIn(o, shift=UP * 0.1), run_time=0.3)
    sc.wait_until(sc.at(8))
    _mark(sc, k, opts, [2])
    _notes(sc, k, opts, [([], t("từ Claude 4.6: không prefill · structured outputs đảm bảo schema",
                                "from Claude 4.6: no prefill · structured outputs guarantee the schema"), k.GREEN),
                         ([0, 1, 3], t("A, B: cùng cách không được hỗ trợ · D: bỏ năng lực mới",
                                       "A, B: same unsupported trick · D: gives up new capabilities"), k.PINK)], 9)


def q3(sc, s, k, lang="vi"):
    t = _tr(lang)
    qn, q, opts = _question(sc, k, 3,
        t("Bước định tuyến dùng thinking effort cao, chậm thêm 3 giây mỗi tin nhắn. Độ chính xác đã 98%. HAI thay đổi nào phù hợp nhất?",
          "A routing step uses thinking at high effort, adding 3 s per message. Accuracy is already 98%. Which TWO changes fit best?"),
        [t("Giảm effort, xác nhận độ chính xác vẫn giữ trên bộ eval", "Lower effort and confirm accuracy holds on the eval set"),
         t("Thêm quy trình suy luận chi tiết 8 bước vào prompt", "Add a detailed 8-step reasoning procedure to the prompt"),
         t("Tăng effort lên max để loại nốt 2% lỗi còn lại", "Raise effort to max to remove the last 2% of errors"),
         t("Thử tầng model nhanh hơn cho bước này và so sánh điểm", "Try a faster model tier for this step and compare scores"),
         t("Yêu cầu Claude viết lập luận trong câu trả lời hiển thị", "Ask Claude to write its reasoning in the visible reply")],
        t("CHỌN HAI", "PICK TWO"), size=20)
    sc.run(FadeIn(qn), run_time=0.3)
    sc.wait_until(sc.at(1))
    sc.run(FadeIn(q), run_time=0.5)
    for i, o in enumerate(opts):
        sc.wait_until(sc.at(3 + i))
        sc.run(FadeIn(o, shift=UP * 0.1), run_time=0.3)
    sc.wait_until(sc.at(8))
    _mark(sc, k, opts, [0, 3])
    _notes(sc, k, opts, [([], t("định tuyến hiếm khi cần suy luận sâu · có eval xác nhận",
                                "routing rarely needs deep reasoning · confirmed by evals"), k.GREEN),
                         ([1, 2, 4], t("B, C, E: thêm token và thời gian cho bước đã chính xác",
                                       "B, C, E: add tokens and time to an accurate step"), k.PINK)], 9)


def q4(sc, s, k, lang="vi"):
    t = _tr(lang)
    qn = k.label(t("Q4 · TÌNH HUỐNG", "Q4 · SCENARIO"), 22, k.GOLD, bold=True).to_corner(UP + LEFT, buff=0.45)
    sc.run(FadeIn(qn), run_time=0.3)
    say = _captioner(sc, k)
    sc.wait_until(sc.at(1))
    job = _box(k, t("Xác định bậc hoàn tiền", "Work out the refund tier"), t("3 chính sách chồng chéo · thinking TẮT",
                                                                          "3 overlapping policies · thinking OFF"), k.ACCENT,
               w=5.0, h=1.15, size=21, sub_size=16).move_to(LEFT * 3.6 + UP * 2.0)
    sc.run(FadeIn(job), run_time=0.5)
    sc.wait_until(sc.at(2))
    bad = card(k, t("code đọc kết quả → hệ thống\n1/10 yêu cầu sai bậc", "code reads the result → system\n1 in 10 gets the wrong tier"),
               k.PINK, 19, 0, bold=False, pad=0.3)
    _fit(bad, 6.0).move_to(RIGHT * 3.4 + UP * 2.0)
    sc.run(FadeIn(bad, shift=LEFT * 0.1), run_time=0.4)
    sc.wait_until(sc.at(3))
    say(t("sửa prompt thế nào?", "how do you fix the prompt?"), k.GOLD)
    rows = [(4, t("CoT thủ công", "Manual CoT"), t("suy luận qua từng chính sách trước → bậc cuối trong <answer>",
                                                   "reason through each policy first → final tier in <answer>"), k.PURPLE),
            (5, t("tách đáp án", "extract"), t("code chỉ lấy <answer> · suy luận không lọt vào hệ thống",
                                               "code takes only <answer> · reasoning never reaches the system"), k.ACCENT),
            (6, t("tự kiểm", "self-check"), t("“Trước khi trả lời, đối chiếu bậc với bảng chính sách”",
                                              "“Before answering, verify the tier against the policy table”"), k.GREEN),
            (7, "few-shot + eval", t("vài ví dụ ca chồng chéo · đo lại tỷ lệ lỗi", "a few overlapping-policy examples · re-measure errors"),
             k.GOLD)]
    for i, (at, tag_text, text, color) in enumerate(rows):
        sc.wait_until(sc.at(at))
        y = 0.45 - i * 0.8
        tag = _fit(card(k, tag_text, color, 18, 20, pad=0.24, min_w=2.9), 3.0).move_to(RIGHT * -5.4 + UP * y)
        lab = k.label(text, 19, k.INK, bold=True, max_width=9.4).move_to(UP * y)
        lab.align_to(RIGHT * -3.7, LEFT)
        sc.run(FadeIn(tag, shift=RIGHT * 0.1), FadeIn(lab, shift=RIGHT * 0.1), run_time=0.4)
    sc.wait_until(sc.at(8))
    say(t("không prefill để ép định dạng → lỗi 400 trên model mới", "no prefill to force a format → 400 on newer models"), k.PINK)


def closing(sc, s, k, lang="vi"):
    t = _tr(lang)
    nxt = k.label(t("Tập sau: bài 2.4 · cửa sổ ngữ cảnh và quản lý token",
                    "Next: lesson 2.4 · the context window and token management"),
                  36, k.ACCENT, bold=True, max_width=12.8).move_to(UP * 1.8)
    sc.run(FadeIn(nxt, shift=UP * 0.2), run_time=0.5)
    sc.wait_until(sc.at(1))
    cmt = bubble(k, t("Bạn dùng few-shot hay thinking nhiều hơn? Kể trong phần bình luận nhé.",
                      "Few-shot or thinking — which do you use more? Tell us in the comments."), k.GOLD, 44, 28)
    cmt.move_to(DOWN * 0.1)
    sc.run(FadeIn(cmt, shift=UP * 0.2), run_time=0.5)
    sc.wait_until(sc.at(2))
    note = k.label(t("Thông tin đề thi có thể đổi — kiểm tra hướng dẫn chính thức trước ngày thi",
                     "Exam details can change — check the official guide before test day"), 22, k.MUTED).to_edge(DOWN, buff=0.5)
    sc.run(FadeIn(note), run_time=0.4)


# ── Thumbnail 1280x720 ───────────────────────────────────────
THUMB_TEXT = {
    "vi": ("ÔN THI CCAR-P  ·  TẬP 9", "Zero-shot", "few-shot", "& chain-of-thought"),
    "en": ("CCAR-P EXAM PREP  ·  EP 9", "Zero-shot", "few-shot", "& chain-of-thought"),
}


def thumbnail(sc, k, lang="vi"):
    tag_text, line1, line2, sub_text = THUMB_TEXT.get(lang, THUMB_TEXT["vi"])
    tag = k.label(tag_text, 30, k.MUTED, bold=True).to_corner(UP + LEFT, buff=0.6)
    left = VGroup(k.label(line1, 90, k.INK, bold=True), k.label(line2, 90, k.GOLD, bold=True))
    left.arrange(DOWN, aligned_edge=LEFT, buff=0.2).scale_to_fit_width(6.0).to_edge(LEFT, buff=0.75).shift(UP * 0.1)
    sub = k.label(sub_text, 40, k.ACCENT, bold=True).next_to(left, DOWN, aligned_edge=LEFT, buff=0.45)
    if sub.width > 6.2:
        sub.scale_to_fit_width(6.2)
    stack = VGroup()
    for name, c, h in [("ZERO-SHOT", k.ACCENT, 0.9), ("FEW-SHOT", k.GREEN, 1.3), ("THINKING", k.PURPLE, 1.7)]:
        r = RoundedRectangle(corner_radius=0.14, width=5.0, height=h, color=c, stroke_width=3).set_fill(c, 0.25)
        stack.add(VGroup(r, k.label(name, 40, c, bold=True).move_to(r)))
    stack.arrange(DOWN, buff=0.18).move_to(RIGHT * 3.85 + DOWN * 0.1)
    sc.add(tag, left, sub, stack)
