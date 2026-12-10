"""
Series "Ôn thi CCAR-P", tập 10: Mảng 2 · Cửa sổ ngữ cảnh và quản lý token — thứ gì chiếm chỗ trong cửa sổ
(cột chồng của một phiên agent), sắp xếp tài liệu dài, có nên đưa vào ngữ cảnh không (RAG / cache), năm vấn đề
và năm cách xử lý cho phiên dài, chi phí lịch sử (bình phương số lượt so với compaction), năm giới hạn.
Tình huống: Sen Vàng (bản Anh: Golden Lotus).

Kịch bản: s6e10_vi.txt và s6e10_en.txt cùng 112 câu, cùng ranh giới đoạn nên dùng chung BOARD.
Bản Anh: s6e10_en.py gọi lại từng cảnh với lang="en". Dùng lại hàm phụ của s6e01, s6e03 và s6e08.
Q1–Q3 theo bài 2.4 (đáp án B, C, A+E); Q4 tự viết: trợ lý chat gửi cả sổ tay chính sách ở mọi lượt.
"""
from __future__ import annotations

import sys
from pathlib import Path

from manim import (
    DOWN, LEFT, RIGHT, UP, Create, FadeIn, FadeOut, GrowArrow, GrowFromEdge, Indicate, LaggedStart, Rectangle,
    RoundedRectangle, VGroup, Write,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _kit import bubble, card, check, code_card, database, heading, padlock  # noqa: E402
import s6e01 as _e1  # noqa: E402
import s6e03 as _e3  # noqa: E402
import s6e08 as _e8  # noqa: E402

_tr, _box, _question, _mark = _e1._tr, _e1._box, _e1._question, _e1._mark
_arr, _xmark, _captioner, _notes = _e3._arr, _e3._xmark, _e3._captioner, _e3._notes
_mono, _fit = _e8._mono, _e8._fit

BOARD = [(0, "series_open"), (2, "the_question"), (8, "what_counts"), (18, "long_docs"), (25, "include_or_not"),
         (31, "strategies"), (42, "history_cost"), (49, "limits"), (55, "drill"), (61, "recap"), (67, "q1"), (78, "q2"),
         (89, "q3"), (100, "q4"), (109, "closing")]


def _pill(k, text, color, w, h=0.46, size=17, fill=0.12):
    r = RoundedRectangle(corner_radius=0.1, width=w, height=h, color=color, stroke_width=2).set_fill(color, fill)
    lab = k.label(text, size, k.INK, bold=True, max_width=w - 0.25).move_to(r)
    return VGroup(r, lab)


def _num(n, lang):
    s = f"{n:,}"
    return s.replace(",", ".") if lang == "vi" else s


# ── Mở đầu ───────────────────────────────────────────────────
def series_open(sc, s, k, lang="vi"):
    t = _tr(lang)
    code = k.label("CCAR-P", 84, k.GOLD, bold=True).move_to(UP * 2.2)
    ep = k.label(t("Tập 10 · Cửa sổ ngữ cảnh và quản lý token", "Episode 10 · The context window and token management"), 34,
                 k.INK, max_width=12.6)
    ep.next_to(code, DOWN, buff=0.35)
    sc.run(Write(code), FadeIn(ep), run_time=0.9)
    sc.wait_until(sc.at(1))
    specs = [("Zero-shot", k.ACCENT), ("Few-shot", k.GREEN), ("Chain-of-thought", k.PURPLE)]
    row = VGroup(*[_pill(k, n, c, 3.6, h=0.7, size=22) for n, c in specs]).arrange(RIGHT, buff=0.35)
    row.move_to(DOWN * 0.7)
    cap = k.label(t("Tập 9: zero-shot · few-shot · chain-of-thought", "Episode 9: zero-shot · few-shot · chain-of-thought"), 24,
                  k.MUTED)
    cap.move_to(DOWN * 2.2)
    sc.run(*[FadeIn(x, shift=UP * 0.1) for x in row], FadeIn(cap), run_time=0.8)


def the_question(sc, s, k, lang="vi"):
    t = _tr(lang)
    heading(sc, k, t("Cửa sổ ngữ cảnh", "The context window"))
    say = _captioner(sc, k)
    sc.wait_until(sc.at(1))
    win = RoundedRectangle(corner_radius=0.12, width=12.0, height=0.8, color=k.ACCENT, stroke_width=3).move_to(UP * 1.9)
    cap = k.label(t("mọi thứ model thấy trong một lần gọi · tới 1.000.000 token",
                    "everything the model sees in one call · up to 1,000,000 tokens"), 20, k.ACCENT, bold=True)
    cap.next_to(win, DOWN, buff=0.18)
    sc.run(Create(win), FadeIn(cap), run_time=0.6)
    sc.wait_until(sc.at(2))
    fill = Rectangle(width=11.9, height=0.7, stroke_width=0).set_fill(k.GOLD, 0.45).move_to(win)
    sc.run(GrowFromEdge(fill, LEFT), run_time=0.8)
    no = _xmark(k, 0.55).move_to(win)
    say(t("cửa sổ 1 triệu token ≠ nên lấp đầy", "a 1M-token window ≠ you should fill it"), k.GOLD)
    sc.run(Create(no), run_time=0.3)
    sc.wait_until(sc.at(3))
    money = card(k, t("1 · Tiền\nmọi token đều bị tính tiền\n— tính lại ở MỖI lần gọi",
                      "1 · Money\nevery token is billed\n— again on EVERY call"), k.PINK, 24, 0, bold=False, pad=0.5, min_w=6.0)
    money.move_to(LEFT * 3.3 + DOWN * 0.5)
    sc.run(FadeIn(money, shift=UP * 0.1), run_time=0.5)
    sc.wait_until(sc.at(4))
    qual = card(k, t("2 · Chất lượng\nngữ cảnh dài → kém chính xác\nvà nhớ lại kém hơn",
                     "2 · Quality\nlonger context → lower accuracy\nand weaker recall"), k.PURPLE, 24, 0, bold=False, pad=0.5, min_w=6.0)
    qual.move_to(RIGHT * 3.3 + DOWN * 0.5)
    bars = VGroup(*[Rectangle(width=0.32, height=h, stroke_width=0).set_fill(k.PURPLE, 0.7)
                    for h in (0.9, 0.78, 0.62, 0.45, 0.3)]).arrange(RIGHT, buff=0.08, aligned_edge=DOWN)
    bars.next_to(qual, DOWN, buff=0.15)
    rot = k.label("context rot", 20, k.PURPLE, bold=True).next_to(bars, RIGHT, buff=0.25)
    sc.run(FadeIn(qual, shift=UP * 0.1), run_time=0.5)
    sc.run(LaggedStart(*[GrowFromEdge(b, DOWN) for b in bars], lag_ratio=0.2), FadeIn(rot), run_time=0.7)
    sc.wait_until(sc.at(5))
    say(t("context engineering: ít token nhất mà vẫn đủ làm tốt việc",
          "context engineering: the fewest tokens that still do the job well"), k.GREEN)


# ── Thứ gì chiếm chỗ ─────────────────────────────────────────
_SEGS = ["tools", "system", "msgs", "results", "out"]
_REQS = [("req 1", [0.5, 0.5, 0.2, 0.0, 0.15]), ("req 5", [0.5, 0.5, 0.6, 0.7, 0.15]),
         ("req 10", [0.5, 0.5, 0.9, 1.6, 0.15]), ("req 20", [0.5, 0.5, 1.2, 2.8, 0.15]),
         ("req 30", [0.5, 0.5, 0.4, 0.4, 0.15])]


def what_counts(sc, s, k, lang="vi"):
    t = _tr(lang)
    heading(sc, k, t("Thứ gì chiếm chỗ trong cửa sổ?", "What takes up space in the window?"))
    say = _captioner(sc, k)
    colors = [k.ACCENT, k.PURPLE, k.GOLD, k.PINK, k.GREEN]
    names = [t("định nghĩa tool", "tool definitions"), "system prompt", t("tin nhắn · thinking", "messages · thinking"),
             t("kết quả tool", "tool results"), t("đầu ra", "output")]
    sc.wait_until(sc.at(1))
    legend = VGroup(*[VGroup(Rectangle(width=0.38, height=0.38, stroke_width=0).set_fill(c, 0.8),
                             k.label(n, 20, k.INK, bold=True)).arrange(RIGHT, buff=0.2) for c, n in zip(colors, names)])
    legend.arrange(DOWN, aligned_edge=LEFT, buff=0.22).move_to(RIGHT * 4.6 + UP * 0.6)
    sc.run(LaggedStart(*[FadeIn(x, shift=LEFT * 0.1) for x in legend], lag_ratio=0.15), run_time=0.8)
    sc.wait_until(sc.at(2))
    say(t("mỗi lượt được thêm vào · lượt cũ vẫn nằm nguyên", "each turn is appended · old turns stay put"), k.INK)
    sc.wait_until(sc.at(3))
    say(t("một agent đối soát của Sen Vàng, qua từng yêu cầu", "a Golden Lotus reconciliation agent, request by request"),
        k.GOLD)
    base, scale = -2.4, 0.85
    xs = [-5.3, -3.7, -2.1, -0.5, 1.1]
    stacks = []
    for i, ((name, hs), x) in enumerate(zip(_REQS, xs)):
        sc.wait_until(sc.at(4 + i if i < 4 else 9))
        segs, y = VGroup(), base
        for h, c in zip(hs, colors):
            if h <= 0:
                continue
            r = Rectangle(width=1.1, height=h * scale, stroke_width=1, stroke_color=k.BG).set_fill(c, 0.85)
            r.move_to(RIGHT * x + UP * (y + h * scale / 2))
            segs.add(r)
            y += h * scale
        lab = k.label(name, 18, k.MUTED, bold=True).move_to(RIGHT * x + UP * (base - 0.3))
        sc.run(LaggedStart(*[GrowFromEdge(r, DOWN) for r in segs], lag_ratio=0.3), FadeIn(lab), run_time=0.7)
        stacks.append(segs)
        if i == 0:
            say(t("phần cố định: gửi lại ở MỌI yêu cầu", "fixed parts: resent on EVERY request"), k.ACCENT)
        elif i == 1:
            say(t("lịch sử + kết quả tool > system prompt · thinking cũng tính",
                  "history + tool results > system prompt · thinking counts too"), k.INK)
        elif i == 2:
            say(t("phần lớn không còn cần · vẫn trả tiền mỗi lần gọi", "mostly no longer needed · still paid on every call"),
                k.PINK)
        elif i == 3:
            note = k.label(t("phần lớn là\nkết quả tool cũ", "mostly old\ntool results"), 18, k.PINK, bold=True)
            note.next_to(segs[3], RIGHT, buff=0.2)
            sc.run(FadeIn(note), run_time=0.3)
            say(t("chi phí tăng mỗi lượt · dữ kiện bị vùi lấp", "cost grows every turn · facts get buried"), k.PINK)
            sc.wait_until(sc.at(8))
            sc.run(Indicate(segs[3], color=k.PINK, scale_factor=1.06), run_time=0.6)
            say("= context rot", k.PINK)
        else:
            tag = k.label(t("sau khi dọn\n+ compaction", "after clearing\n+ compaction"), 18, k.GREEN, bold=True)
            tag.next_to(segs, UP, buff=0.15)
            sc.run(FadeOut(note), FadeIn(tag, shift=DOWN * 0.1), run_time=0.4)
            say(t("dọn kết quả tool cũ + tóm tắt lịch sử → ngữ cảnh gọn", "clear old tool results + summarise → a lean context"),
                k.GREEN)


# ── Tài liệu dài ─────────────────────────────────────────────
def long_docs(sc, s, k, lang="vi"):
    t = _tr(lang)
    heading(sc, k, t("Sắp xếp tài liệu dài", "Arranging long documents"))
    say = _captioner(sc, k)
    sc.wait_until(sc.at(1))
    say(t("thứ tự rất quan trọng · ba quy tắc", "order matters a lot · three rules"), k.GOLD)
    docs = code_card(k, ["<documents>", '  <document index="1">', "    <source>OTA-Agoda.pdf</source> …", "  </document>",
                         '  <document index="2">', "    <source>Policy-2026.pdf</source> …", "  </document>", "</documents>"],
                     k.GOLD, 19)
    _fit(docs, 6.4).move_to(LEFT * 3.1).align_to(UP * 2.5, UP)
    quotes = card(k, t("Trước tiên, trích điều khoản liên quan vào <quotes>",
                       "First, quote the relevant clauses in <quotes>"), k.GREEN, 20, 0, bold=False, pad=0.4, min_w=6.4)
    _fit(quotes, 6.4).next_to(docs, DOWN, buff=0.22).align_to(docs, LEFT)
    ask = card(k, t("Câu hỏi: hợp đồng nào phạt hủy phòng nặng hơn?", "Question: which contract has the harsher cancellation fee?"),
               k.ACCENT, 20, 0, bold=False, pad=0.4, min_w=6.4)
    _fit(ask, 6.4).next_to(quotes, DOWN, buff=0.22).align_to(docs, LEFT)
    rules = [(2, docs, t("1 · Dữ liệu dài ở ĐẦU · mỗi tài liệu một thẻ <document> có ghi nguồn",
                         "1 · Long data at the TOP · each in a <document> tag with a source"), k.GOLD),
             (3, quotes, t("2 · Yêu cầu trích dẫn trước", "2 · Ask for quotes first"), k.GREEN),
             (5, ask, t("3 · Câu hỏi + chỉ dẫn ở CUỐI", "3 · Question + instructions at the END"), k.ACCENT)]
    for at, block, text, color in rules:
        sc.wait_until(sc.at(at))
        c = _fit(card(k, text, color, 21, 28, pad=0.32, min_w=5.4), 5.8).move_to(RIGHT * 3.65).set_y(block.get_y())
        sc.run(FadeIn(block, shift=RIGHT * 0.1), FadeIn(c, shift=LEFT * 0.1), run_time=0.5)
        if at == 3:
            sc.wait_until(sc.at(4))
            say(t("tập trung đúng chỗ · câu trả lời kiểm chứng được", "focuses attention · makes answers checkable"), k.GREEN)
    sc.wait_until(sc.at(6))
    sc.run(Indicate(ask, color=k.GOLD, scale_factor=1.04), run_time=0.6)
    say(t("câu hỏi ở cuối: tốt hơn tới 30% (thử nghiệm nhiều tài liệu của Anthropic)",
          "query at the end: up to 30% better (Anthropic's multi-document tests)"), k.GOLD)


def include_or_not(sc, s, k, lang="vi"):
    t = _tr(lang)
    heading(sc, k, t("Có nên đưa vào ngữ cảnh không?", "Should it be in the context at all?"))
    say = _captioner(sc, k)
    sc.wait_until(sc.at(1))
    db = database(k, k.PURPLE, 1.4, 1.1).move_to(LEFT * 5.3 + UP * 1.2)
    rag = _box(k, t("Truy xuất đúng đoạn cần", "Retrieve just those passages"), t("kho lớn · mỗi câu cần vài đoạn",
                                                                             "big corpus · few passages per question"),
               k.PURPLE, w=4.0, h=1.4, size=21, sub_size=16).move_to(LEFT * 1.9 + UP * 1.2)
    a = _arr(k, db.get_right(), rag.get_left(), k.PURPLE, 4)
    tag1 = k.label(t("RAG · bài 3.5", "RAG · lesson 3.5"), 20, k.PURPLE, bold=True).next_to(rag, DOWN, buff=0.2)
    sc.run(FadeIn(db), GrowArrow(a), FadeIn(rag), FadeIn(tag1), run_time=0.7)
    sc.wait_until(sc.at(2))
    lock = padlock(k, k.GOLD, 0.7).move_to(RIGHT * 2.0 + UP * 1.2)
    cache = _box(k, t("Gửi một lần + cache", "Send once + cache"), t("kho nhỏ · dùng lại nhiều lần", "small corpus · reused often"),
                 k.GOLD, w=3.6, h=1.4, size=21, sub_size=16).move_to(RIGHT * 4.6 + UP * 1.2)
    tag2 = k.label(t("bài 2.5", "lesson 2.5"), 20, k.GOLD, bold=True).next_to(cache, DOWN, buff=0.2)
    sc.run(FadeIn(lock), FadeIn(cache), FadeIn(tag2), run_time=0.6)
    sc.wait_until(sc.at(3))
    trap = card(k, t("Bẫy trong đề: “Cửa sổ 1 triệu token → nạp cả 3.000 tài liệu chính sách vào mọi yêu cầu”",
                     "Exam trap: “1M-token window → load all 3,000 policy docs into every request”"),
                k.PINK, 24, 56, pad=0.45)
    _fit(trap, 11.6).move_to(DOWN * 1.35 + RIGHT * 0.35)
    x = _xmark(k, 0.45).next_to(trap, LEFT, buff=0.2)
    sc.run(FadeIn(trap, shift=UP * 0.1), Create(x), run_time=0.5)
    sc.wait_until(sc.at(4))
    say(t("cửa sổ lớn ≠ miễn phí · ≠ chính xác hơn", "a big window ≠ free · ≠ more accurate"), k.PINK)
    sc.wait_until(sc.at(5))
    say(t("đáp án đúng: truy xuất hoặc cache", "right answer: retrieve or cache"), k.GREEN)
    sc.run(Indicate(rag, color=k.GREEN, scale_factor=1.05), Indicate(cache, color=k.GREEN, scale_factor=1.05), run_time=0.6)


# ── Phiên làm việc dài ───────────────────────────────────────
def strategies(sc, s, k, lang="vi"):
    t = _tr(lang)
    heading(sc, k, t("Phiên dài: 5 vấn đề → 5 cách xử lý", "Long sessions: 5 problems → 5 fixes"))
    say = _captioner(sc, k)
    rows = [(t("Hội thoại dài hơn cửa sổ", "Conversation outgrows the window"),
             t("Compaction (tóm tắt phía server)", "Compaction (server-side summary)"),
             t("tóm tắt phần trước · chạy tiếp quá giới hạn · chiến lược chính", "summarise earlier turns · run past the limit · the main strategy")),
            (t("Kết quả tool cũ chiếm chỗ", "Old tool results crowd the context"),
             t("Context editing: dọn kết quả tool", "Context editing: clear tool results"),
             t("bản ghi đã đối soát · khối thinking cũ", "booking records already reconciled · old thinking blocks")),
            (t("Cần nhớ qua nhiều phiên", "Must remember across sessions"),
             t("Memory tool / file trạng thái", "Memory tool / state files"),
             t("agent tự ghi, tự đọc · không phải bản ghi dài mãi", "the agent writes and reads them · not an endless transcript")),
            (t("Kho lớn, ít phần liên quan", "Huge corpus, few relevant parts"),
             t("Truy xuất khi cần (RAG, tool)", "Retrieve just in time (RAG, tools)"),
             t("giữ mã định danh · tải dữ liệu khi cần", "keep identifiers · load data when needed")),
            (t("Khám phá rộng làm tràn ngữ cảnh", "Broad exploration floods a context"),
             t("Subagent trả về tóm tắt (bài 1.4)", "Subagents return summaries (lesson 1.4)"),
             t("ngữ cảnh riêng → bản tóm tắt cô đọng · ngữ cảnh chính sạch", "own context → a condensed summary · main context stays clean"))]
    for i, (prob, fix, note) in enumerate(rows):
        y = 2.0 - i * 1.0
        sc.wait_until(sc.at(1 + 2 * i))
        p = _pill(k, prob, k.PINK, 5.4, h=0.78, size=22, fill=0.1).move_to(LEFT * 3.45 + UP * y)
        sc.run(FadeIn(p, shift=RIGHT * 0.1), run_time=0.4)
        sc.wait_until(sc.at(2 + 2 * i))
        f = _pill(k, fix, k.GREEN, 6.0, h=0.78, size=22, fill=0.18).move_to(RIGHT * 3.6 + UP * y)
        a = _arr(k, p.get_right(), f.get_left(), k.MUTED, 3)
        sc.run(GrowArrow(a), FadeIn(f, shift=LEFT * 0.1), run_time=0.45)
        say(note, k.GREEN)


def history_cost(sc, s, k, lang="vi"):
    t = _tr(lang)
    heading(sc, k, t("Chi phí của lịch sử hội thoại", "The cost of conversation history"))
    say = _captioner(sc, k)
    head_k, per_turn, turns, keep, summary = 5, 2, 30, 5, 2
    full = [head_k + per_turn * n for n in range(1, turns + 1)]
    comp = [f if n <= keep else head_k + summary + per_turn * keep for n, f in enumerate(full, 1)]
    base, unit, bw, x0 = -2.3, 3.7 / max(full), 0.2, -6.2
    sc.wait_until(sc.at(1))
    say(t("không quản lý: gửi lại toàn bộ lịch sử → tổng ~ bình phương số lượt",
          "unmanaged: resend the whole history → total ~ turns squared"), k.PINK)
    sc.wait_until(sc.at(2))
    params = VGroup(_pill(k, t("đầu cố định 5.000", "fixed head 5,000"), k.ACCENT, 3.9, h=0.55, size=18),
                    _pill(k, t("+2.000 token / lượt", "+2,000 tokens / turn"), k.GOLD, 3.9, h=0.55, size=18),
                    _pill(k, t("30 lượt", "30 turns"), k.MUTED, 3.9, h=0.55, size=18)).arrange(DOWN, buff=0.12)
    params.move_to(RIGHT * 4.3 + UP * 1.75)
    sc.run(*[FadeIn(p, shift=LEFT * 0.1) for p in params], run_time=0.5)
    axis = k.label(t("lượt 1 → 30 · mỗi cột là một yêu cầu", "turn 1 → 30 · each bar is one request"), 18, k.MUTED)
    axis.move_to(RIGHT * (x0 + 15 * (bw + 0.05)) + UP * (base - 0.3))
    sc.wait_until(sc.at(3))
    bars = VGroup()
    for n, v in enumerate(full):
        r = Rectangle(width=bw, height=v * unit, stroke_width=0).set_fill(k.PINK, 0.75)
        r.move_to(RIGHT * (x0 + n * (bw + 0.05)) + UP * (base + v * unit / 2))
        bars.add(r)
    sc.run(FadeIn(axis), LaggedStart(*[GrowFromEdge(b, DOWN) for b in bars], lag_ratio=0.06), run_time=1.4)
    top = k.label(t("65k", "65k"), 18, k.PINK, bold=True).next_to(bars[-1], UP, buff=0.1)
    tot_full = card(k, t(f"Tổng đầu vào ≈ {_num(sum(full) * 1000, lang)}", f"Total input ≈ {_num(sum(full) * 1000, lang)}"),
                    k.PINK, 20, 0, pad=0.3, min_w=4.3).move_to(RIGHT * 4.3 + DOWN * 0.1)
    sc.run(FadeIn(top), FadeIn(tot_full, shift=LEFT * 0.1), run_time=0.5)
    sc.wait_until(sc.at(4))
    say(t("compaction: bản tóm tắt ~2.000 + 5 lượt gần nhất", "compaction: a ~2,000 summary + the 5 latest turns"), k.GREEN)
    sc.wait_until(sc.at(5))
    gbars = VGroup()
    for n, v in enumerate(comp):
        r = Rectangle(width=bw, height=v * unit, stroke_width=0).set_fill(k.GREEN, 0.9)
        r.move_to(RIGHT * (x0 + n * (bw + 0.05)) + UP * (base + v * unit / 2))
        gbars.add(r)
    sc.run(bars.animate.set_fill(opacity=0.25), LaggedStart(*[GrowFromEdge(b, DOWN) for b in gbars], lag_ratio=0.04), run_time=1.0)
    low = k.label("17k", 18, k.GREEN, bold=True).next_to(gbars[-1], UP, buff=0.1)
    tot_comp = card(k, t(f"Đã compaction ≈ {_num(sum(comp) * 1000, lang)}\nchưa tới một nửa",
                         f"Compacted ≈ {_num(sum(comp) * 1000, lang)}\nless than half"),
                    k.GREEN, 20, 0, pad=0.3, min_w=4.3).next_to(tot_full, DOWN, buff=0.25)
    sc.run(FadeIn(low), FadeIn(tot_comp, shift=LEFT * 0.1), run_time=0.5)
    sc.wait_until(sc.at(6))
    heads = VGroup(*[Rectangle(width=bw, height=head_k * unit, stroke_width=0).set_fill(k.ACCENT, 1)
                     .move_to(RIGHT * (x0 + n * (bw + 0.05)) + UP * (base + head_k * unit / 2)) for n in range(turns)])
    sc.run(FadeIn(heads), run_time=0.5)
    say(t("caching: giảm GIÁ phần đầu cố định · KHÔNG giảm token trong cửa sổ",
          "caching: lowers the PRICE of the fixed head · NOT the tokens in the window"), k.ACCENT)


# ── Giới hạn ─────────────────────────────────────────────────
def limits(sc, s, k, lang="vi"):
    t = _tr(lang)
    heading(sc, k, t("Các giới hạn và cách nằm trong giới hạn", "The limits and how to stay inside them"), 36)
    rows = [(t("max_tokens = trần cứng cho thinking + câu trả lời", "max_tokens = hard cap on thinking + answer"),
             t("effort cao → đặt rộng rãi, kẻo bị cắt ngang", "high effort → be generous, or it gets cut"), k.GOLD),
            (t("Riêng đầu vào quá lớn → 400 “prompt is too long”", "Input alone too large → 400 “prompt is too long”"),
             t("đếm token bằng API trước khi gửi", "count tokens with the API before sending"), k.PINK),
            (t("Chạm giới hạn khi đang sinh → stop_reason:\nmodel_context_window_exceeded (Claude 4.5+)",
               "Hit the limit while generating → stop_reason:\nmodel_context_window_exceeded (Claude 4.5+)"),
             t("compaction rồi chạy tiếp", "compact, then continue"), k.PURPLE),
            (t("Khối thinking đi kèm tool use", "Thinking blocks that come with tool use"),
             t("trả lại nguyên vẹn · sửa hay cắt → lỗi", "pass back unchanged · edited or trimmed → error"), k.ACCENT),
            (t("Token đã cache vẫn tính vào cửa sổ", "Cached tokens still count toward the window"),
             t("cache đổi số tiền, không đổi sức chứa", "caching changes the price, not the capacity"), k.GREEN)]
    for i, (fact, mean, color) in enumerate(rows):
        sc.wait_until(sc.at(1 + i))
        y = 2.1 - i * 1.08
        a = _fit(card(k, fact, color, 20, 0, bold=True, pad=0.3, min_w=7.5), 7.6).move_to(LEFT * 2.75 + UP * y)
        b = k.label(mean, 21, k.INK, bold=False, width_chars=26, max_width=5.0).next_to(a, RIGHT, buff=0.35)
        sc.run(FadeIn(a, shift=RIGHT * 0.1), FadeIn(b, shift=LEFT * 0.1), run_time=0.45)


def drill(sc, s, k, lang="vi"):
    t = _tr(lang)
    heading(sc, k, t("Luyện nhanh: tình huống này cần gì?", "Quick drill: which fix fits?"), 34)
    items = [(t("Trò chuyện 2 tiếng, sắp chạm giới hạn cửa sổ", "A 2-hour chat close to the window limit"), "Compaction", k.ACCENT),
             (t("Agent giữ hàng trăm bản ghi đã kiểm xong", "Agent holds hundreds of already-checked records"),
              t("Dọn kết quả tool", "Clear tool results"), k.PINK),
             (t("Nhớ sở thích phòng của khách quen lần sau", "Remember a regular's room preferences next time"),
              t("Bộ nhớ", "Memory"), k.GOLD),
             (t("Bot hỏi đáp trên 3.000 tài liệu chính sách", "Q&A bot over 3,000 policy documents"),
              t("Truy xuất khi cần", "Just-in-time retrieval"), k.GREEN),
             (t("Khảo sát giá trên 50 trang web đối thủ", "Price survey across 50 competitor sites"),
              t("Subagent + tóm tắt", "Subagents + summaries"), k.PURPLE)]
    for i, (text, name, color) in enumerate(items):
        sc.wait_until(sc.at(1 + i))
        y = 2.0 - i * 1.0
        q = k.label(text, 24, k.INK, bold=True, max_width=7.8).move_to(UP * y).to_edge(LEFT, buff=0.7)
        tag = _fit(card(k, name, color, 23, 24, pad=0.3, min_w=3.6), 3.8).move_to(RIGHT * 4.9 + UP * y)
        a = _arr(k, RIGHT * 1.6 + UP * y, tag.get_left(), color, 3)
        sc.run(FadeIn(q, shift=RIGHT * 0.1), run_time=0.3)
        sc.run(GrowArrow(a), FadeIn(tag), run_time=0.35)


def recap(sc, s, k, lang="vi"):
    t = _tr(lang)
    heading(sc, k, t("Tóm lại", "Summary"))
    items = [t("Mọi thứ đều tính vào cửa sổ, kể cả cache · dài hơn ≠ tốt hơn",
               "Everything counts, cached tokens too · longer ≠ better"),
             t("Tài liệu dài ở đầu trong <document> · trích dẫn trước · câu hỏi ở cuối",
               "Long docs on top in <document> · quotes first · question last"),
             t("Compaction · dọn kết quả tool · bộ nhớ · truy xuất · subagent",
               "Compaction · clear tool results · memory · retrieval · subagents"),
             t("max_tokens rộng rãi · đếm token trước khi gửi · xử lý stop_reason khi tràn",
               "Generous max_tokens · count tokens first · handle the overflow stop_reason")]
    rows = VGroup(*[VGroup(check(k, 0.4), k.label(x, 23, k.INK, bold=True, max_width=11.8)).arrange(RIGHT, buff=0.35) for x in items])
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
        t("Agent đối soát chạy qua đêm, đọc hàng trăm bản ghi đặt phòng. Sau vài giờ chi phí tăng vọt và nó bỏ sót chi tiết trong kế hoạch. Thay đổi đầu tiên tốt nhất?",
          "An overnight reconciliation agent reads hundreds of booking records. After hours, costs spike and it misses plan details. Best first change?"),
        [t("Tăng max_tokens để agent có thêm chỗ trả lời", "Increase max_tokens so the agent has more room to answer"),
         t("Dọn kết quả tool cũ và lưu kế hoạch vào file bộ nhớ", "Clear old tool results and store the plan in a memory file"),
         t("Chuyển sang model có cửa sổ ngữ cảnh lớn hơn", "Move to a model with a larger context window"),
         t("Khởi động lại agent từ đầu mỗi giờ", "Restart the agent from scratch every hour")],
        t("MỘT ĐÁP ÁN", "SINGLE ANSWER"))
    sc.run(FadeIn(qn), run_time=0.3)
    sc.wait_until(sc.at(1))
    sc.run(FadeIn(q), run_time=0.5)
    for i, o in enumerate(opts):
        sc.wait_until(sc.at(4 + i))
        sc.run(FadeIn(o, shift=UP * 0.1), run_time=0.3)
    sc.wait_until(sc.at(8))
    _mark(sc, k, opts, [1])
    _notes(sc, k, opts, [([], t("kết quả tool cũ đẩy chi phí + vùi lấp kế hoạch · dọn + lưu ra ngoài giải quyết cả hai",
                                "old results drive cost + bury the plan · clear + store outside fixes both"), k.GREEN),
                         ([0, 2, 3], t("A: chỉ độ dài đầu ra · C: thêm chỗ cho cùng đống lộn xộn · D: mất tiến độ",
                                       "A: output length only · C: room for the same clutter · D: loses progress"), k.PINK)], 9)


def q2(sc, s, k, lang="vi"):
    t = _tr(lang)
    qn, q, opts = _question(sc, k, 2,
        t("Prompt chứa tám hợp đồng dài, câu hỏi so sánh đặt ngay ở đầu. Câu trả lời thường bỏ sót điều khoản. Thay đổi nào nhiều khả năng giúp nhất?",
          "A prompt holds eight long contracts with the comparison question at the top. Answers often miss clauses. Which change most likely helps?"),
        [t("Lặp lại câu hỏi sau mỗi hợp đồng để nó không bao giờ ở xa", "Repeat the question after each contract so it is never far"),
         t("Bỏ nhãn nguồn để tiết kiệm token", "Drop the source labels to save tokens"),
         t("Hợp đồng lên đầu trong thẻ document, yêu cầu trích dẫn, câu hỏi ở cuối",
           "Contracts first in document tags, ask for quotes, question at the end"),
         t("Gộp tất cả thành một khối văn bản thuần, không có thẻ", "Merge them all into one plain block without tags")],
        t("MỘT ĐÁP ÁN", "SINGLE ANSWER"))
    sc.run(FadeIn(qn), run_time=0.3)
    sc.wait_until(sc.at(1))
    sc.run(FadeIn(q), run_time=0.5)
    for i, o in enumerate(opts):
        sc.wait_until(sc.at(4 + i))
        sc.run(FadeIn(o, shift=UP * 0.1), run_time=0.3)
    sc.wait_until(sc.at(8))
    _mark(sc, k, opts, [2])
    _notes(sc, k, opts, [([], t("tài liệu ở đầu · trích dẫn trước · câu hỏi ở cuối = hướng dẫn cho ngữ cảnh dài",
                                "docs first · quotes first · question last = long-context guidance"), k.GREEN),
                         ([0, 1, 3], t("A: thêm nhiễu · B, D: bỏ cấu trúc giúp phân biệt tài liệu",
                                       "A: adds noise · B, D: remove the structure that tells docs apart"), k.PINK)], 9)


def q3(sc, s, k, lang="vi"):
    t = _tr(lang)
    qn, q, opts = _question(sc, k, 3,
        t("HAI phát biểu nào về cửa sổ ngữ cảnh là đúng?", "Which TWO statements about the context window are true?"),
        [t("Định nghĩa tool và kết quả tool được tính vào cửa sổ", "Tool definitions and tool results count toward the window"),
         t("Token đã cache hoàn toàn không tính vào cửa sổ", "Cached tokens do not count toward the window at all"),
         t("Với model hiện nay, thêm ngữ cảnh luôn làm tăng độ chính xác", "With current models, more context always improves accuracy"),
         t("Token thinking miễn phí, không bao giờ tính vào giới hạn nào", "Thinking tokens are free and never count toward any limit"),
         t("API đếm token cho phép ước tính kích thước trước khi gửi", "The token counting API estimates the size before sending")],
        t("CHỌN HAI", "PICK TWO"), size=20)
    sc.run(FadeIn(qn), run_time=0.3)
    sc.wait_until(sc.at(1))
    sc.run(FadeIn(q), run_time=0.5)
    for i, o in enumerate(opts):
        sc.wait_until(sc.at(3 + i))
        sc.run(FadeIn(o, shift=UP * 0.1), run_time=0.3)
    sc.wait_until(sc.at(8))
    _mark(sc, k, opts, [0, 4])
    _notes(sc, k, opts, [([], t("mọi thứ trong yêu cầu đều tính, kể cả tool · đếm token trước được",
                                "everything in the request counts, tools too · size can be counted first"), k.GREEN),
                         ([1, 2, 3], t("B: cache vẫn tính · C: context rot · D: thinking tính như đầu ra",
                                       "B: cached still counts · C: context rot · D: thinking billed as output"), k.PINK)], 9)


def q4(sc, s, k, lang="vi"):
    t = _tr(lang)
    qn = k.label(t("Q4 · TÌNH HUỐNG", "Q4 · SCENARIO"), 22, k.GOLD, bold=True).to_corner(UP + LEFT, buff=0.45)
    sc.run(FadeIn(qn), run_time=0.3)
    say = _captioner(sc, k)
    sc.wait_until(sc.at(1))
    job = _box(k, t("Trợ lý chat của Sen Vàng", "Golden Lotus guest chat"),
               t("sổ tay 80k token mỗi lượt · giữ toàn bộ lịch sử", "80k-token handbook every turn · full history kept"), k.ACCENT,
               w=5.4, h=1.25, size=21, sub_size=16).move_to(LEFT * 3.5 + UP * 2.0)
    sc.run(FadeIn(job), run_time=0.5)
    sc.wait_until(sc.at(2))
    bad = card(k, t("hóa đơn tăng nhanh · quên lời khách lúc đầu\nthỉnh thoảng 400 “prompt is too long”",
                    "bill climbs fast · forgets what the guest said\nsometimes 400 “prompt is too long”"),
               k.PINK, 18, 0, bold=False, pad=0.3)
    _fit(bad, 6.3).move_to(RIGHT * 3.35 + UP * 2.0)
    sc.run(FadeIn(bad, shift=LEFT * 0.1), run_time=0.4)
    sc.wait_until(sc.at(3))
    say(t("thiết kế lại ngữ cảnh thế nào?", "how do you redesign the context?"), k.GOLD)
    rows = [(4, t("truy xuất", "retrieve"), t("không gửi cả sổ tay · chỉ lấy đoạn chính sách liên quan",
                                              "not the whole handbook · only the relevant policy passages"), k.PURPLE),
            (5, "cache", t("system prompt + định nghĩa tool · rẻ hơn, vẫn tính vào cửa sổ",
                           "system prompt + tool definitions · cheaper, still in the window"), k.GOLD),
            (6, t("compaction + bộ nhớ", "compaction + memory"), t("tóm tắt hội thoại dài · mã đặt phòng, yêu cầu đặc biệt → bộ nhớ",
                                                                     "summarise long chats · booking code, special requests → memory"), k.GREEN),
            (7, t("đếm token", "count tokens"), t("trước khi gửi · stop_reason tràn cửa sổ → compaction",
                                                  "before sending · window-exceeded stop_reason → compaction"), k.ACCENT)]
    for i, (at, tag_text, text, color) in enumerate(rows):
        sc.wait_until(sc.at(at))
        y = 0.45 - i * 0.8
        tag = _fit(card(k, tag_text, color, 18, 24, pad=0.24, min_w=3.1), 3.2).move_to(RIGHT * -5.3 + UP * y)
        lab = k.label(text, 19, k.INK, bold=True, max_width=9.3).move_to(UP * y)
        lab.align_to(RIGHT * -3.5, LEFT)
        sc.run(FadeIn(tag, shift=RIGHT * 0.1), FadeIn(lab, shift=RIGHT * 0.1), run_time=0.4)
    sc.wait_until(sc.at(8))
    say(t("đừng chọn model cửa sổ lớn hơn → chỉ làm đống lộn xộn to hơn", "not a bigger window → that only makes the mess bigger"),
        k.PINK)


def closing(sc, s, k, lang="vi"):
    t = _tr(lang)
    nxt = k.label(t("Tập sau: bài 2.5 · caching", "Next: lesson 2.5 · caching"), 40, k.ACCENT, bold=True, max_width=12.8)
    nxt.move_to(UP * 1.8)
    sc.run(FadeIn(nxt, shift=UP * 0.2), run_time=0.5)
    sc.wait_until(sc.at(1))
    cmt = bubble(k, t("Bạn từng gặp lỗi “prompt is too long” hay hóa đơn token tăng vọt chưa? Kể trong phần bình luận nhé.",
                      "Ever hit “prompt is too long” or a token bill that spiked? Tell us in the comments."), k.GOLD, 44, 28)
    cmt.move_to(DOWN * 0.1)
    sc.run(FadeIn(cmt, shift=UP * 0.2), run_time=0.5)
    sc.wait_until(sc.at(2))
    note = k.label(t("Thông tin đề thi có thể đổi — kiểm tra hướng dẫn chính thức trước ngày thi",
                     "Exam details can change — check the official guide before test day"), 22, k.MUTED).to_edge(DOWN, buff=0.5)
    sc.run(FadeIn(note), run_time=0.4)


# ── Thumbnail 1280x720 ───────────────────────────────────────
THUMB_TEXT = {
    "vi": ("ÔN THI CCAR-P  ·  TẬP 10", "Cửa sổ", "ngữ cảnh", "1 triệu token ≠ lấp đầy"),
    "en": ("CCAR-P EXAM PREP  ·  EP 10", "Context", "window", "1M tokens ≠ fill it"),
}


def thumbnail(sc, k, lang="vi"):
    tag_text, line1, line2, sub_text = THUMB_TEXT.get(lang, THUMB_TEXT["vi"])
    tag = k.label(tag_text, 30, k.MUTED, bold=True).to_corner(UP + LEFT, buff=0.6)
    left = VGroup(k.label(line1, 90, k.INK, bold=True), k.label(line2, 90, k.GOLD, bold=True))
    left.arrange(DOWN, aligned_edge=LEFT, buff=0.2).scale_to_fit_width(5.8).to_edge(LEFT, buff=0.75).shift(UP * 0.1)
    sub = k.label(sub_text, 40, k.ACCENT, bold=True).next_to(left, DOWN, aligned_edge=LEFT, buff=0.45)
    if sub.width > 6.2:
        sub.scale_to_fit_width(6.2)
    colors = [k.ACCENT, k.PURPLE, k.GOLD, k.PINK, k.GREEN]
    bars = VGroup()
    for hs in ([0.5, 0.5, 0.3, 0.2, 0.15], [0.5, 0.5, 0.7, 1.2, 0.15], [0.5, 0.5, 1.1, 2.6, 0.15]):
        col = VGroup(*[Rectangle(width=1.2, height=h, stroke_width=2, stroke_color=k.BG).set_fill(c, 0.9)
                       for h, c in zip(hs, colors)]).arrange(UP, buff=0)
        bars.add(col)
    bars.arrange(RIGHT, buff=0.35, aligned_edge=DOWN).move_to(RIGHT * 3.9 + DOWN * 0.3)
    rot = k.label("context rot", 34, k.PINK, bold=True).next_to(bars, UP, buff=0.3).align_to(bars, RIGHT)
    sc.add(tag, left, sub, bars, rot)
