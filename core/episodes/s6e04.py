"""
Series "Ôn thi CCAR-P", tập 4: Mảng 1 · Hệ thống nhiều agent và điều phối —
cái giá token (≈15×) và lợi ích (ngữ cảnh sạch, song song), một lần chạy research
orchestrator–subagent, bốn câu kiểm tra mức phù hợp, giao việc bốn phần, điều chỉnh
công sức, ba cách kết nối agent, bốn vấn đề khi chạy thật và cách đánh giá.
Tình huống xuyên suốt: khách sạn Sen Vàng (bản Anh: Golden Lotus).

Kịch bản: s6e04_vi.txt và s6e04_en.txt cùng 148 câu, cùng ranh giới đoạn nên dùng chung BOARD.
Bản Anh: s6e04_en.py gọi lại từng cảnh với lang="en". Dùng lại hàm phụ của s6e01 và s6e03.
Mỗi cảnh ít nhất ba câu dài: cảnh ngắn hơn tổng thời lượng / 81 thì cảnh SAU nó bị gộp mất.
"""
from __future__ import annotations

import sys
from pathlib import Path

from manim import (
    DOWN, LEFT, RIGHT, UP, Create, DashedVMobject, FadeIn, FadeOut, GrowArrow, GrowFromEdge,
    Indicate, Line, Rectangle, RoundedRectangle, VGroup, Write,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _kit import bubble, card, check, heading  # noqa: E402
import s6e01 as _e1  # noqa: E402
import s6e03 as _e3  # noqa: E402

_tr, _box, _question, _mark, _wipe = _e1._tr, _e1._box, _e1._question, _e1._mark, _e1._wipe
_arr, _xmark, _captioner, _notes = _e3._arr, _e3._xmark, _e3._captioner, _e3._notes

BOARD = [(0, "series_open"), (2, "the_question"), (5, "token_cost"), (12, "why_works"), (20, "research_run"),
         (35, "fit_check"), (47, "fit_cases"), (51, "bad_fits"), (55, "vague_brief"), (61, "full_brief"),
         (67, "effort"), (74, "topologies"), (81, "production"), (93, "evals"), (97, "recap"),
         (105, "q1"), (116, "q2"), (125, "q3"), (137, "q4"), (145, "closing")]


def _city(lang, vi):
    """Tên thành phố: bản Anh bỏ dấu."""
    return vi if lang == "vi" else {"Đà Nẵng": "Da Nang", "Quy Nhơn": "Quy Nhon", "Phú Quốc": "Phu Quoc",
                                    "Hạ Long": "Ha Long"}[vi]


# ── Mở đầu ───────────────────────────────────────────────────
def series_open(sc, s, k, lang="vi"):
    t = _tr(lang)
    code = k.label("CCAR-P", 84, k.GOLD, bold=True).move_to(UP * 2.2)
    ep = k.label(t("Tập 4 · Hệ thống nhiều agent và điều phối", "Episode 4 · Multi-agent systems and orchestration"), 34, k.INK,
                 max_width=12.6)
    ep.next_to(code, DOWN, buff=0.35)
    sc.run(Write(code), FadeIn(ep), run_time=0.9)
    sc.wait_until(sc.at(1))
    steps = VGroup()
    for i, (vi, en, _a, _b, c) in enumerate(_e3._RUNGS):
        b = _box(k, t(vi, en).split(" · ")[1], None, getattr(k, c), w=3.0, h=0.8, size=22)
        b.move_to(RIGHT * (i - 1) * 3.6 + DOWN * (1.3 - i * 0.5))
        steps.add(b)
    arrows = VGroup(*[_arr(k, steps[i].get_right(), steps[i + 1].get_left(), k.MUTED, 3) for i in range(2)])
    cap = k.label(t("Tập 3: thang ba bậc", "Episode 3: the three-rung ladder"), 24, k.MUTED).move_to(DOWN * 2.6)
    sc.run(*[FadeIn(b, shift=UP * 0.1) for b in steps], *[GrowArrow(a) for a in arrows], FadeIn(cap), run_time=0.8)


def the_question(sc, s, k, lang="vi"):
    t = _tr(lang)
    heading(sc, k, t("Một agent → nhiều agent", "One agent → many agents"))
    one = _box(k, "Agent", None, k.PINK, w=2.2, h=0.9, size=26).move_to(LEFT * 4.2 + UP * 1.2)
    lead = _box(k, t("Agent dẫn", "Lead agent"), None, k.ORANGE, w=2.6, h=0.9, size=24).move_to(RIGHT * 3.0 + UP * 1.9)
    subs = VGroup(*[_box(k, f"Sub {i + 1}", None, k.PURPLE, w=1.6, h=0.7, size=20) for i in range(3)]).arrange(RIGHT, buff=0.3)
    subs.move_to(RIGHT * 3.0 + UP * 0.3)
    links = VGroup(*[_arr(k, lead.get_bottom(), x.get_top(), k.MUTED, 3) for x in subs])
    mid = _arr(k, one.get_right() + RIGHT * 0.2, LEFT * 0.4 + UP * 1.2, k.MUTED, 5)
    sc.run(FadeIn(one), run_time=0.3)
    sc.run(GrowArrow(mid), FadeIn(lead), *[GrowArrow(a) for a in links], FadeIn(subs), run_time=0.7)
    sc.wait_until(sc.at(1))
    tag = k.label(t("Đề kiểm tra 3 điều", "The exam checks 3 things"), 26, k.GOLD, bold=True).move_to(DOWN * 1.0)
    sc.run(FadeIn(tag), run_time=0.3)
    sc.wait_until(sc.at(2))
    qs = VGroup(*[card(k, x, c, 22, 18, min_w=3.8) for x, c in (
        (t("Vì sao làm tốt hơn?", "Why do they do better?"), k.GREEN),
        (t("Khi nào đáng chi phí?", "When is it worth the cost?"), k.GOLD),
        (t("Giao việc + kiểm soát ra sao?", "How to brief + control?"), k.ACCENT))]).arrange(RIGHT, buff=0.35)
    qs.move_to(DOWN * 2.3)
    for q in qs:
        sc.run(FadeIn(q, shift=UP * 0.1), run_time=0.3)


# ── Cái giá và lợi ích ───────────────────────────────────────
def token_cost(sc, s, k, lang="vi"):
    t = _tr(lang)
    heading(sc, k, t("Cái giá: token", "The price: tokens"))
    src = k.label(t("số liệu Anthropic · tính năng research", "Anthropic data · research feature"), 20, k.MUTED).move_to(UP * 2.6)
    sc.run(FadeIn(src), run_time=0.3)
    unit, x0 = 0.5, -3.3
    rows = [(t("Chat", "Chat"), 1, "1×", k.ACCENT, 1.6), (t("Một agent", "One agent"), 4, "≈ 4×", k.GOLD, 0.6),
            ("Multi-agent", 15, "≈ 15×", k.PINK, -0.4)]
    for i, (name, v, val, color, y) in enumerate(rows):
        sc.wait_until(sc.at(1 + i))
        lab = k.label(name, 24, k.INK, bold=True).move_to(UP * y).align_to(LEFT * 6.5, LEFT)
        bar = Rectangle(width=unit * v, height=0.55, stroke_width=0).set_fill(color, 0.85)
        bar.move_to(RIGHT * (x0 + unit * v / 2) + UP * y)
        num = k.label(val, 26, color, bold=True).next_to(bar, RIGHT, buff=0.2)
        sc.run(FadeIn(lab), GrowFromEdge(bar, LEFT), FadeIn(num), run_time=0.6)
    sc.wait_until(sc.at(4))
    big = k.label("+90,2%" if lang == "vi" else "+90.2%", 54, k.GREEN, bold=True).move_to(LEFT * 3.8 + DOWN * 1.9)
    sc.run(Write(big), run_time=0.5)
    sc.wait_until(sc.at(5))
    who = k.label(t("Opus 4 dẫn + subagent Sonnet 4  >  một agent Opus 4 · eval research nội bộ",
                    "Opus 4 lead + Sonnet 4 subagents  >  one Opus 4 agent · internal research eval"),
                  20, k.INK, width_chars=34).next_to(big, RIGHT, buff=0.5)
    sc.run(FadeIn(who), run_time=0.4)
    sc.wait_until(sc.at(6))
    say = _captioner(sc, k)
    say(t("phép đánh đổi: chất lượng ↑ · trả bằng token", "a trade: quality ↑ · paid for in tokens"), k.GOLD)


def why_works(sc, s, k, lang="vi"):
    t = _tr(lang)
    heading(sc, k, t("Lợi ích đến từ đâu?", "Where does the gain come from?"))
    sc.wait_until(sc.at(1))
    lt = k.label(t("MỘT AGENT · MỘT NGỮ CẢNH", "ONE AGENT · ONE CONTEXT"), 22, k.PINK, bold=True).move_to(LEFT * 3.6 + UP * 2.5)
    ctx = RoundedRectangle(corner_radius=0.15, width=4.6, height=3.4, color=k.PINK, stroke_width=3).set_fill(k.PINK, 0.06)
    ctx.move_to(LEFT * 3.6 + DOWN * 0.1)
    sc.run(FadeIn(lt), Create(ctx), run_time=0.5)
    sc.wait_until(sc.at(2))
    piles = VGroup()
    for i in range(8):
        w = 3.9 - (i % 3) * 0.6
        r = Rectangle(width=w, height=0.26, stroke_width=0).set_fill(k.MUTED if i % 2 else k.PINK, 0.55)
        r.move_to(ctx.get_bottom() + UP * (0.3 + i * 0.36)).align_to(ctx, LEFT).shift(RIGHT * 0.3)
        piles.add(r)
    for p in piles:
        sc.run(FadeIn(p, shift=DOWN * 0.15), run_time=0.12)
    note = k.label(t("dồn lại · tuần tự · đầy nhiễu", "piles up · sequential · noisy"), 20, k.PINK).next_to(ctx, DOWN, buff=0.2)
    sc.run(FadeIn(note), run_time=0.3)
    sc.wait_until(sc.at(3))
    rt = k.label(t("AGENT DẪN + SUBAGENT", "LEAD + SUBAGENTS"), 22, k.GREEN, bold=True).move_to(RIGHT * 3.6 + UP * 2.5)
    lead = _box(k, t("Agent dẫn", "Lead"), None, k.ORANGE, w=2.4, h=0.75, size=22).move_to(RIGHT * 3.6 + UP * 1.55)
    subs = VGroup()
    for i in range(3):
        box = RoundedRectangle(corner_radius=0.12, width=1.3, height=1.5, color=k.GREEN, stroke_width=3).set_fill(k.GREEN, 0.08)
        lab = k.label(f"Sub {i + 1}", 18, k.INK, bold=True).move_to(box.get_top() + DOWN * 0.25)
        bits = VGroup(*[Rectangle(width=0.9, height=0.14, stroke_width=0).set_fill(k.GREEN, 0.5) for _ in range(2)])
        bits.arrange(DOWN, buff=0.12).next_to(lab, DOWN, buff=0.2)
        subs.add(VGroup(box, lab, bits))
    subs.arrange(RIGHT, buff=0.3).move_to(RIGHT * 3.6 + DOWN * 0.6)
    sc.run(FadeIn(rt), FadeIn(lead), *[FadeIn(x, shift=UP * 0.1) for x in subs], run_time=0.6)
    sc.wait_until(sc.at(4))
    ups = VGroup(*[_arr(k, x.get_top(), lead.get_bottom(), k.GREEN, 3) for x in subs])
    summ = k.label(t("song song · trả về tóm tắt", "in parallel · return a summary"), 20, k.GREEN).next_to(subs, DOWN, buff=0.25)
    sc.run(*[GrowArrow(a) for a in ups], FadeIn(summ), run_time=0.5)
    sc.wait_until(sc.at(5))
    sc.run(Indicate(lead, color=k.GOLD), run_time=0.6)
    sc.wait_until(sc.at(6))
    _wipe(sc)
    big = k.label("≈ 80%", 96, k.GOLD, bold=True).move_to(UP * 1.2)
    cap = k.label(t("mức chênh lệch hiệu năng được giải thích chỉ bởi lượng token",
                    "of the performance gap explained by token usage alone"), 28, k.INK, max_width=12.4).next_to(big, DOWN, buff=0.35)
    src = k.label(t("eval duyệt web của Anthropic", "Anthropic's browsing eval"), 20, k.MUTED).next_to(cap, DOWN, buff=0.2)
    sc.run(Write(big), FadeIn(cap), FadeIn(src), run_time=0.8)
    sc.wait_until(sc.at(7))
    sumc = card(k, t("nhiều agent hiệu quả chủ yếu vì dùng ĐỦ token cho bài toán",
                     "multi-agent works mostly because it spends ENOUGH tokens"), k.GREEN, 26, 60).move_to(DOWN * 2.6)
    sc.run(FadeIn(sumc, shift=UP * 0.1), run_time=0.4)


# ── Một lần chạy research ────────────────────────────────────
def research_run(sc, s, k, lang="vi"):
    t = _tr(lang)
    heading(sc, k, t("Một lần chạy research", "One research run"), 34)
    sc.wait_until(sc.at(1))
    q = bubble(k, t("“3 thành phố biển nào cho khách sạn tiếp theo?”", "“Which 3 coastal cities for our next hotel?”"),
               k.MUTED, 22, 20).move_to(LEFT * 4.7 + UP * 2.1)
    sc.run(FadeIn(q, shift=UP * 0.1), run_time=0.4)
    sc.wait_until(sc.at(2))
    lead = _box(k, t("Agent dẫn", "Lead agent"), t("lập kế hoạch", "plans the research"), k.ORANGE, w=3.0, h=1.0, size=24,
                sub_size=17).move_to(UP * 2.0)
    sc.run(GrowArrow(_arr(k, q.get_right(), lead.get_left(), k.MUTED, 3)), FadeIn(lead), run_time=0.5)
    sc.wait_until(sc.at(3))
    noself = k.label(t("không tự tìm hết", "doesn't search it all itself"), 18, k.MUTED).next_to(lead, DOWN, buff=0.12)
    sc.run(FadeIn(noself), run_time=0.3)
    sc.wait_until(sc.at(4))
    mem = _box(k, t("Bộ nhớ", "Memory"), t("kế hoạch đã lưu", "saved plan"), k.ACCENT, w=2.8, h=1.0, size=22, sub_size=17)
    mem.move_to(RIGHT * 4.6 + UP * 2.0)
    sc.run(GrowArrow(_arr(k, lead.get_right(), mem.get_left(), k.ACCENT, 3)), FadeIn(mem), run_time=0.5)
    sc.wait_until(sc.at(5))
    why = k.label(t("ngữ cảnh bị cắt → kế hoạch vẫn còn", "context trimmed → plan survives"), 18, k.ACCENT).next_to(mem, DOWN, buff=0.12)
    sc.run(FadeOut(noself), FadeIn(why), run_time=0.3)
    sc.wait_until(sc.at(6))
    names = [(t("Sub 1", "Sub 1"), t("nhu cầu du lịch", "tourism demand")),
             (t("Sub 2", "Sub 2"), t("nguồn cung đối thủ", "competitor supply")),
             (t("Sub 3", "Sub 3"), t("đất & giao thông", "land & access"))]
    subs = VGroup(*[_box(k, a, b, k.PURPLE, w=3.4, h=1.05, size=22, sub_size=18) for a, b in names]).arrange(RIGHT, buff=0.55)
    subs.move_to(DOWN * 0.15)
    downs = VGroup(*[_arr(k, lead.get_bottom() + DOWN * 0.3, x.get_top(), k.PURPLE, 3) for x in subs])
    sc.run(*[GrowArrow(a) for a in downs], *[FadeIn(x, shift=DOWN * 0.1) for x in subs], FadeOut(why), run_time=0.6)
    sc.wait_until(sc.at(8))
    own = k.label(t("mỗi sub: ngữ cảnh riêng · tool riêng", "each sub: own context · own tools"), 20, k.PURPLE).next_to(subs, DOWN, buff=0.2)
    sc.run(FadeIn(own), run_time=0.3)
    sc.wait_until(sc.at(9))
    back = k.label(t("↑ kết quả cô đọng", "↑ condensed results"), 20, k.GREEN, bold=True).move_to(LEFT * 5.0 + UP * 0.95)
    sc.run(*[Indicate(x, color=k.GREEN) for x in subs], FadeIn(back), run_time=0.6)
    sc.wait_until(sc.at(10))
    more = k.label(t("cần tìm thêm? → giao thêm việc", "more research? → hand out more"), 20, k.ORANGE, bold=True)
    more.move_to(RIGHT * 4.6 + UP * 0.95)
    sc.run(FadeIn(more), Indicate(lead, color=k.ORANGE), run_time=0.5)
    sc.wait_until(sc.at(11))
    loop = k.label(t("= vòng lặp", "= the loop"), 20, k.ORANGE).next_to(more, DOWN, buff=0.08)
    sc.run(FadeIn(loop), run_time=0.3)
    sc.wait_until(sc.at(12))
    cite = _box(k, t("Bước trích nguồn", "Citation step"), t("nguồn cho từng nhận định", "a source for every claim"),
                k.GOLD, w=4.0, h=1.0, size=22, sub_size=17).move_to(LEFT * 2.6 + DOWN * 2.3)
    sc.run(FadeOut(own), FadeIn(cite, shift=UP * 0.1), run_time=0.4)
    sc.wait_until(sc.at(13))
    rep = _box(k, t("Báo cáo kèm nguồn", "Report with sources"), None, k.GREEN, w=3.8, h=1.0, size=24).move_to(RIGHT * 2.6 + DOWN * 2.3)
    sc.run(GrowArrow(_arr(k, cite.get_right(), rep.get_left(), k.GREEN, 3)), FadeIn(rep), run_time=0.5)
    sc.wait_until(sc.at(14))
    fast = k.label(t("song song: −90% thời gian research", "parallel: −90% research time"), 24, k.GREEN, bold=True).move_to(DOWN * 3.4)
    sc.run(FadeIn(fast, shift=UP * 0.1), run_time=0.4)


# ── Có đáng không? ───────────────────────────────────────────
def fit_check(sc, s, k, lang="vi"):
    t = _tr(lang)
    heading(sc, k, t("Có đáng không? Bốn câu kiểm tra", "Worth it? Four checks"), 34)
    price = k.label(t("≈ 15× token", "≈ 15× tokens"), 26, k.PINK, bold=True).to_corner(UP + RIGHT, buff=0.5).shift(DOWN * 0.7)
    sc.run(FadeIn(price), run_time=0.3)
    ys = [1.75, 0.55, -0.65, -1.85]
    qtexts = [t("Kết quả giá trị cao?", "High-value result?"), t("Làm song song được?", "Parallelizable?"),
              t("Chung ngữ cảnh / phụ thuộc chặt?", "Shared context / tight deps?"),
              t("Vượt một cửa sổ ngữ cảnh?", "More than one context window?")]
    qs = [card(k, f"{i + 1}. {x}", k.MUTED, 22, 34, min_w=5.8, pad=0.3).move_to(LEFT * 3.4 + UP * y)
          for i, (x, y) in enumerate(zip(qtexts, ys))]

    def ans(word, text, color, y, x=3.6):
        c = card(k, text, color, 20, 30, min_w=5.0, pad=0.3).move_to(RIGHT * x + UP * y)
        a = _arr(k, LEFT * 0.55 + UP * y, c.get_left(), color, 3)
        lab = k.label(word, 16, color, bold=True).next_to(a, UP, buff=0.04)
        return VGroup(a, lab, c)

    no, yes, notyet = t("không", "no"), t("có", "yes"), t("chưa", "not yet")
    plan = [(3, 4, no, t("1 agent / workflow · rẻ, đơn giản", "1 agent / workflow · cheaper"), k.GOLD),
            (5, 6, no, t("ở lại 1 agent", "stay with 1 agent"), k.GOLD),
            (7, 8, yes, t("giẫm chân nhau → 1 agent", "they collide → 1 agent"), k.GOLD),
            (9, 10, yes, t("hợp multi-agent ✓", "multi-agent fits ✓"), k.GREEN)]
    for i, (qa, aa, word, text, color) in enumerate(plan):
        sc.wait_until(sc.at(qa))
        sc.run(FadeIn(qs[i], shift=RIGHT * 0.1), run_time=0.3)
        sc.wait_until(sc.at(aa))
        sc.run(FadeIn(ans(word, text, color, ys[i]), shift=LEFT * 0.1), run_time=0.4)
    sc.wait_until(sc.at(11))
    later = ans(notyet, t("có thể · chứng minh bằng eval trước", "maybe · prove it with evals first"), k.ORANGE, ys[3] - 1.2)
    sc.run(FadeIn(later, shift=LEFT * 0.1), run_time=0.4)


def fit_cases(sc, s, k, lang="vi"):
    t = _tr(lang)
    heading(sc, k, t("Thử với ba việc ở Sen Vàng", "Three Golden Lotus jobs"), 34)
    cases = [(1, t("Nghiên cứu thị trường cho vị trí khách sạn mới", "Market research for a new hotel site"),
              "Multi-agent ✓", k.GREEN, t("giá trị cao · song song · nhiều nguồn", "high value · parallel · many sources")),
             (2, t("Tái cấu trúc module đặt phòng gắn kết chặt", "Refactor a tightly coupled booking module"),
              t("Một agent", "One agent"), k.GOLD, t("mọi thay đổi đụng phần khác", "every change touches the rest")),
             (3, t("Trả lời câu hỏi Wi-Fi của khách", "Answer a guest's Wi-Fi question"),
              t("Một lần gọi", "One call"), k.ACCENT, t("không cần agent nào", "no agent needed"))]
    for i, (at, text, name, color, why) in enumerate(cases):
        sc.wait_until(sc.at(at))
        y = 1.6 - i * 1.6
        c = card(k, text, k.MUTED, 22, 34, bold=False, min_w=6.6, pad=0.35).move_to(LEFT * 2.9 + UP * y)
        r = card(k, name, color, 24, 20, min_w=3.4, pad=0.35).move_to(RIGHT * 4.6 + UP * y)
        w = k.label(why, 18, color, max_width=4.2).next_to(r, DOWN, buff=0.1)
        sc.run(FadeIn(c, shift=RIGHT * 0.1), run_time=0.3)
        sc.run(GrowArrow(_arr(k, c.get_right(), r.get_left(), color, 3)), FadeIn(r), FadeIn(w), run_time=0.4)


def bad_fits(sc, s, k, lang="vi"):
    t = _tr(lang)
    heading(sc, k, t("Ba trường hợp KHÔNG hợp", "Three clear misfits"), 36)
    src = k.label(t("Anthropic nêu rõ", "named by Anthropic"), 20, k.MUTED).move_to(UP * 2.6)
    sc.run(FadeIn(src), run_time=0.3)
    items = [t("Mọi agent cần chung một ngữ cảnh · phụ thuộc nhau nhiều", "Agents need one shared context · heavy dependencies"),
             t("Phần lớn việc lập trình · ít phần song song thật", "Most coding · few truly parallel parts"),
             t("Cần phối hợp theo thời gian thực", "Real-time coordination between agents")]
    for i, text in enumerate(items):
        sc.wait_until(sc.at(1 + i))
        row = VGroup(_xmark(k, 0.4), card(k, text, k.PINK, 24, 52, min_w=10.4, pad=0.4)).arrange(RIGHT, buff=0.4)
        row.move_to(UP * (1.2 - i * 1.5))
        sc.run(FadeIn(row, shift=RIGHT * 0.1), run_time=0.4)


# ── Giao việc ────────────────────────────────────────────────
def vague_brief(sc, s, k, lang="vi"):
    t = _tr(lang)
    heading(sc, k, t("Giao việc cho subagent", "Briefing a subagent"))
    say = _captioner(sc, k)
    sc.wait_until(sc.at(1))
    say(t("giao việc mơ hồ = một trong những nguồn lỗi lớn nhất", "a vague brief = one of the biggest failure sources"), k.PINK)
    sc.wait_until(sc.at(2))
    brief = bubble(k, t("“Tìm hiểu du lịch ở các thành phố biển.”", "“Research tourism in coastal cities.”"), k.MUTED, 44, 26)
    brief.move_to(UP * 2.2)
    sc.run(FadeIn(brief, shift=UP * 0.1), run_time=0.4)
    sc.wait_until(sc.at(3))
    subs = VGroup(*[_box(k, f"Sub {i + 1}", None, k.PURPLE, w=2.2, h=0.75, size=22) for i in range(3)]).arrange(RIGHT, buff=1.8)
    subs.move_to(UP * 0.7)
    dn = _box(k, _city(lang, "Đà Nẵng"), None, k.PINK, w=3.0, h=0.8, size=22).move_to(LEFT * 3.6 + DOWN * 1.0)
    qn = DashedVMobject(RoundedRectangle(corner_radius=0.15, width=3.0, height=0.8, color=k.MUTED, stroke_width=3), num_dashes=30)
    qn.move_to(RIGHT * 0.4 + DOWN * 1.0)
    qn_l = k.label(_city(lang, "Quy Nhơn") + " ?", 22, k.MUTED, bold=True).move_to(qn)
    a1 = _arr(k, subs[0].get_bottom(), dn.get_top() + LEFT * 0.4, k.PINK, 3)
    a2 = _arr(k, subs[1].get_bottom(), dn.get_top() + RIGHT * 0.4, k.PINK, 3)
    sc.run(FadeIn(subs[:2]), FadeIn(dn), GrowArrow(a1), GrowArrow(a2), run_time=0.5)
    dup = k.label(t("làm trùng", "duplicated"), 20, k.PINK, bold=True).next_to(dn, DOWN, buff=0.12)
    miss = k.label(t("không ai tìm", "nobody covers it"), 20, k.MUTED, bold=True).next_to(qn, DOWN, buff=0.12)
    sc.run(Create(qn), FadeIn(qn_l), FadeIn(dup), FadeIn(miss), run_time=0.5)
    sc.wait_until(sc.at(4))
    raw = _box(k, t("40 trang văn bản thô", "40 pages of raw text"), None, k.GOLD, w=3.6, h=0.8, size=20)
    raw.move_to(RIGHT * 4.4 + DOWN * 1.0)
    sc.run(FadeIn(subs[2]), GrowArrow(_arr(k, subs[2].get_bottom(), raw.get_top(), k.GOLD, 3)), FadeIn(raw), run_time=0.4)
    sc.wait_until(sc.at(5))
    say(t("làm trùng · bỏ sót · tìm sai thứ", "duplicated · gaps · wrong target"), k.GOLD)


_BRIEF = [  # (tiêu đề vi, en, nội dung vi, en, màu)
    ("1 · MỤC TIÊU", "1 · OBJECTIVE", "Lượng khách quốc tế đến Quy Nhơn, Phú Quốc, Hạ Long · 3 năm gần nhất",
     "International arrivals for Quy Nhon, Phu Quoc, Ha Long · last 3 years", "ORANGE"),
    ("2 · ĐỊNH DẠNG ĐẦU RA", "2 · OUTPUT FORMAT", "Bảng: thành phố · năm · lượt khách · URL nguồn + tóm tắt 3 dòng",
     "Table: city · year · arrivals · source URL + 3-line summary", "ACCENT"),
    ("3 · TOOL & NGUỒN", "3 · TOOLS & SOURCES", "Tìm web · ưu tiên số liệu thống kê chính thức hơn blog",
     "Web search · prefer official statistics over blogs", "GREEN"),
    ("4 · GIỚI HẠN", "4 · BOUNDARIES", "Không làm nguồn cung khách sạn (Sub 2 làm) · dừng ở ~15 lần gọi tool",
     "Not hotel supply (Sub 2 does it) · stop at ~15 tool calls", "PINK"),
]


def full_brief(sc, s, k, lang="vi"):
    t = _tr(lang)
    heading(sc, k, t("Bản giao việc đầy đủ: bốn phần", "A complete brief: four parts"), 34)
    cells = []
    for i, (hv, he, bv, be, c) in enumerate(_BRIEF):
        color = getattr(k, c)
        box = RoundedRectangle(corner_radius=0.18, width=6.0, height=2.1, color=color, stroke_width=3).set_fill(color, 0.1)
        head = k.label(t(hv, he), 22, color, bold=True).move_to(box.get_top() + DOWN * 0.35)
        body = k.label(t(bv, be), 20, k.INK, width_chars=40, max_width=5.5).next_to(head, DOWN, buff=0.2)
        cells.append(VGroup(box, head, body))
    grid = VGroup(*cells).arrange_in_grid(rows=2, cols=2, buff=(0.35, 0.3)).move_to(DOWN * 0.15)
    for i, c in enumerate(cells):
        sc.wait_until(sc.at([1, 2, 3, 4][i]))
        sc.run(FadeIn(c, shift=UP * 0.1), run_time=0.4)
    sc.wait_until(sc.at(5))
    word = k.label(t("mục tiêu · đầu ra · công cụ · giới hạn", "objective · output · tools · boundaries"), 26, k.GOLD, bold=True)
    word.next_to(grid, DOWN, buff=0.3)
    sc.run(FadeIn(word), run_time=0.4)


def effort(sc, s, k, lang="vi"):
    t = _tr(lang)
    heading(sc, k, t("Công sức theo độ phức tạp", "Scale effort to complexity"), 34)
    say = _captioner(sc, k)
    sc.wait_until(sc.at(1))
    say(t("agent không giỏi tự đo công sức một việc cần", "agents are bad at judging the effort a job needs"), k.PINK)
    sc.wait_until(sc.at(2))
    say(t("→ ghi quy tắc rõ ràng trong prompt của agent dẫn", "→ write clear rules into the lead agent's prompt"), k.GREEN)
    sc.wait_until(sc.at(3))
    xs = [-4.7, -1.6, 0.5, 4.0]
    heads = [t("Loại câu hỏi", "Question type"), t("Số agent", "Agents"), t("Gọi tool", "Tool calls"),
             t("Ví dụ ở Sen Vàng", "Golden Lotus example")]
    hdr = VGroup(*[k.label(h, 22, k.MUTED, bold=True).move_to(RIGHT * x + UP * 2.3) for h, x in zip(heads, xs)])
    rule = Line(LEFT * 6.6 + UP * 1.95, RIGHT * 6.6 + UP * 1.95, color=k.MUTED, stroke_width=2).set_opacity(0.6)
    sc.run(FadeIn(hdr), Create(rule), run_time=0.4)
    rows = [(t("Dữ kiện đơn giản", "Simple fact"), "1", "3–10", t("khoảng cách sân bay – khách sạn ở Quy Nhơn",
                                                                   "airport–hotel distance in Quy Nhon"), k.GREEN),
            (t("So sánh trực tiếp", "Direct comparison"), "2–4", t("10–15 / agent", "10–15 each"),
             t("công suất phòng ở hai thành phố", "room capacity in two cities"), k.GOLD),
            (t("Nghiên cứu phức tạp", "Complex research"), "> 10", t("tùy nhu cầu", "as needed"),
             t("ba địa điểm khách sạn tiếp theo · chia vai rõ", "next three hotel sites · clear roles"), k.PINK)]
    for i, (a, b, c, d, color) in enumerate(rows):
        sc.wait_until(sc.at(4 + i))
        y = 1.3 - i * 1.25
        cells = VGroup(k.label(a, 22, color, bold=True, max_width=2.9).move_to(RIGHT * xs[0] + UP * y),
                       k.label(b, 26, k.INK, bold=True).move_to(RIGHT * xs[1] + UP * y),
                       k.label(c, 22, k.INK, max_width=2.0).move_to(RIGHT * xs[2] + UP * y),
                       k.label(d, 20, k.MUTED, width_chars=24, max_width=4.4).move_to(RIGHT * xs[3] + UP * y))
        sc.run(FadeIn(cells, shift=UP * 0.08), run_time=0.4)


# ── Ba cách kết nối ──────────────────────────────────────────
def topologies(sc, s, k, lang="vi"):
    t = _tr(lang)
    heading(sc, k, t("Ba cách kết nối các agent", "Three ways to connect agents"), 34)
    xs = [-4.5, 0.0, 4.5]

    def node(text, color, pos, w=1.3):
        return _box(k, text, None, color, w=w, h=0.6, size=18).move_to(pos)

    def panel(x, title, color):
        box = RoundedRectangle(corner_radius=0.2, width=4.1, height=4.6, color=color, stroke_width=3).set_fill(color, 0.06)
        box.move_to(RIGHT * x + DOWN * 0.25)
        ttl = k.label(title, 20, color, bold=True, max_width=3.8).move_to(box.get_top() + DOWN * 0.35)
        return box, ttl

    sc.wait_until(sc.at(1))
    b1, t1 = panel(xs[0], "ORCHESTRATOR · SUBAGENT", k.GREEN)
    ld = node(t("Dẫn", "Lead"), k.ORANGE, RIGHT * xs[0] + UP * 1.0, 1.5)
    ss = VGroup(*[node(f"S{i + 1}", k.PURPLE, RIGHT * (xs[0] + (i - 1) * 1.25) + DOWN * 0.4, 1.0) for i in range(3)])
    ar = VGroup(*[_arr(k, ld.get_bottom(), x.get_top(), k.MUTED, 3) for x in ss])
    d1 = k.label(t("điều khiển tập trung, song song", "central control, parallel"), 18, k.INK, width_chars=20).move_to(
        RIGHT * xs[0] + DOWN * 1.45)
    sc.run(Create(b1), FadeIn(t1), FadeIn(ld), FadeIn(ss), *[GrowArrow(a) for a in ar], FadeIn(d1), run_time=0.7)
    sc.wait_until(sc.at(2))
    u1 = k.label(t("research, phân tích rộng", "research, broad analysis"), 18, k.GREEN, bold=True, width_chars=20)
    u1.move_to(RIGHT * xs[0] + DOWN * 2.1)
    sc.run(FadeIn(u1), run_time=0.3)
    sc.wait_until(sc.at(3))
    b2, t2 = panel(xs[1], t("CHUYỂN GIAO TUẦN TỰ", "SEQUENTIAL HANDOFF"), k.GOLD)
    chain = VGroup(*[node(x, k.GOLD, RIGHT * xs[1] + UP * (1.1 - i * 0.95), 1.4) for i, x in enumerate("ABC")])
    car = VGroup(*[_arr(k, chain[i].get_bottom(), chain[i + 1].get_top(), k.GOLD, 3) for i in range(2)])
    d2 = k.label(t("đầu ra → đầu vào agent sau · dễ lần vết", "output feeds the next · easy to trace"), 18, k.INK,
                 width_chars=22).move_to(RIGHT * xs[1] + DOWN * 1.75)
    sc.run(Create(b2), FadeIn(t2), FadeIn(chain), *[GrowArrow(a) for a in car], FadeIn(d2), run_time=0.7)
    sc.wait_until(sc.at(4))
    b3, t3 = panel(xs[2], t("NGANG HÀNG · A2A", "PEER · A2A"), k.PINK)
    pts = [RIGHT * xs[2] + UP * 1.0, RIGHT * (xs[2] - 1.1) + DOWN * 0.5, RIGHT * (xs[2] + 1.1) + DOWN * 0.5]
    peers = VGroup(*[node(f"A{i + 1}", k.PINK, p, 1.0) for i, p in enumerate(pts)])
    mesh = VGroup(*[Line(peers[i].get_center(), peers[j].get_center(), color=k.PINK, stroke_width=3).set_opacity(0.6)
                    for i, j in ((0, 1), (1, 2), (0, 2))])
    d3 = k.label(t("nói chuyện trực tiếp · linh hoạt · khó kiểm soát nhất", "talk directly · flexible · hardest to control"),
                 18, k.INK, width_chars=22).move_to(RIGHT * xs[2] + DOWN * 1.75)
    sc.run(Create(b3), FadeIn(t3), Create(mesh), FadeIn(peers), FadeIn(d3), run_time=0.7)
    sc.wait_until(sc.at(5))
    pick = k.label(t("kiểm soát + lần vết + song song → orchestrator–subagent",
                     "control + tracing + parallel → orchestrator–subagent"), 24, k.GREEN, bold=True, max_width=12.6)
    pick.move_to(DOWN * 3.15)
    sc.run(b1.animate.set_stroke(width=6).set_fill(k.GREEN, 0.15), FadeIn(pick), run_time=0.5)
    sc.wait_until(sc.at(6))
    a2a = k.label(t("A2A: nói kỹ ở bài 3.7", "A2A: more in lesson 3.7"), 18, k.MUTED).next_to(b3, UP, buff=0.12).align_to(b3, RIGHT)
    sc.run(FadeIn(a2a), run_time=0.3)


# ── Vận hành thật ────────────────────────────────────────────
_PROD = [  # (vấn đề vi, en, cách xử lý vi, en)
    ("Lỗi cộng dồn trong lần chạy dài có trạng thái", "Errors compound in long stateful runs",
     "Checkpoint: chạy tiếp, không chạy lại · báo agent tool lỗi", "Checkpoints: resume, don't restart · tell the agent which tool failed"),
    ("Cùng đầu vào, mỗi lần một đường khác", "Same input, a different path each run",
     "Trace đầy đủ quyết định + lần gọi tool", "Full tracing of decisions + tool calls"),
    ("Triển khai bản mới khi agent đang chạy dở", "Updates land while agents are mid-run",
     "Rainbow deploy: chạy song song cũ + mới, chuyển dần", "Rainbow deploy: old + new side by side, shift gradually"),
    ("Agent dẫn chờ subagent chậm nhất", "Lead waits for the slowest subagent",
     "Chấp nhận lúc này · sau này chạy bất đồng bộ", "Accept it now · async execution later"),
]


def production(sc, s, k, lang="vi"):
    t = _tr(lang)
    heading(sc, k, t("Vận hành thật: bốn vấn đề", "In production: four problems"), 34)
    sc.wait_until(sc.at(1))
    hp = k.label(t("VẤN ĐỀ", "PROBLEM"), 20, k.PINK, bold=True).move_to(LEFT * 3.5 + UP * 2.5)
    hf = k.label(t("CÁCH XỬ LÝ", "FIX"), 20, k.GREEN, bold=True).move_to(RIGHT * 3.5 + UP * 2.5)
    sc.run(FadeIn(hp), FadeIn(hf), run_time=0.3)
    beats = [(2, 4), (6, 7), (8, 9), (10, 11)]
    for i, ((pv, pe, fv, fe), (pa, fa)) in enumerate(zip(_PROD, beats)):
        y = 1.65 - i * 1.3
        p = card(k, t(pv, pe), k.PINK, 20, 34, bold=False, min_w=6.0, pad=0.3).move_to(LEFT * 3.5 + UP * y)
        f = card(k, t(fv, fe), k.GREEN, 20, 34, bold=False, min_w=6.0, pad=0.3).move_to(RIGHT * 3.5 + UP * y)
        sc.wait_until(sc.at(pa))
        sc.run(FadeIn(p, shift=RIGHT * 0.1), run_time=0.35)
        if i == 0:
            sc.wait_until(sc.at(3))
            lost = k.label(t("bước 40 lỗi ≠ mất 39 bước trước", "a failure at step 40 ≠ losing 39 steps"), 18, k.PINK)
            lost.next_to(p, DOWN, buff=0.06)
            sc.run(FadeIn(lost), run_time=0.3)
        sc.wait_until(sc.at(fa))
        anims = [GrowArrow(_arr(k, p.get_right(), f.get_left(), k.GREEN, 3)), FadeIn(f)]
        if i == 0:
            anims.append(FadeOut(lost))
        sc.run(*anims, run_time=0.4)


def evals(sc, s, k, lang="vi"):
    t = _tr(lang)
    heading(sc, k, t("Đánh giá hệ thống multi-agent", "Evaluating a multi-agent system"), 34)
    sc.wait_until(sc.at(1))
    small = card(k, t("Bắt đầu nhỏ: ~20 câu hỏi thật", "Start small: ~20 real questions"), k.GOLD, 26, 30).move_to(LEFT * 3.4 + UP * 1.7)
    why = k.label(t("thay đổi ban đầu tác động lớn", "early changes have big impact"), 20, k.MUTED).next_to(small, DOWN, buff=0.15)
    sc.run(FadeIn(small, shift=UP * 0.1), FadeIn(why), run_time=0.4)
    sc.wait_until(sc.at(2))
    out = card(k, t("Chấm KẾT QUẢ, không chấm đường đi", "Grade the OUTCOME, not the path"), k.GREEN, 26, 30).move_to(RIGHT * 3.4 + UP * 1.7)
    sc.run(FadeIn(out, shift=UP * 0.1), run_time=0.4)
    sc.wait_until(sc.at(3))
    judge = _box(k, t("LLM chấm theo rubric", "LLM judge with a rubric"), None, k.ACCENT, w=4.6, h=0.8, size=24).move_to(DOWN * 0.3)
    crit = [t("độ chính xác", "accuracy"), t("trích nguồn", "citations"), t("độ đầy đủ", "completeness"),
            t("chất lượng nguồn", "source quality"), t("dùng tool hiệu quả", "tool efficiency")]
    chips = VGroup(*[card(k, c, k.ACCENT, 20, 18, bold=False, pad=0.25) for c in crit]).arrange(RIGHT, buff=0.2)
    chips.next_to(judge, DOWN, buff=0.3)
    if chips.width > 12.8:
        chips.scale_to_fit_width(12.8)
    human = k.label(t("+ người thử nghiệm → bắt được hầu hết vấn đề", "+ human testers → catch most problems"), 24, k.GREEN,
                    bold=True).next_to(chips, DOWN, buff=0.35)
    sc.run(FadeIn(judge), run_time=0.3)
    sc.run(*[FadeIn(c, shift=UP * 0.08) for c in chips], run_time=0.5)
    sc.run(FadeIn(human), run_time=0.3)


def recap(sc, s, k, lang="vi"):
    t = _tr(lang)
    heading(sc, k, t("Tóm lại", "Summary"))
    items = [t("Tốt hơn nhờ nhiều token + ngữ cảnh sạch · giá ≈ 15× token", "Better via more tokens + clean contexts · costs ≈ 15×"),
             t("Chỉ dùng khi: giá trị cao · song song · không chung ngữ cảnh", "Use only if: high value · parallel · no shared context"),
             t("Giao việc đủ 4 phần · công sức theo độ khó", "Briefs with 4 parts · effort matches difficulty"),
             t("Chạy thật: checkpoint · trace · rainbow deploy · eval nhỏ mà thật",
               "Production: checkpoints · tracing · rainbow deploys · small real evals")]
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
        t("Báo cáo research liên tục có hai subagent cùng tìm giá phòng ở Phú Quốc, không ai tìm đường bay tới Quy Nhơn, và một subagent trả về cả chục trang văn bản thô. Nguyên nhân gốc khả dĩ nhất?",
          "Research reports keep showing two subagents both pricing rooms in Phu Quoc, nobody checking flights to Quy Nhon, and one subagent dumping a dozen pages of raw text. Most likely root cause?"),
        [t("Subagent dùng mô hình nhỏ hơn agent dẫn", "Subagents use a smaller model than the lead"),
         t("Subagent chạy song song thay vì lần lượt", "Subagents run in parallel, not one by one"),
         t("Bản giao việc thiếu mục tiêu, định dạng đầu ra, giới hạn", "Briefs lack an objective, output format, boundaries"),
         t("Cửa sổ ngữ cảnh của subagent quá nhỏ", "Subagent context windows are too small")],
        t("MỘT ĐÁP ÁN", "SINGLE ANSWER"))
    sc.run(FadeIn(qn), run_time=0.3)
    sc.wait_until(sc.at(1))
    sc.run(FadeIn(q), run_time=0.5)
    for i, o in enumerate(opts):
        sc.wait_until(sc.at(4 + i))
        sc.run(FadeIn(o, shift=UP * 0.1), run_time=0.3)
    sc.wait_until(sc.at(8))
    _mark(sc, k, opts, [2])
    _notes(sc, k, opts, [([], t("làm trùng · bỏ sót · văn bản thô = dấu hiệu giao việc mơ hồ",
                                "duplication · gaps · raw dumps = signs of a vague brief"), k.GREEN),
                         ([0, 1, 3], t("A, B, D: không giải thích vì sao chia việc bị chồng lấn",
                                       "A, B, D: don't explain the overlapping split"), k.PINK)], 9)


def q2(sc, s, k, lang="vi"):
    t = _tr(lang)
    qn, q, opts = _question(sc, k, 2,
        t("Việc nào dưới đây hợp nhất với một hệ thống nhiều agent?", "Which job fits a multi-agent system best?"),
        [t("Sửa lỗi trong module thanh toán gắn kết chặt", "Fix a bug in a tightly coupled payment module"),
         t("Nghiên cứu 3 thị trường mới từ nhiều nguồn độc lập", "Research 3 new markets from many independent sources"),
         t("Trả lời khách hỏi mật khẩu Wi-Fi", "Tell a guest the Wi-Fi password"),
         t("Hai agent thương lượng theo thời gian thực để chia phòng", "Two agents negotiate in real time to allocate rooms")],
        t("MỘT ĐÁP ÁN", "SINGLE ANSWER"))
    sc.run(FadeIn(qn), FadeIn(q), run_time=0.5)
    for i, o in enumerate(opts):
        sc.wait_until(sc.at(2 + i))
        sc.run(FadeIn(o, shift=UP * 0.1), run_time=0.3)
    sc.wait_until(sc.at(6))
    _mark(sc, k, opts, [1])
    _notes(sc, k, opts, [([], t("giá trị cao · phần độc lập · chạy song song được", "high value · independent parts · parallel"), k.GREEN),
                         ([0, 2, 3], t("A: lập trình phụ thuộc chặt · C: một lần gọi · D: phối hợp thời gian thực",
                                       "A: coupled coding · C: one call · D: real-time coordination"), k.PINK)], 7)


def q3(sc, s, k, lang="vi"):
    t = _tr(lang)
    qn, q, opts = _question(sc, k, 3,
        t("Research dài hay lỗi ở ~bước 40 rồi chạy lại từ đầu; cùng câu hỏi mỗi lần ra kết quả khác, không ai hiểu vì sao. Hai biện pháp nào giúp nhiều nhất?",
          "Long runs fail near step 40 and restart from scratch; the same question gives different results each run, and no one knows why. Which two measures help most?"),
        [t("Checkpoint để chạy tiếp từ chỗ lỗi", "Checkpoints to resume from the failure"),
         t("Đổi mọi agent sang mô hình lớn nhất", "Switch every agent to the largest model"),
         t("Trace đầy đủ quyết định + lần gọi tool", "Full tracing of decisions + tool calls"),
         t("Bỏ bước trích nguồn cho nhanh", "Drop the citation step to save time"),
         t("Tạo thêm subagent", "Spawn more subagents")],
        t("CHỌN HAI", "PICK TWO"), size=20)
    sc.run(FadeIn(qn), run_time=0.3)
    sc.wait_until(sc.at(1))
    sc.run(FadeIn(q), run_time=0.5)
    for i, o in enumerate(opts):
        sc.wait_until(sc.at(4 + i))
        sc.run(FadeIn(o, shift=UP * 0.1), run_time=0.3)
    sc.wait_until(sc.at(9))
    _mark(sc, k, opts, [0, 2])
    _notes(sc, k, opts, [([], t("checkpoint giữ công đã làm · trace cho thấy agent quyết định ra sao",
                                "checkpoints keep finished work · tracing shows how it decided"), k.GREEN),
                         ([1, 3, 4], t("B, E: tốn thêm, không chạm gốc · D: mất khả năng kiểm chứng",
                                       "B, E: cost more, miss the cause · D: loses verification"), k.PINK)], 10)


def q4(sc, s, k, lang="vi"):
    t = _tr(lang)
    qn = k.label(t("Q4 · TÌNH HUỐNG", "Q4 · SCENARIO"), 22, k.GOLD, bold=True).to_corner(UP + LEFT, buff=0.45)
    sc.run(FadeIn(qn), run_time=0.3)
    sc.wait_until(sc.at(1))
    ask = bubble(k, t("“Sân bay cách khách sạn ở Quy Nhơn bao xa?”", "“How far is the airport from the hotel in Quy Nhon?”"),
                 k.MUTED, 40, 24).move_to(LEFT * 2.8 + UP * 2.3)
    lead = _box(k, t("Agent dẫn", "Lead"), None, k.ORANGE, w=2.2, h=0.75, size=22).move_to(RIGHT * 4.3 + UP * 2.3)
    sc.run(FadeIn(ask, shift=UP * 0.1), FadeIn(lead), run_time=0.5)
    ten = VGroup(*[_box(k, "", None, k.PURPLE, w=0.55, h=0.45) for _ in range(10)]).arrange(RIGHT, buff=0.12)
    ten.next_to(lead, DOWN, buff=0.35).align_to(lead, RIGHT)
    sc.run(*[FadeIn(x, shift=DOWN * 0.1) for x in ten], run_time=0.6)
    sc.wait_until(sc.at(2))
    cost = k.label(t("10 subagent · chi phí đội lên", "10 subagents · costs shoot up"), 24, k.PINK, bold=True).next_to(ten, DOWN, buff=0.2)
    cost.align_to(ten, RIGHT)
    sc.run(FadeIn(cost), run_time=0.3)
    sc.wait_until(sc.at(4))
    two = k.label(t("Hai việc:", "Two fixes:"), 30, k.GOLD, bold=True).move_to(LEFT * 5.0 + DOWN * 0.3)
    sc.run(FadeIn(two), run_time=0.3)
    sc.wait_until(sc.at(5))
    f1 = card(k, t("Quy tắc công sức trong prompt agent dẫn: dữ kiện đơn giản → 1 agent, vài lần gọi tool",
                   "Effort rules in the lead prompt: simple fact → 1 agent, a few tool calls"), k.GREEN, 22, 60).move_to(DOWN * 1.2)
    sc.run(FadeIn(f1, shift=UP * 0.1), run_time=0.4)
    sc.wait_until(sc.at(6))
    f2 = card(k, t("Định tuyến câu hỏi đơn giản tới 1 agent trước khi vào hệ thống research",
                   "Route simple questions to 1 agent before the research system"), k.GREEN, 22, 60).next_to(f1, DOWN, buff=0.25)
    sc.run(FadeIn(f2, shift=UP * 0.1), run_time=0.4)
    sc.wait_until(sc.at(7))
    nope = k.label(t("mô hình lớn hơn / nhiều lần gọi tool hơn → chỉ tốn thêm", "bigger model / more tool calls → only more cost"),
                   20, k.PINK).next_to(f2, DOWN, buff=0.25)
    sc.run(FadeIn(nope), run_time=0.3)


def closing(sc, s, k, lang="vi"):
    t = _tr(lang)
    nxt = k.label(t("Tập sau: chia nhỏ bài toán phức tạp — cắt ở đâu?", "Next: breaking down complex problems — where to cut?"),
                  36, k.ACCENT, bold=True, max_width=12.8).move_to(UP * 1.8)
    sc.run(FadeIn(nxt, shift=UP * 0.2), run_time=0.5)
    sc.wait_until(sc.at(1))
    cmt = bubble(k, t("Việc nào của bạn đáng dùng nhiều agent? Để lại bình luận nhé.",
                      "Which of your jobs is worth many agents? Leave a comment."), k.GOLD, 44, 28)
    cmt.move_to(DOWN * 0.1)
    sc.run(FadeIn(cmt, shift=UP * 0.2), run_time=0.5)
    sc.wait_until(sc.at(2))
    note = k.label(t("Thông tin đề thi có thể đổi — kiểm tra hướng dẫn chính thức trước ngày thi",
                     "Exam details can change — check the official guide before test day"), 22, k.MUTED).to_edge(DOWN, buff=0.5)
    sc.run(FadeIn(note), run_time=0.4)


# ── Thumbnail 1280x720 ───────────────────────────────────────
THUMB_TEXT = {
    "vi": ("ÔN THI CCAR-P  ·  TẬP 4", "Nhiều agent:", "có đáng?", "≈15× token · giao việc 4 phần"),
    "en": ("CCAR-P EXAM PREP  ·  EP 4", "Many agents:", "worth it?", "≈15× tokens · 4-part briefs"),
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
    lead = _box(k, t("Agent dẫn", "Lead"), None, k.ORANGE, w=3.2, h=1.1, size=34).move_to(RIGHT * 3.9 + UP * 1.4)
    lead[0].set_fill(k.ORANGE, 0.3)
    subs = VGroup(*[_box(k, f"Sub {i + 1}", None, k.PURPLE, w=1.7, h=0.9, size=26) for i in range(3)]).arrange(RIGHT, buff=0.25)
    subs.move_to(RIGHT * 3.9 + DOWN * 1.0)
    for x in subs:
        x[0].set_fill(k.PURPLE, 0.3)
    arrows = VGroup(*[_arr(k, lead.get_bottom(), x.get_top(), k.INK, 5) for x in subs])
    sc.add(tag, left, sub, lead, subs, arrows)
