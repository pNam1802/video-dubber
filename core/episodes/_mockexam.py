"""
Cảnh "chữa đề thi thử" dựng từ dữ liệu, dùng chung cho các tập chữa đề (không chứa nội dung đề).

Mỗi câu là một cảnh, gồm lần lượt các phần:
  case   — (tuỳ chọn) đoạn tình huống tiếng Anh, lời giảng tiếng Việt
  stem   — đề tiếng Anh; mỗi câu giảng có thể kèm một cụm từ khoá {"en", "vi"} hiện thành thẻ bên dưới
  opts   — 4 lựa chọn tiếng Anh
  answer — đánh dấu đáp án đúng, ghi chú tiếng Việt ở cột phải
  wrong  — làm mờ từng lựa chọn sai, ghi lý do ở cột phải
  tip    — mẹo chốt lại

Dữ liệu câu hỏi (q): {"n", "domain", "case_title", "case", "stem", "options": [{"key","text"}], "answer": ["C"]}
Lời giảng (p): {"case": [str], "stem": [{"say", "en"?, "vi"?}], "opts": str,
                "answer": [{"say", "note"?}], "wrong": [{"key", "say", "note"}], "tip": {"say", "note"}}
Mỗi "say" đúng MỘT câu (scripts/build_mock_episode.py kiểm tra), nên chỉ số câu trong cảnh tính thẳng từ p.
"""
from __future__ import annotations

import textwrap

from manim import DOWN, LEFT, RIGHT, UP, UL, FadeIn, FadeOut, Indicate, RoundedRectangle, VGroup, Write

DOMAIN_VI = {
    "Solution Design and Architecture": "Thiết kế giải pháp",
    "Claude Models, Prompting, and Context Engineering": "Model, prompt và ngữ cảnh",
    "Evaluation, Testing, and Optimization": "Đánh giá, kiểm thử, tối ưu",
    "Developer Productivity and Operational Enablement": "Năng suất dev và vận hành",
    "Governance, Safety, and Risk Management": "Quản trị, an toàn, rủi ro",
    "Integration": "Tích hợp",
    "Stakeholder Communication and Lifecycle Management": "Truyền đạt và vòng đời",
}


def _wrap(text, width):
    """Tự xuống dòng nhưng giữ các dòng có sẵn (k.label với width_chars>0 làm mất '\\n')."""
    lines = []
    for para in str(text).replace("`", "").split("\n"):
        wrapped = textwrap.wrap(para, width) or [""]
        if wrapped == [""] and (not lines or lines[-1] == ""):
            continue  # gộp các dòng trống liền nhau (khối ``` để lại dòng trống thừa)
        lines += wrapped
    return "\n".join(lines).strip()


def _panel(k, w, h, color, fill=0.08):
    return RoundedRectangle(corner_radius=0.16, width=w, height=h, color=color, stroke_width=2).set_fill(color, fill)


def sentence_count(p):
    return (len(p.get("case", [])) + len(p["stem"]) + 1 + len(p["answer"]) + len(p["wrong"]) + 1)


def _tag(k, q, total):
    dom = q["domain"]
    txt = f"Q{q['n']}/{total}  ·  {dom}  ·  {DOMAIN_VI.get(dom, '')}"
    return k.label(txt, 20, k.GOLD, bold=True, max_width=12.8).to_corner(UL, buff=0.4)


def _case(sc, k, q, p, t0):
    head = k.label(f"CASE · {q.get('case_title', '')}", 26, k.ACCENT, bold=True).to_edge(UP, buff=0.45)
    body = k.label(_wrap(q["case"], 96), 20, k.INK, max_width=12.6)
    box = _panel(k, body.width + 0.6, body.height + 0.5, k.ACCENT)
    grp = VGroup(box, body.move_to(box)).next_to(head, DOWN, buff=0.3)
    sc.run(Write(head), FadeIn(grp, shift=UP * 0.1), run_time=0.8)
    cap = None
    for i, item in enumerate(p["case"]):
        if not item.get("note"):
            continue
        if i:
            sc.wait_until(sc.at(t0 + i))
        new = k.label(item["note"], 24, k.GOLD, bold=True, max_width=12.6).to_edge(DOWN, buff=0.45)
        sc.run(FadeIn(new, shift=UP * 0.1), *([FadeOut(cap)] if cap else []), run_time=0.4)
        cap = new
    sc.wait_until(sc.at(t0 + len(p["case"])) - 0.5)
    sc.run(*[FadeOut(m) for m in sc.mobjects], run_time=0.4)


def question(sc, s, k, q, p, total):
    i = 0
    if p.get("case"):
        _case(sc, k, q, p, 0)
        i = len(p["case"])
        sc.wait_until(sc.at(i))
    tag = _tag(k, q, total)
    # Đề ở cột trái, thẻ từ khoá ở cột phải (đề dài nhất ~22 dòng).
    stem_txt = k.label(_wrap(q["stem"], 64), 20, k.INK, max_width=8.4)
    if stem_txt.height > 6.75:
        stem_txt.scale_to_fit_height(6.75)
    stem_txt.next_to(tag, DOWN, buff=0.3, aligned_edge=LEFT)
    sc.run(FadeIn(tag), FadeIn(stem_txt, shift=UP * 0.1), run_time=0.6)

    # Thẻ từ khoá: cụm tiếng Anh + nghĩa tiếng Việt.
    chips, col_left, col_w, top = VGroup(), 2.45, 3.95, stem_txt.get_top()[1]
    for j, item in enumerate(p["stem"]):
        if j:
            sc.wait_until(sc.at(i + j))
        if not item.get("en"):
            continue
        en = k.label(_wrap(f"“{item['en']}”", 30), 19, k.GOLD, bold=True, max_width=col_w - 0.3)
        vi = k.label(_wrap(f"» {item.get('vi', '')}", 32), 18, k.GREEN, max_width=col_w - 0.3)
        row = VGroup(en, vi).arrange(DOWN, aligned_edge=LEFT, buff=0.1)
        box = _panel(k, col_w, row.height + 0.3, k.GOLD, 0.06)
        row.move_to(box).align_to(box, LEFT).shift(RIGHT * 0.15)
        chip = VGroup(box, row)
        if len(chips):
            chip.next_to(chips[-1], DOWN, buff=0.14)
        else:
            chip.move_to(RIGHT * (col_left + col_w / 2) + UP * (top - chip.height / 2))
        chips.add(chip)
        sc.run(FadeIn(chip, shift=LEFT * 0.1), run_time=0.4)
        if chips.get_bottom()[1] < -3.8:
            sc.run(chips.animate.scale_to_fit_height(top + 3.8).move_to(
                RIGHT * (col_left + col_w / 2) + UP * (top - (top + 3.8) / 2)), run_time=0.3)
    i += len(p["stem"])

    # Bốn lựa chọn ở cột trái, ghi chú tiếng Việt ở cột phải.
    sc.wait_until(sc.at(i))
    last_line = [ln for ln in str(q["stem"]).strip().split("\n") if ln.strip()][-1]
    ask = k.label(last_line, 24, k.INK, bold=True, max_width=12.6).next_to(tag, DOWN, buff=0.3, aligned_edge=LEFT)
    sc.run(FadeOut(stem_txt), FadeOut(chips), FadeIn(ask), run_time=0.5)
    keys = [o["key"] for o in q["options"]]
    opts = VGroup()
    for o in q["options"]:
        txt = k.label(_wrap(f"{o['key']}.  {o['text']}", 56), 21, k.INK, max_width=7.6)
        box = _panel(k, 8.0, txt.height + 0.32, k.MUTED, 0.05)
        txt.move_to(box).align_to(box, LEFT).shift(RIGHT * 0.2)
        opts.add(VGroup(box, txt))
    opts.arrange(DOWN, buff=0.16, aligned_edge=LEFT)
    if opts.height > 5.6:
        opts.scale_to_fit_height(5.6)
    opts.next_to(ask, DOWN, buff=0.3, aligned_edge=LEFT)
    sc.run(*[FadeIn(o, shift=UP * 0.1) for o in opts], run_time=0.6)
    i += 1

    notes = VGroup()
    note_x = 4.55

    def add_note(text, color):
        lab = k.label(_wrap(text, 30), 18, color, bold=False, max_width=3.9)
        if len(notes):
            lab.next_to(notes[-1], DOWN, buff=0.22, aligned_edge=LEFT)
        else:
            lab.move_to(RIGHT * note_x + UP * (opts.get_top()[1] - lab.height / 2))
            lab.align_to(RIGHT * (note_x - 1.95), LEFT)
        notes.add(lab)
        sc.run(FadeIn(lab, shift=LEFT * 0.1), run_time=0.35)

    right = [keys.index(a) for a in q["answer"]]
    for j, item in enumerate(p["answer"]):
        sc.wait_until(sc.at(i + j))
        if j == 0:
            sc.run(*[opts[r][0].animate.set_stroke(k.GREEN, width=4).set_fill(k.GREEN, 0.2) for r in right],
                   run_time=0.5)
            sc.run(*[Indicate(opts[r], color=k.GREEN, scale_factor=1.03) for r in right], run_time=0.6)
        if item.get("note"):
            add_note(("✓ " if j == 0 else "") + item["note"], k.GREEN)
    i += len(p["answer"])

    for j, item in enumerate(p["wrong"]):
        sc.wait_until(sc.at(i + j))
        idx = keys.index(item["key"])
        sc.run(opts[idx].animate.set_opacity(0.3), run_time=0.35)
        add_note(f"{item['key']}: {item['note']}", k.PINK)
    i += len(p["wrong"])

    if notes.get_bottom()[1] < -2.6:
        notes.scale_to_fit_height(max(1.0, opts.get_top()[1] + 2.6)).align_to(opts, UP)
    sc.wait_until(sc.at(i))
    tip = k.label(p["tip"]["note"], 22, k.BG, bold=True, max_width=12.0)
    box = RoundedRectangle(corner_radius=0.15, width=tip.width + 0.6, height=tip.height + 0.35, stroke_width=0)
    box.set_fill(k.GOLD, 1)
    pill = VGroup(box, tip.move_to(box)).to_edge(DOWN, buff=0.35)
    sc.run(FadeIn(pill, shift=UP * 0.15), run_time=0.5)


def title_card(sc, k, big, sub, lines):
    """Cảnh mở/đóng: chữ lớn, dòng phụ, rồi các dòng hiện lần lượt theo câu."""
    head = k.label(big, 72, k.GOLD, bold=True).move_to(UP * 2.2)
    sub_m = k.label(sub, 30, k.INK, max_width=12.6).next_to(head, DOWN, buff=0.3)
    sc.run(Write(head), FadeIn(sub_m), run_time=0.9)
    shown = VGroup()
    for n, (at, text, color) in enumerate(lines):
        sc.wait_until(sc.at(at))
        lab = k.label(text, 26, getattr(k, color), bold=True, max_width=12.4)
        if len(shown):
            lab.next_to(shown[-1], DOWN, buff=0.25)
        else:
            lab.next_to(sub_m, DOWN, buff=0.6)
        shown.add(lab)
        sc.run(FadeIn(lab, shift=UP * 0.1), run_time=0.4)
