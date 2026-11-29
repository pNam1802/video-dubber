"""
Series "Nhật ký sửa lỗi", tập 1: Ba lỗi "lúc bị lúc không" khi đưa web lên mây.
1) Web lỗi 500 sau khi Neon tự ngủ (kết nối chết trong pool) — pool_pre_ping, pool_recycle, rollback.
2) Alembic báo hai head vì mã migration bị trùng — đổi mã, thêm test một head; migrate trước deploy.
3) Video 404 ngay khi job báo DONE — commit volume trước khi báo xong, trình phát tự thử lại.

Kịch bản: core/episodes/s5e01_vi.txt. Mỗi hàm là một cảnh (sc, spec, k); sc.at(i) = lúc câu thứ i
của cảnh bắt đầu. Mảnh ghép chung ở core/episodes/_kit.py.
"""
from __future__ import annotations

import sys
from pathlib import Path

from manim import (
    DOWN, LEFT, RIGHT, UP, Arc, Arrow, Circle, Create, Dot, FadeIn, FadeOut, GrowArrow,
    Indicate, Line, Rectangle, RoundedRectangle, SurroundingRectangle, Text, Transform,
    VGroup, Write,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _kit import PANEL, arrow, bubble, card, check, code_card, cross, database, heading  # noqa: E402

BOARD = [(0, "series_open"), (2, "flaky"), (8, "bug1_symptom"), (11, "neon_db"), (16, "pool"),
         (21, "dead_pool"), (28, "broken_session"), (31, "neon_fix"), (36, "lesson1"),
         (37, "bug2_symptom"), (40, "migration_chain"), (48, "two_heads"), (54, "chain_fix"),
         (56, "head_test"), (59, "deploy_order"), (63, "bug3_symptom"), (66, "volume"),
         (70, "race_timeline"), (80, "race_name"), (82, "reorder_fix"), (85, "retry"), (87, "recap"),
         (91, "closing")]


# ── Mảnh ghép riêng của tập ──────────────────────────────────
def _browser(k, width=6.4, height=3.8, url="app / trang chủ"):
    frame = RoundedRectangle(corner_radius=0.18, width=width, height=height, color=k.MUTED, stroke_width=3)
    frame.set_fill(PANEL, opacity=1)
    bar = Line(frame.get_corner(UP + LEFT) + DOWN * 0.55, frame.get_corner(UP + RIGHT) + DOWN * 0.55,
               color=k.MUTED, stroke_width=2)
    dots = VGroup(*[Dot(radius=0.07, color=c) for c in (k.PINK, k.GOLD, k.GREEN)]).arrange(RIGHT, buff=0.12)
    dots.move_to(frame.get_corner(UP + LEFT) + RIGHT * 0.5 + DOWN * 0.28)
    addr = k.label(url, 18, k.MUTED).next_to(dots, RIGHT, buff=0.35)
    body_center = frame.get_center() + DOWN * 0.28
    return VGroup(frame, bar, dots, addr), body_center


def _terminal(k, lines, color=None, size=24):
    color = color or k.MUTED
    rows = VGroup(*[Text(t, font=k.MONO, font_size=size, color=c) for t, c in lines])
    rows.arrange(DOWN, aligned_edge=LEFT, buff=0.16)
    box = RoundedRectangle(corner_radius=0.18, width=max(rows.width + 0.8, 6), height=rows.height + 0.8,
                           color=color, stroke_width=2).set_fill(PANEL, opacity=1)
    rows.move_to(box).align_to(box, LEFT).shift(RIGHT * 0.4)
    return VGroup(box, rows)


def _refresh(k, color=None, radius=0.35):
    color = color or k.ACCENT
    arc = Arc(radius=radius, start_angle=0.5, angle=5.0, color=color, stroke_width=5)
    arc.add_tip(tip_length=radius * 0.55, tip_width=radius * 0.55)
    return arc


def _moon(k, size=0.5):
    outer = Circle(radius=size, color=k.GOLD, stroke_width=0).set_fill(k.GOLD, opacity=0.9)
    bite = Circle(radius=size * 0.85, color=k.GOLD, stroke_width=0).set_fill("#0f1117", opacity=1)
    bite.move_to(outer.get_center() + RIGHT * size * 0.45 + UP * size * 0.25)
    zz = k.label("z z", 26, k.MUTED, bold=True).next_to(outer, UP + RIGHT, buff=0.05)
    return VGroup(outer, bite, zz)


def _phone(k, color, size=1.0):
    body = RoundedRectangle(corner_radius=0.12 * size, width=0.7 * size, height=1.2 * size, color=color,
                            stroke_width=4).set_fill(color, opacity=0.15)
    screen = Rectangle(width=0.5 * size, height=0.75 * size, color=color, stroke_width=2).move_to(body)
    screen.shift(UP * 0.06 * size)
    return VGroup(body, screen)


def _server(k, color, text, w=2.6):
    rack = VGroup(*[RoundedRectangle(corner_radius=0.08, width=w, height=0.42, color=color, stroke_width=3)
                    .set_fill(color, opacity=0.12) for _ in range(3)]).arrange(DOWN, buff=0.08)
    leds = VGroup(*[Dot(radius=0.06, color=color).move_to(r.get_left() + RIGHT * 0.25) for r in rack])
    name = k.label(text, 24, k.INK, bold=True).next_to(rack, DOWN, buff=0.2)
    return VGroup(rack, leds, name)


def _player(k, width=5.6, height=3.4, color=None):
    color = color or k.MUTED
    screen = RoundedRectangle(corner_radius=0.15, width=width, height=height, color=color, stroke_width=3)
    screen.set_fill("#000000", opacity=0.6)
    play = VGroup(Circle(radius=0.45, color=k.INK, stroke_width=4))
    tri = VGroup(Line(LEFT * 0.12 + UP * 0.2, LEFT * 0.12 + DOWN * 0.2, color=k.INK, stroke_width=4),
                 Line(LEFT * 0.12 + UP * 0.2, RIGHT * 0.22, color=k.INK, stroke_width=4),
                 Line(LEFT * 0.12 + DOWN * 0.2, RIGHT * 0.22, color=k.INK, stroke_width=4))
    play.add(tri)
    play.move_to(screen)
    track = Line(screen.get_corner(DOWN + LEFT) + RIGHT * 1.3 + UP * 0.35,
                 screen.get_corner(DOWN + RIGHT) + LEFT * 0.4 + UP * 0.35, color=k.MUTED, stroke_width=4)
    clock = Text("00:00", font=k.MONO, font_size=22, color=k.INK).next_to(track, LEFT, buff=0.2)
    return VGroup(screen, play, track, clock)


def _step(k, text, color, w=2.3, size=24):
    return card(k, text, color, size, 20, min_w=w)


def _chain(k, texts, color=None, w=2.0):
    color = color or k.ACCENT
    boxes = VGroup(*[_step(k, t, color, w, 22) for t in texts]).arrange(RIGHT, buff=0.55)
    links = VGroup(*[arrow(k, boxes[i], boxes[i + 1]) for i in range(len(boxes) - 1)])
    return boxes, links


def _head_flag(k, mob, color=None, text="đầu"):
    color = color or k.GOLD
    pole = Line(mob.get_top(), mob.get_top() + UP * 0.7, color=color, stroke_width=4)
    flag = card(k, text, color, 20, 6, pad=0.3).next_to(pole.get_end(), RIGHT, buff=0).shift(DOWN * 0.15)
    return VGroup(pole, flag)


# ── Mở đầu ───────────────────────────────────────────────────
def series_open(sc, s, k):
    title = k.label("Nhật ký sửa lỗi", 64, k.GOLD, bold=True).move_to(UP * 2.4)
    sub = k.label("lỗi có thật, kể từ đầu tới cuối", 30, k.MUTED).next_to(title, DOWN, buff=0.3)
    sc.run(Write(title), run_time=0.8)
    sc.run(FadeIn(sub), run_time=0.5)

    sc.wait_until(sc.at(1))
    steps = VGroup(card(k, "Trông như thế nào", k.PINK, 28, 18, min_w=3.4),
                   card(k, "Vì sao xảy ra", k.GOLD, 28, 18, min_w=3.4),
                   card(k, "Sửa ra sao", k.GREEN, 28, 18, min_w=3.4)).arrange(RIGHT, buff=0.8)
    steps.move_to(DOWN * 0.8)
    links = VGroup(arrow(k, steps[0], steps[1]), arrow(k, steps[1], steps[2]))
    sc.run(FadeIn(steps[0], shift=UP * 0.2), run_time=0.5)
    sc.run(GrowArrow(links[0]), FadeIn(steps[1], shift=UP * 0.2), run_time=0.5)
    sc.run(GrowArrow(links[1]), FadeIn(steps[2], shift=UP * 0.2), run_time=0.5)
    app = k.label("app lồng tiếng video", 26, k.ACCENT).next_to(steps, DOWN, buff=0.7)
    sc.run(FadeIn(app), run_time=0.4)


def flaky(sc, s, k):
    bugs = VGroup(card(k, "Lỗi 500 buổi sáng", k.PINK, 28, 16, min_w=3.6),
                  card(k, "Migration hai đầu", k.PINK, 28, 16, min_w=3.6),
                  card(k, "Video 404 lúc vừa xong", k.PINK, 28, 16, min_w=3.6)).arrange(RIGHT, buff=0.4)
    bugs.move_to(UP * 1.6)
    nums = VGroup(*[k.label(str(i + 1), 34, k.GOLD, bold=True).next_to(b, UP, buff=0.2) for i, b in enumerate(bugs)])
    for b, n in zip(bugs, nums):
        sc.run(FadeIn(b, shift=DOWN * 0.2), FadeIn(n), run_time=0.4)

    sc.wait_until(sc.at(1))
    tag = k.label("lúc bị lúc không", 46, k.GOLD, bold=True).move_to(DOWN * 0.4)
    sc.run(Write(tag), run_time=0.7)

    sc.wait_until(sc.at(2))
    ref = _refresh(k).move_to(LEFT * 1.6 + DOWN * 2.2)
    gone = k.label("tải lại là hết", 30, k.GREEN, bold=True).next_to(ref, RIGHT, buff=0.4)
    sc.run(Create(ref), FadeIn(gone), run_time=0.6)
    bright = bugs.copy()
    sc.run(*[b.animate.fade(0.65) for b in bugs], run_time=0.5)

    sc.wait_until(sc.at(4))
    user = k.label("Người dùng lần đầu: “app hỏng rồi”", 30, k.PINK, bold=True).move_to(DOWN * 3.2)
    sc.run(FadeIn(user, shift=UP * 0.2), Transform(bugs, bright), run_time=0.6)

    sc.wait_until(sc.at(5))
    steps = VGroup(*[k.label(t, 30, c, bold=True) for t, c in
                     (("triệu chứng", k.PINK), ("nguyên nhân", k.GOLD), ("cách sửa", k.GREEN))])
    steps.arrange(RIGHT, buff=1.0).move_to(DOWN * 0.4)
    sc.run(FadeOut(tag), FadeOut(ref), FadeOut(gone), FadeOut(user), run_time=0.4)
    for st in steps:
        sc.run(FadeIn(st, shift=UP * 0.2), run_time=0.35)


# ── Lỗi 1: Neon ngủ, kết nối chết ────────────────────────────
def bug1_symptom(sc, s, k):
    num = k.label("Lỗi 1", 34, k.GOLD, bold=True).to_corner(UP + LEFT, buff=0.6)
    sc.run(FadeIn(num), run_time=0.3)
    sc.wait_until(sc.at(1))
    win, center = _browser(k)
    win.move_to(LEFT * 2.6 + DOWN * 0.2)
    center = win[0].get_center() + DOWN * 0.28
    sun = Circle(radius=0.45, color=k.GOLD, stroke_width=0).set_fill(k.GOLD, opacity=0.9).move_to(RIGHT * 4.2 + UP * 2.2)
    morning = k.label("buổi sáng", 26, k.GOLD).next_to(sun, DOWN, buff=0.2)
    sc.run(FadeIn(win), FadeIn(sun), FadeIn(morning), run_time=0.6)
    err = k.label("500", 96, k.PINK, bold=True).move_to(center + UP * 0.3)
    err_sub = k.label("Lỗi hệ thống", 28, k.PINK).next_to(err, DOWN, buff=0.2)
    sc.run(FadeIn(err, scale=0.7), FadeIn(err_sub), run_time=0.5)
    note = k.label("lỗi phía máy chủ", 28, k.MUTED).move_to(RIGHT * 4.2 + DOWN * 0.3)
    sc.run(FadeIn(note), run_time=0.4)

    sc.wait_until(sc.at(2))
    ref = _refresh(k).move_to(RIGHT * 4.2 + DOWN * 1.6)
    sc.run(Create(ref), run_time=0.5)
    ok = check(k, 1.0).move_to(center)
    fine = k.label("Bình thường", 30, k.GREEN, bold=True).next_to(ok, DOWN, buff=0.3)
    sc.run(FadeOut(err), FadeOut(err_sub), run_time=0.3)
    sc.run(Create(ok), FadeIn(fine), run_time=0.5)


def neon_db(sc, s, k):
    heading(sc, k, "Hai khái niệm cần biết")
    db = database(k, k.PURPLE, 2.0, 1.6).move_to(LEFT * 3.4 + DOWN * 0.3)
    db_name = k.label("Cơ sở dữ liệu", 30, k.INK, bold=True).next_to(db, DOWN, buff=0.3)
    sc.wait_until(sc.at(1))
    sc.run(FadeIn(db), FadeIn(db_name), run_time=0.6)
    items = VGroup(*[card(k, t, k.PURPLE, 22, 10, pad=0.35) for t in ("tài khoản", "video", "kịch bản")])
    items.arrange(DOWN, buff=0.2).next_to(db, RIGHT, buff=0.6)
    for it in items:
        sc.run(FadeIn(it, shift=LEFT * 0.2), run_time=0.25)

    sc.wait_until(sc.at(2))
    cloud = card(k, "Neon · cơ sở dữ liệu trên mây", k.ACCENT, 26, 30).next_to(db_name, DOWN, buff=0.35)
    cloud.align_to(db_name, LEFT).shift(LEFT * 0.6)
    sc.run(FadeIn(cloud, shift=UP * 0.2), run_time=0.5)

    sc.wait_until(sc.at(3))
    sc.run(FadeOut(items), run_time=0.3)
    moon = _moon(k, 0.55).move_to(RIGHT * 3.6 + UP * 1.9)
    idle = k.label("vài phút không ai dùng", 26, k.MUTED).next_to(moon, DOWN, buff=0.3)
    save = k.label("tự ngủ để tiết kiệm tiền", 28, k.GOLD, bold=True).next_to(idle, DOWN, buff=0.15)
    sc.run(FadeIn(moon), FadeIn(idle), run_time=0.5)
    sc.run(FadeIn(save), db.animate.fade(0.5), run_time=0.5)

    sc.wait_until(sc.at(4))
    lines = VGroup(*[Line(db.get_right() + RIGHT * 0.2 + DOWN * (0.35 * i - 0.35), RIGHT * 6.2 + DOWN * (1.5 + 0.45 * i),
                          color=k.ACCENT, stroke_width=4) for i in range(3)])
    sc.run(Create(lines), run_time=0.5)
    cuts = VGroup(*[cross(k, Rectangle(width=0.3, height=0.3).move_to(ln.point_from_proportion(0.55))).scale(0.8)
                    for ln in lines])
    sc.run(Create(cuts), *[ln.animate.set_color(k.MUTED).set_opacity(0.5) for ln in lines], run_time=0.6)
    cut = k.label("cắt hết kết nối", 26, k.PINK, bold=True).next_to(lines, DOWN, buff=0.25)
    sc.run(FadeIn(cut), run_time=0.4)


def pool(sc, s, k):
    heading(sc, k, "Bể kết nối")
    app = card(k, "App", k.ACCENT, 32, 6, min_w=2.0).move_to(LEFT * 5.0 + DOWN * 0.4)
    db = database(k, k.PURPLE, 1.6, 1.3).move_to(RIGHT * 5.0 + DOWN * 0.4)
    sc.run(FadeIn(app), FadeIn(db), run_time=0.5)

    sc.wait_until(sc.at(1))
    slow = Line([app.get_right()[0], 1.4, 0], [db.get_left()[0], 1.4, 0], color=k.MUTED, stroke_width=3)
    slow_t = k.label("mở kết nối mới: chậm", 24, k.MUTED).next_to(slow, UP, buff=0.15)
    sc.run(Create(slow), FadeIn(slow_t), run_time=0.8)
    tank = RoundedRectangle(corner_radius=0.3, width=3.6, height=2.4, color=k.GOLD, stroke_width=3)
    tank.set_fill(k.GOLD, opacity=0.06).move_to(DOWN * 0.4)
    tank_t = k.label("bể", 26, k.GOLD, bold=True).next_to(tank, DOWN, buff=0.2)
    pipes = VGroup(*[Line(tank.get_left() + RIGHT * 0.3, tank.get_right() + LEFT * 0.3, color=k.GREEN, stroke_width=6)
                     .shift(UP * (0.6 - 0.6 * i)) for i in range(3)])
    sc.run(FadeIn(tank), FadeIn(tank_t), run_time=0.5)
    sc.run(Create(pipes), run_time=0.6)
    sc.run(GrowArrow(Arrow(app.get_right(), tank.get_left(), buff=0.15, color=k.MUTED, stroke_width=4)),
           GrowArrow(Arrow(tank.get_right(), db.get_left(), buff=0.15, color=k.MUTED, stroke_width=4)), run_time=0.5)

    sc.wait_until(sc.at(2))
    take = pipes[0].copy()
    sc.run(take.animate.shift(UP * 1.6).set_color(k.ACCENT), run_time=0.5)
    sc.run(take.animate.move_to(pipes[0]).set_color(k.GREEN), run_time=0.5)
    use = k.label("lấy ra dùng, xong thì trả lại", 26, k.GREEN).next_to(tank_t, DOWN, buff=0.15)
    sc.run(FadeIn(use), run_time=0.4)

    sc.wait_until(sc.at(3))
    sc.run(FadeOut(slow), FadeOut(slow_t), FadeOut(take), run_time=0.3)
    phones = VGroup(*[_phone(k, k.GREEN, 0.6) for _ in range(3)]).arrange(RIGHT, buff=0.4)
    phones.move_to(UP * 1.9)
    calls = k.label("cuộc gọi chưa cúp máy", 26, k.GREEN, bold=True).next_to(phones, RIGHT, buff=0.4)
    sc.run(FadeIn(phones, shift=DOWN * 0.2), FadeIn(calls), run_time=0.6)

    sc.wait_until(sc.at(4))
    talk = bubble(k, "nói luôn, khỏi bấm số", k.ACCENT, 22, 24).next_to(phones, LEFT, buff=0.4)
    sc.run(FadeIn(talk, shift=RIGHT * 0.2), run_time=0.5)


def dead_pool(sc, s, k):
    app = card(k, "App", k.ACCENT, 32, 6, min_w=2.0).move_to(LEFT * 5.0 + DOWN * 0.2)
    tank = RoundedRectangle(corner_radius=0.3, width=3.6, height=2.4, color=k.GOLD, stroke_width=3)
    tank.set_fill(k.GOLD, opacity=0.06).move_to(DOWN * 0.2)
    pipes = VGroup(*[Line(tank.get_left() + RIGHT * 0.3, tank.get_right() + LEFT * 0.3, color=k.GREEN, stroke_width=6)
                     .shift(UP * (0.6 - 0.6 * i)) for i in range(3)])
    db = database(k, k.PURPLE, 1.6, 1.3).move_to(RIGHT * 5.0 + DOWN * 0.2)
    awake = db.copy()
    sc.run(FadeIn(app), FadeIn(tank), FadeIn(pipes), FadeIn(db), run_time=0.5)

    sc.wait_until(sc.at(1))
    moon = _moon(k, 0.5).next_to(db, UP, buff=0.4)
    night = k.label("đêm qua", 26, k.MUTED).to_corner(UP + RIGHT, buff=0.6)
    sc.run(FadeIn(moon), FadeIn(night), db.animate.fade(0.6), run_time=0.6)
    hang = cross(k, Rectangle(width=0.4, height=0.4)).move_to(tank.get_right() + RIGHT * 0.7)
    sc.run(Create(hang), run_time=0.4)

    sc.wait_until(sc.at(2))
    think = bubble(k, "vẫn còn sống mà", k.GOLD, 20, 24).next_to(tank, UP, buff=0.4)
    sc.run(FadeIn(think, shift=DOWN * 0.2), run_time=0.5)
    sc.run(*[p.animate.set_color(k.MUTED).set_opacity(0.6) for p in pipes], run_time=0.8)
    dead = k.label("thật ra đã chết", 26, k.PINK, bold=True).next_to(tank, DOWN, buff=0.3)
    sc.run(FadeIn(dead), run_time=0.4)

    sc.wait_until(sc.at(3))
    sc.run(FadeOut(night), FadeOut(think), FadeOut(moon), run_time=0.3)
    user = k.label("sáng ra: có người vào web", 26, k.GOLD).to_corner(UP + LEFT, buff=0.6)
    sc.run(FadeIn(user), run_time=0.4)

    sc.wait_until(sc.at(4))
    take = pipes[0].copy().set_color(k.ACCENT).set_opacity(1)
    sc.run(take.animate.move_to(tank.get_top() + UP * 0.6), run_time=0.5)
    hello = bubble(k, "...?", k.ACCENT, 8, 26).next_to(take, RIGHT, buff=0.3)
    sc.run(FadeIn(hello), run_time=0.4)

    sc.wait_until(sc.at(5))
    err = k.label("500", 80, k.PINK, bold=True).next_to(app, UP, buff=0.4)
    sc.run(FadeIn(err, scale=0.6), Indicate(app, color=k.PINK), run_time=0.6)

    sc.wait_until(sc.at(6))
    sc.run(FadeOut(take), FadeOut(hello), FadeOut(pipes), FadeOut(dead), run_time=0.4)
    fresh = VGroup(*[Line(tank.get_left() + RIGHT * 0.3, tank.get_right() + LEFT * 0.3, color=k.GREEN, stroke_width=6)
                     .shift(UP * (0.6 - 0.6 * i)) for i in range(3)])
    sc.run(Create(fresh), Transform(db, awake), FadeOut(hang), run_time=0.7)
    ok = check(k, 0.6).next_to(app, UP, buff=0.4)
    sc.run(Transform(err, ok), run_time=0.5)
    new_t = k.label("lần sau: kết nối mới, chạy bình thường", 26, k.GREEN).next_to(tank, DOWN, buff=0.3)
    sc.run(FadeIn(new_t), run_time=0.4)


def broken_session(sc, s, k):
    heading(sc, k, "Cái bẫy thứ hai")
    sc.wait_until(sc.at(1))
    sess = card(k, "Phiên làm việc với cơ sở dữ liệu", k.PURPLE, 26, 34).move_to(UP * 1.0 + LEFT * 2.4)
    stuck = card(k, "kẹt ở trạng thái hỏng", k.PINK, 26, 20).next_to(sess, RIGHT, buff=1.0)
    sc.run(FadeIn(sess), run_time=0.4)
    sc.run(GrowArrow(arrow(k, sess, stuck, color=k.PINK)), FadeIn(stuck), run_time=0.6)

    sc.wait_until(sc.at(2))
    page = card(k, "Trang báo lỗi", k.GOLD, 28, 14, min_w=3.0).move_to(LEFT * 4.2 + DOWN * 1.6)
    who = card(k, "ai đang đăng nhập?", k.ACCENT, 24, 18).move_to(RIGHT * 0.2 + DOWN * 1.6)
    sc.run(FadeIn(page), run_time=0.4)
    sc.run(GrowArrow(arrow(k, page, who)), FadeIn(who), run_time=0.5)
    boom = k.label("cũng nổ theo", 34, k.PINK, bold=True).next_to(who, RIGHT, buff=0.6)
    link = Arrow(stuck.get_bottom(), who.get_top() + RIGHT * 0.6, buff=0.15, color=k.PINK, stroke_width=4)
    sc.run(GrowArrow(link), run_time=0.4)
    sc.run(FadeIn(boom, scale=1.2), Indicate(page, color=k.PINK), run_time=0.7)


def neon_fix(sc, s, k):
    heading(sc, k, "Cách sửa: ba phần, vài dòng")
    rows = VGroup(card(k, "1. Thử “a lô” trước khi dùng", k.GREEN, 24, 32, min_w=5.4, bold=False),
                  card(k, "2. Giữ quá ~5 phút thì tự bỏ", k.GREEN, 24, 32, min_w=5.4, bold=False),
                  card(k, "3. Có lỗi: dọn phiên trước, rồi mới vẽ trang lỗi", k.GREEN, 24, 32, min_w=5.4,
                       bold=False))
    rows.arrange(DOWN, aligned_edge=LEFT, buff=0.4).to_edge(LEFT, buff=0.5).shift(DOWN * 0.3)
    code = code_card(k, ["ENGINE_OPTIONS = {",
                         "    \"pool_pre_ping\": True,",
                         "    \"pool_recycle\": 280,",
                         "}",
                         "# trong trang báo lỗi:",
                         "db.session.rollback()"], k.ACCENT, 22)
    code.next_to(rows, RIGHT, buff=0.5)
    if code.get_right()[0] > 6.8:
        code.scale_to_fit_width(6.8 - code.get_left()[0])
    lines = code[1]

    def mark(i):
        return SurroundingRectangle(lines[i], color=k.GREEN, buff=0.08, corner_radius=0.06)

    sc.wait_until(sc.at(1))
    sc.run(FadeIn(code), FadeIn(rows[0], shift=RIGHT * 0.2), run_time=0.6)
    box = mark(1)
    sc.run(Create(box), run_time=0.5)
    sc.wait_until(sc.at(2))
    tag = k.label("pre ping", 24, k.GOLD, bold=True).next_to(code, UP, buff=0.2).align_to(code, LEFT)
    sc.run(FadeIn(tag), run_time=0.4)

    sc.wait_until(sc.at(3))
    sc.run(FadeIn(rows[1], shift=RIGHT * 0.2), Transform(box, mark(2)), run_time=0.6)
    sc.wait_until(sc.at(4))
    sc.run(FadeIn(rows[2], shift=RIGHT * 0.2), Transform(box, mark(5)), run_time=0.6)


def lesson1(sc, s, k):
    tag = k.label("Bài học 1", 32, k.MUTED).to_edge(UP, buff=0.7)
    sc.run(FadeIn(tag), run_time=0.3)
    kept = card(k, "thứ cất sẵn để dùng lại", k.GOLD, 30, 14)
    test = card(k, "kiểm tra còn dùng được không", k.GREEN, 30, 16)
    VGroup(kept, test).arrange(RIGHT, buff=1.4).move_to(UP * 0.2)
    sc.run(FadeIn(kept), run_time=0.5)
    sc.run(GrowArrow(arrow(k, kept, test, color=k.GREEN)), FadeIn(test), run_time=0.7)
    trust = k.label("rồi mới tin", 40, k.INK, bold=True).next_to(VGroup(kept, test), DOWN, buff=0.9)
    sc.run(Write(trust), run_time=0.7)


# ── Lỗi 2: Alembic hai head ──────────────────────────────────
def bug2_symptom(sc, s, k):
    num = k.label("Lỗi 2", 34, k.GOLD, bold=True).to_corner(UP + LEFT, buff=0.6)
    sc.run(FadeIn(num), run_time=0.3)
    sc.wait_until(sc.at(1))
    db = database(k, k.PURPLE, 1.6, 1.2).move_to(RIGHT * 4.4 + UP * 0.8)
    table = card(k, "+ bảng mới", k.GREEN, 26, 12).next_to(db, DOWN, buff=0.4)
    sc.run(FadeIn(db), FadeIn(table, shift=UP * 0.2), run_time=0.6)

    sc.wait_until(sc.at(2))
    term = _terminal(k, [("$ flask db upgrade", k.INK),
                         ("ERROR: Multiple head revisions", k.PINK), ("are present", k.PINK)])
    term.move_to(LEFT * 2.2 + DOWN * 0.2)
    sc.run(FadeIn(term[0]), FadeIn(term[1][0]), run_time=0.5)
    sc.run(FadeIn(term[1][1:]), run_time=0.4)
    vi = k.label("có nhiều đầu", 34, k.PINK, bold=True).next_to(term, DOWN, buff=0.4)
    sc.run(FadeIn(vi, shift=UP * 0.2), Create(cross(k, table)), run_time=0.6)


def migration_chain(sc, s, k):
    heading(sc, k, "Migration là gì?")
    sc.wait_until(sc.at(1))
    db = database(k, k.PURPLE, 1.4, 1.0).move_to(LEFT * 5.2 + UP * 0.6)
    grow = VGroup(card(k, "+ bảng", k.GREEN, 22, 8), card(k, "+ cột", k.GREEN, 22, 8)).arrange(DOWN, buff=0.2)
    grow.next_to(db, RIGHT, buff=0.4)
    sc.run(FadeIn(db), FadeIn(grow, shift=LEFT * 0.2), run_time=0.6)

    sc.wait_until(sc.at(2))
    sc.run(FadeOut(db), FadeOut(grow), run_time=0.3)
    boxes, links = _chain(k, ["Bước 1", "Bước 2", "Bước 3", "Bước 4"], k.ACCENT, 2.2)
    VGroup(boxes, links).move_to(UP * 0.6)
    for i, b in enumerate(boxes):
        anims = [FadeIn(b, shift=RIGHT * 0.2)] + ([GrowArrow(links[i - 1])] if i else [])
        sc.run(*anims, run_time=0.35)
    recipe = k.label("giống các bước trong công thức nấu ăn", 26, k.MUTED).next_to(VGroup(boxes), DOWN, buff=0.5)
    sc.run(FadeIn(recipe), run_time=0.4)

    sc.wait_until(sc.at(3))
    ids = ["a1b2", "c3d4", "e5f6", "9f8e"]
    tags = VGroup(*[Text(i, font=k.MONO, font_size=22, color=k.GOLD).next_to(b, UP, buff=0.15)
                    for i, b in zip(ids, boxes)])
    sc.run(FadeOut(recipe), FadeIn(tags), run_time=0.5)
    after = VGroup(*[Text(f"sau: {ids[i - 1] if i else 'None'}", font=k.MONO, font_size=18, color=k.MUTED)
                     .next_to(b, DOWN, buff=0.15) for i, b in enumerate(boxes)])
    sc.run(FadeIn(after), run_time=0.5)

    sc.wait_until(sc.at(4))
    sc.run(*[Indicate(ln, color=k.GOLD) for ln in links], run_time=0.8)

    sc.wait_until(sc.at(5))
    tool = card(k, "Alembic", k.PURPLE, 30, 10).move_to(DOWN * 2.4 + LEFT * 3.6)
    tool_t = k.label("công cụ quản lý chuỗi", 26, k.MUTED).next_to(tool, RIGHT, buff=0.4)
    sc.run(FadeIn(tool), FadeIn(tool_t), run_time=0.5)

    sc.wait_until(sc.at(6))
    flag = _head_flag(k, tags[-1])
    sc.run(Create(flag[0]), FadeIn(flag[1]), run_time=0.6)
    sc.wait_until(sc.at(7))
    one = k.label("đúng một đầu: biết chạy tới đâu", 28, k.GREEN, bold=True).next_to(tool_t, RIGHT, buff=0.1)
    one.next_to(tool, RIGHT, buff=0.4)
    sc.run(FadeOut(tool_t), FadeIn(one), run_time=0.5)


def two_heads(sc, s, k):
    boxes, links = _chain(k, ["Bước 1", "Bước 2", "Bước 3"], k.ACCENT, 2.0)
    VGroup(boxes, links).move_to(LEFT * 2.6 + DOWN * 0.3)
    ids = VGroup(*[Text(i, font=k.MONO, font_size=22, color=k.GOLD).next_to(b, UP, buff=0.15)
                   for i, b in zip(["a1b2", "c3d4", "e5f6"], boxes)])
    sc.run(FadeIn(boxes), FadeIn(links), FadeIn(ids), run_time=0.5)

    sc.wait_until(sc.at(1))
    feat_a = _step(k, "Tính năng A", k.GREEN, 2.4, 22).move_to(RIGHT * 3.6 + UP * 1.0)
    feat_b = _step(k, "Tính năng B", k.ORANGE, 2.4, 22).move_to(RIGHT * 3.6 + DOWN * 1.7)
    la = Arrow(boxes[-1].get_right(), feat_a.get_left(), buff=0.15, color=k.MUTED, stroke_width=4)
    lb = Arrow(boxes[-1].get_right(), feat_b.get_left(), buff=0.15, color=k.MUTED, stroke_width=4)
    sc.run(GrowArrow(la), FadeIn(feat_a), GrowArrow(lb), FadeIn(feat_b), run_time=0.7)
    par = k.label("làm song song", 24, k.MUTED).next_to(VGroup(feat_a, feat_b), RIGHT, buff=0.2)
    par.move_to(RIGHT * 3.6 + DOWN * 0.35)
    sc.run(FadeIn(par), run_time=0.3)

    sc.wait_until(sc.at(2))
    id_a = Text("c3d4", font=k.MONO, font_size=22, color=k.PINK).next_to(feat_a, UP, buff=0.15)
    id_b = Text("7a8b", font=k.MONO, font_size=22, color=k.GOLD).next_to(feat_b, UP, buff=0.15)
    sc.run(FadeIn(id_b), FadeIn(id_a), run_time=0.4)
    same = SurroundingRectangle(ids[1], color=k.PINK, buff=0.1)
    same2 = SurroundingRectangle(id_a, color=k.PINK, buff=0.1)
    dup = k.label("trùng mã!", 30, k.PINK, bold=True).move_to(UP * 2.9 + LEFT * 2.6)
    sc.run(Create(same), Create(same2), FadeIn(dup), run_time=0.6)

    sc.wait_until(sc.at(3))
    confused = k.label("Alembic không phân biệt được", 26, k.MUTED).move_to(DOWN * 2.9 + LEFT * 2.6)
    sc.run(FadeIn(confused), run_time=0.4)

    sc.wait_until(sc.at(4))
    fa = _head_flag(k, id_a, k.PINK)
    fb = _head_flag(k, id_b, k.PINK)
    sc.run(FadeOut(par), FadeOut(dup), Create(fa[0]), FadeIn(fa[1]), Create(fb[0]), FadeIn(fb[1]), run_time=0.6)

    sc.wait_until(sc.at(5))
    stop = card(k, "dừng lại cho an toàn", k.PINK, 26, 20).move_to(DOWN * 2.9 + RIGHT * 3.2)
    sc.run(FadeIn(stop, scale=1.1), run_time=0.5)


def chain_fix(sc, s, k):
    heading(sc, k, "Cách sửa")
    texts = ["Bước 1", "Bước 2", "Bước 3", "Tính năng B", "Tính năng A"]
    boxes = VGroup(*[_step(k, t, k.ACCENT if i < 3 else (k.ORANGE if i == 3 else k.GREEN), 1.6, 20)
                     for i, t in enumerate(texts)]).arrange(RIGHT, buff=0.6).move_to(UP * 0.2)
    links = VGroup(*[arrow(k, boxes[i], boxes[i + 1]) for i in range(4)])
    ids = ["a1b2", "c3d4", "e5f6", "7a8b", "c3d4"]
    tags = VGroup(*[Text(t, font=k.MONO, font_size=20, color=k.PINK if i == 4 else k.GOLD).next_to(b, UP, buff=0.15)
                    for i, (t, b) in enumerate(zip(ids, boxes))])
    sc.run(FadeIn(boxes[:4]), FadeIn(links[:3]), FadeIn(tags[:4]), run_time=0.5)
    sc.run(FadeIn(boxes[4]), FadeIn(tags[4]), run_time=0.4)
    fixed = Text("f1a2", font=k.MONO, font_size=20, color=k.GREEN).move_to(tags[4])
    sc.run(Transform(tags[4], fixed), run_time=0.6)
    sc.run(GrowArrow(links[3]), run_time=0.5)
    note = k.label("mã mới chưa ai dùng, đứng sau bước mới nhất", 26, k.MUTED).next_to(boxes, DOWN, buff=0.6)
    sc.run(FadeIn(note), run_time=0.4)

    sc.wait_until(sc.at(1))
    flag = _head_flag(k, tags[4], k.GREEN)
    sc.run(Create(flag[0]), FadeIn(flag[1]), run_time=0.5)
    straight = k.label("chuỗi lại thẳng, một đầu", 32, k.GREEN, bold=True).to_edge(DOWN, buff=0.8)
    sc.run(FadeIn(straight, shift=UP * 0.2), run_time=0.5)


def head_test(sc, s, k):
    heading(sc, k, "Chặn nó tái diễn")
    sc.wait_until(sc.at(1))
    code = code_card(k, ["def test_revisions_unique_and_single_head():",
                         "    revs, downs = doc_tat_ca_migration()",
                         "    assert len(revs) == len(set(revs))",
                         "    heads = set(revs) - downs",
                         "    assert len(heads) == 1"], k.ACCENT, 22)
    code.move_to(UP * 0.4)
    sc.run(FadeIn(code[0]), FadeIn(code[1][:2]), run_time=0.6)
    t1 = k.label("không trùng mã", 24, k.GREEN, bold=True).next_to(code, RIGHT, buff=0.2).align_to(code[1][2], UP)
    sc.run(FadeIn(code[1][2]), run_time=0.4)
    sc.run(Indicate(code[1][2], color=k.GREEN), run_time=0.6)
    sc.run(FadeIn(code[1][3:]), run_time=0.4)
    sc.run(Indicate(code[1][4], color=k.GREEN), run_time=0.6)
    ticks = VGroup(card(k, "không mã nào trùng", k.GREEN, 24, 20), card(k, "đúng một đầu", k.GREEN, 24, 14))
    ticks.arrange(RIGHT, buff=0.6).next_to(code, DOWN, buff=0.4)
    sc.run(FadeIn(ticks, shift=UP * 0.2), run_time=0.5)

    sc.wait_until(sc.at(2))
    red = card(k, "FAILED · báo đỏ ngay trên máy", k.PINK, 26, 30).to_edge(DOWN, buff=0.4)
    sc.run(FadeOut(ticks), run_time=0.2)
    sc.run(FadeIn(red, scale=1.1), run_time=0.5)
    before = k.label("trước khi lên máy chủ", 24, k.MUTED).next_to(red, RIGHT, buff=0.4)
    if before.get_right()[0] > 6.9:
        VGroup(red, before).shift(LEFT * (before.get_right()[0] - 6.9))
    sc.run(FadeIn(before), run_time=0.4)
    del t1


def deploy_order(sc, s, k):
    heading(sc, k, "Lỗi anh em: sai thứ tự")
    sc.wait_until(sc.at(1))
    wrong = VGroup(_step(k, "Đưa code lên", k.PINK, 2.8, 24), _step(k, "Nâng cấp CSDL", k.MUTED, 2.8, 24))
    wrong.arrange(RIGHT, buff=1.0).move_to(UP * 0.9 + LEFT * 2.0)
    wl = arrow(k, wrong[0], wrong[1])
    sc.run(FadeIn(wrong[0]), run_time=0.4)
    sc.run(GrowArrow(wl), FadeIn(wrong[1]), run_time=0.5)

    sc.wait_until(sc.at(2))
    ask = bubble(k, "bảng mới đâu?", k.PINK, 16, 24).next_to(wrong, RIGHT, buff=0.5)
    sc.run(FadeIn(ask), run_time=0.4)
    err = k.label("500 một lúc", 32, k.PINK, bold=True).next_to(ask, DOWN, buff=0.3)
    sc.run(FadeIn(err), Create(cross(k, VGroup(wrong, wl))), run_time=0.6)

    sc.wait_until(sc.at(3))
    right = VGroup(_step(k, "1. Nâng cấp CSDL", k.GREEN, 3.2, 24), _step(k, "2. Đưa code lên", k.GREEN, 3.2, 24))
    right.arrange(RIGHT, buff=1.0).move_to(DOWN * 1.8 + LEFT * 1.6)
    rl = arrow(k, right[0], right[1], color=k.GREEN)
    sc.run(FadeIn(right[0], shift=UP * 0.2), run_time=0.4)
    sc.run(GrowArrow(rl), FadeIn(right[1], shift=UP * 0.2), run_time=0.5)
    ok = check(k, 0.6).next_to(right, RIGHT, buff=0.5)
    sc.run(Create(ok), run_time=0.4)


# ── Lỗi 3: video 404 lúc vừa xong ────────────────────────────
def bug3_symptom(sc, s, k):
    num = k.label("Lỗi 3", 34, k.GOLD, bold=True).to_corner(UP + LEFT, buff=0.6)
    sc.run(FadeIn(num), run_time=0.3)
    sc.wait_until(sc.at(1))
    done = card(k, "Đã xong", k.GREEN, 30, 10).move_to(RIGHT * 4.2 + UP * 1.6)
    player = _player(k).move_to(LEFT * 2.0 + DOWN * 0.2)
    sc.run(FadeIn(done, scale=1.1), run_time=0.4)
    sc.run(FadeIn(player), run_time=0.5)
    stuck = k.label("đứng im ở 00:00", 30, k.PINK, bold=True).next_to(player, DOWN, buff=0.3)
    sc.run(Indicate(player[3], color=k.PINK, scale_factor=1.6), FadeIn(stuck), run_time=0.8)

    sc.wait_until(sc.at(2))
    later = k.label("dán lại link một lúc sau", 26, k.MUTED).move_to(RIGHT * 4.2 + DOWN * 0.2)
    ok = check(k, 0.7).next_to(later, DOWN, buff=0.3)
    sc.run(FadeIn(later), run_time=0.4)
    sc.run(Create(ok), player[0].animate.set_stroke(k.GREEN), run_time=0.5)


def volume(sc, s, k):
    head = heading(sc, k, "Modal và ổ đĩa dùng chung")
    worker = _server(k, k.ORANGE, "máy xử lý").move_to(LEFT * 4.6 + UP * 0.4)
    web = _server(k, k.ACCENT, "máy phục vụ web").move_to(RIGHT * 4.6 + UP * 0.4)
    sc.run(FadeIn(worker), FadeIn(web), run_time=0.6)
    cloud = k.label("Modal · thuê máy tính trên mây", 24, k.MUTED).next_to(head, DOWN, buff=0.3)
    sc.run(FadeIn(cloud), run_time=0.4)

    sc.wait_until(sc.at(1))
    disk = database(k, k.GOLD, 2.2, 1.0).move_to(DOWN * 1.7)
    disk_t = k.label("volume", 28, k.GOLD, bold=True).next_to(disk, DOWN, buff=0.2)
    sc.run(FadeIn(disk), FadeIn(disk_t), run_time=0.5)
    sc.run(GrowArrow(Arrow(worker.get_bottom(), disk.get_left(), buff=0.15, color=k.MUTED, stroke_width=4)),
           GrowArrow(Arrow(web.get_bottom(), disk.get_right(), buff=0.15, color=k.MUTED, stroke_width=4)), run_time=0.6)

    sc.wait_until(sc.at(2))
    file = card(k, "video.mp4", k.GREEN, 22, 10, pad=0.35).next_to(worker, RIGHT, buff=0.4)
    sc.run(FadeIn(file, shift=LEFT * 0.2), run_time=0.4)
    not_yet = k.label("chưa thấy", 24, k.PINK, bold=True).next_to(web, LEFT, buff=0.4)
    sc.run(FadeIn(not_yet), run_time=0.4)

    sc.wait_until(sc.at(3))
    save = card(k, "commit = bấm lưu", k.GOLD, 26, 16).move_to(UP * 1.6)
    sc.run(FadeIn(save, scale=1.1), run_time=0.4)
    sc.run(file.animate.move_to(disk.get_center() + DOWN * 0.25), run_time=0.7)
    seen = k.label("thấy rồi", 24, k.GREEN, bold=True).move_to(not_yet)
    sc.run(Transform(not_yet, seen), run_time=0.4)


def race_timeline(sc, s, k):
    heading(sc, k, "Thứ tự lúc job kết thúc")
    axis = Line(LEFT * 6.2, RIGHT * 6.2, color=k.MUTED, stroke_width=3).move_to(UP * 0.6)
    t_lbl = k.label("thời gian", 20, k.MUTED).next_to(axis, RIGHT, buff=0.1).shift(UP * 0.3 + LEFT * 0.9)
    sc.run(Create(axis), FadeIn(t_lbl), run_time=0.5)
    x1, x2 = -3.0, 3.0

    sc.wait_until(sc.at(1))
    s1 = card(k, "1. Ghi: job đã xong", k.GREEN, 24, 20).move_to(RIGHT * x1 + UP * 1.7)
    d1 = Dot([x1, axis.get_center()[1], 0], color=k.GREEN, radius=0.1)
    sc.run(FadeIn(s1, shift=DOWN * 0.2), FadeIn(d1), run_time=0.5)

    sc.wait_until(sc.at(2))
    s2 = card(k, "2. Commit volume", k.GOLD, 24, 20).move_to(RIGHT * x2 + UP * 1.7)
    d2 = Dot([x2, axis.get_center()[1], 0], color=k.GOLD, radius=0.1)
    sc.run(FadeIn(s2, shift=DOWN * 0.2), FadeIn(d2), run_time=0.5)

    sc.wait_until(sc.at(3))
    gap = Rectangle(width=x2 - x1 - 0.3, height=0.5, color=k.PINK, stroke_width=0).set_fill(k.PINK, opacity=0.25)
    gap.move_to([(x1 + x2) / 2, axis.get_center()[1], 0])
    gap_t = k.label("khe hở", 26, k.PINK, bold=True).next_to(gap, DOWN, buff=0.15)
    sc.run(FadeIn(gap), FadeIn(gap_t), run_time=0.5)

    sc.wait_until(sc.at(4))
    page = card(k, "Trang job", k.ACCENT, 24, 10).move_to(LEFT * 5.2 + DOWN * 1.9)
    polls = VGroup(*[k.label("xong chưa?", 20, k.MUTED).move_to([x, -1.2, 0]) for x in (-5.3, -3.6)])
    sc.run(FadeIn(page), run_time=0.3)
    for p in polls:
        sc.run(FadeIn(p, shift=UP * 0.1), run_time=0.3)

    sc.wait_until(sc.at(5))
    seen = k.label("thấy “xong”", 22, k.GREEN, bold=True).move_to([-1.8, -1.2, 0])
    ask = card(k, "xin video.mp4", k.ACCENT, 22, 14).move_to([-0.4, -2.3, 0])
    sc.run(FadeIn(seen), run_time=0.3)
    sc.run(FadeIn(ask, shift=RIGHT * 0.2), run_time=0.4)

    sc.wait_until(sc.at(6))
    nf = card(k, "404 · không tìm thấy", k.PINK, 24, 20).next_to(ask, RIGHT, buff=0.8)
    sc.run(GrowArrow(arrow(k, ask, nf, color=k.PINK)), FadeIn(nf), run_time=0.6)

    sc.wait_until(sc.at(7))
    stop = k.label("trình phát đứng yên, không thử lại", 24, k.PINK).to_edge(DOWN, buff=0.35).shift(LEFT * 2.0)
    sc.run(FadeIn(stop), run_time=0.4)

    sc.wait_until(sc.at(8))
    ready = k.label("file đã có", 22, k.GOLD, bold=True).next_to(d2, DOWN, buff=0.5)
    sc.run(FadeIn(ready), Indicate(s2, color=k.GOLD), run_time=0.6)
    nobody = k.label("…nhưng không ai xin lại", 22, k.MUTED).next_to(ready, DOWN, buff=0.15)
    sc.run(FadeIn(nobody), run_time=0.4)

    sc.wait_until(sc.at(9))
    sc.run(Indicate(gap, color=k.PINK), run_time=0.8)


def race_name(sc, s, k):
    name = k.label("Tranh chấp thời điểm", 54, k.GOLD, bold=True).move_to(UP * 2.3)
    en = k.label("race condition", 28, k.MUTED).next_to(name, DOWN, buff=0.2)
    sc.run(Write(name), FadeIn(en), run_time=0.8)
    a = card(k, "đẩy file ra", k.GOLD, 26, 14, min_w=3.0).move_to(LEFT * 2.0 + UP * 0.1)
    b = card(k, "trang xin file", k.ACCENT, 26, 14, min_w=3.0).move_to(LEFT * 2.0 + DOWN * 1.2)
    sc.run(FadeIn(a), FadeIn(b), run_time=0.5)
    first = k.label("ai về trước?", 34, k.PINK, bold=True).move_to(RIGHT * 2.8 + DOWN * 0.55)
    sc.run(a.animate.shift(RIGHT * 0.6), b.animate.shift(RIGHT * 0.9), run_time=0.6)
    sc.run(FadeIn(first, scale=1.1), run_time=0.4)

    sc.wait_until(sc.at(1))
    here = card(k, "file: volume", k.GOLD, 24, 14)
    two = k.label("hai chỗ khác nhau", 24, k.MUTED)
    there = card(k, "trạng thái: Postgres", k.PURPLE, 24, 22)
    VGroup(here, two, there).arrange(RIGHT, buff=0.6).move_to(DOWN * 3.0)
    sc.run(FadeIn(here), FadeIn(there), FadeIn(two), run_time=0.6)


def reorder_fix(sc, s, k):
    heading(sc, k, "Cách sửa: đổi thứ tự")
    old = VGroup(_step(k, "báo xong", k.MUTED, 2.6, 24), _step(k, "commit volume", k.MUTED, 2.6, 24))
    old.arrange(RIGHT, buff=0.9).move_to(UP * 1.2)
    ol = arrow(k, old[0], old[1])
    sc.run(FadeIn(old), FadeIn(ol), run_time=0.5)
    new = VGroup(_step(k, "1. commit volume", k.GOLD, 2.9, 24), _step(k, "2. báo xong", k.GREEN, 2.9, 24))
    new.arrange(RIGHT, buff=0.9).move_to(DOWN * 0.4)
    nl = arrow(k, new[0], new[1], color=k.GREEN)
    sc.run(Create(cross(k, VGroup(old, ol))), run_time=0.4)
    sc.run(FadeIn(new[0], shift=UP * 0.2), run_time=0.4)
    sc.run(GrowArrow(nl), FadeIn(new[1], shift=UP * 0.2), run_time=0.5)
    code = code_card(k, ["commit_volume()", "db.session.commit()  # DONE"], k.ACCENT, 22).next_to(new, DOWN, buff=0.5)
    sc.run(FadeIn(code), run_time=0.5)

    sc.wait_until(sc.at(1))
    ok = check(k, 0.6).next_to(new, RIGHT, buff=0.4)
    sc.run(Create(ok), run_time=0.4)

    sc.wait_until(sc.at(2))
    motto = k.label("Đừng báo xong khi chưa thật sự xong", 34, k.GOLD, bold=True).to_edge(DOWN, buff=0.4)
    sc.run(Write(motto), run_time=0.8)


def retry(sc, s, k):
    heading(sc, k, "Lớp phòng hờ: tự thử lại")
    player = _player(k, 4.4, 2.6).move_to(LEFT * 3.8 + DOWN * 0.2)
    sc.run(FadeIn(player), run_time=0.4)
    base = DOWN * 1.6
    tries = VGroup(*[card(k, f"{2 * (i + 1)} giây", k.ACCENT, 20, 8, pad=0.3, min_w=0.6 + 0.35 * i)
                     for i in range(5)]).arrange(RIGHT, buff=0.15, aligned_edge=DOWN)
    tries.move_to(RIGHT * 2.6 + base)
    cap = k.label("tối đa 5 lần, mỗi lần chờ lâu hơn", 24, k.MUTED).next_to(tries, UP, buff=0.4)
    sc.run(FadeIn(cap), run_time=0.3)
    for i, t in enumerate(tries):
        sc.run(FadeIn(t, shift=UP * 0.15), run_time=0.25)
        if i == 1:
            sc.run(player[0].animate.set_stroke(k.GREEN), Create(check(k, 0.5).next_to(player, UP, buff=0.2)),
                   run_time=0.4)

    sc.wait_until(sc.at(1))
    net = card(k, "trục trặc mạng chưa lường trước", k.ORANGE, 24, 40).to_edge(DOWN, buff=0.4)
    sc.run(FadeIn(net, shift=UP * 0.2), run_time=0.5)


# ── Tóm lại ──────────────────────────────────────────────────
def recap(sc, s, k):
    heading(sc, k, "Ba lỗi, ba bài học")
    rows = [("Kết nối cất sẵn có thể đã chết", "kiểm tra trước khi dùng"),
            ("Mã migration không được trùng", "để bài kiểm thử canh giúp"),
            ("Báo xong", "khi mọi thứ thật sự xong")]
    mobs = []
    for i, (a, b) in enumerate(rows):
        left = card(k, a, k.PINK, 26, 30, min_w=5.6, bold=False)
        right = card(k, b, k.GREEN, 26, 26, min_w=4.6)
        row = VGroup(left, right).arrange(RIGHT, buff=0.9)
        mobs.append(VGroup(row, arrow(k, left, right, color=k.GREEN)))
    VGroup(*mobs).arrange(DOWN, buff=0.45).move_to(DOWN * 0.4)
    for i, m in enumerate(mobs):
        sc.wait_until(sc.at(i + 1))
        sc.run(FadeIn(m[0][0], shift=RIGHT * 0.2), run_time=0.4)
        sc.run(GrowArrow(m[1]), FadeIn(m[0][1]), run_time=0.5)


def closing(sc, s, k):
    ref = _refresh(k, k.MUTED, 0.5).move_to(UP * 2.0)
    easy = k.label("tự hết khi thử lại  =  dễ bị bỏ qua", 32, k.MUTED).next_to(ref, DOWN, buff=0.4)
    sc.run(Create(ref), FadeIn(easy), run_time=0.7)

    sc.wait_until(sc.at(1))
    no = cross(k, ref)
    sc.run(Create(no), run_time=0.4)

    sc.wait_until(sc.at(2))
    a = card(k, "phần A nghĩ...", k.ACCENT, 28, 16, min_w=3.4).move_to(LEFT * 3.0 + DOWN * 0.8)
    b = card(k, "phần B nghĩ...", k.PURPLE, 28, 16, min_w=3.4).move_to(RIGHT * 3.0 + DOWN * 0.8)
    neq = Text("≠", font=k.MONO, font_size=80, color=k.GOLD).move_to(DOWN * 0.8)
    sc.run(FadeIn(a), FadeIn(b), run_time=0.5)
    sc.run(FadeIn(neq, scale=0.6), run_time=0.4)
    q = k.label("Hai phần nào đang hiểu khác nhau về cùng một chuyện?", 30, k.GOLD,
                bold=True).next_to(VGroup(a, b), DOWN, buff=0.7)
    sc.run(Write(q), run_time=0.9)

    sc.wait_until(sc.at(3))
    sc.run(*[FadeOut(m) for m in (ref, no, easy, a, b, neq, q)], run_time=0.4)
    nxt = k.label("Tập sau: những lỗi khác", 40, k.ACCENT, bold=True).move_to(UP * 0.6)
    sc.run(FadeIn(nxt, shift=UP * 0.2), run_time=0.5)
    sc.wait_until(sc.at(4))
    cmt = bubble(k, "Bạn từng gặp lỗi nào tương tự? Kể ở phần bình luận nhé.", k.GOLD, 40, 28)
    cmt.next_to(nxt, DOWN, buff=0.7)
    sc.run(FadeIn(cmt, shift=UP * 0.2), run_time=0.5)


# ── Thumbnail 1280x720 ───────────────────────────────────────
THUMB_TEXT = {
    "vi": ("TẬP 1  ·  NHẬT KÝ SỬA LỖI", "Lỗi", "lúc bị lúc không", "tải lại là hết?"),
    "en": ("EPISODE 1  ·  BUG DIARY", "Bugs that", "come and go", "just refresh?"),
}


def thumbnail(sc, k, lang="vi"):
    tag_text, line1, line2, sub_text = THUMB_TEXT.get(lang, THUMB_TEXT["vi"])
    tag = k.label(tag_text, 30, k.MUTED, bold=True).to_corner(UP + LEFT, buff=0.6)
    left = VGroup(k.label(line1, 100, k.INK, bold=True), k.label(line2, 100, k.GOLD, bold=True))
    left.arrange(DOWN, aligned_edge=LEFT, buff=0.2).scale_to_fit_width(6.6).to_edge(LEFT, buff=0.75).shift(DOWN * 0.1)
    sub = k.label(sub_text, 46, k.PINK, bold=True).next_to(left, DOWN, aligned_edge=LEFT, buff=0.45)
    codes = VGroup(*[k.label(t, 90, k.PINK, bold=True) for t in ("500", "404")]).arrange(DOWN, buff=0.5)
    heads = k.label("2 heads", 50, k.GOLD, bold=True)
    right = VGroup(codes[0], heads, codes[1]).arrange(DOWN, buff=0.35).move_to(RIGHT * 4.3)
    ref = _refresh(k, k.ACCENT, 0.5).next_to(right, LEFT, buff=0.4)
    sc.add(tag, left, sub, right, ref)
