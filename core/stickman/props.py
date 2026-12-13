"""
core/stickman/props.py
Đạo cụ vẽ tay cho cảnh người que. Mỗi đạo cụ có tên trong PROPS và một chỗ
đặt: "hand" (cầm ở tay), "hands" (cầm hai tay trước ngực), "above" (lơ lửng
trên đầu), "chest" (trên ngực), "beside" (đứng cạnh nhân vật).
"""
from __future__ import annotations

import math
import random

import numpy as np

from core.stickman.draw import (BLUE, COFFEE, GOLD, GRAY, GREEN, INK, NAVY, PAPER, PINK, RED, YELLOW, draw_block,
                                draw_text, drop_shape, ellipse, fill_shape, poly, stroke_line)

# tên -> chỗ đặt
PROPS: dict[str, str] = {
    "mug": "hand", "phone": "hands", "book": "hands", "money": "hand", "letter": "hand",
    "lightbulb": "above", "question": "above", "exclaim": "above", "heart": "above",
    "rain_cloud": "above", "zzz": "above", "broken_heart": "above",
    "stain": "chest", "star_badge": "chest",
    "clock": "beside", "trophy": "beside", "laptop": "beside", "bed": "beside",
}


def spotlight(ctx, x_top, x_floor, y_floor, width, alpha, y_top=-10):
    if alpha <= 0:
        return
    ctx.set_source_rgba(*YELLOW, 0.28 * alpha)
    ctx.move_to(x_top - 30, y_top)
    ctx.line_to(x_top + 30, y_top)
    ctx.line_to(x_floor + width / 2, y_floor)
    ctx.line_to(x_floor - width / 2, y_floor)
    ctx.close_path()
    ctx.fill()
    ellipse(ctx, x_floor, y_floor, width / 2, 16, 0, 7, fill=YELLOW, stroke=None, alpha=0.45 * alpha)
    stroke_line(ctx, [(x_top - 30, y_top), (x_floor - width / 2, y_floor)], 1.6, 3, YELLOW, 0.8 * alpha)
    stroke_line(ctx, [(x_top + 30, y_top), (x_floor + width / 2, y_floor)], 1.6, 4, YELLOW, 0.8 * alpha)


def _at(ctx, x, y, angle=0.0, scale=1.0):
    ctx.save()
    ctx.translate(x, y)
    ctx.rotate(math.radians(angle))
    ctx.scale(scale, scale)


def mug(ctx, x, y, size, angle=0.0, seed=5):
    _at(ctx, x, y, angle)
    w, h = size, size * 1.15
    poly(ctx, [(-w / 2, -h / 2), (w / 2, -h / 2), (w / 2 * 0.88, h / 2), (-w / 2 * 0.88, h / 2)], 2.6, seed, fill=PAPER)
    ellipse(ctx, 0, -h / 2 + 3, w / 2 - 3, 3.5, 0, seed + 1, fill=COFFEE, stroke=None)
    stroke_line(ctx, [(w / 2, -h / 4), (w / 2 + w * 0.32, -h / 6), (w / 2 + w * 0.32, h / 6), (w / 2 * 0.92, h / 4)],
                2.6, seed + 2)
    stroke_line(ctx, [(-w / 2 * 0.7, -h / 8), (w / 2 * 0.7, -h / 8)], 3, seed + 3, RED, 0.8)
    ctx.restore()


def phone(ctx, x, y, size, angle=0.0):
    _at(ctx, x, y, angle)
    w, h = size * 0.6, size
    poly(ctx, [(-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2)], 2.2, 77, fill=NAVY)
    ctx.set_source_rgba(0.6, 0.8, 1.0, 0.9)
    ctx.rectangle(-w / 2 + 3, -h / 2 + 3, w - 6, h - 8)
    ctx.fill()
    ctx.restore()


def book(ctx, x, y, size, angle=0.0):
    _at(ctx, x, y, angle)
    w, h = size * 1.3, size * 0.9
    poly(ctx, [(-w / 2, -h / 2), (0, -h / 2 + 5), (0, h / 2 + 5), (-w / 2, h / 2)], 2.4, 81, fill=(0.95, 0.9, 0.75))
    poly(ctx, [(0, -h / 2 + 5), (w / 2, -h / 2), (w / 2, h / 2), (0, h / 2 + 5)], 2.4, 85, fill=(0.95, 0.9, 0.75))
    for k in range(3):
        stroke_line(ctx, [(-w * 0.4, -h * 0.25 + k * h * 0.2), (-w * 0.08, -h * 0.22 + k * h * 0.2)], 1.6, 90 + k, GRAY)
        stroke_line(ctx, [(w * 0.08, -h * 0.22 + k * h * 0.2), (w * 0.4, -h * 0.25 + k * h * 0.2)], 1.6, 95 + k, GRAY)
    ctx.restore()


def money(ctx, x, y, size):
    for k in range(3):
        ellipse(ctx, x, y - k * size * 0.22, size * 0.5, size * 0.16, 2.2, 120 + k, fill=YELLOW)
    draw_text(ctx, "$", x, y - size * 0.95, size=int(size * 0.7), color=GOLD, anchor="center")


def letter(ctx, x, y, size, angle=0.0):
    _at(ctx, x, y, angle)
    w, h = size * 1.2, size * 0.8
    poly(ctx, [(-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2)], 2.4, 130, fill=PAPER)
    stroke_line(ctx, [(-w / 2, -h / 2), (0, h * 0.1), (w / 2, -h / 2)], 2.2, 131)
    ctx.restore()


def lightbulb(ctx, x, y, size, k=1.0):
    if k <= 0:
        return
    _at(ctx, x, y, 0, 0.7 + 0.3 * k)
    for i in range(7):  # tia sáng
        a = math.radians(-90 + (i - 3) * 30)
        stroke_line(ctx, [(math.cos(a) * size * 0.75, math.sin(a) * size * 0.75),
                          (math.cos(a) * size * 1.0, math.sin(a) * size * 1.0)], 2.4, 140 + i, GOLD, k)
    ellipse(ctx, 0, 0, size * 0.48, size * 0.5, 2.6, 150, fill=YELLOW, alpha=k)
    poly(ctx, [(-size * 0.2, size * 0.45), (size * 0.2, size * 0.45), (size * 0.17, size * 0.72),
               (-size * 0.17, size * 0.72)], 2.4, 151, fill=(0.8, 0.8, 0.8), alpha=k)
    ctx.restore()


def symbol(ctx, x, y, size, text, color, k=1.0):
    if k > 0:
        draw_text(ctx, text, x, y - size * 0.6 - (1 - k) * 10, size=int(size * 1.3), color=color, anchor="center",
                  alpha=k)


def heart(ctx, x, y, size, color=RED, k=1.0, broken=False):
    if k <= 0:
        return
    _at(ctx, x, y, 0, 0.7 + 0.3 * k)
    s = size * 0.5
    ctx.move_to(0, s * 0.9)
    ctx.curve_to(-s * 1.6, -s * 0.2, -s * 0.8, -s * 1.4, 0, -s * 0.5)
    ctx.curve_to(s * 0.8, -s * 1.4, s * 1.6, -s * 0.2, 0, s * 0.9)
    ctx.set_source_rgba(*color, 0.9 * k)
    ctx.fill_preserve()
    ctx.set_source_rgba(*INK, k)
    ctx.set_line_width(2.4)
    ctx.stroke()
    if broken:
        stroke_line(ctx, [(0, -s * 0.5), (-s * 0.2, -s * 0.1), (s * 0.15, s * 0.2), (0, s * 0.9)], 3, 160, PAPER, k)
    ctx.restore()


def rain_cloud(ctx, x, y, size, t, k=1.0):
    if k <= 0:
        return
    _at(ctx, x, y)
    for i, (dx, dy, rr) in enumerate(((-0.45, 0.05, 0.38), (0.0, -0.15, 0.48), (0.45, 0.05, 0.36))):
        ellipse(ctx, dx * size, dy * size, rr * size, rr * size * 0.85, 2.6, 170 + i, fill=(0.82, 0.84, 0.88), alpha=k)
    ellipse(ctx, 0, 0.12 * size, 0.7 * size, 0.22 * size, 0, 175, fill=(0.82, 0.84, 0.88), stroke=None, alpha=k)
    for i in range(4):
        q = (t * 1.6 + i * 0.27) % 1.0
        drop_shape(ctx, (-0.45 + i * 0.3) * size, 0.45 * size + q * 0.7 * size, size * 0.06, 1.6, k * (1 - q),
                   fill=BLUE)
    ctx.restore()


def zzz(ctx, x, y, size, t, k=1.0):
    for i in range(3):
        q = (t * 0.7 + i / 3) % 1.0
        draw_text(ctx, "z", x + q * size, y - q * size * 1.2, size=int(size * (0.4 + 0.3 * q)), color=GRAY,
                  alpha=k * (1 - q) * min(1.0, q * 4))


def clock(ctx, x, y, size, t):
    ellipse(ctx, x, y, size, size, 2.8, 180, fill=PAPER)
    for i in range(12):
        a = math.radians(i * 30)
        stroke_line(ctx, [(x + math.cos(a) * size * 0.8, y + math.sin(a) * size * 0.8),
                          (x + math.cos(a) * size * 0.92, y + math.sin(a) * size * 0.92)], 2, 181 + i)
    a = math.radians(t * 60 - 90)
    stroke_line(ctx, [(x, y), (x + math.cos(a) * size * 0.7, y + math.sin(a) * size * 0.7)], 2.4, 195, RED)
    stroke_line(ctx, [(x, y), (x + size * 0.1, y - size * 0.45)], 3, 196)


def trophy(ctx, x, y, size):
    poly(ctx, [(x - size * 0.45, y - size), (x + size * 0.45, y - size), (x + size * 0.25, y - size * 0.35),
               (x - size * 0.25, y - size * 0.35)], 2.6, 200, fill=YELLOW)
    stroke_line(ctx, [(x, y - size * 0.35), (x, y - size * 0.1)], 3, 201)
    poly(ctx, [(x - size * 0.3, y - size * 0.1), (x + size * 0.3, y - size * 0.1), (x + size * 0.3, y),
               (x - size * 0.3, y)], 2.6, 202, fill=GOLD)


def laptop(ctx, x, y, size):
    poly(ctx, [(x - size * 0.6, y - size * 0.85), (x + size * 0.6, y - size * 0.85), (x + size * 0.55, y - size * 0.1),
               (x - size * 0.55, y - size * 0.1)], 2.6, 210, fill=NAVY)
    ctx.set_source_rgba(0.6, 0.8, 1.0, 0.9)
    ctx.rectangle(x - size * 0.5, y - size * 0.78, size, size * 0.6)
    ctx.fill()
    poly(ctx, [(x - size * 0.75, y - size * 0.1), (x + size * 0.75, y - size * 0.1), (x + size * 0.85, y),
               (x - size * 0.85, y)], 2.6, 215, fill=(0.85, 0.85, 0.85))


def bed(ctx, x, y, size):
    poly(ctx, [(x - size, y - size * 0.35), (x + size, y - size * 0.35), (x + size, y - size * 0.15),
               (x - size, y - size * 0.15)], 2.6, 220, fill=(0.75, 0.82, 0.95))
    stroke_line(ctx, [(x - size, y - size * 0.8), (x - size, y)], 3, 221)
    stroke_line(ctx, [(x + size, y - size * 0.5), (x + size, y)], 3, 222)
    ellipse(ctx, x - size * 0.7, y - size * 0.45, size * 0.22, size * 0.1, 2.2, 223, fill=PAPER)


def stain(ctx, x, y, size, k=1.0):
    if k <= 0:
        return
    rnd = random.Random(42)
    pts = [(x + math.cos(a) * size * k * rnd.uniform(0.6, 1.15), y + math.sin(a) * size * 0.85 * k * rnd.uniform(0.6, 1.15))
           for a in np.linspace(0, 2 * math.pi, 13)[:-1]]
    fill_shape(ctx, pts, COFFEE, 0.85)


def star_badge(ctx, x, y, size, color=RED):
    pts = []
    for i in range(10):
        a = -math.pi / 2 + i * math.pi / 5
        rr = size if i % 2 == 0 else size * 0.45
        pts.append((x + math.cos(a) * rr, y + math.sin(a) * rr))
    ctx.set_source_rgba(*color, 0.9)
    ctx.move_to(*pts[0])
    for p in pts[1:]:
        ctx.line_to(*p)
    ctx.close_path()
    ctx.fill()


def chest_drawer(name):
    """Hàm vẽ lên ngực cho draw_figure(chest=...)."""
    def draw(ctx, hip, neck, s):
        cx, cy = hip[0] + (neck[0] - hip[0]) * 0.56, hip[1] + (neck[1] - hip[1]) * 0.56
        if name == "stain":
            stain(ctx, cx + 6 * s, cy, 13 * s)
        elif name == "star_badge":
            star_badge(ctx, cx, cy, 15 * s)
    return draw


def draw_prop(ctx, name, info, s, t, k=1.0, facing=1):
    """Vẽ đạo cụ `name` theo vị trí cơ thể (info từ draw_figure)."""
    place = PROPS.get(name)
    if place is None or k <= 0:
        return
    r = info["r"]
    if place == "hand":
        hx, hy = info["rhand"] if facing > 0 else info["lhand"]
        if name == "mug":
            mug(ctx, hx + 4 * facing, hy - 10, 24 * s)
        elif name == "money":
            money(ctx, hx + 8 * facing, hy - 4, 30 * s)
        elif name == "letter":
            letter(ctx, hx + 10 * facing, hy - 6, 30 * s, 10 * facing)
    elif place == "hands":
        lx, ly = info["lhand"]
        rx, ry = info["rhand"]
        cx, cy = (lx + rx) / 2, (ly + ry) / 2 - 10
        if name == "phone":
            phone(ctx, cx, cy, 22 * s, -8 * facing)
        else:
            book(ctx, cx, cy - 4, 26 * s, -6 * facing)
    elif place == "above":
        tx, ty = info["top"]
        y = ty - 0.6 * r + math.sin(t * 2.2) * 3
        x = tx + 0.5 * r * facing
        if name == "lightbulb":
            lightbulb(ctx, x, y - 10, 0.9 * r, k)
        elif name == "question":
            symbol(ctx, x, y, 1.0 * r, "?", RED, k)
        elif name == "exclaim":
            symbol(ctx, x, y, 1.0 * r, "!", RED, k)
        elif name in ("heart", "broken_heart"):
            heart(ctx, x, y, 0.9 * r, PINK, k, broken=name == "broken_heart")
        elif name == "rain_cloud":
            rain_cloud(ctx, tx, ty - 0.9 * r, 1.4 * r, t, k)
        elif name == "zzz":
            zzz(ctx, tx + 0.6 * r * facing, ty - 0.2 * r, 1.1 * r, t, k)
    elif place == "beside":
        hip_x, hip_y = info["hip"]
        floor = max(info["lfoot"][1], info["rfoot"][1])
        bx = hip_x + 3.6 * r * facing
        if name == "clock":
            clock(ctx, bx, hip_y - 2.6 * r, 1.3 * r, t)
        elif name == "trophy":
            trophy(ctx, bx, floor, 1.8 * r)
        elif name == "laptop":
            laptop(ctx, bx, hip_y + 0.2 * r, 1.6 * r)
        elif name == "bed":
            bed(ctx, bx, floor, 2.4 * r)


# ── Bong bóng, biểu đồ ─────────────────────────────────────
def thought(ctx, x, y, w, h, tail_to, k, seed=11):
    """Bong bóng suy nghĩ tâm (x, y); k: 0..1 hiện dần."""
    if k <= 0:
        return
    ctx.save()
    ctx.translate(x, y)
    ctx.scale(0.85 + 0.15 * k, 0.85 + 0.15 * k)
    ctx.push_group()
    rnd = random.Random(seed)
    for i in range(11):
        a = 2 * math.pi * i / 11
        br = (w + h) * 0.14 * rnd.uniform(0.85, 1.1)
        ellipse(ctx, math.cos(a) * w * 0.42, math.sin(a) * h * 0.38, br, br * 0.9, 2.6, seed + i, fill=PAPER)
    ellipse(ctx, 0, 0, w * 0.47, h * 0.42, 0, seed, fill=PAPER, stroke=None)
    tx, ty = tail_to[0] - x, tail_to[1] - y
    for j, (fr, rr) in enumerate(((0.55, 10), (0.8, 6))):
        ellipse(ctx, tx * fr, ty * fr + (1 - fr) * h * 0.4, rr, rr * 0.9, 2.4, seed + 30 + j, fill=PAPER)
    ctx.pop_group_to_source()
    ctx.paint_with_alpha(k)
    ctx.restore()


def speech(ctx, x, y, w, h, tail_to, k, seed=21):
    """Bong bóng lời thoại bo góc, tâm (x, y), đuôi chỉ về tail_to."""
    if k <= 0:
        return
    ctx.push_group()
    pts = []
    rr = min(w, h) * 0.3
    for cx, cy, a0 in ((x + w / 2 - rr, y - h / 2 + rr, -90), (x + w / 2 - rr, y + h / 2 - rr, 0),
                       (x - w / 2 + rr, y + h / 2 - rr, 90), (x - w / 2 + rr, y - h / 2 + rr, 180)):
        for i in range(5):
            a = math.radians(a0 + i * 22.5)
            pts.append((cx + math.cos(a) * rr, cy + math.sin(a) * rr))
    base = (x + (tail_to[0] - x) * 0.25, y + h / 2)
    tail = [(base[0] - 14, y + h / 2 - 2), (tail_to[0], tail_to[1]), (base[0] + 14, y + h / 2 - 2)]
    fill_shape(ctx, pts, PAPER)
    ctx.set_source_rgb(*PAPER)
    ctx.move_to(*tail[0])
    ctx.line_to(*tail[1])
    ctx.line_to(*tail[2])
    ctx.close_path()
    ctx.fill()
    stroke_line(ctx, pts[:-1] + [pts[0]], 2.6, seed, amount=0.3)
    stroke_line(ctx, tail, 2.6, seed + 1, amount=0.3)
    ctx.set_source_rgb(*PAPER)  # xoá đoạn viền giữa đuôi và bong bóng
    ctx.set_line_width(4)
    ctx.move_to(tail[0][0] + 3, y + h / 2)
    ctx.line_to(tail[2][0] - 3, y + h / 2)
    ctx.stroke()
    ctx.pop_group_to_source()
    ctx.paint_with_alpha(k)


def bar(ctx, x, base, w, h, value, color, seed, label="", value_text="", k_text=1.0):
    """Cột dọc đáy tại base; value 0..1 là phần đã tô."""
    poly(ctx, [(x, base - h), (x + w, base - h), (x + w, base), (x, base)], 2.6, seed)
    if value > 0:
        ctx.set_source_rgba(*color, 0.85)
        fh = (h - 6) * value
        ctx.rectangle(x + 4, base - 3 - fh, w - 8, fh)
        ctx.fill()
    if label:
        draw_block(ctx, label, x + w / 2, base + 8, w + 60, 34, 24, color=GRAY, anchor="center", max_lines=1)
    if value_text:
        draw_text(ctx, value_text, x + w / 2, base - 6 - (h - 6) * value - 64, size=54, color=color, anchor="center",
                  alpha=k_text)


def arrow(ctx, x0, y0, x1, y1, progress=1.0, color=INK, seed=230, lw=3.0):
    if progress <= 0:
        return
    mx, my = (x0 + x1) / 2, (y0 + y1) / 2 - abs(x1 - x0) * 0.12
    stroke_line(ctx, [(x0, y0), (mx, my), (x1, y1)], lw, seed, color, progress=progress)
    if progress >= 1:
        a = math.atan2(y1 - my, x1 - mx)
        for d in (-1, 1):
            b = a + math.pi + d * 0.45
            stroke_line(ctx, [(x1, y1), (x1 + math.cos(b) * 16, y1 + math.sin(b) * 16)], lw, seed + 1 + d, color)


BAR_COLORS = (YELLOW, GREEN, BLUE, RED)
