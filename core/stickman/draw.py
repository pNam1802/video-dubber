"""
core/stickman/draw.py
Nét vẽ kiểu B1 (Minimal Line Art, theo kaomei/stickman-video-director, MIT):
nét bút đen hơi run tay trên nền giấy kẻ ô mờ, vài điểm màu marker.

Nét run nhưng ỔN ĐỊNH giữa các khung: độ lệch lấy từ seed cố định của từng nét,
nên người que không "sôi" nét khi đứng yên. Chữ vẽ bằng PIL rồi dán vào cairo
(pycairo không nạp được file font).
"""
from __future__ import annotations

import math
import random
from functools import lru_cache
from pathlib import Path

import cairo
import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H = 1280, 720
# Dải phụ đề ở đáy: không vẽ gì khác xuống dưới đường này.
CAPTION_TOP = 610
PAPER = (0xFD / 255, 0xFD / 255, 0xFC / 255)
INK = (0.08, 0.08, 0.09)
RED = (0.86, 0.20, 0.18)
YELLOW = (0.98, 0.78, 0.22)
GOLD = (0.85, 0.62, 0.05)
GREEN = (0.30, 0.62, 0.38)
BLUE = (0.25, 0.48, 0.80)
NAVY = (0.16, 0.24, 0.40)
GRAY = (0.45, 0.47, 0.50)
CAPTION_INK = (0.23, 0.25, 0.27)
COFFEE = (0.52, 0.33, 0.18)
PINK = (0.93, 0.45, 0.55)

FONT_DIR = Path(__file__).resolve().parent.parent / "fonts"
# Patrick Hand (OFL): chữ viết tay có đủ dấu tiếng Việt — Caveat thiếu Ệ, Ứ.
FONT_HAND = str(FONT_DIR / "PatrickHand.ttf")
FONT_CAPTION = str(FONT_DIR / "BeVietnamPro-SemiBold.ttf")


def ease(x: float) -> float:
    x = min(1.0, max(0.0, x))
    return x * x * (3 - 2 * x)


def ramp(t: float, start: float, dur: float = 0.35) -> float:
    return ease((t - start) / dur) if dur > 0 else float(t >= start)


def vec(a_deg: float, length: float):
    """Góc tính từ hướng thẳng xuống, tăng dần ngược chiều kim đồng hồ: 90 là sang phải."""
    a = math.radians(a_deg)
    return math.sin(a) * length, math.cos(a) * length


# ── Nét bút ─────────────────────────────────────────────────
def _catmull(ctx, pts, closed=False):
    if closed:
        pts = pts + pts[:3]
    ctx.move_to(*pts[0])
    if len(pts) == 2:
        ctx.line_to(*pts[1])
        return
    ext = [pts[0]] + pts + [pts[-1]]
    for i in range(1, len(ext) - 2):
        p0, p1, p2, p3 = ext[i - 1], ext[i], ext[i + 1], ext[i + 2]
        c1 = (p1[0] + (p2[0] - p0[0]) / 6, p1[1] + (p2[1] - p0[1]) / 6)
        c2 = (p2[0] - (p3[0] - p1[0]) / 6, p2[1] - (p3[1] - p1[1]) / 6)
        ctx.curve_to(*c1, *c2, *p2)


def wobble(pts, seed, amount=1.0):
    rnd = random.Random(seed)
    out = [pts[0]]
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        dx, dy = x1 - x0, y1 - y0
        length = math.hypot(dx, dy) or 1
        nx, ny = -dy / length, dx / length
        off = rnd.uniform(-1, 1) * (0.6 + 0.012 * length) * amount
        out.append((x0 + dx / 2 + nx * off, y0 + dy / 2 + ny * off))
        out.append((x1, y1))
    return out


def partial(pts, progress):
    """Đoạn đầu của đường gấp khúc, dài bằng progress (0..1) tổng chiều dài."""
    lengths = [math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts, pts[1:])]
    target = sum(lengths) * progress
    out = [pts[0]]
    for (a, b), length in zip(zip(pts, pts[1:]), lengths):
        if target <= 0:
            break
        if length <= target:
            out.append(b)
        else:
            k = target / length
            out.append((a[0] + (b[0] - a[0]) * k, a[1] + (b[1] - a[1]) * k))
        target -= length
    return out


def stroke_line(ctx, pts, lw, seed, color=INK, alpha=1.0, progress=1.0, amount=1.0):
    pts = wobble(pts, seed, amount)
    if progress < 1.0:
        pts = partial(pts, progress)
        if len(pts) < 2:
            return
    ctx.set_source_rgba(*color, alpha)
    ctx.set_line_width(lw)
    ctx.set_line_cap(cairo.LINE_CAP_ROUND)
    ctx.set_line_join(cairo.LINE_JOIN_ROUND)
    _catmull(ctx, pts)
    ctx.stroke()


def blob_points(cx, cy, rx, ry, seed, n=26, rough=0.035, overshoot=0.22):
    rnd = random.Random(seed)
    a0 = rnd.uniform(0, 2 * math.pi)
    noise = [rnd.uniform(-1, 1) for _ in range(3)]
    pts = []
    for i in range(n + 1):
        a = a0 + (2 * math.pi + overshoot) * i / n
        k = 1 + rough * sum(noise[j] * math.sin((j + 1) * a + j) for j in range(3)) / 2
        pts.append((cx + math.cos(a) * rx * k, cy + math.sin(a) * ry * k))
    return pts


def ellipse(ctx, cx, cy, rx, ry, lw, seed, fill=None, stroke=INK, alpha=1.0, rough=0.035):
    pts = blob_points(cx, cy, rx, ry, seed, rough=rough)
    if fill is not None:
        ctx.set_source_rgba(*fill, alpha)
        _catmull(ctx, pts[:-1], closed=True)
        ctx.fill()
    if stroke is not None and lw > 0:
        ctx.set_source_rgba(*stroke, alpha)
        ctx.set_line_width(lw)
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        _catmull(ctx, pts)
        ctx.stroke()


def poly(ctx, pts, lw, seed, fill=None, stroke=INK, alpha=1.0):
    if fill is not None:
        ctx.set_source_rgba(*fill, alpha)
        ctx.move_to(*pts[0])
        for p in pts[1:]:
            ctx.line_to(*p)
        ctx.close_path()
        ctx.fill()
    if stroke is not None:
        closed = pts + [pts[0]]
        for k, (a, b) in enumerate(zip(closed, closed[1:])):
            stroke_line(ctx, [a, b], lw, seed + k, stroke, alpha)


def fill_shape(ctx, pts, color, alpha=1.0):
    ctx.set_source_rgba(*color, alpha)
    _catmull(ctx, pts, closed=True)
    ctx.fill()


# ── Nền giấy ────────────────────────────────────────────────
@lru_cache(maxsize=1)
def paper_surface():
    surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, W, H)
    ctx = cairo.Context(surf)
    ctx.set_source_rgb(*PAPER)
    ctx.paint()
    ctx.set_source_rgba(76 / 255, 90 / 255, 105 / 255, 0.045)
    ctx.set_line_width(0.8)
    for x in range(0, W + 1, 64):
        ctx.move_to(x + 0.5, 0)
        ctx.line_to(x + 0.5, CAPTION_TOP)
    for y in range(0, CAPTION_TOP + 1, 64):
        ctx.move_to(0, y + 0.5)
        ctx.line_to(W, y + 0.5)
    ctx.stroke()
    return surf


# ── Chữ (PIL -> cairo) ──────────────────────────────────────
_KEEP: list = []


@lru_cache(maxsize=512)
def text_surface(text, font=FONT_HAND, size=64, color=INK):
    f = ImageFont.truetype(font, size)
    left, top, right, bottom = f.getbbox(text or " ")
    w, h = max(1, right - left + 8), max(1, bottom - top + 8)
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    ImageDraw.Draw(img).text((4 - left, 4 - top), text, font=f, fill=tuple(int(c * 255) for c in color) + (255,))
    arr = np.asarray(img).astype(np.float32)
    a = arr[..., 3] / 255.0
    bgra = np.empty_like(arr)
    bgra[..., 0] = arr[..., 2] * a
    bgra[..., 1] = arr[..., 1] * a
    bgra[..., 2] = arr[..., 0] * a
    bgra[..., 3] = arr[..., 3]
    data = bytearray(bgra.astype(np.uint8).tobytes())
    stride = cairo.ImageSurface.format_stride_for_width(cairo.FORMAT_ARGB32, w)
    if stride != w * 4:  # cairo đòi hàng căn lề: chép lại theo stride
        padded = bytearray(stride * h)
        for row in range(h):
            padded[row * stride:row * stride + w * 4] = data[row * w * 4:(row + 1) * w * 4]
        data = padded
    surf = cairo.ImageSurface.create_for_data(data, cairo.FORMAT_ARGB32, w, h, stride)
    _KEEP.append(data)  # bộ nhớ phải sống cùng surface
    return surf, w, h


def text_size(text, size=64, font=FONT_HAND):
    _, w, h = text_surface(text, font, size, INK)
    return w, h


def draw_text(ctx, text, x, y, size=64, color=INK, font=FONT_HAND, reveal=1.0, alpha=1.0, anchor="left"):
    """Vẽ chữ, góc trên-trái tại (x, y) (anchor đổi theo chiều ngang).
    reveal < 1 thì lộ dần từ trái sang như đang viết."""
    if not text or reveal <= 0 or alpha <= 0:
        return 0, 0
    surf, w, h = text_surface(text, font, size, color)
    if anchor == "center":
        x -= w / 2
    elif anchor == "right":
        x -= w
    ctx.save()
    ctx.rectangle(x, y - 4, w * min(1.0, reveal), h + 8)
    ctx.clip()
    ctx.set_source_surface(surf, x, y)
    ctx.paint_with_alpha(alpha)
    ctx.restore()
    return w, h


def fit_lines(text, max_w, size, min_size, font=FONT_HAND, max_lines=2):
    """Cỡ chữ lớn nhất (từ size giảm dần) để text vừa max_w, ngắt tối đa max_lines
    dòng. Trả về (cỡ, [các dòng])."""
    words = text.split()
    for s in range(size, min_size - 1, -4):
        lines, cur = [], ""
        for word in words:
            trial = f"{cur} {word}".strip()
            if text_size(trial, s, font)[0] <= max_w or not cur:
                cur = trial
            else:
                lines.append(cur)
                cur = word
        if cur:
            lines.append(cur)
        if len(lines) <= max_lines and all(text_size(line, s, font)[0] <= max_w for line in lines):
            return s, lines
    return min_size, lines[:max_lines]


def draw_block(ctx, text, x, y, max_w, size, min_size=28, color=INK, reveal=1.0, alpha=1.0, anchor="left",
               max_lines=2, gap=1.05):
    """Khối chữ tự co và xuống dòng; trả về chiều cao đã dùng."""
    if not text:
        return 0
    s, lines = fit_lines(text, max_w, size, min_size, max_lines=max_lines)
    total = sum(len(line) for line in lines) or 1
    done, yy = 0, y
    for line in lines:
        part = (reveal * total - done) / max(1, len(line))
        draw_text(ctx, line, x, yy, size=s, color=color, reveal=part, alpha=alpha, anchor=anchor)
        done += len(line)
        yy += s * gap
    return yy - y


def underline(ctx, x, y, w, progress, color=RED, seed=3, lw=5):
    if progress > 0:
        stroke_line(ctx, [(x, y), (x + w * 0.5, y + 3), (x + w, y - 2)], lw, seed, color, 0.9, progress=progress)


def drop_shape(ctx, x, y, size, lw, alpha=1.0, fill=None):
    """Giọt nước (mồ hôi, nước mắt, cà phê)."""
    ctx.move_to(x, y - size * 1.6)
    ctx.curve_to(x + size * 1.1, y, x + size, y + size, x, y + size)
    ctx.curve_to(x - size, y + size, x - size * 1.1, y, x, y - size * 1.6)
    if fill is not None:
        ctx.set_source_rgba(*fill, alpha)
        ctx.fill_preserve()
    ctx.set_source_rgba(*INK, alpha)
    ctx.set_line_width(lw)
    ctx.stroke()
