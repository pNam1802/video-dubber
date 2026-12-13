"""
core/stickman/figure.py
Người que có khớp: thân một nét, tay/chân hai đoạn, bàn tay/chân hình bầu dục
nhỏ, đầu tròn có tóc. Diễn bằng cả người (tư thế) + mặt (biểu cảm).

Góc khớp theo core/stickman/draw.vec: 0 là thẳng xuống, 90 sang phải, 180
thẳng lên. Tay "l"/"r" là tay bên TRÁI/PHẢI màn hình. Tư thế trong POSES viết
cho nhân vật quay sang PHẢI; mirror() lật lại khi nhân vật quay sang trái.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import cairo

from core.stickman.draw import (INK, PAPER, RED, drop_shape, ease, ellipse, stroke_line, vec)

STAND = dict(x=0.0, y=0.0, lean=0.0, tilt=0.0, f=0.0,
             lua=-14.0, lfa=-6.0, rua=14.0, rfa=6.0,
             lth=-7.0, lsh=0.0, rth=7.0, rsh=0.0)

# Tư thế có tên (quay sang phải). "walk"/"run"/"wave" có chuyển động riêng
# (xem pose_at). "sit" vẽ kèm ghế.
POSES: dict[str, dict] = {
    "stand": dict(f=0.3),
    "talk": dict(f=0.4, rua=55, rfa=50, lua=-16, lfa=-10),
    "wave": dict(f=0.3, rua=150, rfa=-20),
    "point": dict(f=0.5, rua=100, rfa=-5, tilt=4),
    "present": dict(f=0.4, rua=62, rfa=38, lua=-20, lfa=-15),
    "shrug": dict(f=0.2, lua=-55, lfa=-95, rua=55, rfa=95, tilt=8),
    "cheer": dict(f=0.1, lua=-150, lfa=-15, rua=150, rfa=15),
    "shock": dict(f=0.1, lua=-58, lfa=-40, rua=58, rfa=40),
    "think": dict(f=0.4, rua=80, rfa=135, tilt=8, lua=-18, lfa=-30),
    "head_scratch": dict(f=0.3, rua=152, rfa=42, tilt=-10),
    "facepalm": dict(f=0.2, rua=110, rfa=95, tilt=-8, lean=-4),
    "hold": dict(f=0.2, lua=-25, lfa=85, rua=25, rfa=-85, tilt=-6, lean=-2),
    "sip": dict(f=0.2, rua=112, rfa=96, lua=-12, lfa=-8),
    "sad": dict(f=0.2, lean=-5, tilt=-14, lua=-4, lfa=0, rua=4, rfa=0),
    "cross_arms": dict(f=0.2, lua=-20, lfa=100, rua=20, rfa=-100, tilt=4),
    "sit": dict(f=0.5, lth=82, lsh=-84, rth=76, rsh=-78, lua=30, lfa=40, rua=18, rfa=50),
    "walk": dict(f=0.5),
    "run": dict(f=0.6, lean=-10),
    "trip": dict(f=0.5, lean=-28, lua=-150, lfa=20, rua=150, rfa=-20, lth=-30, rth=30, rsh=40, y=10),
    "tired": dict(f=0.2, lean=-10, tilt=-18, lua=-2, lfa=0, rua=2, rfa=0, lth=-4, rth=4, y=6),
}


@dataclass(frozen=True)
class Face:
    eyes: str = "normal"      # normal | wide | squint | closed
    brows: str = "neutral"    # neutral | worried | angry | raised | sad
    mouth: str = "smile"      # smile | grin | frown | flat | wavy | o | open
    sweat: float = 0.0
    blush: bool = False
    tears: bool = False


FACES: dict[str, Face] = {
    "neutral": Face(mouth="flat"),
    "happy": Face(mouth="smile"),
    "grin": Face(eyes="squint", brows="raised", mouth="grin"),
    "sad": Face(brows="sad", mouth="frown"),
    "crying": Face(eyes="closed", brows="sad", mouth="frown", tears=True),
    "worried": Face(brows="worried", mouth="wavy", sweat=0.6),
    "shocked": Face(eyes="wide", brows="raised", mouth="open", sweat=0.5),
    "surprised": Face(eyes="wide", brows="raised", mouth="o"),
    "angry": Face(brows="angry", mouth="frown"),
    "embarrassed": Face(brows="worried", mouth="wavy", blush=True, sweat=0.4),
    "thinking": Face(eyes="squint", brows="raised", mouth="flat"),
    "sleepy": Face(eyes="closed", mouth="flat"),
    "proud": Face(eyes="squint", mouth="smile", blush=True),
}

HAIRS = ("tufts", "long", "spiky", "bun", "bald")


def mirror(pose: dict) -> dict:
    """Lật trái-phải: tư thế quay sang phải -> quay sang trái."""
    p = {**STAND, **pose}
    return dict(p, lean=-p["lean"], tilt=-p["tilt"], f=-p["f"], x=-p["x"],
                lua=-p["rua"], lfa=-p["rfa"], rua=-p["lua"], rfa=-p["lfa"],
                lth=-p["rth"], lsh=-p["rsh"], rth=-p["lth"], rsh=-p["lsh"])


def walk_cycle(phase: float, stride=24.0) -> dict:
    s, c = math.sin(phase), math.cos(phase)
    return dict(lth=-stride * s, rth=stride * s,
                lsh=max(0.0, 26 * c) * 0.9 - 4, rsh=max(0.0, -26 * c) * 0.9 - 4,
                lua=stride * 0.8 * s - 6, rua=-stride * 0.8 * s + 6, lfa=12, rfa=12,
                y=-abs(c) * 4)


def pose_at(name: str, t: float, facing: int = 1) -> dict:
    """Tư thế tên `name` ở thời điểm t (giây), quay sang phải (facing=1) hoặc trái (-1)."""
    p = {**STAND, **POSES.get(name, POSES["stand"])}
    if name in ("walk", "run"):
        p.update(walk_cycle(t * (7.5 if name == "walk" else 11), 24 if name == "walk" else 34))
    elif name == "wave":
        p["rua"] += math.sin(t * 9) * 14
    elif name == "talk":
        p["rfa"] += math.sin(t * 3.1) * 10
        p["rua"] += math.sin(t * 2.3) * 6
    return p if facing > 0 else mirror(p)


def blend(a: dict, b: dict, k: float) -> dict:
    k = ease(k)
    return {key: a[key] + (b[key] - a[key]) * k for key in a}


def draw_figure(ctx, hx, hy, s, pose, face: Face, seed=1, t=0.0, idle=True, hair="tufts", chest=None):
    """Vẽ người que, hông tại (hx, hy), tỉ lệ s (đầu bán kính 25*s).
    chest(ctx, hip, neck, s): vẽ thêm lên ngực (vết bẩn, huy hiệu).
    Trả về vị trí đầu, tay, chân để gắn đạo cụ."""
    p = {**STAND, **pose}
    if idle:  # thở nhẹ để nhân vật không đứng hình
        p["lean"] += math.sin(t * 2.1 + seed) * 1.2
        p["tilt"] += math.sin(t * 1.3 + seed * 2) * 2.0
    r = 25 * s
    lw = 2.4 + 1.0 * s
    hx += p["x"]
    hy += p["y"]
    torso = 74 * s
    nx, ny = vec(180 + p["lean"], torso)
    neck = (hx + nx, hy + ny)
    sx, sy = vec(180 + p["lean"], torso * 0.84)
    shoulder = (hx + sx, hy + sy)

    def limb(base, a1, rel, l1, l2):
        e = (base[0] + vec(a1, l1)[0], base[1] + vec(a1, l1)[1])
        h = (e[0] + vec(a1 + rel, l2)[0], e[1] + vec(a1 + rel, l2)[1])
        return [base, e, h]

    larm = limb(shoulder, p["lua"], p["lfa"], 33 * s, 31 * s)
    rarm = limb(shoulder, p["rua"], p["rfa"], 33 * s, 31 * s)
    lleg = limb((hx, hy), p["lth"], p["lsh"], 40 * s, 40 * s)
    rleg = limb((hx, hy), p["rth"], p["rsh"], 40 * s, 40 * s)

    face_dir = 1 if p["f"] >= 0 else -1
    for k, leg in enumerate((lleg, rleg)):
        stroke_line(ctx, leg, lw, seed * 100 + 10 + k)
        fx, fy = leg[-1]
        ellipse(ctx, fx + face_dir * 0.22 * r, fy + 0.04 * r, 0.3 * r, 0.13 * r, lw * 0.9,
                seed * 100 + 20 + k, fill=PAPER)
    stroke_line(ctx, [(hx, hy), shoulder, neck], lw, seed * 100 + 1)
    if chest:
        chest(ctx, (hx, hy), neck, s)
    hcx, hcy = vec(180 + p["lean"] + p["tilt"] * 0.3, r + 1)
    head = (neck[0] + hcx, neck[1] + hcy)
    ctx.save()
    ctx.translate(*head)
    ctx.rotate(math.radians(-p["tilt"]))
    draw_head(ctx, r, lw, face, p["f"], seed, t, hair)
    ctx.restore()
    # Tay vẽ SAU đầu: tay đặt lên đầu/cằm phải nằm trên mặt.
    for k, arm in enumerate((larm, rarm)):
        stroke_line(ctx, arm, lw, seed * 100 + 30 + k)
        ex, ey = arm[-1]
        ellipse(ctx, ex, ey, 0.2 * r, 0.15 * r, lw * 0.9, seed * 100 + 40 + k, fill=PAPER)
    return dict(head=head, r=r, lhand=larm[-1], rhand=rarm[-1], neck=neck, hip=(hx, hy),
                lfoot=lleg[-1], rfoot=rleg[-1], shoulder=shoulder, top=(head[0], head[1] - 1.7 * r))


def draw_hair(ctx, r, lw, seed, hair):
    if hair == "tufts":
        stroke_line(ctx, [(0.05 * r, -0.98 * r), (0.2 * r, -1.35 * r), (0.62 * r, -1.62 * r)], lw * 0.85, seed * 100 + 51)
        stroke_line(ctx, [(-0.08 * r, -0.97 * r), (0.0, -1.3 * r), (0.32 * r, -1.68 * r)], lw * 0.85, seed * 100 + 52)
    elif hair == "long":
        for side in (-1, 1):
            stroke_line(ctx, [(side * 0.2 * r, -1.02 * r), (side * 0.95 * r, -0.75 * r), (side * 1.12 * r, 0.1 * r),
                              (side * 1.05 * r, 0.95 * r)], lw * 0.85, seed * 100 + 53 + side)
        stroke_line(ctx, [(-0.6 * r, -0.8 * r), (0.1 * r, -1.08 * r), (0.7 * r, -0.75 * r)], lw * 0.85, seed * 100 + 56)
    elif hair == "spiky":
        pts = [(-0.7 * r, -0.72 * r)]
        for i in range(5):
            x = -0.55 * r + i * 0.28 * r
            pts += [(x, -1.38 * r - (0.1 * r if i % 2 else 0)), (x + 0.14 * r, -0.98 * r)]
        stroke_line(ctx, pts, lw * 0.85, seed * 100 + 57, amount=0.4)
    elif hair == "bun":
        ellipse(ctx, 0.1 * r, -1.25 * r, 0.32 * r, 0.28 * r, lw * 0.85, seed * 100 + 58, fill=INK)


def draw_head(ctx, r, lw, face: Face, f, seed, t, hair="tufts"):
    if hair == "bun":
        draw_hair(ctx, r, lw, seed, hair)
    ellipse(ctx, 0, 0, r, r * 0.98, lw, seed * 100 + 50, fill=PAPER)
    if hair != "bun":
        draw_hair(ctx, r, lw, seed, hair)
    cx = f * 0.32 * r
    blink = (t + seed * 0.37) % 3.7 < 0.12
    open_k = {"normal": 1.0, "wide": 1.35, "squint": 0.45, "closed": 0.0}.get(face.eyes, 1.0)
    if blink and face.eyes != "closed":
        open_k = 0.12
    for side in (-1, 1):
        ex, ey = cx + side * 0.27 * r, -0.04 * r
        if open_k <= 0.15:
            curve = 0.05 * r if face.eyes == "closed" else 0.0
            stroke_line(ctx, [(ex - 0.1 * r, ey), (ex, ey + curve), (ex + 0.1 * r, ey)], lw * 0.8, seed + side)
        else:
            rx, ry = 0.085 * r * (1.15 if face.eyes == "wide" else 1), 0.16 * r * open_k
            ctx.set_source_rgb(*INK)
            ctx.save()
            ctx.translate(ex, ey)
            ctx.scale(rx, ry)
            ctx.arc(0, 0, 1, 0, 2 * math.pi)
            ctx.restore()
            ctx.fill()
        by = ey - 0.33 * r - (0.06 * r if face.eyes == "wide" else 0)
        di, do = {"neutral": (0, 0), "worried": (-0.1, 0.05), "angry": (0.08, -0.05),
                  "raised": (-0.08, -0.08), "sad": (-0.12, 0.06)}.get(face.brows, (0, 0))
        inner = (ex - side * 0.1 * r, by + di * r)
        outer = (ex + side * 0.13 * r, by + do * r)
        stroke_line(ctx, [inner, outer], lw * 0.85, seed * 10 + side + 5)
        if face.tears:
            drop_shape(ctx, ex + side * 0.02 * r, ey + 0.3 * r + (t * 30 % (0.4 * r)), 0.07 * r, lw * 0.6)
    mx, my = cx, 0.42 * r
    m = face.mouth
    if m == "smile":
        stroke_line(ctx, [(mx - 0.2 * r, my - 0.04 * r), (mx, my + 0.08 * r), (mx + 0.2 * r, my - 0.04 * r)], lw * 0.85, seed + 61)
    elif m == "grin":
        ctx.set_source_rgb(*INK)
        ctx.move_to(mx - 0.26 * r, my - 0.08 * r)
        ctx.curve_to(mx - 0.26 * r, my + 0.3 * r, mx + 0.26 * r, my + 0.3 * r, mx + 0.26 * r, my - 0.08 * r)
        ctx.close_path()
        ctx.fill()
    elif m == "frown":
        stroke_line(ctx, [(mx - 0.18 * r, my + 0.08 * r), (mx, my - 0.03 * r), (mx + 0.18 * r, my + 0.08 * r)], lw * 0.85, seed + 62)
    elif m == "flat":
        stroke_line(ctx, [(mx - 0.15 * r, my + 0.02 * r), (mx + 0.15 * r, my)], lw * 0.85, seed + 63)
    elif m == "wavy":
        stroke_line(ctx, [(mx - 0.2 * r, my), (mx - 0.1 * r, my - 0.05 * r), (mx, my + 0.03 * r),
                          (mx + 0.1 * r, my - 0.05 * r), (mx + 0.2 * r, my)], lw * 0.8, seed + 64, amount=0.3)
    elif m == "o":
        ellipse(ctx, mx, my + 0.04 * r, 0.1 * r, 0.13 * r, lw * 0.8, seed + 65, fill=INK)
    elif m == "open":
        ellipse(ctx, mx, my + 0.08 * r, 0.2 * r, 0.22 * r, lw * 0.8, seed + 66, fill=INK)
    if face.sweat > 0:
        for k, (dx, dy) in enumerate(((1.25, -0.5), (1.45, -0.1), (-1.3, -0.4))):
            a = min(1.0, face.sweat * 1.5 - k * 0.25)
            if a > 0:
                drop_shape(ctx, dx * r, dy * r + math.sin(t * 6 + k) * 1.5, 0.11 * r, lw * 0.7, a)
    if face.blush:
        for side in (-1, 1):
            ellipse(ctx, cx + side * 0.5 * r, 0.22 * r, 0.14 * r, 0.07 * r, 0, seed + side, fill=RED, stroke=None,
                    alpha=0.25)


def chair(ctx, x, y, s, seed, facing=1):
    """Ghế nhìn nghiêng, (x, y) là giữa mặt ghế; lưng ghế ở phía sau nhân vật."""
    w = 46 * s
    stroke_line(ctx, [(x - w / 2, y), (x + w / 2, y)], 2.8, seed)
    stroke_line(ctx, [(x - w / 2 + 4, y), (x - w / 2 + 2, y + 58 * s)], 2.6, seed + 1)
    stroke_line(ctx, [(x + w / 2 - 4, y), (x + w / 2 - 2, y + 58 * s)], 2.6, seed + 2)
    bx = x - facing * w / 2
    stroke_line(ctx, [(bx, y), (bx - facing * 4, y - 62 * s)], 2.8, seed + 3)


def render_check() -> bytes:
    """Vẽ một nhân vật ra PNG — dùng trong test để chắc cairo chạy được."""
    import io

    surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, 200, 300)
    ctx = cairo.Context(surf)
    draw_figure(ctx, 100, 200, 1.0, pose_at("wave", 0.5), FACES["happy"])
    buf = io.BytesIO()
    surf.write_to_png(buf)
    return buf.getvalue()
