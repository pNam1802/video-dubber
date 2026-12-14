"""Vùng tóc + vùng váy/áo cho chuyển động "chỉ tóc, mắt, vạt áo" — thân người đứng yên.

Tóc tách bằng màu (tóc nhân vật thường một màu ít bão hoà hoặc một màu riêng) cộng vị trí:
quanh đầu ngoài khuôn mặt, và các lọn rủ hai bên thân; bỏ da (ấm/hồng) và dải giữa ngực
dưới cằm (cổ áo, sơ mi) để không làm méo người.
"""
from __future__ import annotations

import cv2
import numpy as np


def _smooth(x, e0, e1):
    t = np.clip((x - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


def hair_color_ref(rgb: np.ndarray, a: np.ndarray, face: tuple[float, float], hh: float) -> np.ndarray:
    """Màu tóc tham chiếu (Lab): lấy vùng đỉnh đầu, phía trên mặt."""
    fx, fy = face
    y0, y1 = int(max(0, fy - 0.62 * hh)), int(max(1, fy - 0.38 * hh))
    x0, x1 = int(max(0, fx - 0.25 * hh)), int(fx + 0.25 * hh)
    lab = cv2.cvtColor(np.clip(rgb, 0, 255).astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
    patch = lab[y0:y1, x0:x1].reshape(-1, 3)
    al = a[y0:y1, x0:x1].reshape(-1)
    patch = patch[al > 0.8] if (al > 0.8).any() else lab.reshape(-1, 3)
    return np.median(patch, axis=0)


def hair_mask(rgb, a, face, hh, neck, hips_y) -> np.ndarray:
    ch, cw = a.shape
    fx, fy = face
    lab = cv2.cvtColor(np.clip(rgb, 0, 255).astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
    ref = hair_color_ref(rgb, a, face, hh)
    # khoảng cách màu tới tóc, nặng ở sắc độ (a, b), nhẹ ở độ sáng (tóc có bóng tối/sáng)
    d = np.sqrt(((lab[..., 1] - ref[1]) * 1.6) ** 2 + ((lab[..., 2] - ref[2]) * 1.6) ** 2 + ((lab[..., 0] - ref[0]) * 0.2) ** 2)
    col = _smooth(d, 26, 12)
    skin = _smooth(lab[..., 1] - 128, 4, 9)                       # da hồng/ấm
    col *= 1 - skin
    yy, xx = np.mgrid[0:ch, 0:cw].astype(np.float32)
    # quanh đầu, ngoài khuôn mặt
    face_d = np.hypot((xx - fx) / (0.30 * hh), (yy - fy) / (0.42 * hh))
    near_head = _smooth(np.hypot(xx - fx, yy - fy) / hh, 1.6, 1.1)
    head = near_head * _smooth(face_d, 0.9, 1.25)
    # lọn rủ: dưới cằm, cách trục giữa > 0.45 đầu, tới ngang hông
    dx = np.abs(xx - neck[0]) / hh
    side = (_smooth(dx, 0.38, 0.6) * _smooth(dx, 1.05, 0.8)
            * _smooth(yy, min(hips_y, neck[1] + 1.9 * hh), min(hips_y, neck[1] + 1.9 * hh) - 0.6 * hh)
            * _smooth(yy, fy, fy + 0.3 * hh))
    region = np.maximum(head, side)
    m = col * region * (a > 0.4)
    # bỏ đốm lẻ, giữ mảng tóc liền
    m = cv2.morphologyEx(m.astype(np.float32), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return cv2.GaussianBlur(m, (0, 0), max(1.0, hh * 0.03)).astype(np.float32)


def spread(m: np.ndarray, a: np.ndarray, px: float) -> np.ndarray:
    """Nới vùng ra ngoài bóng nhân vật một chút để mép tóc/váy bay ra nền được."""
    k = max(3, int(px) | 1)
    grown = cv2.dilate(m, np.ones((k, k), np.uint8))
    return np.maximum(m, grown * (a < 0.4)).astype(np.float32)


def cloth_mask(rgb, a, hh, hips_y, bottom_y) -> np.ndarray:
    """Váy + vạt áo khoác: dưới hông, không phải da; 0 ở eo → 1 ở gấu."""
    ch, cw = a.shape
    lab = cv2.cvtColor(np.clip(rgb, 0, 255).astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
    skin = _smooth(lab[..., 1] - 128, 3, 8) * _smooth(lab[..., 0], 120, 160)
    yy = np.mgrid[0:ch, 0:cw][0].astype(np.float32)
    s = np.clip((yy - hips_y - 0.15 * hh) / max(1.0, bottom_y - hips_y - 0.15 * hh), 0, 1)
    m = (a > 0.4) * (1 - skin) * np.sqrt(s)                        # bay rõ ngay từ dưới eo, gấu bay nhiều nhất
    m = cv2.morphologyEx(m.astype(np.float32), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return cv2.GaussianBlur(m, (0, 0), max(1.0, hh * 0.04)).astype(np.float32)


def find_eyes(rgb, a, face, hh) -> list[tuple[float, float, float, float]]:
    """Mắt = mảng màu đậm (không đỏ/hồng) lớn nhất trong khuôn mặt. Trả [(cx, cy, nửa rộng, nửa cao)]."""
    ch, cw = a.shape
    fx, fy = face
    x0, x1 = int(max(0, fx - 0.55 * hh)), int(min(cw, fx + 0.55 * hh))
    y0, y1 = int(max(0, fy - 0.35 * hh)), int(min(ch, fy + 0.15 * hh))
    if x1 - x0 < 4 or y1 - y0 < 4:
        return []
    hsv = cv2.cvtColor(np.clip(rgb[y0:y1, x0:x1], 0, 255).astype(np.uint8), cv2.COLOR_RGB2HSV)
    h, s, v = hsv[..., 0].astype(int), hsv[..., 1], hsv[..., 2]
    pinkish = (h < 15) | (h > 160)
    ok = ~pinkish & (a[y0:y1, x0:x1] > 0.5) & (v > 60)
    thr = max(45.0, 0.6 * float(np.percentile(s[ok], 99))) if ok.any() else 90.0
    m = ((s > thr) & ok).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, lab, st, cen = cv2.connectedComponentsWithStats(m)
    blobs = sorted(range(1, n), key=lambda i: -st[i, cv2.CC_STAT_AREA])
    eyes = []
    for i in blobs[:2]:
        if st[i, cv2.CC_STAT_AREA] < (0.03 * hh) ** 2:
            continue
        x, y, w, hgt = st[i, :4]
        eyes.append((x0 + x + w / 2, y0 + y + hgt / 2, w / 2, hgt / 2))
    return eyes


def blink_rows(y: np.ndarray, top: float, low: float, k: float) -> np.ndarray:
    """Ánh xạ ngược theo chiều dọc cho một mắt nhắm k (0..1): nội dung mắt [top, low] dồn về
    mi dưới, da mí phía trên [top - lid, top] giãn xuống phủ chỗ trống."""
    lid = 0.8 * (low - top)
    U, T, C = top - lid, top, low
    L = C - (C - T) * (1 - k)                  # mép mí trên sau khi khép
    out = y.copy()
    a = (y >= U) & (y < L)
    out[a] = U + (y[a] - U) * (T - U) / max(1e-3, L - U)
    b = (y >= L) & (y <= C)
    out[b] = T + (y[b] - L) * (C - T) / max(1e-3, C - L)
    return out


def bangs_mask(rgb, a, face, hh, eyes) -> tuple[np.ndarray, np.ndarray]:
    """Tóc mái: tóc trong khung mặt, từ chân tóc trán xuống tới ngay trên mắt.
    Trả (mặt nạ, độ xa chân tóc 0..1). Dừng trên mi mắt để chớp mắt/mắt không bị kéo méo."""
    ch, cw = a.shape
    fx, fy = face
    lab = cv2.cvtColor(np.clip(rgb, 0, 255).astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
    ref = hair_color_ref(rgb, a, face, hh)
    d = np.sqrt(((lab[..., 1] - ref[1]) * 1.6) ** 2 + ((lab[..., 2] - ref[2]) * 1.6) ** 2 + ((lab[..., 0] - ref[0]) * 0.2) ** 2)
    col = _smooth(d, 26, 12) * (1 - _smooth(lab[..., 1] - 128, 4, 9))
    yy, xx = np.mgrid[0:ch, 0:cw].astype(np.float32)
    root = fy - 0.55 * hh                                     # chân tóc mái (đỉnh trán)
    tip = min([ey - rh * 1.6 for _x, ey, _w, rh in eyes], default=fy - 0.08 * hh)
    tip = max(tip, root + 0.2 * hh)
    inside = _smooth(np.hypot((xx - fx) / (0.48 * hh), (yy - fy) / (0.62 * hh)), 1.15, 0.9)
    band = _smooth(yy, root - 0.05 * hh, root + 0.08 * hh) * _smooth(yy, tip + 0.04 * hh, tip - 0.06 * hh)
    m = col * inside * band * (a > 0.4)
    for ex, ey, rw, rh in eyes:                               # chừa hẳn vùng mắt
        m *= 1 - _smooth(np.hypot((xx - ex) / (rw * 2.6), (yy - ey) / (rh * 2.4)), 1.2, 0.9)
    m = cv2.GaussianBlur(m.astype(np.float32), (0, 0), max(1.0, hh * 0.02))
    s_ = np.clip((yy - root) / max(1.0, tip - root), 0, 1).astype(np.float32)
    return m, s_
