"""Khung xương 2D cho nhân vật một lớp ảnh — kiểu "idle" của game gacha / Live2D.

Ảnh nhân vật là một tấm phẳng, không tách lớp, nên không xoay hẳn từng bộ phận được.
Thay vào đó mỗi điểm ảnh bám vào xương gần nó với trọng số mềm (skinning), mỗi khung hình
mỗi xương nhận một phép biến hình nhỏ (xoay quanh khớp + dời), rồi trộn lại thành một
trường ánh xạ ngược cho cv2.remap. Góc nhỏ (vài độ) nên chỗ nối giữa các phần vẫn liền.

Điểm khớp lưu theo tỉ lệ hộp nhân vật (0..1), chưa lật. Khoá cấu hình "rig" là chuỗi JSON
{"neck":[x,y], "hips":[x,y], "shoulder_l":..., "elbow_l":..., "hand_l":..., ...};
thiếu khoá nào thì tự đoán từ bóng nhân vật.
"""
from __future__ import annotations

import json
import math

import numpy as np

JOINTS = ("neck", "hips", "shoulder_l", "elbow_l", "hand_l", "shoulder_r", "elbow_r", "hand_r")


def estimate(a: np.ndarray, face: tuple[float, float, float]) -> dict[str, list[float]]:
    """Đoán khớp từ alpha (h×w) và mặt (x, y, chiều cao đầu — tỉ lệ)."""
    ch, cw = a.shape
    fx, fy, hs = face
    hh = hs * ch
    neck = (fx * cw, fy * ch + 0.62 * hh)
    sy = neck[1] + 0.35 * hh
    row = np.where(a[min(ch - 1, int(sy))] > 0.5)[0]
    left, right = (row.min(), row.max()) if len(row) else (neck[0] - hh, neck[0] + hh)
    sl = (max(left + 0.45 * hh, neck[0] - 1.6 * hh), sy)       # vai trái ảnh
    sr = (min(right - 0.45 * hh, neck[0] + 1.6 * hh), sy)
    hips = (neck[0], neck[1] + 2.7 * hh)
    j = {"neck": neck, "hips": hips,
         "shoulder_l": sl, "elbow_l": (sl[0] - 0.15 * hh, sl[1] + 1.4 * hh), "hand_l": (sl[0] - 0.1 * hh, sl[1] + 2.7 * hh),
         "shoulder_r": sr, "elbow_r": (sr[0] + 0.15 * hh, sr[1] + 1.4 * hh), "hand_r": (sr[0] + 0.1 * hh, sr[1] + 2.7 * hh)}
    return {k: [float(v[0] / cw), float(v[1] / ch)] for k, v in j.items()}


def parse(text: str) -> dict:
    if not text:
        return {}
    try:
        d = json.loads(text)
    except (TypeError, ValueError):
        return {}
    out = {}
    for k in JOINTS:
        v = d.get(k) if isinstance(d, dict) else None
        if isinstance(v, (list, tuple)) and len(v) == 2:
            try:
                out[k] = [float(v[0]), float(v[1])]
            except (TypeError, ValueError):
                pass
    return out


def _smooth(x, e0, e1):
    t = np.clip((x - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


def _seg_dist(px, py, a, b):
    """Khoảng cách tới đoạn ab và tham số chiếu s∈[0,1]."""
    ax, ay = a; bx, by = b
    vx, vy = bx - ax, by - ay
    L2 = max(1e-6, vx * vx + vy * vy)
    s = np.clip(((px - ax) * vx + (py - ay) * vy) / L2, 0, 1)
    return np.hypot(px - (ax + s * vx), py - (ay + s * vy)), s


def _rot(theta, pivot, d=(0.0, 0.0), sy=1.0):
    """Ma trận 3×3: co giãn dọc sy quanh pivot, xoay theta quanh pivot, rồi dời d."""
    c, s = math.cos(theta), math.sin(theta)
    px, py = pivot
    S = np.array([[1, 0, 0], [0, sy, py * (1 - sy)], [0, 0, 1]], np.float64)
    R = np.array([[c, -s, px - c * px + s * py], [s, c, py - s * px - c * py], [0, 0, 1]], np.float64)
    T = np.array([[1, 0, d[0]], [0, 1, d[1]], [0, 0, 1]], np.float64)
    return T @ R @ S


BLINK_CLOSE, BLINK_HOLD, BLINK_OPEN = 0.14, 0.08, 0.26   # giây: khép êm, nhắm thoáng, mở chậm hơn khép


def _ease(u: float) -> float:
    return u * u * (3 - 2 * u)


def blink_curve(t: float, seed: int = 7) -> float:
    """0 = mở, 1 = nhắm. Nhịp chớp giả ngẫu nhiên 2,5–6 s, ~1/5 lần chớp đôi; tất định theo t."""
    rng = np.random.default_rng(seed)
    k, tt = 0.0, 1.2
    total = BLINK_CLOSE + BLINK_HOLD + BLINK_OPEN
    while tt < t + 1:
        times = [tt] + ([tt + total + 0.12] if rng.random() < 0.2 else [])
        for b in times:
            u = t - b
            if 0 <= u < BLINK_CLOSE:
                k = max(k, _ease(u / BLINK_CLOSE))
            elif BLINK_CLOSE <= u < BLINK_CLOSE + BLINK_HOLD:
                k = 1.0
            elif BLINK_CLOSE + BLINK_HOLD <= u < total:
                k = max(k, 1 - _ease((u - BLINK_CLOSE - BLINK_HOLD) / BLINK_OPEN))
        tt += rng.uniform(2.5, 6.0)
    return k


class Rig:
    """Trọng số dựng một lần cho hộp nhân vật kích thước (ch, cw); map(t) trả (mx, my)."""

    def __init__(self, a: np.ndarray, joints: dict, head_h: float, face_px: tuple[float, float]):
        ch, cw = a.shape
        self.ch, self.cw, self.hh = ch, cw, head_h
        P = {k: (v[0] * cw, v[1] * ch) for k, v in joints.items()}
        self.P = P
        # tính trọng số ở 1/4 độ phân giải rồi phóng lên cho nhanh
        q = 4
        sh, sw = max(2, ch // q), max(2, cw // q)
        yy, xx = np.mgrid[0:sh, 0:sw].astype(np.float32)
        xx = (xx + 0.5) * cw / sw; yy = (yy + 0.5) * ch / sh
        hh = head_h
        neck, hips = P["neck"], P["hips"]
        # thân: từ hông trở lên; dưới hông (chân) đứng yên
        w_spine = _smooth(yy, hips[1] + 0.4 * hh, hips[1] - 0.6 * hh)
        # đầu: trên đường cổ, trong bán kính quanh mặt (tóc dài phía dưới để phần tóc lo)
        fx, fy = face_px
        w_head = _smooth(yy, neck[1] + 0.12 * hh, neck[1] - 0.22 * hh)
        w_head = w_head * _smooth(np.hypot(xx - fx, yy - fy), 2.6 * hh, 1.9 * hh)
        arms = []
        for side in ("l", "r"):
            s, e, h = P[f"shoulder_{side}"], P[f"elbow_{side}"], P[f"hand_{side}"]
            d1, s1 = _seg_dist(xx, yy, s, e)
            d2, s2 = _seg_dist(xx, yy, e, h)
            l1 = math.hypot(e[0] - s[0], e[1] - s[1]); l2 = math.hypot(h[0] - e[0], h[1] - e[1])
            along = np.where(d1 <= d2, s1 * l1, l1 + s2 * l2) / max(1e-6, l1 + l2)   # 0 vai → 1 bàn tay
            d = np.minimum(d1, d2)
            w = np.exp(-(d / (0.42 * hh)) ** 2) * _smooth(along, 0.0, 0.18)   # sát vai thì để thân lo
            on_face = math.hypot(h[0] - fx, h[1] - fy) < 1.3 * hh               # tay chạm má → bám theo đầu
            arms.append((side, w.astype(np.float32), along.astype(np.float32), on_face))
        import cv2  # noqa: E402 — chỉ cần khi dựng
        up = lambda m: cv2.resize(m.astype(np.float32), (cw, ch), interpolation=cv2.INTER_LINEAR)  # noqa: E731
        self.w_spine = up(w_spine)
        self.w_head = up(w_head)
        self.arms = [(s, up(w), up(al), f) for s, w, al, f in arms]
        gy, gx = np.mgrid[0:ch, 0:cw].astype(np.float32)
        self.gx, self.gy = gx, gy

    def transforms(self, t: float, amp: dict) -> dict:
        P, hh = self.P, self.hh
        neck, hips = P["neck"], P["hips"]
        tau = 2 * math.pi
        br = math.sin(tau * t / 3.6) * amp["breathing"]                       # thở
        sway = math.radians(0.7) * amp["sway"] * (math.sin(tau * t / 6.7) + 0.35 * math.sin(tau * t / 2.9 + 1.3))
        lift = -0.035 * hh * br                                               # vai/đầu nhô lên khi hít vào
        spine = _rot(sway, hips, (0, 0), 1 + 0.010 * br)

        def head_angle(tt):
            return math.radians(2.4) * amp["head"] * (0.6 * math.sin(tau * tt / 5.3) + 0.4 * math.sin(tau * tt / 3.7 + 1.0))

        th = head_angle(t)
        nod = 0.04 * hh * amp["head"] * math.sin(tau * t / 4.1 + 0.6)
        head = spine @ _rot(th, neck, (0, nod + lift))
        arm_ends = {}
        for side, ph in (("l", 0.0), ("r", 2.1)):
            sh_ = P[f"shoulder_{side}"]
            ta = math.radians(1.6) * amp["arms"] * math.sin(tau * t / 5.9 + ph) - 0.6 * sway
            arm_ends[side] = spine @ _rot(ta, sh_, (0, lift))
        return {"spine": spine, "head": head, "arms": arm_ends,
                "hair_lag": head_angle(t) - head_angle(t - 0.35), "lift": lift}

    def map(self, t: float, amp: dict) -> tuple[np.ndarray, np.ndarray, dict]:
        T = self.transforms(t, amp)
        # trộn ma trận theo lớp: chân (đứng yên) → thân → tay → đầu
        I = np.eye(3)
        A = {}
        for i in range(2):
            for j in range(3):
                A[i, j] = I[i, j] + (T["spine"][i, j] - I[i, j]) * self.w_spine
        for side, w, along, on_face in self.arms:
            end = T["head"] if on_face else T["arms"][side]
            for i in range(2):
                for j in range(3):
                    target = T["spine"][i, j] + (end[i, j] - T["spine"][i, j]) * along
                    A[i, j] = A[i, j] + (target - A[i, j]) * w
        for i in range(2):
            for j in range(3):
                A[i, j] = A[i, j] + (T["head"][i, j] - A[i, j]) * self.w_head
        # ánh xạ ngược: điểm đích p lấy màu từ M⁻¹p; góc nhỏ nên nghịch đảo xấp xỉ bậc một: 2p − Mp
        gx, gy = self.gx, self.gy
        fx = A[0, 0] * gx + A[0, 1] * gy + A[0, 2]
        fy = A[1, 0] * gx + A[1, 1] * gy + A[1, 2]
        return (2 * gx - fx).astype(np.float32), (2 * gy - fy).astype(np.float32), T
