"""Bộ dựng video nhạc: nhân vật 2D (tách nền) đứng trong ảnh phố thật.

Mọi toạ độ trong cấu hình là tỉ lệ theo khung (0..1) để trang chỉnh trên web
(khung nhỏ) và video 4K cho cùng một bố cục.

Phối cảnh: máy ảnh chụp ngang tầm mắt (`camera_height_m`), nên đường chân trời
`horizon_y` là tầm mắt. Người cao `person_height_m` đứng chân tại `feet_y` sẽ
cao (feet_y - horizon_y) * person_height_m / camera_height_m — kéo nhân vật lại
gần hay ra xa, chiều cao tự đúng tỉ lệ người thật.
"""
from __future__ import annotations

import hashlib
import json
import math
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from . import hair as hair_mod
from . import rig as rig_mod

FONT_DIR = Path(__file__).resolve().parent.parent / "fonts"
FONT_BOLD = FONT_DIR / "BeVietnamPro-Bold.ttf"
FONT_SEMI = FONT_DIR / "BeVietnamPro-SemiBold.ttf"

DEFAULTS: dict = {
    "width": 2880, "height": 2160, "fps": 30,
    "background": "", "character": "", "music": "", "lyrics": "",
    "audio_start": 0.0, "duration": 0.0,          # 0 = hết bài
    # bối cảnh
    "bg_zoom": 1.0, "bg_x": 0.5, "bg_y": 0.5, "bg_blur": 0.0, "bg_brightness": 1.0,
    # phối cảnh + vị trí
    "horizon_y": 0.49, "camera_height_m": 1.5, "person_height_m": 1.58,
    "auto_scale": True, "char_height": 0.45,
    # vị trí mặt trong hộp nhân vật (tỉ lệ); face_y < 0 = tự đoán theo vai
    "face_x": -1.0, "face_y": -1.0, "face_size": 0.12,
    "char_x": 0.62, "feet_y": 0.93, "flip": False,
    # ánh sáng
    "exposure": 0.64, "ambient_tint": 0.75, "warmth": 0.0, "top_light": 0.30,
    "rim": 0.35, "rim_color": "#d8e6ff", "light_wrap": 0.12, "char_soften": 0.6,
    "shadow": 0.65, "cast_shadow": 0.35, "reflection": 0.28,
    # chuyển động / không khí
    # mặc định thân đứng yên: chỉ tóc bay, mắt chớp, vạt áo/váy phất nhẹ
    "breathing": 0.0, "sway": 0.0, "hair": 1.0, "cloth": 0.5, "blink": True,
    # tóc đung đưa qua lại theo gió (con lắc, ngọn trễ pha) — kiểu tóc dài nhân vật MMD
    "hair_swing": 0.0, "bangs": 0.0,
    # nhân vật phát sáng nhẹ trên nền tối: quầng sáng mờ quanh người
    "char_glow": 0.0,
    # nguồn sáng chính trên nền (đèn pha, đèn đường): tự dò vị trí + màu, chiếu ngược lên nhân vật
    "key_light": 0.0, "light_x": -1.0, "light_y": -1.0, "bg_bloom": 0.0,
    # khung xương kiểu game 2D: chuỗi JSON toạ độ khớp (tỉ lệ hộp nhân vật, chưa lật); "" = tự đoán
    "rig": "", "head_motion": 0.0, "arm_motion": 0.0,
    "rain": 0.4, "grain": 0.012, "camera_push": 0.0, "vignette": 0.25,
    # chỉnh màu toàn khung (sau khi ghép, trước chữ)
    "grade_saturation": 1.0, "grade_contrast": 1.0, "grade_tint": 0.0, "grade_brightness": 1.0,
    # chữ (giống video mẫu: "••", lời hiện dần, tên bài nhỏ)
    "label": "", "show_dots": True, "text_x": 0.08, "text_y": 0.56, "text_size": 0.05,
    "text_width": 0.36,
}


def merged(cfg: dict | None) -> dict:
    out = dict(DEFAULTS)
    for k, v in (cfg or {}).items():
        if k in DEFAULTS and v is not None:
            out[k] = type(DEFAULTS[k])(v) if isinstance(DEFAULTS[k], (int, float)) and not isinstance(DEFAULTS[k], bool) else v
    return out


def hex_rgb(s: str) -> np.ndarray:
    s = (s or "#ffffff").lstrip("#")
    return np.array([int(s[i:i + 2], 16) for i in (0, 2, 4)], np.float32)


# ───────────────────────────── tách nền nhân vật ─────────────────────────────

def prepare_character(src: str | Path, cache_dir: str | Path) -> Path:
    """Tách nền sáng của tranh, giữ khối lớn nhất (bỏ sao/chữ ký), cắt sát, lưu PNG RGBA.
    Ảnh đã có kênh alpha thì dùng luôn alpha đó."""
    src = Path(src)
    cache_dir = Path(cache_dir); cache_dir.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha1(src.read_bytes()).hexdigest()[:16]
    out = cache_dir / f"char_{key}.png"
    if out.exists():
        return out
    img = cv2.imread(str(src), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"Không đọc được ảnh nhân vật: {src.name}")
    if img.ndim == 3 and img.shape[2] == 4 and img[..., 3].min() < 250:
        bgr, alpha = img[..., :3], img[..., 3].astype(np.float32) / 255
    elif (ai := _ai_alpha(img)) is not None:
        bgr, alpha = img[..., :3], ai
    else:
        bgr = img[..., :3] if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        chroma = np.hypot(lab[..., 1] - 128, lab[..., 2] - 128)
        bright = ((lab[..., 0] > 222) & (chroma < 8)).astype(np.uint8)
        n, cc = cv2.connectedComponents(bright, connectivity=4)
        edge = set(np.unique(np.concatenate([cc[0], cc[-1], cc[:, 0], cc[:, -1]]))) - {0}
        bg = np.isin(cc, list(edge))
        fg = (~bg).astype(np.uint8)
        n2, cc2, st, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
        if n2 < 2:
            raise ValueError("Không tìm thấy nhân vật trên nền ảnh")
        big = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
        m = (cc2 == big).astype(np.float32)
        # viền mềm 1px, ăn vào trong một chút để khỏi dính quầng trắng
        m = cv2.erode(m, np.ones((3, 3), np.uint8))
        alpha = cv2.GaussianBlur(m, (0, 0), 0.8)
    ys, xs = np.where(alpha > 0.02)
    pad = 4
    y0, y1 = max(0, ys.min() - pad), min(alpha.shape[0], ys.max() + pad + 1)
    x0, x1 = max(0, xs.min() - pad), min(alpha.shape[1], xs.max() + pad + 1)
    rgba = np.dstack([bgr[y0:y1, x0:x1], (alpha[y0:y1, x0:x1] * 255).astype(np.uint8)])
    cv2.imwrite(str(out), rgba)
    return out


def defringe(rgb: np.ndarray, a: np.ndarray, px: float) -> tuple[np.ndarray, np.ndarray]:
    """Khử viền nền cũ (thường là trắng) bám ở mép sau khi tách nền: mép lấy màu từ phía trong,
    rồi thu alpha vào ~px điểm ảnh. Không làm thì nhân vật trên nền tối có viền trắng như hình dán."""
    k = max(3, int(round(px * 2.5)) | 1)
    inner = cv2.erode((a > 0.95).astype(np.float32), np.ones((k, k), np.uint8))
    sig = max(1.0, px * 2.0)
    num = cv2.GaussianBlur(rgb * inner[..., None], (0, 0), sig)
    den = cv2.GaussianBlur(inner, (0, 0), sig)[..., None]
    fill = num / np.maximum(den, 1e-4)
    w = np.clip(1 - cv2.GaussianBlur(inner, (0, 0), max(0.8, px * 0.6)), 0, 1)[..., None] * (den > 1e-3)
    rgb = rgb * (1 - w) + fill * w
    a = cv2.erode(a.astype(np.float32), np.ones((3, 3), np.uint8), iterations=max(1, int(round(px * 0.6))))
    a = cv2.GaussianBlur(a, (0, 0), max(0.6, px * 0.4))
    return rgb.astype(np.float32), np.clip(a, 0, 1).astype(np.float32)


def find_light(bg: np.ndarray) -> tuple[float, float, np.ndarray]:
    """Đèn chính trên nền: mảng sáng nhất (sau khi làm mờ) — trả (x, y, màu RGB)."""
    H, W = bg.shape[:2]
    sm = cv2.resize(bg, (max(8, W // 8), max(8, H // 8)), interpolation=cv2.INTER_AREA)
    lum = cv2.GaussianBlur(sm.mean(axis=2), (0, 0), 2.0)
    y, x = np.unravel_index(int(np.argmax(lum)), lum.shape)
    hot = sm.reshape(-1, 3)[(lum > np.percentile(lum, 99.7)).reshape(-1)]
    col = hot.mean(axis=0) if len(hot) else np.array([255, 240, 220], np.float32)
    return (x + 0.5) * W / sm.shape[1], (y + 0.5) * H / sm.shape[0], col.astype(np.float32)


def _smooth01(x, e0, e1):
    t = np.clip((x - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


def face_estimate(a: np.ndarray) -> tuple[float, float, float]:
    """Đoán tâm mặt + chiều cao đầu từ bóng nhân vật: vai là chỗ bề ngang bóng bật rộng ra.
    Trả (x, y) tỉ lệ theo hộp nhân vật và chiều cao đầu tỉ lệ theo chiều cao hộp."""
    ch, cw = a.shape
    width = (a > 0.5).sum(axis=1).astype(np.float32)
    rows = np.where(width > 0)[0]
    if not len(rows):
        return 0.5, 0.1, 0.12
    top = int(rows[0])
    k = max(3, ch // 200)
    width = np.convolve(width, np.ones(k) / k, mode="same")
    ref = float(np.median(width[top + int(ch * 0.02): top + int(ch * 0.05) + 1]) or 1.0)
    head_h = None
    for y in range(top + int(ch * 0.05), min(ch, top + int(ch * 0.45))):
        if width[y] > 2.0 * ref:
            head_h = (y - top) * 0.92          # vai bắt đầu ngay dưới cằm
            break
    if head_h is None:
        head_h = ch * 0.12
    fy = top + head_h * 0.55
    band = a[int(top + head_h * 0.35): int(top + head_h * 0.75)]
    cols = np.where(band.max(axis=0) > 0.5)[0] if band.size else []
    fx = (cols.min() + cols.max()) / 2 if len(cols) else cw / 2
    return fx / cw, fy / ch, head_h / ch


def _ai_alpha(img: np.ndarray) -> np.ndarray | None:
    """Tách nền bằng rembg + mô hình isnet-anime (chạy CPU, tự tải ~170 MB lần đầu).
    Không cài rembg thì trả None để dùng cách tách nền trắng. Chỉ giữ khối lớn nhất
    (bỏ chữ, chữ ký, ngôi sao trang trí)."""
    try:
        from rembg import new_session, remove
    except ImportError:
        return None
    global _REMBG
    if _REMBG is None:
        _REMBG = new_session("isnet-anime")
    rgb = cv2.cvtColor(img[..., :3], cv2.COLOR_BGR2RGB)
    out = np.array(remove(Image.fromarray(rgb), session=_REMBG))
    a = out[..., 3].astype(np.float32) / 255
    n, cc, st, _ = cv2.connectedComponentsWithStats((a > 0.5).astype(np.uint8), connectivity=8)
    if n < 2:
        return None
    big = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    keep = cv2.dilate((cc == big).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(np.float32)
    return a * keep


_REMBG = None


# ───────────────────────────── lời bài hát ─────────────────────────────

def load_lyrics(path: str) -> list[dict]:
    """JSON dạng [{start, end, words:[[t0, t1, "chữ"], ...]}] (định dạng faster-whisper)
    hoặc .txt mỗi dòng "mm:ss.xx lời" (chia đều thời gian cho từng chữ)."""
    if not path or not Path(path).exists():
        return []
    p = Path(path)
    if p.suffix.lower() == ".json":
        return json.loads(p.read_text(encoding="utf8"))
    rows = []
    for line in p.read_text(encoding="utf8").splitlines():
        line = line.strip()
        if not line or " " not in line:
            continue
        ts, text = line.split(" ", 1)
        try:
            mm, ss = ts.strip("[]").split(":")
            rows.append((int(mm) * 60 + float(ss), text.strip()))
        except ValueError:
            continue
    segs = []
    for i, (t0, text) in enumerate(rows):
        t1 = rows[i + 1][0] if i + 1 < len(rows) else t0 + 4
        words = text.split()
        step = min(0.45, (t1 - t0) * 0.7 / max(1, len(words)))
        segs.append({"start": t0, "end": t1 - 0.1,
                     "words": [[t0 + k * step, t0 + (k + 1) * step, w] for k, w in enumerate(words)]})
    return segs


# ───────────────────────────── bộ dựng ─────────────────────────────

@dataclass
class Layout:
    W: int
    H: int
    cw: int            # kích thước nhân vật sau scale
    ch: int
    x0: int            # góc trên-trái nhân vật trên khung
    y0: int
    feet_x: float
    feet_y: float


class Renderer:
    """Chuẩn bị mọi thứ tĩnh một lần; `frame(t)` trả ảnh RGB uint8."""

    def __init__(self, cfg: dict, cache_dir: str | Path, scale: float = 1.0):
        self.c = c = merged(cfg)
        self.W = W = max(64, int(round(c["width"] * scale)))
        self.H = H = max(48, int(round(c["height"] * scale)))
        self.fps = int(c["fps"])
        self.rng = np.random.default_rng(11)
        self._bg(c)
        self._character(c, cache_dir)
        self._ground_effects(c)
        self._text(c)
        self._rain_setup(c)
        gy = np.linspace(-1, 1, H, dtype=np.float32)[:, None]
        gx = np.linspace(-1, 1, W, dtype=np.float32)[None, :]
        self.vig = (1 - c["vignette"] * np.clip(gx ** 2 * 0.6 + gy ** 2 * 0.6, 0, 1.4) ** 1.6)[..., None]
        self.grain = [self.rng.normal(0, 1, (H // 2, W // 2)).astype(np.float32) for _ in range(6)]

    # nền: phủ kín khung, có zoom + chọn vùng
    def _bg(self, c):
        W, H = self.W, self.H
        img = cv2.imread(c["background"], cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("Chưa chọn ảnh bối cảnh hoặc ảnh hỏng")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        bh, bw = img.shape[:2]
        s = max(W / bw, H / bh) * max(1.0, c["bg_zoom"])
        sw, sh = int(math.ceil(bw * s)), int(math.ceil(bh * s))
        interp = cv2.INTER_AREA if s < 1 else cv2.INTER_LANCZOS4
        big = cv2.resize(img, (sw, sh), interpolation=interp)
        ox = int(round((sw - W) * min(1, max(0, c["bg_x"]))))
        oy = int(round((sh - H) * min(1, max(0, c["bg_y"]))))
        bg = big[oy:oy + H, ox:ox + W].astype(np.float32)
        if c["bg_blur"] > 0:
            bg = cv2.GaussianBlur(bg, (0, 0), c["bg_blur"] * H / 1000)
        self.bg = bg * c["bg_brightness"]
        self.light = find_light(self.bg) if c["light_y"] < 0 else (
            c["light_x"] * W, c["light_y"] * H, find_light(self.bg)[2])
        if c["bg_bloom"] > 0:
            lum = self.bg.mean(axis=2, keepdims=True)
            hot = self.bg * np.clip((lum - 170) / 70, 0, 1)            # chỉ chỗ thật sáng (bóng đèn)
            bloom = (cv2.GaussianBlur(hot, (0, 0), H * 0.006) * 0.8 + cv2.GaussianBlur(hot, (0, 0), H * 0.03) * 0.9
                     + cv2.GaussianBlur(hot, (0, 0), H * 0.09) * 0.6) * c["bg_bloom"]
            self.bg = 255 - (255 - self.bg) * (1 - np.clip(bloom, 0, 255) / 255)

    def layout(self) -> Layout:
        return self._layout

    def _character(self, c, cache_dir):
        W, H = self.W, self.H
        png = prepare_character(c["character"], cache_dir)
        rgba = cv2.imread(str(png), cv2.IMREAD_UNCHANGED)
        rgba = cv2.cvtColor(rgba, cv2.COLOR_BGRA2RGBA)
        if c["flip"]:
            rgba = rgba[:, ::-1].copy()
        ih, iw = rgba.shape[:2]
        feet_y = c["feet_y"] * H
        if c["auto_scale"]:
            ch = (c["feet_y"] - c["horizon_y"]) * H * c["person_height_m"] / max(0.3, c["camera_height_m"])
        else:
            ch = c["char_height"] * H
        ch = int(max(16, ch)); cw = max(8, int(iw * ch / ih))
        interp = cv2.INTER_AREA if ch < ih else cv2.INTER_LANCZOS4
        im = cv2.resize(rgba, (cw, ch), interpolation=interp).astype(np.float32)
        rgb, a = im[..., :3], im[..., 3] / 255
        rgb, a = defringe(rgb, a, max(1.5, ch / 900))
        im = np.dstack([rgb, a * 255]).astype(np.float32)
        # đáy giày là hàng có alpha thấp nhất -> chân chạm feet_y
        rows = np.where(a.max(axis=1) > 0.3)[0]
        foot_row = int(rows.max()) if len(rows) else ch - 1
        x0 = int(round(c["char_x"] * W - cw / 2)); y0 = int(round(feet_y - foot_row))
        self._layout = Layout(W, H, cw, ch, x0, y0, c["char_x"] * W, feet_y)

        # ── ánh sáng: lấy màu môi trường quanh chỗ đứng ──
        pad = int(0.6 * cw)
        ry0, ry1 = max(0, y0), min(H, y0 + ch); rx0, rx1 = max(0, x0 - pad), min(W, x0 + cw + pad)
        local = self.bg[ry0:ry1, rx0:rx1].reshape(-1, 3) if ry1 > ry0 and rx1 > rx0 else self.bg.reshape(-1, 3)
        amb = local.mean(axis=0) + 1e-3
        tint = amb / amb.mean()
        mix = 1 + c["ambient_tint"] * (tint - 1)
        warm = np.array([1 + 0.08 * c["warmth"], 1.0, 1 - 0.08 * c["warmth"]], np.float32)
        yy = np.linspace(0, 1, ch, dtype=np.float32)[:, None, None]
        grad = 1 + c["top_light"] * (0.5 - yy) * 2            # trên sáng hơn, chân tối hơn
        rgb = rgb * c["exposure"] * mix * warm * grad
        # rim light: dải viền ngoài, mạnh ở nửa trên (đèn đường phía sau)
        inner = cv2.GaussianBlur(a, (0, 0), max(1.0, ch * 0.006))
        band = np.clip(a - inner, 0, 1) * 1.6
        band *= np.clip((0.40 - yy[..., 0]) / 0.25, 0, 1)        # chỉ tóc + vai
        rgb = rgb + (band * c["rim"])[..., None] * hex_rgb(c["rim_color"]) * 0.9
        if c["key_light"] > 0:
            # ánh sáng ngược từ đèn chính: viền phía quay về đèn sáng lên theo màu đèn
            lx, ly, lcol = self.light
            cx_, cy_ = x0 + cw / 2, y0 + ch * 0.3
            dvec = np.array([lx - cx_, ly - cy_], np.float32)
            dvec /= max(1e-3, float(np.hypot(*dvec)))
            soft = cv2.GaussianBlur(a, (0, 0), max(1.0, ch * 0.004))
            gx_ = cv2.Sobel(soft, cv2.CV_32F, 1, 0, ksize=3); gy_ = cv2.Sobel(soft, cv2.CV_32F, 0, 1, ksize=3)
            nrm = np.sqrt(gx_ ** 2 + gy_ ** 2) + 1e-6
            facing = np.clip((-gx_ * dvec[0] - gy_ * dvec[1]) / nrm, 0, 1) ** 1.5     # pháp tuyến hướng ra ngoài
            facing = cv2.GaussianBlur(facing * (nrm > 0.002), (0, 0), max(1.0, ch * 0.01))
            edge = np.clip(a - cv2.GaussianBlur(a, (0, 0), max(1.0, ch * 0.010)), 0, 1) * 2.2
            edge_wide = np.clip(a - cv2.GaussianBlur(a, (0, 0), max(1.0, ch * 0.035)), 0, 1) * 0.9
            rim_k = (edge + edge_wide) * np.clip(facing * 3, 0, 1)
            # phía quay về đèn sáng hơn cả khối
            xs = (np.arange(cw, dtype=np.float32) - cw / 2) / cw
            ys = (np.arange(ch, dtype=np.float32) - ch * 0.3) / ch
            side = np.clip(0.5 + (xs[None, :] * dvec[0] + ys[:, None] * dvec[1]) * 1.2, 0, 1)
            lcol_n = lcol / max(1.0, float(lcol.max())) * 255
            rgb = rgb * (1 + 0.25 * c["key_light"] * side[..., None])
            rgb = rgb + (rim_k * c["key_light"])[..., None] * lcol_n * 0.85
        # light wrap: màu nền loang nhẹ vào mép nhân vật
        if c["light_wrap"] > 0:
            region = np.zeros((ch, cw, 3), np.float32)
            sy0, sy1 = max(0, y0), min(H, y0 + ch); sx0, sx1 = max(0, x0), min(W, x0 + cw)
            if sy1 > sy0 and sx1 > sx0:
                region[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = self.bg[sy0:sy1, sx0:sx1]
            region = cv2.GaussianBlur(region, (0, 0), max(1.0, ch * 0.02))
            wrap = np.clip(a - cv2.GaussianBlur(a, (0, 0), max(1.0, ch * 0.012)), 0, 1) * 2
            rgb = rgb * (1 - (wrap * c["light_wrap"])[..., None]) + region * (wrap * c["light_wrap"])[..., None]
        # nét vẽ quá sắc so với ảnh chụp -> làm mềm một chút
        if c["char_soften"] > 0:
            rgb = cv2.GaussianBlur(rgb, (0, 0), c["char_soften"] * H / 2160)
        self.char = np.dstack([np.clip(rgb, 0, 255), a * 255]).astype(np.float32)

        # ── vùng chuyển động: tóc (quanh đầu, ngoài mặt), mắt (chớp) ──
        fxr, fyr, fsz = face_estimate(a) if c["face_y"] < 0 else (c["face_x"], c["face_y"], c["face_size"])
        if c["face_y"] >= 0 and c["flip"]:
            fxr = 1 - fxr                                 # toạ độ mặt nhập theo ảnh gốc chưa lật
        self.face = (fxr, fyr, fsz)                      # tỉ lệ theo hộp nhân vật, fsz theo chiều cao
        fx, fy, hh = fxr * cw, fyr * ch, fsz * ch       # hh ~ chiều cao đầu
        yyg, xxg = np.mgrid[0:ch, 0:cw].astype(np.float32)
        self.gx, self.gy = xxg, yyg
        self.foot_row = foot_row
        self.head_h = hh
        # chớp mắt: dải ngang quanh mắt, kéo mi trên xuống bằng remap
        ey = fy - hh * 0.10
        self.eye_mask = (np.exp(-((yyg - ey) / (hh * 0.05)) ** 2) *
                         np.exp(-((xxg - fx) / (hh * 0.30)) ** 2)).astype(np.float32)
        # khung xương: khớp tự đoán, khớp nào user đã đặt thì lấy của user (toạ độ ảnh gốc → lật nếu cần)
        auto = rig_mod.estimate(a, (fx / cw, fy / ch, hh / ch))
        user = rig_mod.parse(c["rig"])
        if c["flip"]:
            user = {k: [1 - v[0], v[1]] for k, v in user.items()}
        self.joints = {**auto, **user}
        self.rig = rig_mod.Rig(a, self.joints, hh, (fx, fy))
        # tóc + váy/vạt áo: tách từ ảnh gốc (chưa chỉnh sáng)
        J = {k: (v[0] * cw, v[1] * ch) for k, v in self.joints.items()}
        hm = hair_mod.hair_mask(im[..., :3], a, (fx, fy), hh, J["neck"], J["hips"][1])
        arm = np.zeros_like(hm)
        for _side, w, along, on_face in self.rig.arms:
            arm = np.maximum(arm, w * _smooth01(along, 0.15, 0.35))         # cánh tay (trừ phần vai) không phải tóc
        hm *= 1 - arm
        # nới vùng tóc ra ngoài theo độ bay, kẻo ngọn tóc văng ra bị cắt cụt
        self.hair_mask = hair_mod.spread(hm, a, hh * (0.04 + 0.05 * (c["hair"] + c["hair_swing"])))
        # độ xa chân tóc: 0 ở đỉnh đầu → 1 ở ngọn (ngọn bay nhiều nhất)
        crown = (fx, fy - 0.45 * hh)
        self.hair_s = np.clip((np.hypot(xxg - crown[0], yyg - crown[1]) - 0.25 * hh) / (2.2 * hh), 0, 1).astype(np.float32)
        rows = np.where(a.max(axis=1) > 0.3)[0]
        bottom = float(min(rows.max() if len(rows) else ch - 1, foot_row))
        cm = hair_mod.cloth_mask(im[..., :3], a, hh, J["hips"][1], bottom) * (1 - hm)
        self.cloth_mask = hair_mod.spread(cm, a, hh * (0.03 + 0.04 * c["cloth"]))
        self.eyes = hair_mod.find_eyes(im[..., :3], a, (fx, fy), hh)
        self.bangs_mask, self.bangs_s = hair_mod.bangs_mask(im[..., :3], a, (fx, fy), hh, self.eyes)
        self.glow = None
        if c["char_glow"] > 0:
            layer = np.zeros((H, W, 3), np.float32)
            prem = self.char[..., :3] * (self.char[..., 3:4] / 255)
            Lc = self._layout
            sy0, sy1 = max(0, Lc.y0), min(H, Lc.y0 + ch); sx0, sx1 = max(0, Lc.x0), min(W, Lc.x0 + cw)
            if sy1 > sy0 and sx1 > sx0:
                layer[sy0:sy1, sx0:sx1] = prem[sy0 - Lc.y0:sy1 - Lc.y0, sx0 - Lc.x0:sx1 - Lc.x0]
            wide = cv2.GaussianBlur(layer, (0, 0), max(2.0, H * 0.035))
            near = cv2.GaussianBlur(layer, (0, 0), max(1.0, H * 0.008))
            # quầng rộng mờ; quầng hẹp chỉ chút ít (nhiều quá thành đường viền như hình dán)
            self.glow = np.clip((wide * 0.6 + near * 0.06) * c["char_glow"], 0, 255).astype(np.float32)

    # bóng đổ + phản chiếu trên mặt đường ướt
    def _ground_effects(self, c):
        W, H = self.W, self.H; L = self._layout
        a = self.char[..., 3] / 255
        sh = np.zeros((H, W), np.float32)
        fx, fy = int(L.feet_x), int(L.feet_y)
        rx, ry = max(2, int(L.cw * 0.42)), max(2, int(L.ch * 0.022))
        cv2.ellipse(sh, (fx, fy), (rx, ry), 0, 0, 360, 0.55, -1, cv2.LINE_AA)
        sh = cv2.GaussianBlur(sh, (0, 0), max(1.0, L.ch * 0.015))
        # bóng sát giày: lấy dải dưới cùng của nhân vật, ép dẹt
        band_h = max(2, int(L.ch * 0.05))
        feet = a[max(0, self.foot_row - band_h):self.foot_row + 1]
        flat = cv2.resize(feet, (L.cw, max(2, band_h // 3)))
        self._paste_mask(sh, flat, L.x0, fy - flat.shape[0] // 2, 0.9)
        # bóng đổ do đèn phía sau: đổ về phía máy ảnh (xuống dưới khung), ngắn, mờ
        if c["cast_shadow"] > 0:
            flip = a[: self.foot_row + 1][::-1]
            cast = cv2.resize(flip, (L.cw, max(2, int(flip.shape[0] * 0.35))))
            cast = cv2.GaussianBlur(cast, (0, 0), max(1.0, L.ch * 0.012))
            self._paste_mask(sh, cast * c["cast_shadow"], L.x0, fy, 1.0)
        self.shadow = np.clip(sh * c["shadow"], 0, 0.92)[..., None]
        # phản chiếu
        self.refl = None
        if c["reflection"] > 0:
            body = self.char[: self.foot_row + 1][::-1].copy()
            n = body.shape[0]
            fade = np.clip(1 - np.linspace(0, 1, n, dtype=np.float32) / 0.55, 0, 1) ** 1.5
            body[..., 3] *= fade[:, None] * c["reflection"]
            body[..., :3] *= 0.55
            k = max(1, int(L.ch * 0.012)) | 1
            body = cv2.blur(body, (max(1, k // 3), k))
            self.refl = body

    @staticmethod
    def _paste_mask(dst, m, x0, y0, w):
        H, W = dst.shape
        h, wd = m.shape
        ys, ye = max(0, y0), min(H, y0 + h); xs, xe = max(0, x0), min(W, x0 + wd)
        if ye > ys and xe > xs:
            dst[ys:ye, xs:xe] = np.maximum(dst[ys:ye, xs:xe], m[ys - y0:ye - y0, xs - x0:xe - x0] * w)

    @staticmethod
    def _over(dst, rgba, x0, y0):  # noqa: D401 — dán RGBA lên khung
        H, W = dst.shape[:2]
        h, w = rgba.shape[:2]
        ys, ye = max(0, y0), min(H, y0 + h); xs, xe = max(0, x0), min(W, x0 + w)
        if ye <= ys or xe <= xs:
            return
        s = rgba[ys - y0:ye - y0, xs - x0:xe - x0]
        al = s[..., 3:4] / 255
        dst[ys:ye, xs:xe] = dst[ys:ye, xs:xe] * (1 - al) + s[..., :3] * al

    def _grade(self, img):
        c = self.c
        if c["grade_saturation"] != 1.0:
            lum = (img * np.array([0.299, 0.587, 0.114], np.float32)).sum(axis=2, keepdims=True)
            img = lum + (img - lum) * c["grade_saturation"]
        if c["grade_contrast"] != 1.0:
            img = (img - 118.0) * c["grade_contrast"] + 118.0
        if c["grade_tint"]:
            k = c["grade_tint"] * 0.10                      # âm = lạnh (xanh), dương = ấm
            img = img * np.array([1 + k, 1 + 0.15 * k, 1 - k], np.float32)
        if c["grade_brightness"] != 1.0:
            img = img * c["grade_brightness"]
        return img

    # chữ
    def _text(self, c):
        W, H = self.W, self.H
        self.phrases = []
        size = max(8, int(c["text_size"] * H))
        self.font = ImageFont.truetype(str(FONT_BOLD), size)
        tx, ty = int(c["text_x"] * W), int(c["text_y"] * H)
        maxw = int(c["text_width"] * W); lh = int(size * 1.3)
        segs = load_lyrics(c["lyrics"])
        for k, seg in enumerate(segs):
            words = [w for w in seg.get("words", []) if str(w[2]).strip()]
            if not words:
                continue
            lines, cur, cwid = [], [], 0.0
            sp = self.font.getlength(" ")
            for t0, _t1, txt in words:
                txt = str(txt).strip(); ww = self.font.getlength(txt)
                if cur and cwid + sp + ww > maxw:
                    lines.append(cur); cur, cwid = [], 0.0
                cur.append((txt, float(t0) - c["audio_start"], cwid + (sp if cur else 0)))
                cwid += (sp if len(cur) > 1 else 0) + ww
            if cur:
                lines.append(cur)
            nxt = (segs[k + 1]["start"] if k + 1 < len(segs) else 1e9) - c["audio_start"]
            end = min(float(seg["end"]) - c["audio_start"] + 0.8, nxt)
            placed = [[(t, t0, tx + x, ty + i * lh) for (t, t0, x) in ln] for i, ln in enumerate(lines[:3])]
            self.phrases.append((float(words[0][0]) - c["audio_start"] - 0.05, end, placed))
        st = Image.new("RGBA", (W, H), (0, 0, 0, 0)); d = ImageDraw.Draw(st)
        if c["show_dots"]:
            r = max(2, int(size * 0.16)); cy = ty - int(size * 1.05)
            for k in range(2):
                cx = tx + r + k * int(size * 0.55)
                d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(255, 255, 255, 255))
        if c["label"]:
            fl = ImageFont.truetype(str(FONT_SEMI), max(8, int(size * 0.42)))
            d.text((tx, ty + int(size * 1.3) * 3 + int(size * 0.4)), f"_ {c['label']} _", font=fl, fill=(255, 255, 255, 235))
        self.static_text = self._shadowed(st) if (c["show_dots"] or c["label"]) else None

    def _shadowed(self, img: Image.Image) -> np.ndarray:
        sh = img.filter(ImageFilter.GaussianBlur(max(1, self.H // 360)))
        arr = np.array(sh).astype(np.float32); arr[..., :3] = 0; arr[..., 3] *= 0.75
        return np.array(Image.alpha_composite(Image.fromarray(arr.astype(np.uint8)), img)).astype(np.float32)

    def _lyrics_layer(self, t):
        for start, end, lines in self.phrases:
            if start <= t < end:
                out_a = min(1.0, (end - t) / 0.25)
                im = Image.new("RGBA", (self.W, self.H), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
                for ln in lines:
                    for txt, t0, x, y in ln:
                        p = min(1.0, max(0.0, (t - t0) / 0.18))
                        if p > 0:
                            d.text((x, y + int((1 - p) * self.H * 0.004)), txt, font=self.font,
                                   fill=(255, 255, 255, int(255 * p * out_a)))
                return self._shadowed(im)
        return None

    # mưa: vệt rơi nhiều lớp sâu + tia bắn trên mặt đường
    def _rain_setup(self, c):
        n = int(260 * c["rain"])
        r = self.rng
        self.drops = dict(x=r.uniform(0, 1, n), y=r.uniform(0, 1, n), z=r.uniform(0.15, 1, n))
        m = int(40 * c["rain"])
        hz = c["horizon_y"]
        self.splash = dict(x=r.uniform(0, 1, m), y=hz + (1 - hz) * r.uniform(0.15, 1, m) ** 0.7,
                           ph=r.uniform(0, 1, m), per=r.uniform(0.35, 0.8, m))

    def _rain(self, t):
        if not len(self.drops["x"]):
            return None
        W2, H2 = self.W // 2, self.H // 2
        layer = np.zeros((H2, W2), np.float32)
        d = self.drops
        for x, y, z in zip(d["x"], d["y"], d["z"]):
            speed = 1.6 + 2.4 * z                      # khung/giây
            yy = ((y + speed * t) % 1.15 - 0.075) * H2
            xx = (x * W2 + 0.18 * (yy - y * H2)) % W2
            ln = (0.025 + 0.06 * z) * H2
            cv2.line(layer, (int(xx), int(yy)), (int(xx - 0.18 * ln), int(yy - ln)), 0.10 + 0.22 * z,
                     max(1, int(z * self.H / 1400)), cv2.LINE_AA)
        s = self.splash
        for x, y, ph, per in zip(s["x"], s["y"], s["ph"], s["per"]):
            u = ((t / per) + ph) % 1.0
            if u < 0.35:
                k = u / 0.35; rx = int((2 + 10 * k) * self.H / 2160 * (0.4 + y)); ry = max(1, rx // 4)
                cv2.ellipse(layer, (int(x * W2), int(y * H2)), (rx, ry), 0, 0, 360, 0.35 * (1 - k), 1, cv2.LINE_AA)
        return cv2.resize(layer, (self.W, self.H), interpolation=cv2.INTER_LINEAR)[..., None]

    # ── chuyển động nhân vật, chân giữ nguyên chỗ ──
    def _animate(self, t):
        c = self.c; hh = self.head_h
        amp = {"breathing": c["breathing"], "sway": c["sway"], "head": c["head_motion"], "arms": c["arm_motion"]}
        gx, gy = self.rig.gx, self.rig.gy
        if any(v > 0 for v in amp.values()):
            mx, my, T = self.rig.map(t, amp)
            lag = T["hair_lag"] * (gy - self.joints["neck"][1] * self.rig.ch + 1.5 * hh) * 1.2
        else:
            mx, my, lag = gx, gy, 0.0
        tau = 2 * math.pi
        # gió: lúc mạnh lúc nhẹ, thổi chéo một bên
        gust = 0.55 + 0.45 * (0.5 + 0.5 * math.sin(tau * t / 6.3)) * (0.7 + 0.3 * math.sin(tau * t / 2.7 + 0.8))
        if c["hair"] > 0:
            s = self.hair_s
            w = tau * t / 2.2
            # sóng chạy từ chân tóc ra ngọn, ngọn trễ pha và bay rộng nhất (như vật lý tóc trong game)
            wave = (np.sin(w - 2.6 * s + gx / hh * 0.9) + 0.35 * np.sin(2.3 * w - 4.0 * s + gx / hh * 1.7))
            dx = (0.9 * gust + 0.8 * wave) * (s ** 1.4) * 0.030 * hh * c["hair"]
            dy = -np.abs(dx) * 0.25 + np.sin(0.7 * w - 2.0 * s) * (s ** 1.4) * 0.006 * hh * c["hair"]
            mx = mx - (dx + lag) * self.hair_mask
            my = my - dy * self.hair_mask
        if c["hair_swing"] > 0:
            s_ = self.hair_s
            # con lắc chu kỳ ~3,4 s; ngọn trễ pha nên tóc uốn cong như bị gió đẩy qua lại
            swing = (np.sin(tau * t / 3.4 - 1.3 * s_) + 0.25 * np.sin(tau * t / 1.7 - 2.0 * s_ + 0.6))
            sdx = swing * (s_ ** 1.25) * 0.055 * hh * c["hair_swing"]
            mx = mx - sdx * self.hair_mask
            my = my + np.abs(sdx) * 0.12 * self.hair_mask      # ngọn nhích lên khi văng ra
        if c["bangs"] > 0:
            # tóc mái: gốc ở trán đứng yên, ngọn (trên mắt) lắc ngang nhẹ theo cùng cơn gió
            bs = self.bangs_s
            bw = (np.sin(tau * t / 2.6 - 1.2 * bs + gx / hh * 2.0) + 0.4 * np.sin(tau * t / 1.3 - 2.0 * bs + gx / hh * 3.5))
            bdx = (0.5 * gust + bw) * (bs ** 1.5) * 0.020 * hh * c["bangs"]
            mx = mx - bdx * self.bangs_mask
            my = my + np.abs(bdx) * 0.15 * self.bangs_mask
        if c["cloth"] > 0:
            w = tau * t / 1.9
            cdx = (0.6 * gust + np.sin(w + gx / hh * 2.2) + 0.3 * np.sin(2.1 * w + gx / hh * 4.1)) * 0.018 * hh * c["cloth"]
            cdy = np.sin(1.3 * w + gx / hh * 3.0) * 0.006 * hh * c["cloth"]
            mx = mx - cdx * self.cloth_mask
            my = my - cdy * self.cloth_mask
        if c["blink"]:
            k = rig_mod.blink_curve(t)
            if k > 0.01 and self.eyes:
                my = np.array(my, np.float32, copy=True)
                H, Wc = my.shape
                for ex, ey, rw, rh in self.eyes:
                    hw = rw * 2.1                              # con ngươi → cả khoé mắt
                    top, low = ey - rh * 1.35, ey + rh * 1.05
                    y0, y1 = int(max(0, top - 1.0 * (low - top))), int(min(H, low + 2))
                    x0, x1 = int(max(0, ex - hw * 1.3)), int(min(Wc, ex + hw * 1.3))
                    if y1 <= y0 or x1 <= x0:
                        continue
                    ys = gy[y0:y1, x0:x1]
                    tgt = hair_mod.blink_rows(ys, top, low, k)
                    wx = np.clip(1.3 - np.abs(gx[y0:y1, x0:x1] - ex) / hw, 0, 1) ** 0.7   # khép cong ở hai khoé
                    my[y0:y1, x0:x1] += (tgt - ys) * np.minimum(1.0, wx)
            elif k > 0.01:
                my = my - self.eye_mask * k * hh * 0.05
        return cv2.remap(self.char, np.asarray(mx, np.float32), np.asarray(my, np.float32), cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    def frame(self, t: float, total: float | None = None) -> np.ndarray:
        c = self.c; L = self._layout; W, H = self.W, self.H
        img = self.bg * (1 - self.shadow)
        if self.refl is not None:
            ripple = self.refl
            if c["rain"] > 0:
                rh, rw = ripple.shape[:2]
                yy, xx = np.mgrid[0:rh, 0:rw].astype(np.float32)
                dx = np.sin(yy / max(1, rh) * 60 + t * 9) * rh * 0.006
                ripple = cv2.remap(ripple, xx + dx, yy, cv2.INTER_LINEAR)
            self._over(img, ripple, L.x0, int(L.feet_y))
        self._over(img, self._animate(t), L.x0, L.y0)
        if self.glow is not None:
            img = 255 - (255 - img) * (1 - self.glow / 255)          # screen: chỉ làm sáng
        rain = self._rain(t)
        if rain is not None:
            img = img + rain * np.array([200, 210, 225], np.float32)
        img = img * self.vig
        img = self._grade(img)
        if c["grain"] > 0:
            g = self.grain[int(t * self.fps) % len(self.grain)]
            img = img + cv2.resize(g, (W, H), interpolation=cv2.INTER_LINEAR)[..., None] * (255 * c["grain"])
        for layer in (self.static_text, self._lyrics_layer(t)):
            if layer is not None:
                al = layer[..., 3:4] / 255
                img = img * (1 - al) + layer[..., :3] * al
        if total:
            img = img * max(0.0, min(1.0, t / 0.6, (total - t) / 1.0))
        out = np.clip(img, 0, 255).astype(np.uint8)
        if c["camera_push"] > 0 and total:
            z = 1 + c["camera_push"] * min(1.0, t / total)
            cx, cy = L.feet_x, (c["horizon_y"] * H + L.feet_y) / 2
            M = np.float32([[z, 0, cx - z * cx], [0, z, cy - z * cy]])
            out = cv2.warpAffine(out, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        return out


# ───────────────────────────── xuất ─────────────────────────────

def audio_length(path: str) -> float:
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                        "-of", "default=nw=1:nk=1", path], capture_output=True, text=True)
    try:
        return float(r.stdout.strip())
    except ValueError:
        return 0.0


def total_duration(cfg: dict) -> float:
    c = merged(cfg)
    alen = audio_length(c["music"]) - c["audio_start"] if c["music"] else 0.0
    if c["duration"] > 0:
        return min(c["duration"], alen) if alen > 0 else c["duration"]
    return alen if alen > 0 else 10.0


def render_still(cfg: dict, cache_dir: str | Path, out: str | Path, t: float = 2.0, scale: float = 0.5) -> Path:
    r = Renderer(cfg, cache_dir, scale=scale)
    img = r.frame(t, total=None)
    out = Path(out)
    cv2.imwrite(str(out), cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])
    return out


_WORKER: Renderer | None = None


def _init_worker(cfg, cache_dir):
    global _WORKER
    cv2.setNumThreads(1)
    _WORKER = Renderer(cfg, cache_dir)


def _work(args):
    t, total = args
    return _WORKER.frame(t, total).tobytes()


def render_video(cfg: dict, cache_dir: str | Path, out: str | Path, workers: int = 2,
                 progress: Callable[[float], None] | None = None) -> Path:
    """Dựng video. `workers` tiến trình song song — mỗi tiến trình ~0,5–0,8 GB RAM ở 4K."""
    from multiprocessing import get_context

    c = merged(cfg)
    total = total_duration(c)
    n = int(total * c["fps"])
    W, H = int(c["width"]), int(c["height"])
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
           "-r", str(c["fps"]), "-i", "-"]
    if c["music"]:
        cmd += ["-ss", str(c["audio_start"]), "-i", c["music"],
                "-af", f"afade=t=in:d=0.4,afade=t=out:st={max(0, total - 1.5):.2f}:d=1.5", "-map", "0:v", "-map", "1:a"]
    cmd += ["-t", f"{total:.3f}", "-c:v", "libx264", "-preset", "medium", "-crf", "17", "-pix_fmt", "yuv420p"]
    if c["music"]:
        cmd += ["-c:a", "aac", "-b:a", "256k"]
    cmd += ["-movflags", "+faststart", str(out)]
    ff = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    jobs = [(i / c["fps"], total) for i in range(n)]
    try:
        if workers <= 1:
            _init_worker(c, cache_dir)
            frames = map(_work, jobs)
            for i, fr in enumerate(frames):
                ff.stdin.write(fr)
                if progress and i % 30 == 0:
                    progress(i / n)
        else:
            with get_context("spawn").Pool(workers, initializer=_init_worker, initargs=(c, str(cache_dir))) as pool:
                for i, fr in enumerate(pool.imap(_work, jobs, chunksize=4)):
                    ff.stdin.write(fr)
                    if progress and i % 30 == 0:
                        progress(i / n)
    finally:
        ff.stdin.close()
        rc = ff.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg lỗi (mã {rc})")
    if progress:
        progress(1.0)
    return Path(out)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Dựng video nhạc nhân vật 2D giữa phố thật")
    ap.add_argument("config"); ap.add_argument("out")
    ap.add_argument("--still", type=float, help="chỉ xuất một khung tại giây này")
    ap.add_argument("--scale", type=float, default=0.5)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--cache", default="data/musicvideo/cache")
    a = ap.parse_args()
    conf = json.loads(Path(a.config).read_text(encoding="utf8"))
    if a.still is not None:
        render_still(conf, a.cache, a.out, a.still, a.scale)
    else:
        render_video(conf, a.cache, a.out, a.workers, progress=lambda p: print(f"{p:.0%}", flush=True))
