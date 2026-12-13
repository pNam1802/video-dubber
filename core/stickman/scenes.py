"""
core/stickman/scenes.py
Bảng phân cảnh -> video người que.

Mỗi cảnh là một dict (đã qua normalize_scene): bắt đầu ở câu "start" (đếm từ
0), một bố cục trong LAYOUTS và nội dung của bố cục đó. Các phần tử hiện dần
theo lời đọc: phần thứ i của cảnh (ghi chú, gạch đầu dòng, câu thoại...) hiện
lúc câu thứ i của cảnh bắt đầu, nên hình khớp với giọng mà không cần mốc từng từ.
"""
from __future__ import annotations

import math
import re
import subprocess
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import cairo

from core.stickman import props as P
from core.stickman.draw import (CAPTION_INK, CAPTION_TOP, FONT_CAPTION, GRAY, H, INK, RED, W, YELLOW, draw_block,
                                draw_text, ease, ellipse, fit_lines, paper_surface, ramp, text_size, underline)
from core.stickman.figure import FACES, HAIRS, POSES, blend, chair, draw_figure, pose_at

FPS = 25
LAYOUTS = ("solo", "thought", "duo", "crowd", "compare", "title", "list", "versus")
SIGNS = ("≠", "→", ">", "<", "=", "vs")
MAX_TEXT = 60          # ký tự cho headline / ghi chú
MAX_SHORT = 28         # chữ trong hình: bong bóng, gạch đầu dòng, nhãn
MIN_SCENE_SEC = 2.5


# ── Chuẩn hoá bảng phân cảnh ────────────────────────────────
def _text(value, limit) -> str:
    text = " ".join(str(value or "").split())
    return text[:limit].rstrip()


def _pick(value, allowed, default):
    value = str(value or "").strip().lower()
    return value if value in allowed else default


def _figure(raw, default_pose="stand", default_face="happy") -> dict:
    raw = raw if isinstance(raw, dict) else {}
    prop = _pick(raw.get("prop"), P.PROPS, "")
    return {"pose": _pick(raw.get("pose"), POSES, default_pose),
            "face": _pick(raw.get("face"), FACES, default_face),
            "prop": prop or None,
            "hair": _pick(raw.get("hair"), HAIRS, "tufts"),
            "spotlight": bool(raw.get("spotlight"))}


def _sentence(value, count, default=None):
    try:
        k = int(value)
    except (TypeError, ValueError):
        return default
    return k if 0 <= k < count else default


def normalize_scene(raw: dict, sentence_count: int) -> Optional[dict]:
    """Một cảnh từ Gemini (câu đếm từ 0) -> cảnh hợp lệ, hoặc None nếu hỏng."""
    if not isinstance(raw, dict):
        return None
    start = _sentence(raw.get("start"), sentence_count)
    if start is None:
        return None
    layout = _pick(raw.get("layout"), LAYOUTS, "solo")
    scene = {"start": start, "layout": layout,
             "headline": _text(raw.get("headline"), MAX_TEXT),
             "note": _text(raw.get("note"), MAX_TEXT),
             "figure": _figure(raw.get("figure"), "talk")}
    figures = raw.get("figures") if isinstance(raw.get("figures"), list) else []
    hairs = ("tufts", "long", "spiky")
    scene["figures"] = [dict(_figure(f, "stand", "neutral"), hair=_pick((f or {}).get("hair") if isinstance(f, dict)
                                                                         else None, HAIRS, hairs[i % 3]))
                        for i, f in enumerate(figures[:3])]
    says = raw.get("says") if isinstance(raw.get("says"), list) else []
    scene["says"] = [_text(s, MAX_SHORT) for s in says[:2]]
    scene["bubble"] = _text(raw.get("bubble"), MAX_SHORT)
    items = raw.get("items") if isinstance(raw.get("items"), list) else []
    scene["items"] = [_text(i, MAX_SHORT + 12) for i in items[:3] if _text(i, MAX_SHORT)]
    bars = []
    for b in (raw.get("bars") if isinstance(raw.get("bars"), list) else [])[:3]:
        if not isinstance(b, dict):
            continue
        try:
            value = max(0.0, min(100.0, float(b.get("value"))))
        except (TypeError, ValueError):
            continue
        bars.append({"label": _text(b.get("label"), MAX_SHORT), "value": value,
                     "text": _text(b.get("text"), 8) or f"{value:g}%"})
    scene["bars"] = bars
    scene["left"] = _text(raw.get("left"), MAX_SHORT)
    scene["right"] = _text(raw.get("right"), MAX_SHORT)
    scene["sign"] = raw.get("sign") if raw.get("sign") in SIGNS else "→"
    react = raw.get("react") if isinstance(raw.get("react"), dict) else None
    at = _sentence(react.get("at"), sentence_count) if react else None
    scene["react"] = ({"at": at, "pose": _pick(react.get("pose"), POSES, ""),
                       "face": _pick(react.get("face"), FACES, "")} if at is not None and at > start else None)
    # Bố cục thiếu nội dung bắt buộc thì lùi về "solo" — cảnh trống không giúp ai hiểu.
    if (layout == "duo" and len(scene["figures"]) < 2) or (layout == "crowd" and not scene["figures"]) \
            or (layout == "compare" and len(bars) < 2) or (layout == "list" and not scene["items"]) \
            or (layout == "versus" and not (scene["left"] and scene["right"])) \
            or (layout == "thought" and not scene["bubble"]) or (layout == "title" and not scene["headline"]):
        scene["layout"] = "solo"
    return scene


def normalize_board(raw_scenes, timings: List[Tuple[float, float]]) -> List[dict]:
    """Danh sách cảnh hợp lệ, sắp theo câu, cảnh đầu từ câu 0; cảnh quá ngắn
    (< MIN_SCENE_SEC) gộp vào cảnh trước."""
    count = len(timings)
    scenes: Dict[int, dict] = {}
    for raw in raw_scenes or []:
        scene = normalize_scene(raw, count)
        if scene is not None:
            scenes.setdefault(scene["start"], scene)
    board = [scenes[k] for k in sorted(scenes)]
    if not board:
        return []
    board[0]["start"] = 0
    kept = [board[0]]
    for scene in board[1:]:
        if timings[scene["start"]][0] - timings[kept[-1]["start"]][0] >= MIN_SCENE_SEC:
            kept.append(scene)
    return kept


FALLBACK_CYCLE = (("talk", "happy"), ("think", "thinking"), ("present", "grin"), ("shrug", "surprised"),
                  ("point", "happy"), ("head_scratch", "worried"))


def fallback_board(timings: List[Tuple[float, float]], scene_sec: float = 7.0) -> List[dict]:
    """Không có đạo diễn: một nhân vật đổi tư thế mỗi ~scene_sec giây, chữ chỉ ở phụ đề."""
    starts, last = [0], timings[0][0]
    for k, (a, _) in enumerate(timings):
        if a - last >= scene_sec:
            starts.append(k)
            last = a
    return [normalize_scene({"start": s, "layout": "solo",
                             "figure": {"pose": FALLBACK_CYCLE[i % 6][0], "face": FALLBACK_CYCLE[i % 6][1]}},
                            len(timings)) for i, s in enumerate(starts)]


# ── Phụ đề theo cụm ─────────────────────────────────────────
def phrases(sentences: List[str], timings: List[Tuple[float, float]], max_chars: int = 46):
    """[(bắt đầu, kết thúc, cụm chữ)]: tách câu ở dấu phẩy/chấm hỏi/hai chấm,
    cụm còn dài thì cắt ở khoảng trắng; thời gian chia theo số ký tự."""
    out = []
    for sentence, (t0, t1) in zip(sentences, timings):
        parts = []
        for p in re.split(r"(?<=[,?:;])\s+", " ".join(sentence.split())):
            while len(p) > max_chars:
                cut = p.rfind(" ", 0, len(p) // 2 + 8)
                if cut <= 0:
                    break
                parts.append(p[:cut])
                p = p[cut + 1:]
            if p:
                parts.append(p)
        total = sum(len(p) for p in parts) or 1
        acc = 0
        for p in parts:
            a = t0 + (t1 - t0) * acc / total
            acc += len(p)
            out.append((a, t0 + (t1 - t0) * acc / total, p))
    return out


# ── Vẽ cảnh ────────────────────────────────────────────────
class Stage:
    """Một cảnh đang chiếu: thời gian cục bộ + mốc các câu trong cảnh."""

    def __init__(self, scene: dict, t0: float, t1: float, marks: List[float], t: float):
        self.scene, self.t0, self.t1, self.marks, self.t = scene, t0, t1, marks, t
        self.lt = t - t0
        self.dur = t1 - t0

    def mark(self, i: int, default: float) -> float:
        """Lúc phần thứ i hiện: đầu câu thứ i của cảnh, thiếu thì rải đều."""
        if i < len(self.marks):
            return self.marks[i]
        return min(self.dur * 0.8, default)


def _react(stage: Stage, fig: dict):
    """(tư thế, mặt) của nhân vật chính, có đổi giữa cảnh nếu có "react"."""
    react = stage.scene.get("react")
    pose, face = fig["pose"], fig["face"]
    if react:
        at = react["at_local"]
        if stage.lt >= at:
            return (react["pose"] or pose, react["face"] or face, at)
    return pose, face, None


def hero(ctx, stage: Stage, x, y, s, facing, fig=None, seed=1, walk_in=True):
    """Nhân vật chính của cảnh. "walk"/"run" thì đi từ mép vào rồi đứng lại."""
    fig = fig or stage.scene["figure"]
    pose_name, face_name, react_at = _react(stage, fig)
    lt = stage.lt
    if fig["spotlight"]:
        P.spotlight(ctx, x - 40 * facing, x, y + 84 * s, 170 * s, ramp(lt, 0.05, 0.5), y_top=150)
    hx = x
    if fig["pose"] in ("walk", "run") and walk_in:
        arrive = min(2.2, stage.dur * 0.5)
        start_x = -140 if facing > 0 else W + 140
        hx = start_x + (x - start_x) * ease(lt / arrive)
        if lt >= arrive and pose_name == fig["pose"]:
            pose_name = "stand"
    pose = pose_at(pose_name, lt, facing)
    if react_at is not None and lt - react_at < 0.4:
        before = pose_at(fig["pose"] if fig["pose"] not in ("walk", "run") else "stand", lt, facing)
        pose = blend(before, pose, (lt - react_at) / 0.4)
    elif lt < 0.35 and pose_name not in ("walk", "run"):
        pose = blend(pose_at("stand", lt, facing), pose, lt / 0.35)
    chest = P.chest_drawer(fig["prop"]) if fig["prop"] and P.PROPS[fig["prop"]] == "chest" else None
    if pose_name == "sit":
        chair(ctx, hx - 4 * facing, y + 4, s * 0.9, 500 + seed, facing=facing)
    info = draw_figure(ctx, hx, y, s, pose, FACES[face_name], seed=seed, t=stage.t, hair=fig["hair"], chest=chest)
    if fig["prop"] and not chest:
        P.draw_prop(ctx, fig["prop"], info, s, stage.t, k=ramp(lt, 0.3, 0.35), facing=facing)
    return info


def headline(ctx, stage: Stage, x=80, y=52, max_w=W - 160, size=64, color=INK, line=False):
    text = stage.scene["headline"]
    if not text:
        return 0
    s, lines = fit_lines(text.upper(), max_w, size, 40, max_lines=2)
    h = draw_block(ctx, text.upper(), x, y, max_w, size, 40, color=color, reveal=ramp(stage.lt, 0.1, 0.6))
    if line:
        w = max(text_size(line_, s)[0] for line_ in lines)
        underline(ctx, x + 4, y + h + 2, w - 8, ramp(stage.lt, 0.7, 0.4), YELLOW, seed=len(text))
    return h


def note(ctx, stage: Stage, x, y, max_w, color=RED, size=46):
    text = stage.scene["note"]
    if text:
        draw_block(ctx, text, x, y, max_w, size, 30, color=color, reveal=ramp(stage.lt, stage.mark(1, 1.0), 0.5))


def layout_solo(ctx, stage):
    h = headline(ctx, stage, max_w=640, line=True)
    note(ctx, stage, 84, 70 + max(h, 64) + 12, 600)
    hero(ctx, stage, 860, 415, 2.0, -1)


def layout_thought(ctx, stage):
    headline(ctx, stage, max_w=W - 160)
    info = hero(ctx, stage, 940, 415, 1.9, -1)
    k = ramp(stage.lt, 0.4, 0.4)
    bx, by = 470, 330
    P.thought(ctx, bx, by, 440, 240, (info["head"][0] - 60, info["head"][1] - 30), k)
    if k > 0.6:
        draw_block(ctx, stage.scene["bubble"], bx, by - 46, 330, 64, 30, reveal=ramp(stage.lt, 0.7, 0.5),
                   anchor="center")


def layout_duo(ctx, stage):
    headline(ctx, stage, max_w=W - 160)
    a, b = stage.scene["figures"][:2]
    infos = (hero(ctx, stage, 360, 440, 1.6, 1, fig=a, seed=31), hero(ctx, stage, 920, 440, 1.6, -1, fig=b, seed=32))
    for i, (text, info, side) in enumerate(zip(stage.scene["says"], infos, (1, -1))):
        k = ramp(stage.lt, stage.mark(i, 0.4 + i * stage.dur / 2), 0.3)
        if text and k > 0:
            hx, hy = info["head"]
            bx, by = hx + side * 120, hy - 105
            P.speech(ctx, bx, by, 260, 88, (hx + side * 22, hy - 38), k, seed=40 + i)
            size, lines = fit_lines(text, 228, 36, 22, max_lines=2)
            draw_block(ctx, text, bx, by - len(lines) * size * 1.05 / 2, 228, 36, 22, anchor="center", alpha=k)


CROWD_X = (300, 640, 980)


def layout_crowd(ctx, stage):
    headline(ctx, stage, max_w=W - 160)
    figs = stage.scene["figures"]
    xs = CROWD_X if len(figs) == 3 else (420, 860) if len(figs) == 2 else (640,)
    for i, (fig, x) in enumerate(zip(figs, xs)):
        sub = Stage(dict(stage.scene, react=None), stage.t0 + i * 0.35, stage.t1, stage.marks, stage.t)
        facing = 1 if x < 640 else -1
        hero(ctx, sub, x, 425, 1.6, facing, fig=fig, seed=20 + i, walk_in=False)


def layout_compare(ctx, stage):
    headline(ctx, stage, max_w=W - 160, line=True)
    bars = stage.scene["bars"]
    top = max(b["value"] for b in bars) or 1
    for i, b in enumerate(bars):
        start = 0.4 + i * 0.7
        k = ramp(stage.lt, start, 0.6)
        P.bar(ctx, 150 + i * 210, 545, 120, 300, b["value"] / top * k, P.BAR_COLORS[i], 600 + i * 10,
              label=b["label"], value_text=b["text"] if k > 0.5 else "", k_text=ramp(stage.lt, start + 0.4, 0.3))
    hero(ctx, stage, 1010, 415, 1.8, -1)


def layout_title(ctx, stage):
    text = stage.scene["headline"].upper()
    s, lines = fit_lines(text, 760, 104, 56, max_lines=2)
    h = draw_block(ctx, text, 100, 200, 760, 104, 56, reveal=ramp(stage.lt, 0.3, 0.9))
    w = max(text_size(line, s)[0] for line in lines)
    underline(ctx, 104, 200 + h + 2, w - 10, ramp(stage.lt, 1.2, 0.5), RED, seed=8, lw=6)
    if stage.scene["note"]:
        draw_block(ctx, stage.scene["note"], 106, 200 + h + 30, 720, 40, 28, color=GRAY,
                   reveal=ramp(stage.lt, 1.6, 0.5))
    fig = dict(stage.scene["figure"])
    if fig["pose"] in ("talk", "stand"):
        fig["pose"] = "point"
    hero(ctx, stage, 1060, 420, 1.75, -1, fig=fig)


def layout_list(ctx, stage):
    headline(ctx, stage, max_w=W - 160, line=True)
    items = stage.scene["items"]
    for i, item in enumerate(items):
        at = stage.mark(i, 0.5 + i * stage.dur / (len(items) + 1))
        k = ramp(stage.lt, at, 0.3)
        y = 180 + i * 118
        if k > 0:
            ellipse(ctx, 130, y + 34, 30, 28, 2.6, 700 + i, fill=YELLOW, alpha=k)
            draw_text(ctx, str(i + 1), 130, y + 8, size=44, anchor="center", alpha=k)
            draw_block(ctx, item, 182, y + 6, 640, 52, 30, reveal=ramp(stage.lt, at + 0.1, 0.5), max_lines=1)
    hero(ctx, stage, 1050, 415, 1.8, -1)


def layout_versus(ctx, stage):
    headline(ctx, stage, max_w=W - 160)
    sc = stage.scene
    k1, k2 = ramp(stage.lt, stage.mark(0, 0.3), 0.5), ramp(stage.lt, stage.mark(1, stage.dur * 0.45), 0.5)
    draw_block(ctx, sc["left"].upper(), 290, 250, 360, 64, 32, reveal=k1, anchor="center")
    draw_block(ctx, sc["right"].upper(), 790, 250, 360, 64, 32, color=RED, reveal=k2, anchor="center")
    if k2 > 0:
        if sc["sign"] == "→":
            P.arrow(ctx, 480, 300, 600, 300, ramp(stage.lt, stage.mark(1, stage.dur * 0.45) - 0.2, 0.4))
        else:
            draw_text(ctx, sc["sign"], 540, 236, size=80, color=RED, anchor="center", alpha=k2)
    hero(ctx, stage, 1130, 430, 1.4, -1)


LAYOUT_DRAW: Dict[str, Callable] = {
    "solo": layout_solo, "thought": layout_thought, "duo": layout_duo, "crowd": layout_crowd,
    "compare": layout_compare, "title": layout_title, "list": layout_list, "versus": layout_versus,
}



# ── Hiệu ứng âm thanh ──────────────────────────────────────
# Mốc (giây trong cảnh) lấy đúng các hằng số ramp() của layout_* / hero() ở trên:
# tiếng nằm ở lúc vật hiện ra, không rải theo từng chữ.
PROP_SOUNDS = {"mug": "thud2", "phone": "click", "book": "page_open", "money": "coins", "letter": "page_place",
               "lightbulb": "ding", "trophy": "ding", "star_badge": "ding", "laptop": "click", "heart": "pluck2",
               "question": "question", "exclaim": "bing", "bed": "thump"}
POSE_SOUNDS = {"trip": "thump", "shock": "bing", "cheer": "ding", "facepalm": "thud", "sip": "drink"}
FACE_SOUNDS = {"shocked": "bing", "surprised": "bing"}
WALK_RATE = {"walk": 7.5, "run": 11.0}  # như pose_at(): pha bước = t * rate
CUE_GAP = 0.25  # hai tiếng sát hơn thế thì bỏ tiếng sau


def figure_cues(fig: dict, dur: float, walk_in: bool = True) -> List[Tuple[float, str]]:
    out = []
    if fig["pose"] in WALK_RATE and walk_in:
        # Chân chạm đất khi sin(pha) = ±1; đi vào trong min(2.2, nửa cảnh) như hero().
        arrive, rate, k = min(2.2, dur * 0.5), WALK_RATE[fig["pose"]], 0
        while (t := (math.pi / 2 + k * math.pi) / rate) < arrive:
            out.append((t, ("step", "step2", "step3")[k % 3]))
            k += 1
    elif fig["pose"] in POSE_SOUNDS:
        out.append((0.3, POSE_SOUNDS[fig["pose"]]))  # tư thế hoà từ "stand" trong 0,35 s
    if fig["prop"] in PROP_SOUNDS:
        out.append((0.45, PROP_SOUNDS[fig["prop"]]))  # đạo cụ hiện: ramp(lt, 0.3, 0.35)
    return out


def scene_cues(scene: dict, dur: float, marks: List[float]) -> List[Tuple[float, str]]:
    """[(giây trong cảnh, tên tiếng)] của một cảnh."""
    st = Stage(scene, 0.0, dur, marks, 0.0)
    layout, out = scene["layout"], []
    if layout in ("solo", "compare", "list") and scene["headline"]:
        out.append((0.7, "scratch"))                       # gạch chân headline
    if layout == "title":
        out += [(0.3, "page"), (1.2, "scratch2")]
    elif layout == "thought":
        out.append((0.4, "pop"))
    elif layout == "duo":
        out += [(st.mark(i, 0.4 + i * dur / 2), "pop") for i, text in enumerate(scene["says"]) if text]
    elif layout == "list":
        items = scene["items"]
        out += [(st.mark(i, 0.5 + i * dur / (len(items) + 1)), ("tick", "tick2")[i % 2]) for i in range(len(items))]
    elif layout == "compare":
        out += [(0.4 + i * 0.7, "pluck") for i in range(len(scene["bars"]))]
    elif layout == "versus":
        at = st.mark(1, dur * 0.45)
        out.append((at - 0.2, "swish") if scene["sign"] == "→" else (at, "thud"))

    if layout == "duo":
        for fig in scene["figures"][:2]:
            out += figure_cues(fig, dur)
    elif layout == "crowd":
        for i, fig in enumerate(scene["figures"]):
            out += [(t + i * 0.35, name) for t, name in figure_cues(fig, dur, walk_in=False)]
    else:
        fig = dict(scene["figure"])
        if layout == "title" and fig["pose"] in ("talk", "stand"):
            fig["pose"] = "point"
        out += figure_cues(fig, dur)
    react = scene.get("react")
    if react and "at_local" in react:
        name = POSE_SOUNDS.get(react["pose"]) or FACE_SOUNDS.get(react["face"])
        if name:
            out.append((react["at_local"] + 0.3, name))     # đổi tư thế trong 0,4 s
    return out


# ── Dựng video ─────────────────────────────────────────────
class Timeline:
    def __init__(self, board: List[dict], sentences: List[str], timings: List[Tuple[float, float]], total: float):
        self.board, self.timings, self.total = board, timings, total
        self.starts = [0.0] + [max(0.0, timings[s["start"]][0] - 0.2) for s in board[1:]]
        self.ends = self.starts[1:] + [total]
        self.phrases = phrases(sentences, timings)
        self.marks = []
        for k, scene in enumerate(board):
            last = board[k + 1]["start"] if k + 1 < len(board) else len(timings)
            self.marks.append([max(0.0, timings[i][0] - self.starts[k]) for i in range(scene["start"], last)])
            react = scene.get("react")
            if react:
                react["at_local"] = max(0.0, timings[react["at"]][0] - self.starts[k])

    def cues(self) -> List[Tuple[float, str]]:
        """Mọi tiếng hiệu ứng của video, theo thời gian, không chồng sát nhau."""
        found = []
        for k, scene in enumerate(self.board):
            t0, dur = self.starts[k], self.ends[k] - self.starts[k]
            found += [(t0 + lt, name) for lt, name in scene_cues(scene, dur, self.marks[k]) if 0 <= lt < dur - 0.1]
        kept: List[Tuple[float, str]] = []
        for t, name in sorted(found):
            if not kept or t - kept[-1][0] >= CUE_GAP:
                kept.append((round(t, 3), name))
        return kept

    def scene_at(self, t: float) -> int:
        k = 0
        for i, s in enumerate(self.starts):
            if s <= t:
                k = i
        return k

    def frame(self, t: float) -> cairo.ImageSurface:
        surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, W, H)
        ctx = cairo.Context(surf)
        ctx.set_source_surface(paper_surface(), 0, 0)
        ctx.paint()
        k = self.scene_at(t)
        stage = Stage(self.board[k], self.starts[k], self.ends[k], self.marks[k], t)
        LAYOUT_DRAW[self.board[k]["layout"]](ctx, stage)
        self.caption(ctx, t)
        return surf

    def caption(self, ctx, t: float):
        for i, (a, b, text) in enumerate(self.phrases):
            nxt = self.phrases[i + 1][0] if i + 1 < len(self.phrases) else b + 0.6
            if a <= t < max(b, nxt):
                draw_text(ctx, text, W / 2, CAPTION_TOP + 24, size=30, color=CAPTION_INK, font=FONT_CAPTION,
                          anchor="center")
                return


def make_video(timeline: Timeline, audio: Path, output: Path, progress=lambda done, total: None) -> None:
    """Vẽ từng khung (CPU) và đẩy thẳng vào ffmpeg cùng giọng đọc."""
    total = int(math.ceil(timeline.total * FPS))
    proc = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgra", "-s", f"{W}x{H}", "-r", str(FPS),
         "-i", "-", "-i", str(audio), "-map", "0:v", "-map", "1:a", "-c:v", "libx264", "-preset", "veryfast",
         "-crf", "21", "-pix_fmt", "yuv420p", "-af", "apad", "-c:a", "aac", "-b:a", "128k",
         # Đệm lặng cho giọng rồi cắt đúng độ dài hình: khung cuối giữ thêm TAIL_SEC.
         "-t", f"{total / FPS:.3f}", "-movflags", "+faststart", str(output)],
        stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        for i in range(total):
            proc.stdin.write(bytes(timeline.frame(i / FPS).get_data()))
            if i % (FPS * 10) == 0:
                progress(i, total)
        proc.stdin.close()
    except BrokenPipeError:
        pass  # ffmpeg đã dừng: lý do nằm trong stderr bên dưới
    except BaseException:
        proc.kill()
        raise
    err = proc.stderr.read().decode("utf-8", "replace")
    if proc.wait(timeout=600) != 0:
        raise RuntimeError(f"Không dựng được video người que: {err[-400:]}")
