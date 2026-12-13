"""
core/stickman/director.py
Gemini làm đạo diễn: đọc cả kịch bản rồi chia cảnh, mỗi cảnh chọn một bố cục
(core/stickman/scenes.LAYOUTS), tư thế, biểu cảm, đạo cụ và vài chữ ngắn trên hình.

Cách dựng cảnh học theo hướng dẫn của kaomei/stickman-video-director: cảnh đầu là
"móc câu", ý trừu tượng đổi thành ẩn dụ nhìn thấy được, có cảnh phản ứng, chữ
trên hình ngắn và không chép lại lời đọc (lời đọc đã có phụ đề).

Gemini đánh số câu từ 1, code đổi về 0 trước khi qua scenes.normalize_board — mọi
giá trị lạ đều bị thay hoặc bỏ ở đó, không tin JSON trả về.
"""
from __future__ import annotations

import json
from typing import List, Optional, Tuple

from core.stickman.figure import FACES, HAIRS, POSES
from core.stickman.props import PROPS
from core.stickman.scenes import SIGNS

SCENE_SEC = 6.0
MAX_SCENES = 200

LAYOUT_GUIDE = """\
- "solo": one figure acting out the moment. Fields: headline, note (optional short red line under it), figure.
- "thought": a figure with a thought bubble. Fields: headline, bubble (what they think, max 4 words), figure.
- "duo": two figures facing each other, each may say one short line. Fields: headline, figures (exactly 2), says (0-2 lines, max 4 words each, in order).
- "crowd": 2 or 3 figures side by side, e.g. many people with the same problem or a group. Fields: headline, figures (2-3).
- "compare": a bar chart of 2-3 numbers FROM THE NARRATION. Fields: headline, bars [{"label", "value" 0-100, "text" e.g. "50%"}], figure reacting.
- "title": big title card for naming a concept or a new section. Fields: headline (the concept name), note (small subtitle), figure pointing at it.
- "list": 1-3 short numbered points that appear one by one as each sentence is read. Fields: headline, items, figure.
- "versus": two short ideas compared with a sign. Fields: headline, left, right, sign (one of SIGNS), figure."""


def director_request(sentences: List[str], timings: List[Tuple[float, float]], count: int) -> str:
    from core.script_images import numbered_lines

    return (
        "You are the director of a hand-drawn stick figure explainer video, in the style of channels like Casually "
        "Explained and A Better Mind: simple black line stick figures on white paper, a short hand-written headline "
        "per scene, a few colored props. The narration is below, one numbered sentence per line with its start time. "
        "It may be in Vietnamese or English. Read the WHOLE script first, then answer in JSON only:\n"
        '{"scenes": [{"start": 1, "layout": "solo", "headline": "...", "note": "...", '
        '"figure": {"pose": "...", "face": "...", "prop": null, "hair": "tufts", "spotlight": false}, '
        '"react": {"at": 2, "pose": "...", "face": "..."}}]}\n\n'
        "Rules:\n"
        f"- About {count} scenes, each covering 1 to 3 sentences (roughly 4 to 10 seconds). \"start\" is the sentence "
        "number where the scene begins; the first scene starts at sentence 1 and starts increase.\n"
        "- Scene 1 is the hook: show the situation, problem or contradiction right away.\n"
        "- Turn abstract ideas into concrete visual metaphors the figure can act out with the poses and props "
        "below (anxiety: worried face with a rain cloud; an idea: lightbulb; wasting time: clock). Show reactions. "
        "Never use the same layout more than twice in a row.\n"
        "- All on-screen text is in the narration's language. headline: at most 5 words, punchy, never a copy of the "
        "sentence. Text inside drawings (bubble, says, items, bar labels, left, right): at most 4 words.\n"
        "- Only use numbers that appear in the narration. Never invent statistics, names or facts.\n"
        "- The main character (the viewer, or the person the story is about) keeps hair \"tufts\" in every scene; give "
        "other people a different hair.\n"
        "- react (optional): a change of pose/face at a LATER sentence of the same scene, e.g. calm then shocked.\n\n"
        f"Layouts:\n{LAYOUT_GUIDE.replace('SIGNS', ', '.join(SIGNS))}\n\n"
        f"poses: {', '.join(POSES)} (walk/run: enters walking; trip: stumbling; sit: on a chair)\n"
        f"faces: {', '.join(FACES)}\n"
        f"props (or null): {', '.join(PROPS)}\n"
        f"hair: {', '.join(HAIRS)}\n"
        "spotlight: true puts a stage spotlight on the figure (feeling watched, being the center of attention).\n\n"
        f"{numbered_lines(sentences, timings)}"
    )


def _shift(value):
    try:
        return int(value) - 1
    except (TypeError, ValueError):
        return None


def parse_director(raw: str) -> list:
    """JSON của Gemini -> danh sách cảnh thô, câu đếm từ 0."""
    data = json.loads(raw)
    items = data.get("scenes") if isinstance(data, dict) else data
    out = []
    for scene in items or []:
        if not isinstance(scene, dict):
            continue
        scene = dict(scene, start=_shift(scene.get("start")))
        if isinstance(scene.get("react"), dict):
            scene["react"] = dict(scene["react"], at=_shift(scene["react"].get("at")))
        out.append(scene)
    return out


def scene_count(timings: List[Tuple[float, float]]) -> int:
    return min(MAX_SCENES, max(1, round(timings[-1][1] / SCENE_SEC)))


def direct(sentences: List[str], timings: List[Tuple[float, float]]) -> Optional[list]:
    """Bảng phân cảnh thô từ Gemini; lỗi (kể cả thiếu key) thì None để dùng cảnh dự phòng."""
    from core.script_images import ask_gemini_json

    try:
        board = parse_director(ask_gemini_json(director_request(sentences, timings, scene_count(timings))))
        if not board:
            raise RuntimeError("bảng phân cảnh rỗng")
        return board
    except Exception as exc:
        print(f"[Người que] Không dựng được bảng phân cảnh ({exc}), dùng cảnh dự phòng.")
        return None
