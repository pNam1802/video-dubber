"""Kiểu hình "Người que": chuẩn hoá bảng phân cảnh, khung hình, video."""
from __future__ import annotations

import json
import subprocess

import pytest

pytest.importorskip("cairo")

from core import stickman  # noqa: E402
from core.stickman import draw, figure, props, scenes  # noqa: E402


def _timings(count: int, sentence_sec: float = 2.6, pause: float = 0.4):
    out, t = [], 0.3
    for _ in range(count):
        out.append((t, t + sentence_sec))
        t += sentence_sec + pause
    return out


ALL_LAYOUTS = [
    {"start": 0, "layout": "solo", "headline": "Vết cà phê", "note": "Ai cũng thấy?",
     "figure": {"pose": "sip", "face": "worried", "prop": "mug", "spotlight": True}},
    {"start": 2, "layout": "thought", "headline": "Nghĩ gì?", "bubble": "50%", "figure": {"pose": "think"}},
    {"start": 4, "layout": "duo", "figures": [{"pose": "walk"}, {"pose": "talk", "hair": "long"}],
     "says": ["Chào!", "Ừ"]},
    {"start": 6, "layout": "crowd", "figures": [{"pose": "sit"}, {"pose": "hold", "prop": "phone"}, {}]},
    {"start": 8, "layout": "compare", "bars": [{"label": "Đoán", "value": 50}, {"label": "Thật", "value": 25}]},
    {"start": 10, "layout": "title", "headline": "Hiệu ứng ánh đèn sân khấu", "note": "(spotlight effect)"},
    {"start": 12, "layout": "list", "headline": "Ba điều", "items": ["Một", "Hai", "Ba"]},
    {"start": 14, "layout": "versus", "left": "Bạn nghĩ", "right": "Thực tế", "sign": "≠",
     "react": {"at": 15, "face": "grin", "pose": "cheer"}},
]


# ── Chuẩn hoá ──────────────────────────────────────────────
def test_normalize_scene_replaces_unknown_names_and_trims_text():
    scene = scenes.normalize_scene({"start": 1, "layout": "hologram", "headline": "x" * 200,
                                    "figure": {"pose": "moonwalk", "face": "smug", "prop": "jetpack"}}, 5)
    assert scene["layout"] == "solo"
    assert len(scene["headline"]) == scenes.MAX_TEXT
    assert scene["figure"]["pose"] == "talk" and scene["figure"]["face"] == "happy"
    assert scene["figure"]["prop"] is None


def test_normalize_scene_rejects_bad_start_and_falls_back_when_content_missing():
    assert scenes.normalize_scene({"start": 9}, 5) is None
    assert scenes.normalize_scene({"start": "abc"}, 5) is None
    assert scenes.normalize_scene("junk", 5) is None
    # thiếu nội dung bắt buộc -> solo
    assert scenes.normalize_scene({"start": 0, "layout": "compare", "bars": [{"value": 10}]}, 5)["layout"] == "solo"
    assert scenes.normalize_scene({"start": 0, "layout": "duo", "figures": [{}]}, 5)["layout"] == "solo"
    assert scenes.normalize_scene({"start": 0, "layout": "versus", "left": "A"}, 5)["layout"] == "solo"
    bars = scenes.normalize_scene({"start": 0, "layout": "compare",
                                   "bars": [{"label": "A", "value": 150}, {"label": "B", "value": "x"},
                                            {"label": "C", "value": 20}]}, 5)["bars"]
    assert [b["value"] for b in bars] == [100.0, 20.0]


def test_react_must_come_after_scene_start():
    assert scenes.normalize_scene({"start": 2, "react": {"at": 2, "face": "grin"}}, 5)["react"] is None
    react = scenes.normalize_scene({"start": 2, "react": {"at": 3, "face": "grin", "pose": "nope"}}, 5)["react"]
    assert react == {"at": 3, "pose": "", "face": "grin"}


def test_normalize_board_sorts_merges_short_scenes_and_starts_at_zero():
    timings = _timings(10, sentence_sec=1.0, pause=0.2)  # 1,2 giây một câu
    board = scenes.normalize_board([{"start": 4}, {"start": 2}, {"start": 3, "layout": "list", "items": ["a"]},
                                    {"start": 2, "layout": "list"}, {"start": 99}], timings)
    # cảnh đầu (câu 2) kéo về câu 0; câu 3 cách 3,6 giây -> giữ; câu 4 chỉ cách 1,2 giây -> gộp
    assert [s["start"] for s in board] == [0, 3]
    assert board[1]["layout"] == "list"
    assert scenes.normalize_board([], timings) == []


def test_fallback_board_covers_script():
    timings = _timings(30)
    board = scenes.fallback_board(timings)
    assert board[0]["start"] == 0 and len(board) >= 10
    assert all(s["layout"] == "solo" and not s["headline"] for s in board)


def test_phrases_follow_sentence_timings():
    sentences = ["Một câu ngắn.", "Câu này dài hơn nhiều, có dấu phẩy, và còn kéo dài thêm vài chữ nữa cho đủ dài."]
    timings = [(0.0, 1.0), (1.5, 6.0)]
    out = scenes.phrases(sentences, timings)
    assert out[0] == (0.0, 1.0, "Một câu ngắn.")
    second = [p for p in out if p[0] >= 1.5]
    assert second[0][0] == 1.5 and abs(second[-1][1] - 6.0) < 1e-9
    assert all(len(p[2]) <= 46 for p in out)


def test_mirror_swaps_sides():
    pose = figure.pose_at("point", 0.0, 1)
    flipped = figure.pose_at("point", 0.0, -1)
    assert flipped["lua"] == -pose["rua"] and flipped["f"] == -pose["f"]
    assert figure.mirror(flipped)["rua"] == pose["rua"]


def test_every_prop_and_face_has_a_drawing():
    assert set(props.PROPS.values()) <= {"hand", "hands", "above", "chest", "beside"}
    assert set(figure.FACES) >= {"happy", "sad", "worried", "shocked", "grin", "neutral"}
    assert figure.render_check().startswith(b"\x89PNG")


def test_fonts_are_bundled_with_vietnamese_glyphs():
    from PIL import ImageFont

    font = ImageFont.truetype(draw.FONT_HAND, 40)
    # Ệ và Ứ là hai chữ Caveat thiếu — font viết tay phải có.
    assert font.getmask("Ệ").getbbox() and font.getmask("Ứ").getbbox()


# ── Khung hình + video ─────────────────────────────────────
def test_every_layout_draws_ink(tmp_path):
    timings = _timings(16)
    sentences = [f"Câu số {i}." for i in range(16)]
    board = scenes.normalize_board(ALL_LAYOUTS, timings)
    assert [s["layout"] for s in board] == [s["layout"] for s in ALL_LAYOUTS]
    timeline = scenes.Timeline(board, sentences, timings, timings[-1][1] + 1)
    for k in range(len(board)):
        for t in (timeline.starts[k] + 0.05, timeline.starts[k] + 2.0, timeline.ends[k] - 0.05):
            data = timeline.frame(t).get_data()
            # có nét mực (pixel tối) ngoài nền giấy
            assert min(bytes(data)[0::4][::97]) < 120, (board[k]["layout"], t)


def test_render_makes_video_with_audio(tmp_path):
    timings = _timings(3, sentence_sec=0.8, pause=0.2)
    audio = tmp_path / "voice.wav"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "sine=frequency=300:duration=3.2", str(audio)],
                   check=True)
    out = tmp_path / "out.mp4"
    stages = []
    result = stickman.render(["Một.", "Hai.", "Ba."], timings, audio, out, tmp_path / "work",
                             lambda p, m: stages.append(p), board=None)
    assert out.exists() and out.stat().st_size > 1000
    assert "stickman" in result and "images" not in result
    probe = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type", "-of", "csv=p=0", str(out)],
                           capture_output=True, text=True, check=True).stdout.split()
    assert sorted(probe) == ["audio", "video"]
    duration = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
                                     str(out)], capture_output=True, text=True, check=True).stdout)
    # giọng 3,2 giây nhưng hình giữ thêm khung cuối
    assert abs(duration - (timings[-1][1] + stickman.TAIL_SEC)) < 0.15


# ── Đạo diễn (Gemini) ──────────────────────────────────────
def test_director_request_lists_vocabulary_and_numbered_script():
    from core.stickman import director

    timings = _timings(3)
    req = director.director_request(["Một.", "Hai.", "Ba."], timings, 2)
    for word in ("thought", "versus", "head_scratch", "rain_cloud", "spotlight", "[1]", "[3]", "About 2 scenes"):
        assert word in req
    assert "Never invent statistics" in req


def test_parse_director_counts_sentences_from_zero():
    from core.stickman import director

    raw = json.dumps({"scenes": [{"start": 1, "layout": "solo"}, {"start": "3", "react": {"at": 4, "face": "grin"}},
                                 "junk", {"start": "x"}]})
    board = director.parse_director(raw)
    assert [s["start"] for s in board] == [0, 2, None]
    assert board[1]["react"]["at"] == 3


def test_direct_returns_none_when_gemini_fails(monkeypatch):
    from core import script_images
    from core.stickman import director

    def boom(req):
        raise RuntimeError("chưa có GEMINI_API_KEY")

    monkeypatch.setattr(script_images, "ask_gemini_json", boom)
    assert director.direct(["Một."], [(0.0, 1.0)]) is None
    monkeypatch.setattr(script_images, "ask_gemini_json", lambda req: '{"scenes": []}')
    assert director.direct(["Một."], [(0.0, 1.0)]) is None


def test_render_uses_director_board(monkeypatch, tmp_path):
    from core import script_images

    seen = {}

    def fake_make_video(timeline, audio, output, progress):
        seen["layouts"] = [s["layout"] for s in timeline.board]
        output.write_bytes(b"mp4")

    monkeypatch.setattr(script_images, "ask_gemini_json", lambda req: json.dumps({"scenes": [
        {"start": 1, "layout": "title", "headline": "Hiệu ứng"},
        {"start": 3, "layout": "thought", "bubble": "Ai nhìn?"}]}))
    monkeypatch.setattr(scenes, "make_video", fake_make_video)
    result = stickman.render(["Một.", "Hai.", "Ba.", "Bốn."], _timings(4), tmp_path / "a.wav", tmp_path / "o.mp4",
                             tmp_path / "w")
    assert seen["layouts"] == ["title", "thought"]
    assert set(result) == {"storyboard", "stickman"}


def test_stickman_is_an_image_mode():
    from core import script_images

    assert "stickman" in script_images.MODES
