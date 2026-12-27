"""
core/comic.py
"Review truyện": ảnh một chương truyện -> lời kể theo từng cảnh -> video.

Ba bước, tách nhau để người dùng sửa được lời kể ở giữa:
  1. read_pages(): DeepSeek xem từng ảnh, ghi lại thoại, việc đang diễn ra và chỗ cần nhìn.
  2. write_story() viết lời kể cả chương từ các ghi chú đó, hoặc match_story() chọn ảnh cho lời có sẵn.
  3. render(): giọng đọc + ảnh thành video. Khung đứng yên, phóng rất nhẹ, đổi ảnh theo lời kể.

Lời kể là danh sách dòng {"text", "image", "scene"}: mỗi dòng một ảnh; các dòng liền nhau thuộc cùng
một câu cho tới khi gặp dấu chấm; "scene" đánh dấu dòng mở đầu một cảnh mới (nghỉ dài hơn).
"""
from __future__ import annotations

import base64
import io
import json
import re
import subprocess
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

READ_BATCH = 8          # ảnh mỗi lượt xem: nhiều hơn thì model hay gán nhầm số ảnh
READ_WIDTH = 640
READ_WORKERS = 6
STRIP_RATIO = 10        # cao hơn 10 lần bề ngang thì coi là dải dài, cắt nhỏ
PAGE_WIDTH = 1200
MAX_PAGES = 350
WRITE_BATCH = 170       # ảnh mỗi lượt viết: thường cả chương trong một lượt cho liền mạch
SENTENCES_PER_IMAGE = 0.65
SENTENCE_END = ".!?…。！？"
#: Ngôn ngữ lời kể. Ghi chú từng ảnh luôn là tiếng Việt, nên đổi ngôn ngữ không phải xem lại ảnh.
LANGUAGES = {"vi": "Tiếng Việt", "en": "Tiếng Anh", "ja": "Tiếng Nhật", "zh": "Tiếng Trung", "ko": "Tiếng Hàn"}
PROMPT_LANGUAGES = {"en": "natural American English", "ja": "Japanese", "zh": "Simplified Chinese (Mandarin)", "ko": "Korean"}
#: Một ký tự Nhật/Trung/Hàn chứa nhiều hơn một chữ cái: mọi ngưỡng độ dài câu nhân với hệ số này.
DENSITY = {"ja": 0.45, "zh": 0.4, "ko": 0.55}
CHARS_PER_SECOND = {"vi": 19, "en": 15, "ja": 7, "zh": 5, "ko": 7}   # chỉ để ước lượng độ dài video
NO_SPACES = {"ja", "zh"}
MAX_ROW_CHARS = 250     # như core/script_reader.MAX_SENTENCE_CHARS: câu dài hơn thì giọng đọc hay hụt

Progress = Callable[[int, str], None]
#: ask(nội dung tin nhắn, có ảnh hay không) -> chuỗi JSON
Ask = Callable[[list, bool], str]


# ── Gọi model ────────────────────────────────────────────────
class DeepSeek:
    """Một phiên gọi DeepSeek, cộng dồn số token để tính chi phí."""

    def __init__(self) -> None:
        from openai import OpenAI

        from config.settings import DEEPSEEK_API_KEY, DEEPSEEK_BASE_URL, DEEPSEEK_MODEL

        if not DEEPSEEK_API_KEY:
            raise RuntimeError("chưa có DEEPSEEK_API_KEY")
        self.client = OpenAI(api_key=DEEPSEEK_API_KEY, base_url=DEEPSEEK_BASE_URL, timeout=240)
        self.model = DEEPSEEK_MODEL
        self.prompt_tokens = self.completion_tokens = 0

    def __call__(self, content: list, vision: bool) -> str:
        from core.translator.llm_common import call_with_retry

        response = call_with_retry(lambda: self.client.chat.completions.create(
            model=self.model, messages=[{"role": "user", "content": content}],
            temperature=0.2 if vision else 0.8, max_tokens=16000, response_format={"type": "json_object"},
            extra_body={"thinking": {"type": "disabled"}},
        ), what="DeepSeek (review truyện)")
        if response.usage:
            self.prompt_tokens += response.usage.prompt_tokens
            self.completion_tokens += response.usage.completion_tokens
        return response.choices[0].message.content or ""


def _json(raw: str) -> dict:
    match = re.search(r"\{.*\}", raw or "", re.S)
    data = json.loads(match.group(0)) if match else {}
    return data if isinstance(data, dict) else {}


def _ask_json(ask: Ask, content: list, vision: bool, valid: Callable[[dict], bool]) -> dict:
    """Hỏi, sai định dạng thì hỏi lại tối đa hai lần."""
    for attempt in range(3):
        try:
            data = _json(ask(content, vision))
            if valid(data):
                return data
        except ValueError:
            pass
        print(f"[Review truyện] Câu trả lời sai định dạng, thử lại ({attempt + 1})")
    return {}


# ── Bước 1: xem ảnh ──────────────────────────────────────────
def _runs(image) -> List[Tuple[int, int]]:
    """Các dải có tranh theo chiều dọc: mép trái/phải có màu; cách nhau quá 40 px trắng thì là hai dải."""
    import numpy as np

    pixels = np.asarray(image.convert("RGB")).astype(int)
    edges = np.concatenate([pixels[:, 4:16], pixels[:, -16:-4]], 1)
    drawn = (edges.min(2) < 244).mean(1) > 0.45
    runs, start, last, gap = [], None, 0, 0
    for y, on in enumerate([*drawn, *[False] * 41]):
        if on:
            start = y if start is None else start
            last, gap = y, 0
        elif start is not None:
            gap += 1
            if gap > 40:
                runs.append((start, last + 1))
                start = None
    return runs


def art_box(image) -> Tuple[int, int]:
    """(đỉnh, đáy) phần tranh lớn nhất trong ảnh, bỏ khoảng trắng và bong bóng thoại nằm ngoài khung."""
    top, bottom = max(_runs(image), key=lambda r: r[1] - r[0], default=(0, image.height))
    if bottom - top < 300:
        return 0, image.height
    return top + 4, bottom - 4


def strip_cuts(image) -> List[Tuple[int, int]]:
    """Ảnh dải dài (webtoon ghép cả chương) -> các đoạn, cắt ở giữa khoảng trắng để không mất bong bóng thoại."""
    width, height = image.size
    if height <= STRIP_RATIO * width:
        return [(0, height)]
    runs, marks = _runs(image), [0]
    for (_, end), (start, _) in zip(runs, runs[1:]):
        cut = (end + start) // 2
        if cut - marks[-1] >= 1.2 * width and height - cut >= 0.6 * width:
            marks.append(cut)
    pieces: List[Tuple[int, int]] = []
    for top, bottom in zip(marks, [*marks[1:], height]):
        count = -(-(bottom - top) // int(3 * width)) if bottom - top > STRIP_RATIO * width else 1
        step = (bottom - top) / count
        pieces += [(round(top + k * step), round(top + (k + 1) * step)) for k in range(count)]
    return pieces


def prepare_pages(uploads: List[Path], folder: Path) -> List[Path]:
    """Ảnh tải lên -> folder/0001.jpg...: đọc được, đúng chiều, rộng tối đa PAGE_WIDTH, dải dài đã cắt."""
    from PIL import Image, ImageOps

    folder.mkdir(parents=True, exist_ok=True)
    out: List[Path] = []
    for path in uploads:
        try:
            with Image.open(path) as opened:
                image = ImageOps.exif_transpose(opened).convert("RGB")
        except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
            print(f"[Review truyện] Bỏ qua ảnh hỏng: {path.name}")
            continue
        if image.width < 200 or image.height < 100:
            continue
        for top, bottom in strip_cuts(image):
            if len(out) >= MAX_PAGES:
                raise RuntimeError(f"Chương này dài quá {MAX_PAGES} ảnh, hãy chia làm hai phần")
            piece = image.crop((0, top, image.width, bottom))
            if piece.width > PAGE_WIDTH:
                piece = piece.resize((PAGE_WIDTH, max(1, round(piece.height * PAGE_WIDTH / piece.width))))
            target = folder / f"{len(out) + 1:04}.jpg"
            piece.save(target, "JPEG", quality=90)
            out.append(target)
    if not out:
        raise RuntimeError("Không đọc được ảnh nào")
    return out


def _data_url(image, width: int, quality: int) -> str:
    small = image.convert("RGB")
    if small.width > width:
        small = small.resize((width, max(1, round(small.height * width / small.width))))
    buffer = io.BytesIO()
    small.save(buffer, "JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


READ_PROMPT = """Đây là {count} ảnh liên tiếp của một chương truyện tranh (đọc từ trên xuống), đánh số {first} đến {last}.
Với TỪNG ảnh, ghi lại cho người viết lời kể chưa được xem ảnh:
- "skip": true nếu là quảng cáo, trang giới thiệu nhóm dịch, trang trắng, chỉ có logo hoặc chỉ có chữ mà không có tranh.
- "scene": ai đang làm gì, nét mặt, bối cảnh. Gọi nhân vật bằng tên nếu thoại có nhắc; chưa rõ tên thì tả ngoại hình cố định (ví dụ "chàng trai áo đen buộc tóc cao").
- "dialogue": toàn bộ thoại và khung dẫn trong ảnh, dịch sang tiếng Việt, ghi rõ ai nói nếu biết. Giữ đúng con số. Không có thì để "".
- "focus": vị trí dọc của chỗ đáng nhìn nhất (thường là khuôn mặt hoặc hành động), 0 là đỉnh ảnh, 100 là đáy ảnh.
Chỉ ghi điều thấy trong ảnh, không đoán.
Trả về JSON: {{"images": [{{"n": {first}, "skip": false, "scene": "...", "dialogue": "...", "focus": 35}}, ...]}} đủ {count} ảnh."""


def read_pages(images: List[Path], ask: Ask, progress: Progress = lambda p, m: None) -> List[dict]:
    """Ghi chú cho từng ảnh (đánh số từ 1): {n, skip, scene, dialogue, focus (0-1, theo phần tranh), box, thumb}."""
    from PIL import Image

    def batch(first: int) -> List[dict]:
        group = images[first - 1:first - 1 + READ_BATCH]
        content: list = [{"type": "text", "text": READ_PROMPT.format(
            count=len(group), first=first, last=first + len(group) - 1)}]
        base = {}
        for k, path in enumerate(group):
            with Image.open(path) as opened:
                image = opened.convert("RGB")
            top, bottom = art_box(image)
            base[first + k] = {"box": [top, bottom], "height": image.height,
                               "thumb": _data_url(image.crop((0, top, image.width, bottom)), 200, 70)}
            content += [{"type": "text", "text": f"Ảnh {first + k}:"},
                        {"type": "image_url", "image_url": {"url": _data_url(image, READ_WIDTH, 80)}}]
        data = _ask_json(ask, content, True, lambda d: isinstance(d.get("images"), list) and bool(d["images"]))
        found = {int(i["n"]): i for i in data.get("images", [])
                 if isinstance(i, dict) and str(i.get("n", "")).isdigit()}
        notes = []
        for n, info in base.items():
            note = found.get(n, {})
            top, bottom = info["box"]
            try:
                y = float(note.get("focus", 35)) / 100 * info["height"]
            except (TypeError, ValueError):
                y = 0.35 * info["height"]
            notes.append({"n": n, "skip": bool(note.get("skip")), "scene": str(note.get("scene") or "").strip(),
                          "dialogue": str(note.get("dialogue") or "").strip(), "box": info["box"],
                          "focus": round(min(1.0, max(0.0, (y - top) / max(1, bottom - top))), 3),
                          "thumb": info["thumb"]})
        return notes

    firsts = range(1, len(images) + 1, READ_BATCH)
    out: List[dict] = []
    with ThreadPoolExecutor(max_workers=READ_WORKERS) as pool:
        futures = [pool.submit(batch, first) for first in firsts]
        for future in as_completed(futures):
            out += future.result()
            progress(5 + 60 * len(out) // len(images), f"AI đang xem ảnh {len(out)}/{len(images)}...")
    if not any(note["scene"] for note in out):
        raise RuntimeError("AI không đọc được ảnh nào")
    return sorted(out, key=lambda note: note["n"])


# ── Bước 2: lời kể ───────────────────────────────────────────
def usable(notes: List[dict]) -> List[dict]:
    return [note for note in notes if not note["skip"]]


def _note_lines(notes: List[dict]) -> str:
    return "\n".join(f"[{n['n']}] {n['scene']}" + (f" | Thoại: {n['dialogue']}" if n["dialogue"] else "") for n in notes)


STYLE_SAMPLE = """Thiên Ma nhấp một ngụm trà, rồi thản nhiên đáp, có người cho ta vay.
Tả Sứ nghe xong thì đứng hình, dạ, vay ạ?
Lúc này trong đầu ông ta rối như tơ vò, ai lại đi cho Ma giáo vay tiền cơ chứ, người bình thường nhìn vào là biết chắc chắn sẽ bị quỵt.
Nghĩ mãi, ông ta chỉ tìm ra được một lời giải thích, thế là liền chắp tay cái bốp.
Quả không hổ danh là giáo chủ, chắc hẳn các nhà giàu ở Trung Nguyên vì quá khiếp sợ uy danh của ngài, nên đã tự nguyện dâng tiền lên.
Nào ngờ Thiên Ma gạt đi ngay, ta có phải côn đồ đâu, ngươi nghĩ ta đi cướp của người ta chắc?
Khóe miệng Tả Sứ giật giật, nhưng đã lỡ theo nghề nịnh thì phải nịnh cho trót."""

WRITE_PROMPT = """Bạn là người viết lời cho kênh review truyện tranh nổi tiếng, kể chuyện cuốn hút như đang kể cho bạn thân nghe.
Hãy viết lời kể cho {what} dưới đây, dựa trên ghi chú từng ảnh theo thứ tự.
{context}
GIỌNG VĂN MẪU (chỉ học cách kể, không lấy nội dung):
{sample}

QUY TẮC:
- Viết khoảng {count} câu, tuyệt đối không quá {most} câu, mỗi câu 50 đến 150 ký tự. Không được dài hơn: gộp các ảnh cùng một việc, bỏ chi tiết phụ.
- Kể CHUYỆN: ai làm gì, vì sao, rồi sao nữa. Câu sau nối câu trước bằng lý do hoặc bất ngờ (thế nhưng, nào ngờ, hóa ra).
- TUYỆT ĐỐI không tả tranh: không nhắc quần áo, màu áo, kiểu tóc, râu, giọt mồ hôi, góc nhìn, ánh sáng, cận cảnh. Chỉ nhắc khi nó quan trọng với câu chuyện.
- Thoại quan trọng thì dẫn ngay trong câu như mẫu, không dùng ngoặc kép. Lược thoại phụ.
- Hài nhẹ, đời thường, đúng tình huống. Không thêm sự kiện không có trong ghi chú, giữ đúng con số.
- Mỗi nhân vật chỉ dùng MỘT tên gọi suốt chương. CẤM viết tên phiên âm chữ Latinh như Wiji Cheon, Mak Rihwa, Cheongsang, kể cả trong thoại: thay bằng danh xưng tiếng Việt (Thiên Ma, cô trợ lý, chàng đệ tử Hoa Sơn) hoặc tên Hán Việt.
- Chỉ dùng chữ tiếng Việt đọc lên được: không ngoặc, không ký hiệu, không từ tượng thanh kiểu urgh, tch; số viết bằng chữ.
- Kèm số ảnh cho từng câu: 1 ảnh cho câu ngắn, 2 ảnh cho câu trên 80 ký tự, 3 ảnh cho câu trên 130 ký tự. Phải đúng là ảnh có người và việc câu đó đang kể, theo thứ tự, không dùng lại ảnh (trừ câu mở đầu và câu kết).
{edges}

GHI CHÚ ẢNH:
{notes}

Trả về JSON: {{"names": "nhân vật nào gọi bằng tên gì", "summary": "tóm tắt chuyện tới hết phần này, 2-3 câu", "scenes": [[{{"t": "câu 1", "i": [3]}}, {{"t": "câu 2", "i": [4, 5]}}, ...], [{{"t": "câu mở cảnh hai", "i": [12]}}, ...], ...]}}. Mỗi cảnh 5 đến 10 câu."""

WRITE_PROMPT_OTHER = """You write the voice-over for a hugely popular comic recap channel. You tell the story like you are telling it to a close friend.
Write the narration for {what} below, from the notes on each picture, in order. The notes are in Vietnamese; the narration must be entirely in {language}.
{context}
RULES:
- About {count} sentences, never more than {most}, each {short} to {long} characters. Merge pictures of the same action, drop side details.
- Tell the STORY: who does what, why, and what happens next. Link each sentence to the one before with a reason or a twist.
- NEVER describe the drawing: no clothes, colours, hair, sweat drops, camera angles, lighting or close-ups unless the plot needs them.
- Weave important dialogue into the sentence, without quotation marks. Skip minor dialogue.
- Light everyday humour that fits the moment. Do not invent events. Keep numbers exact.
- Use ONE name per character throughout, in the form natural for {language} readers. The notes may use Vietnamese or Sino-Vietnamese names and titles: convert them, never leave Vietnamese words in the narration.
- Only words that can be read aloud: no brackets, symbols or sound effects; write numbers as words.
- Give the picture numbers for each sentence: 1 picture for a short one, 2 above {two} characters, 3 above {three}. They must show the people and action being told, in order, never reused (except in the opening and the ending).
{edges}

PICTURE NOTES:
{notes}

Return JSON: {{"names": "which character is called what", "summary": "the story so far, 2-3 sentences", "scenes": [[{{"t": "sentence 1", "i": [3]}}, {{"t": "sentence 2", "i": [4, 5]}}, ...], [{{"t": "first sentence of scene two", "i": [12]}}, ...], ...]}}. 5 to 10 sentences per scene. Every "t" is in {language}."""


def _clean(text: str) -> str:
    text = re.sub(r"[\"“”«»「」『』（）*_#\[\]()|~]", "", str(text or ""))
    return " ".join(text.split())


def write_story(notes: List[dict], ask: Ask, title: str = "", hint: str = "",
                progress: Progress = lambda p, m: None, language: str = "vi") -> List[dict]:
    """Lời kể cả chương, mỗi dòng một ảnh. ``hint`` là ghi chú của người dùng (tên nhân vật, chương trước)."""
    from core.script_reader import _split_long

    pages = usable(notes)
    parts = max(1, -(-len(pages) // WRITE_BATCH))
    size = -(-len(pages) // parts)
    story: List[Tuple[str, bool]] = []
    chosen: Dict[int, List[int]] = {}
    allowed = {n["n"] for n in pages}
    names = summary = ""
    for part in range(parts):
        group = pages[part * size:(part + 1) * size]
        progress(66 + 18 * part // parts, "AI đang viết lời kể..." if parts == 1
                 else f"AI đang viết lời kể, phần {part + 1}/{parts}...")
        context = f"Tên truyện: {title}\n" if title else ""
        if hint:
            context += f"Ghi chú của người làm video (ưu tiên làm theo, nhất là tên nhân vật): {hint}\n"
        if story:
            context += (f"Tên gọi đã dùng, giữ nguyên: {names}\nChuyện đã kể: {summary}\n"
                        f"Mấy câu vừa kể, hãy kể nối tiếp, đừng lặp lại: {' '.join(s for s, _ in story[-6:])}\n")
        edges = []
        if part == 0:
            edges.append("- Cảnh đầu tiên chỉ gồm 2 câu gợi tò mò về tình huống hay nhất của chương, rồi mới kể từ đầu. "
                         "Hai câu này dùng hai ảnh khác nhau, ấn tượng nhất chương, có nhân vật.")
        edges.append("- Cảnh cuối cùng chỉ gồm một câu hỏi gợi mở cho chương sau và một câu hẹn gặp lại."
                     if part == parts - 1 else "- Đây chưa phải đoạn cuối: đừng kết luận, đừng chào.")
        size_rule = {"count": max(4, round(len(group) * SENTENCES_PER_IMAGE)), "most": max(6, round(len(group) * 0.75))}
        if language == "vi":
            prompt = WRITE_PROMPT.format(
                what="cả chương" if parts == 1 else f"phần {part + 1}/{parts} của chương", context=context,
                sample=STYLE_SAMPLE, edges="\n".join(edges), notes=_note_lines(group), **size_rule)
        else:
            edges = ["- The first scene is exactly 2 sentences teasing the best moment of the chapter, with two different, "
                     "striking pictures that show characters. Then tell the story from the start."] if part == 0 else []
            edges.append("- The last scene is exactly one question teasing the next chapter and one short goodbye."
                         if part == parts - 1 else "- This is not the end yet: no conclusion, no goodbye.")
            scale = DENSITY.get(language, 1)
            prompt = WRITE_PROMPT_OTHER.format(
                what="the whole chapter" if parts == 1 else f"part {part + 1} of {parts} of the chapter", context=context,
                language=PROMPT_LANGUAGES[language], short=round(50 * scale), long=round(150 * scale),
                two=round(80 * scale), three=round(130 * scale), edges="\n".join(edges), notes=_note_lines(group), **size_rule)
        data = _ask_json(ask, [{"type": "text", "text": prompt}], False,
                         lambda d: isinstance(d.get("scenes"), list) and bool(d["scenes"]))
        before = len(story)
        for scene in data.get("scenes", []):
            opening = True
            for item in scene if isinstance(scene, list) else [scene]:
                item = item if isinstance(item, dict) else {"t": item}
                sentence = _clean(item.get("t"))
                if not sentence:
                    continue
                if sentence[-1] not in SENTENCE_END:
                    sentence = sentence.rstrip(",;:、，；：") + ("。" if language in NO_SPACES else ".")
                pictures = _numbers(item.get("i"), allowed)
                for piece in _split_long(sentence):
                    story.append((piece, opening))
                    chosen[len(story)] = pictures
                    opening = False
        if len(story) == before:
            raise RuntimeError("AI không viết được lời kể")
        names, summary = str(data.get("names") or names)[:1500], str(data.get("summary") or summary)[:1500]
    _borrow_images(story, chosen, pages, DENSITY.get(language, 1))
    return to_rows(story, chosen, pages, language)


def _borrow_images(story: List[Tuple[str, bool]], chosen: Dict[int, List[int]], pages: List[dict], scale: float = 1) -> None:
    """Câu dài mà AI chỉ gắn một ảnh: thêm ảnh ngay sau đó nếu chưa câu nào dùng, để hình không đứng lâu."""
    numbers = [n["n"] for n in pages]
    after = dict(zip(numbers, numbers[1:]))
    used = {n for pictures in chosen.values() for n in pictures}
    for k in range(3, len(story) + 1):   # hai câu mở đầu mượn ảnh ở chỗ khác trong chương
        pictures = chosen.get(k) or []
        extra = after.get(pictures[0]) if len(pictures) == 1 else None
        if extra and extra not in used and len(story[k - 1][0]) > 80 * scale:
            chosen[k] = [pictures[0], extra]
            used.add(extra)


def _numbers(raw, allowed: set) -> List[int]:
    return [int(n) for n in (raw if isinstance(raw, list) else [raw]) if str(n).isdigit() and int(n) in allowed]


def _pieces(sentence: str, count: int, scale: float = 1) -> List[str]:
    """Cắt câu thành tối đa ``count`` đoạn gần đều nhau ở dấu phẩy; không có chỗ cắt thì ít đoạn hơn."""
    cuts, taken = [m.end() for m in re.finditer(r"[,;:]\s|[、，；：]", sentence)], [0]
    for k in range(1, count):
        room = [c for c in cuts if min(c - taken[-1], len(sentence) - c) >= 22 * scale]
        if not room:
            break
        taken.append(min(room, key=lambda c: abs(c - len(sentence) * k / count)))
    return [sentence[a:b].strip() for a, b in zip(taken, [*taken[1:], len(sentence)])]


def to_rows(story: List[Tuple[str, bool]], chosen: Dict[int, List[int]], pages: List[dict], language: str = "vi") -> List[dict]:
    """Câu + ảnh đã chọn (đánh số câu từ 1) -> các dòng một ảnh. Câu thiếu ảnh thì giữ ảnh của câu trước."""
    rows: List[dict] = []
    for k, (sentence, scene) in enumerate(story):
        pictures = chosen.get(k + 1) or [rows[-1]["image"] if rows else pages[0]["n"]]
        rows += [{"text": part, "image": pictures[min(j, len(pictures) - 1)], "scene": scene and j == 0}
                 for j, part in enumerate(_pieces(sentence, len(pictures), DENSITY.get(language, 1)))]
    return rows


MATCH_PROMPT = """Dưới đây là lời kể có sẵn của một video review truyện tranh, đánh số từng câu, và ghi chú từng ảnh của chương.
Hãy chọn ảnh cho từng câu: 1 ảnh cho câu ngắn, 2 ảnh cho câu trên {two} ký tự, 3 ảnh cho câu trên {three} ký tự.
Ảnh phải khớp đúng người và việc câu đó đang kể, đi theo thứ tự của chương, không dùng lại ảnh đã dùng (trừ câu mở đầu và câu kết). Dùng càng nhiều ảnh của chương càng tốt.

LỜI KỂ (câu {first} đến {last}):
{story}

GHI CHÚ ẢNH:
{notes}

Trả về JSON: {{"lines": [{{"s": {first}, "images": [3, 4]}}, ...]}} đủ mọi câu."""


def split_story(text: str, language: str = "vi") -> List[Tuple[str, bool]]:
    """Lời kể người dùng dán vào -> [(câu, mở đầu đoạn mới)]."""
    from core.script_reader import split_script

    if language in NO_SPACES:   # chữ Nhật, Trung viết liền: thêm khoảng trắng để tách được câu
        text = re.sub(r"([。！？…]+[」』）”]*)(?=\S)", r"\1 ", text)
    out, previous = [], None
    for paragraph, sentence in split_script(text):
        sentence = _clean(sentence.replace("|", " "))
        if sentence:
            out.append((sentence, paragraph != previous))
            previous = paragraph
    return out


def match_story(sentences: List[Tuple[str, bool]], notes: List[dict], ask: Ask, progress: Progress = lambda p, m: None,
                language: str = "vi") -> List[dict]:
    """Chọn ảnh cho từng câu, giữ nguyên lời. Câu nào AI bỏ sót thì lấy ảnh theo tỉ lệ vị trí."""
    pages = usable(notes)
    allowed = {n["n"] for n in pages}
    chosen: Dict[int, List[int]] = {}
    step, scale = 60, DENSITY.get(language, 1)
    for first in range(0, len(sentences), step):
        progress(85 + 12 * first // len(sentences), "AI đang ghép ảnh vào lời kể...")
        group = sentences[first:first + step]
        # Chỉ gửi ghi chú quanh đoạn này, chừa rộng hai bên.
        low = max(0, int(len(pages) * (first / len(sentences) - 0.2)))
        high = int(len(pages) * ((first + len(group)) / len(sentences) + 0.2)) + 1
        prompt = MATCH_PROMPT.format(first=first + 1, last=first + len(group), notes=_note_lines(pages[low:high]),
                                     two=round(80 * scale), three=round(130 * scale),
                                     story="\n".join(f"{first + k + 1}. {s}" for k, (s, _) in enumerate(group)))
        data = _ask_json(ask, [{"type": "text", "text": prompt}], False, lambda d: isinstance(d.get("lines"), list))
        for line in data.get("lines", []):
            if isinstance(line, dict) and str(line.get("s", "")).isdigit():
                chosen[int(line["s"])] = _numbers(line.get("images"), allowed)
    for k in range(len(sentences)):
        if not chosen.get(k + 1):
            chosen[k + 1] = [pages[k * len(pages) // len(sentences)]["n"]]
    return to_rows(sentences, chosen, pages, language)


# ── Chuẩn bị dựng ────────────────────────────────────────────
def sentences_of(rows: List[dict], language: str = "vi") -> List[dict]:
    """Gộp dòng thành câu đọc: [{text, scene (số thứ tự cảnh), shots: [[ảnh, phần câu đã qua (0-1)], ...]}]."""
    out: List[dict] = []
    scene, open_sentence, glue = 0, False, "" if language in NO_SPACES else " "
    for row in rows:
        text = " ".join(str(row["text"]).split())
        if not text:
            continue
        if row.get("scene") and out:
            scene, open_sentence = scene + 1, False
        if open_sentence and len(out[-1]["text"]) + len(text) < MAX_ROW_CHARS:
            out[-1]["marks"].append((row["image"], len(out[-1]["text"]) + len(glue)))
            out[-1]["text"] += glue + text
        else:
            out.append({"text": text, "scene": scene, "marks": [(row["image"], 0)]})
        open_sentence = text[-1] not in SENTENCE_END
    return [{"text": s["text"], "scene": s["scene"],
             "shots": [[image, round(at / len(s["text"]), 4)] for image, at in s["marks"]]} for s in out]


# ── Bước 3: dựng hình ────────────────────────────────────────
W, H, FPS = 1920, 1080, 25
FRAME_W = 940                 # bề ngang cột tranh; hai bên là chính ảnh đó làm mờ
BACK_BLUR, BACK_LIGHT = 4, 0.68   # nền: đủ mờ để không tranh chỗ với tranh chính, đủ sáng để vẫn nhận ra truyện
ZOOM, FADE, MIN_SHOT = 0.035, 9, 1.5
SUB_H, SUB_WIDTH, SUB_CHARS = 170, 1250, 72
FONT_FILE = Path(__file__).parent / "fonts" / "BeVietnamPro-Bold.ttf"


# Be Vietnam Pro không có chữ Nhật, Trung, Hàn: dùng Noto CJK (cài trong image Modal), trên Windows thì font của máy.
_NOTO = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
CJK_FONTS = {"ja": [(_NOTO, 0), ("C:/Windows/Fonts/YuGothB.ttc", 0)], "ko": [(_NOTO, 1), ("C:/Windows/Fonts/malgunbd.ttf", 0)],
             "zh": [(_NOTO, 2), ("C:/Windows/Fonts/msyhbd.ttc", 0)]}


@lru_cache(maxsize=len(LANGUAGES))
def _font(language: str = "vi"):
    from PIL import ImageFont

    for path, index in CJK_FONTS.get(language, [(str(FONT_FILE), 0)]):
        if Path(path).is_file():
            return ImageFont.truetype(path, 46, index=index)
    raise RuntimeError(f"Máy chủ thiếu font phụ đề {LANGUAGES[language]}")


def _words(text: str, language: str) -> Tuple[List[str], str]:
    """(các phần không được cắt đôi khi xuống dòng, chuỗi nối chúng lại)."""
    if language in NO_SPACES:   # dấu câu đi liền chữ trước nó, không đứng đầu dòng
        return re.findall(r"(?:[A-Za-z0-9]+|\S)[、。！？，；：…]*", text), ""
    return text.split(), " "


def subtitle_chunks(text: str, language: str = "vi") -> List[str]:
    out: List[str] = []
    most, glue = SUB_CHARS if language not in DENSITY else 40, _words("", language)[1]
    for piece in re.findall(r"[^,.?!…;:、。！？，；：]+[,.?!…;:、。！？，；：]*", text):
        piece = piece.strip()
        if not piece:
            continue
        if out and len(out[-1]) + len(piece) < most:
            out[-1] += glue + piece
        else:
            out.append(piece)
    # Vế quá dài không có dấu phẩy: cắt theo từ để vừa hai dòng.
    fitted: List[str] = []
    for chunk in out:
        words, line = _words(chunk, language)[0], ""
        for word in words:
            if line and _font(language).getlength(line + glue + word) > SUB_WIDTH * 1.8:
                fitted.append(line)
                line = word
            else:
                line = line + glue + word if line else word
        fitted.append(line)
    return fitted


def subtitle_lines(text: str, language: str = "vi") -> List[str]:
    if _font(language).getlength(text) <= SUB_WIDTH:
        return [text]
    words, glue = _words(text, language)
    if len(words) < 2:
        return [text]

    def score(k: int) -> float:
        left, right = _font(language).getlength(glue.join(words[:k])), _font(language).getlength(glue.join(words[k:]))
        return max(left, right) - (60 if words[k - 1][-1] in ",、，" else 0)

    k = min(range(1, len(words)), key=score)
    return [glue.join(words[:k]), glue.join(words[k:])]


def _subtitle_image(text: str, language: str = "vi"):
    from PIL import Image, ImageDraw

    image = Image.new("RGBA", (W, SUB_H))
    draw, lines = ImageDraw.Draw(image), subtitle_lines(text, language)
    for i, line in enumerate(lines):
        draw.text((W / 2, SUB_H - 35 - 62 * (len(lines) - 1 - i)), line, font=_font(language), fill="white",
                  stroke_width=5, stroke_fill="black", anchor="mm")
    return image


def timeline(sentences: List[dict], timings: List[Tuple[float, float]], total: float, language: str = "vi"):
    """([(ảnh, khung hình đầu, khung hình cuối)], [(đầu, cuối, chữ)]). Ảnh nào cũng hiện ít nhất MIN_SHOT giây."""
    shots: List[list] = []
    subtitles = []
    for sentence, (start, end) in zip(sentences, timings):
        for image, at in sentence["shots"]:
            if not shots or shots[-1][0] != image:
                shots.append([image, start + (end - start) * at])
        chunks = subtitle_chunks(sentence["text"], language)
        length, done = sum(map(len, chunks)) or 1, 0
        for chunk in chunks:
            subtitles.append((start + (end - start) * done / length,
                              start + (end - start) * (done + len(chunk)) / length, chunk))
            done += len(chunk)
    for k in range(len(shots) - 1, 0, -1):
        shots[k][1] = min(shots[k][1], (shots[k + 1][1] if k + 1 < len(shots) else total) - MIN_SHOT)
    shots = [shot for k, shot in enumerate(shots) if k == 0 or shot[1] >= MIN_SHOT * 0.5]
    shots[0][1] = 0.0
    edges = [round(at * FPS) for _, at in shots] + [round(total * FPS)]
    return [(shot[0], a, b) for shot, a, b in zip(shots, edges, edges[1:]) if b > a], subtitles


@lru_cache(maxsize=2)
def _picture(path: str, top: int, bottom: int, focus: float):
    """(nền mờ 1920x1080 lấy quanh chỗ đang kể, tranh đã phóng vừa cột)."""
    from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageOps

    with Image.open(path) as opened:
        image = opened.convert("RGB")
    image = image.crop((0, top, image.width, bottom))
    # Bỏ lề hai bên trang, kẻo nền có dải trắng ở mép khung hình.
    side = round(image.width * 0.07)
    art = image.crop((side, 0, image.width - side, image.height))
    # fit() căn theo phần thừa, nên đổi từ vị trí trên ảnh sang tỉ lệ của phần thừa.
    band = art.width * H / W
    spare = image.height - band
    center = min(max((focus * image.height - band / 2) / spare, 0.0), 1.0) if spare > 0 else 0.5
    back = ImageOps.fit(art, (W // 4, H // 4), centering=(0.5, center)).filter(ImageFilter.GaussianBlur(BACK_BLUR))
    back = ImageEnhance.Brightness(back.resize((W, H), Image.BICUBIC)).enhance(BACK_LIGHT)
    x0 = (W - FRAME_W) // 2
    ImageDraw.Draw(back).rectangle((x0 - 4, -5, x0 + FRAME_W + 3, H + 5), outline=(12, 12, 12), width=4)
    scale = max(FRAME_W / image.width, H * 1.06 / image.height)
    return back, image.resize((round(image.width * scale), round(image.height * scale)), Image.LANCZOS)


def frame(picture: dict, moment: float):
    """Một khung hình 1920x1080; ``moment`` 0-1 là tiến độ của lượt ảnh (phóng nhẹ)."""
    from PIL import Image

    back, image = _picture(picture["path"], *picture["box"], picture["focus"])
    zoom = 1 + ZOOM * moment
    width, height = FRAME_W / zoom, H / zoom
    top = min(max(picture["focus"] * image.height - H * 0.42, 0), image.height - H)
    x, y = (image.width - width) / 2, top + (H - height) * 0.42
    out = back.copy()
    out.paste(image.resize((FRAME_W, H), Image.BILINEAR, box=(x, y, x + width, y + height)), ((W - FRAME_W) // 2, 0))
    return out


def _clip(task: dict) -> str:
    from PIL import Image

    first, last = task["first"], task["last"]
    before = frame(task["before"], 1.0) if task["before"] else None
    drawn: Dict[int, object] = {}
    process = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
         "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-threads", "2", "-pix_fmt", "yuv420p", task["output"]],
        stdin=subprocess.PIPE)
    try:
        for f in range(last - first):
            image = frame(task["picture"], f / (last - first))
            if before is not None and f < FADE:
                image = Image.blend(before, image, (f + 1) / (FADE + 1))
            now = (first + f) / FPS
            for k, (start, end, text) in enumerate(task["subtitles"]):
                if start <= now < end:
                    if k not in drawn:
                        drawn[k] = _subtitle_image(text, task["language"])
                    image.paste(drawn[k], (0, H - SUB_H - 30), drawn[k])
            process.stdin.write(image.tobytes())
    finally:
        process.stdin.close()
        code = process.wait()
    if code:
        raise RuntimeError("Không dựng được hình cho một cảnh.")
    return task["output"]


def render(sentences: List[dict], timings: List[Tuple[float, float]], pictures: Dict[int, dict], audio: Path,
           output: Path, work_dir: Path, progress: Progress = lambda p, m: None, workers: Optional[int] = None,
           language: str = "vi") -> None:
    """``pictures``: số ảnh -> {path, box, focus}."""
    import os

    from utils.proc import run_command

    work_dir.mkdir(parents=True, exist_ok=True)
    total = timings[-1][1] + 0.6
    shots, subtitles = timeline(sentences, timings, total, language)
    tasks = []
    for k, (image, first, last) in enumerate(shots):
        tasks.append({"picture": pictures[image], "before": pictures[shots[k - 1][0]] if k else None,
                      "first": first, "last": last, "language": language, "output": str(work_dir / f"{k:04}.mkv"),
                      "subtitles": [s for s in subtitles if s[1] > first / FPS and s[0] < last / FPS]})
    # "spawn": tiến trình web/worker đang giữ kết nối database, không được fork.
    with ProcessPoolExecutor(workers or min(8, max(2, (os.cpu_count() or 2) // 2)), mp_context=get_context("spawn")) as pool:
        futures = [pool.submit(_clip, task) for task in tasks]
        for done, future in enumerate(as_completed(futures), 1):
            future.result()
            if done % 5 == 0 or done == len(tasks):
                progress(75 + 21 * done // len(tasks), f"Đang dựng hình {done}/{len(tasks)}...")
    listing = work_dir / "clips.txt"
    listing.write_text("".join(f"file '{Path(t['output']).resolve().as_posix()}'\n" for t in tasks), encoding="utf-8")
    run_command(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(listing), "-i", str(audio),
                 "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-af", "loudnorm=I=-15:TP=-1.5:LRA=11,apad", "-ar", "48000",
                 "-c:a", "aac", "-b:a", "192k",
                 "-t", f"{total:.3f}", "-movflags", "+faststart", str(output)],
                timeout=1800, error_message="Không ghép được hình và giọng đọc.")
