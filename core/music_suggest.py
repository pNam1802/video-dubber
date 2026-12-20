"""
core/music_suggest.py
Gợi ý nhạc nền hợp kịch bản cho "Đọc kịch bản". Web chỉ GỢI Ý và cho nghe thử;
người dùng tự tải bài mình chọn rồi tải lên lại kèm cam kết có quyền dùng
(app/api.py::create_script_job), nên họ tự chịu trách nhiệm về bản quyền.

  1. LLM xếp kịch bản vào 1-2 tâm trạng trong bộ MOODS cố định (Gemini, lỗi thì
     DeepSeek; cả hai lỗi thì DEFAULT_MOODS). Gọi thẳng REST bằng requests vì ảnh
     container web (requirements-web.txt) không có SDK Gemini/OpenAI.
  2. Mỗi tâm trạng là một truy vấn cố định trên Openverse (kho tổng hợp nhạc
     Creative Commons: Jamendo, Freesound, ccMixter...). Truy cập ẩn danh chỉ
     được 10 lượt tìm/ngày (đo 21/12/2026), nên kết quả mỗi tâm trạng được cache
     CACHE_TTL_SEC trên volume và bộ tâm trạng giữ nhỏ: cả tuần chỉ tốn ~12 lượt.
     Có OPENVERSE_CLIENT_ID/SECRET thì dùng token, hạn mức cao hơn nhiều.
  3. Chỉ lấy giấy phép CC BY và CC0: ND cấm chỉnh sửa (ghép vào video là chỉnh
     sửa), NC cấm kênh kiếm tiền, SA có thể buộc cả video theo BY-SA. Bỏ bài có lời
     — nhạc nền nằm dưới giọng đọc thì lời hát đè lên lời đọc.
"""
from __future__ import annotations

import json
import os
import re
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional

API = "https://api.openverse.org/v1"
#: khoá -> (nhãn tiếng Việt, mô tả cho LLM, truy vấn Openverse)
MOODS: Dict[str, tuple] = {
    "calm": ("Nhẹ nhàng", "calm, gentle, relaxing", "calm"),
    "inspiring": ("Truyền cảm hứng", "motivational, uplifting, self-improvement", "inspiring"),
    "happy": ("Vui tươi", "cheerful, bright, positive", "happy"),
    "sad": ("Sâu lắng", "sad, emotional, nostalgic, heartbreak", "sad"),
    "epic": ("Hoành tráng", "epic, heroic, big achievements, history", "epic"),
    "mysterious": ("Bí ẩn", "mystery, unknown, space, secrets", "mysterious"),
    "suspense": ("Hồi hộp", "thriller, crime, danger, tension", "suspense"),
    "romantic": ("Lãng mạn", "love story, romance", "romantic"),
    "tech": ("Công nghệ", "technology, business, science explainer", "technology"),
    "lofi": ("Lofi, chill", "study, reading, cozy, slow life", "lofi"),
    "playful": ("Tinh nghịch", "funny, comedy, kids, quirky", "funny"),
    "documentary": ("Kể chuyện", "documentary, narration, facts", "documentary"),
}
DEFAULT_MOODS = ("calm", "inspiring")
LICENSES = "by,cc0"
LICENSE_LABELS = {"by": "CC BY", "cc0": "CC0"}
# Tag Jamendo/Freesound cho bài có lời.
VOCAL_TAGS = frozenset({"vocal", "vocals", "singing", "singer", "song", "voice", "rap", "lyrics", "choir"})
MIN_TRACK_SEC = 60
PER_MOOD = 8
# Truy cập ẩn danh bị trả 401 nếu page_size > 20.
PAGE_SIZE = 20
SUGGEST_COUNT = 6
CACHE_TTL_SEC = 7 * 24 * 3600
SCRIPT_EXCERPT_CHARS = 4000

_token_lock = threading.Lock()
_token: dict = {}


class MusicSuggestError(RuntimeError):
    pass


# ── Tâm trạng ────────────────────────────────────────────────
def mood_request(text: str) -> str:
    moods = "\n".join(f'- "{key}": {desc}' for key, (_, desc, _) in MOODS.items())
    return (
        "You pick background music for a narrated video. Read the script below and choose the 1 or 2 moods "
        "that fit it best, most fitting first. Only use these keys:\n"
        f"{moods}\n\n"
        'Answer JSON only: {"moods": ["key", "key"]}\n\n'
        f"SCRIPT:\n{text[:SCRIPT_EXCERPT_CHARS]}"
    )


def parse_moods(raw: str) -> List[str]:
    try:
        data = json.loads(raw)
    except ValueError:
        match = re.search(r"\{.*\}", raw or "", re.S)
        data = json.loads(match.group(0)) if match else {}
    picked = data.get("moods") if isinstance(data, dict) else None
    out = []
    for key in picked if isinstance(picked, list) else []:
        if isinstance(key, str) and key.strip().lower() in MOODS and key.strip().lower() not in out:
            out.append(key.strip().lower())
    return out[:2]


def _ask_gemini(request: str, http) -> str:
    from config.settings import GEMINI_API_KEY, GEMINI_MODEL

    if not GEMINI_API_KEY:
        raise RuntimeError("chưa có GEMINI_API_KEY")
    response = http.post(
        f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent",
        headers={"x-goog-api-key": GEMINI_API_KEY}, timeout=60,
        json={"contents": [{"parts": [{"text": request}]}],
              "generationConfig": {"temperature": 0.3, "responseMimeType": "application/json"}},
    )
    response.raise_for_status()
    parts = response.json()["candidates"][0]["content"]["parts"]
    return "".join(part.get("text", "") for part in parts)


def _ask_deepseek(request: str, http) -> str:
    from config.settings import DEEPSEEK_API_KEY, DEEPSEEK_BASE_URL, DEEPSEEK_MODEL

    if not DEEPSEEK_API_KEY:
        raise RuntimeError("chưa có DEEPSEEK_API_KEY")
    response = http.post(
        f"{DEEPSEEK_BASE_URL.rstrip('/')}/chat/completions", timeout=60,
        headers={"Authorization": f"Bearer {DEEPSEEK_API_KEY}"},
        json={"model": DEEPSEEK_MODEL, "temperature": 0.3, "response_format": {"type": "json_object"},
              "messages": [{"role": "user", "content": request}], "thinking": {"type": "disabled"}},
    )
    response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"] or ""


def pick_moods(text: str, http=None) -> List[str]:
    """1-2 khoá trong MOODS hợp kịch bản. LLM lỗi hết thì DEFAULT_MOODS."""
    http = http or _session()
    request = mood_request(text)
    for name, ask in (("Gemini", _ask_gemini), ("DeepSeek", _ask_deepseek)):
        try:
            moods = parse_moods(ask(request, http))
            if moods:
                return moods
        except Exception as exc:
            print(f"[Gợi ý nhạc] {name}: {exc}")
    return list(DEFAULT_MOODS)


# ── Openverse ────────────────────────────────────────────────
def _session():
    import requests

    return requests.Session()


def _auth_headers(http) -> dict:
    """Token OAuth nếu có OPENVERSE_CLIENT_ID/SECRET, không thì gọi ẩn danh."""
    client_id = os.getenv("OPENVERSE_CLIENT_ID", "").strip()
    secret = os.getenv("OPENVERSE_CLIENT_SECRET", "").strip()
    if not client_id or not secret:
        return {}
    with _token_lock:
        if _token.get("expires", 0) < time.time() + 60:
            response = http.post(f"{API}/auth_tokens/token/", timeout=20, data={
                "grant_type": "client_credentials", "client_id": client_id, "client_secret": secret})
            response.raise_for_status()
            body = response.json()
            _token.update(value=body["access_token"], expires=time.time() + float(body.get("expires_in", 3600)))
        return {"Authorization": f"Bearer {_token['value']}"}


def to_track(hit: dict) -> Optional[dict]:
    """Kết quả Openverse -> bài gợi ý; None nếu không dùng được (có lời, quá ngắn, sai giấy phép)."""
    license_ = str(hit.get("license") or "").lower()
    if license_ not in LICENSE_LABELS or not hit.get("url"):
        return None
    tags = {str(tag.get("name") or "").lower() for tag in hit.get("tags") or [] if isinstance(tag, dict)}
    if tags & VOCAL_TAGS:
        return None
    seconds = round((hit.get("duration") or 0) / 1000)
    if 0 < seconds < MIN_TRACK_SEC:
        return None
    version = str(hit.get("license_version") or "").strip()
    label = LICENSE_LABELS[license_] + (f" {version}" if version and license_ != "cc0" else "")
    return {
        "id": str(hit.get("id") or ""),
        "title": str(hit.get("title") or "Không tên").strip(),
        "creator": str(hit.get("creator") or "").strip(),
        "license": label,
        "license_url": hit.get("license_url") or "",
        "preview": hit["url"],
        "page": hit.get("foreign_landing_url") or "",
        "credit": str(hit.get("attribution") or "").strip(),
        "seconds": seconds,
        "source": str(hit.get("source") or ""),
    }


class MusicLibrary:
    """Tìm nhạc theo tâm trạng, cache trên đĩa (trên Modal: volume /data)."""

    def __init__(self, cache_dir: Path, http=None):
        self.cache_dir = cache_dir
        self.http = http or _session()

    def _cache(self, mood: str) -> Path:
        return self.cache_dir / f"{mood}.json"

    def tracks(self, mood: str) -> List[dict]:
        if mood not in MOODS:
            raise MusicSuggestError("Không có tâm trạng nhạc này.")
        cache = self._cache(mood)
        if cache.exists() and time.time() - cache.stat().st_mtime < CACHE_TTL_SEC:
            return json.loads(cache.read_text(encoding="utf-8"))
        try:
            tracks = self._search(MOODS[mood][2])
        except Exception as exc:
            print(f"[Gợi ý nhạc] Openverse ({mood}): {exc}")
            if cache.exists():  # cache cũ vẫn hơn không có gì
                return json.loads(cache.read_text(encoding="utf-8"))
            raise MusicSuggestError("Kho nhạc tạm thời hết lượt tìm kiếm, hãy thử lại sau ít phút.") from exc
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(tracks, ensure_ascii=False), encoding="utf-8")
        return tracks

    def _search(self, query: str) -> List[dict]:
        response = self.http.get(f"{API}/audio/", timeout=20, headers=self._headers(), params={
            "q": query, "license": LICENSES, "category": "music", "page_size": PAGE_SIZE, "mature": "false"})
        response.raise_for_status()
        hits = response.json().get("results") or []
        # Một từ khoá mỗi tâm trạng: thêm từ là Openverse đòi khớp cả, ra rất ít bài (21/12/2026
        # "inspiring uplifting instrumental" chỉ được 1). Openverse khớp cả tên bài nên "calm" ra cả
        # "Harsh Calm [Hardcore Techno]": bài có TAG đúng tâm trạng xếp trước, rồi tới tag instrumental.
        def rank(hit: dict) -> tuple:
            tags = {str(t.get("name") or "").lower() for t in hit.get("tags") or [] if isinstance(t, dict)}
            return query.lower() not in tags, "instrumental" not in tags

        hits.sort(key=rank)
        tracks, seen = [], set()
        for track in filter(None, map(to_track, hits)):
            key = (track["title"].lower(), track["creator"].lower())  # cùng bài đăng hai lần
            if key not in seen:
                seen.add(key)
                tracks.append(track)
        return tracks[:PER_MOOD]

    def _headers(self) -> dict:
        return {"User-Agent": "video-dubber-music-suggest/1.0", **_auth_headers(self.http)}


def suggest(text: str, library: MusicLibrary, mood: str | None = None) -> dict:
    """{"moods": [...], "tracks": [...]}. Có `mood` thì bỏ qua LLM, chỉ lấy bài của tâm trạng đó."""
    moods = [mood] if mood else pick_moods(text, library.http)
    tracks, seen = [], set()
    lists = [library.tracks(key) for key in moods]
    # Xen kẽ hai tâm trạng, tâm trạng hợp nhất đứng trước.
    for rank in range(PER_MOOD):
        for found in lists:
            if rank < len(found) and found[rank]["id"] not in seen:
                seen.add(found[rank]["id"])
                tracks.append(found[rank])
    return {"moods": moods, "tracks": tracks[:SUGGEST_COUNT]}


def mood_options() -> List[dict]:
    return [{"key": key, "label": label} for key, (label, _, _) in MOODS.items()]
