"""
app/musicvideo.py
"Video nhạc" (chỉ admin): ghép nhân vật 2D vào ảnh phố thật, chỉnh vị trí/ánh sáng
trên một khung kéo-thả, xem khung thật do server dựng, rồi dựng video có nhạc.
Logic dựng hình ở core/musicvideo/engine.py.

Cấu hình chỉ lưu TÊN file tư liệu; server tự ghép đường dẫn trong DATA_DIR/musicvideo,
nên không trỏ ra ngoài được. Dựng video chạy trên CPU trong thread nền của tiến trình
web — dùng khi chạy app trên máy (JOB_RUNNER=thread).
"""
from __future__ import annotations

import json
import re
import threading
import time
from pathlib import Path

from flask import Blueprint, abort, jsonify, render_template, request, send_from_directory

from app.permissions import require_admin, require_admin_page
from config.settings import DATA_DIR, JOB_RUNNER

bp = Blueprint("musicvideo", __name__)

ROOT = DATA_DIR / "musicvideo"
ASSETS = ROOT / "assets"
PROJECTS = ROOT / "projects"
CACHE = ROOT / "cache"
OUT = ROOT / "out"
for _d in (ASSETS, PROJECTS, CACHE, OUT):
    _d.mkdir(parents=True, exist_ok=True)

KINDS = {
    "image": {".jpg", ".jpeg", ".png", ".webp"},
    "audio": {".mp3", ".wav", ".m4a", ".aac", ".ogg", ".flac", ".mp4"},
    "lyrics": {".json", ".txt", ".lrc"},
}
ASSET_FIELDS = {"background": "image", "character": "image", "music": "audio", "lyrics": "lyrics"}
PROJECT = "default"

_render = {"state": "idle", "progress": 0.0, "file": "", "error": "", "started": 0.0}
_lock = threading.Lock()


def _kind(name: str) -> str | None:
    ext = Path(name).suffix.lower()
    return next((k for k, exts in KINDS.items() if ext in exts), None)


def _safe_name(name: str) -> str:
    stem, ext = Path(name).stem, Path(name).suffix.lower()
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._")[:80] or "file"
    return f"{stem}{ext}"


def _asset(name: str) -> Path:
    """Tên file -> đường dẫn trong ASSETS; tên lạ (có thư mục, không tồn tại) thì 404."""
    if not name or name != Path(name).name:
        abort(404)
    path = ASSETS / name
    if not path.is_file():
        abort(404)
    return path


def _project_path() -> Path:
    return PROJECTS / f"{PROJECT}.json"


def load_project() -> dict:
    from core.musicvideo import DEFAULTS

    cfg = dict(DEFAULTS)
    p = _project_path()
    if p.exists():
        cfg.update({k: v for k, v in json.loads(p.read_text(encoding="utf8")).items() if k in DEFAULTS})
    return cfg


def _clean(cfg: dict) -> dict:
    """Giữ đúng khoá đã biết, ép kiểu theo mặc định, tên tư liệu phải là file có thật."""
    from core.musicvideo import DEFAULTS

    out = {}
    for k, default in DEFAULTS.items():
        if k not in cfg:
            continue
        v = cfg[k]
        try:
            if isinstance(default, bool):
                v = bool(v)
            elif isinstance(default, int):
                v = int(v)
            elif isinstance(default, float):
                v = float(v)
            else:
                v = str(v)
        except (TypeError, ValueError):
            continue
        if k in ASSET_FIELDS and v:
            v = Path(v).name
            if not (ASSETS / v).is_file():
                v = ""
        out[k] = v
    out["width"] = max(320, min(3840, out.get("width", DEFAULTS["width"])))
    out["height"] = max(240, min(3840, out.get("height", DEFAULTS["height"])))
    out["fps"] = max(12, min(60, out.get("fps", DEFAULTS["fps"])))
    return out


def resolved(cfg: dict) -> dict:
    """Cấu hình cho engine: tên tư liệu -> đường dẫn tuyệt đối."""
    c = dict(cfg)
    for k in ASSET_FIELDS:
        c[k] = str(ASSETS / c[k]) if c.get(k) else ""
    return c


# ── Trang ────────────────────────────────────────────────────
@bp.get("/quan-tri/video-nhac")
@require_admin_page
def page():
    return render_template("admin_musicvideo.html")


# ── Tư liệu ──────────────────────────────────────────────────
@bp.get("/api/musicvideo/assets")
@require_admin
def list_assets():
    items = []
    for p in sorted(ASSETS.iterdir()):
        k = _kind(p.name)
        if p.is_file() and k:
            items.append({"name": p.name, "kind": k, "size": p.stat().st_size})
    return jsonify({"assets": items})


@bp.post("/api/musicvideo/assets")
@require_admin
def upload_asset():
    f = request.files.get("file")
    if f is None or not f.filename:
        return jsonify({"error": "Chưa chọn file."}), 400
    name = _safe_name(f.filename)
    if _kind(name) is None:
        return jsonify({"error": "Chỉ nhận ảnh (jpg, png, webp), nhạc (mp3, wav, m4a...) hoặc lời (json, txt, lrc)."}), 400
    f.save(ASSETS / name)
    return jsonify({"name": name, "kind": _kind(name)})


@bp.get("/api/musicvideo/assets/<name>")
@require_admin
def get_asset(name: str):
    p = _asset(name)
    return send_from_directory(p.parent, p.name, max_age=3600)


@bp.get("/api/musicvideo/cutout/<name>")
@require_admin
def cutout(name: str):
    """Nhân vật đã tách nền (PNG trong suốt) để khung kéo-thả vẽ đúng hình dáng."""
    from core.musicvideo import prepare_character

    p = _asset(name)
    if _kind(p.name) != "image":
        abort(404)
    try:
        png = prepare_character(p, CACHE)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    return send_from_directory(png.parent, png.name, max_age=3600)


@bp.get("/api/musicvideo/rig/<name>")
@require_admin
def rig_guess(name: str):
    """Khớp xương tự đoán (tỉ lệ hộp nhân vật, chưa lật) để khung kéo-thả vẽ khi chưa đặt tay.
    ?fx=&fy=&fs= = vị trí mặt user đã đặt; thiếu thì tự đoán mặt."""
    import cv2
    from core.musicvideo import prepare_character
    from core.musicvideo.engine import face_estimate
    from core.musicvideo.rig import estimate

    p = _asset(name)
    if _kind(p.name) != "image":
        abort(404)
    try:
        png = prepare_character(p, CACHE)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    a = cv2.imread(str(png), cv2.IMREAD_UNCHANGED)[..., 3].astype("float32") / 255
    try:
        face = (float(request.args["fx"]), float(request.args["fy"]), float(request.args["fs"]))
        if face[1] < 0:
            raise ValueError
    except (KeyError, ValueError):
        face = face_estimate(a)
    return jsonify({"face": list(face), "joints": estimate(a, face)})


# ── Dự án ────────────────────────────────────────────────────
@bp.get("/api/musicvideo/project")
@require_admin
def get_project():
    from core.musicvideo import DEFAULTS

    return jsonify({"config": load_project(), "defaults": DEFAULTS})


@bp.post("/api/musicvideo/project")
@require_admin
def save_project():
    cfg = load_project()
    cfg.update(_clean(request.get_json(silent=True) or {}))
    _project_path().write_text(json.dumps(cfg, ensure_ascii=False, indent=1), encoding="utf8")
    return jsonify({"config": cfg})


@bp.post("/api/musicvideo/preview")
@require_admin
def preview():
    """Dựng đúng một khung bằng engine thật (đủ ánh sáng, bóng, mưa) ở nửa độ phân giải."""
    from core.musicvideo import render_still

    body = request.get_json(silent=True) or {}
    cfg = load_project()
    cfg.update(_clean(body.get("config") or {}))
    if not cfg.get("background") or not cfg.get("character"):
        return jsonify({"error": "Chọn ảnh bối cảnh và ảnh nhân vật trước đã."}), 400
    t = max(0.0, float(body.get("t") or 2.0))
    out = OUT / "preview.jpg"
    try:
        render_still(resolved(cfg), CACHE, out, t=t, scale=0.5)
    except Exception as exc:  # ảnh hỏng, font thiếu... — báo lên trang thay vì 500
        return jsonify({"error": f"Không dựng được khung: {exc}"}), 400
    return send_from_directory(out.parent, out.name, max_age=0)


# ── Dựng video ───────────────────────────────────────────────
def _run(cfg: dict, out: Path, workers: int) -> None:
    from core.musicvideo import render_video

    def prog(p: float) -> None:
        _render["progress"] = round(p, 3)

    try:
        render_video(resolved(cfg), CACHE, out, workers=workers, progress=prog)
        _render.update(state="done", file=out.name, progress=1.0)
    except Exception as exc:
        _render.update(state="error", error=str(exc))


@bp.post("/api/musicvideo/render")
@require_admin
def start_render():
    if JOB_RUNNER == "modal":
        return jsonify({"error": "Dựng video nhạc chạy bằng CPU của máy — hãy mở app trên máy (JOB_RUNNER=thread)."}), 400
    body = request.get_json(silent=True) or {}
    with _lock:
        if _render["state"] == "running":
            return jsonify({"error": "Đang dựng một video khác."}), 409
        cfg = load_project()
        cfg.update(_clean(body.get("config") or {}))
        if not cfg.get("background") or not cfg.get("character"):
            return jsonify({"error": "Chọn ảnh bối cảnh và ảnh nhân vật trước đã."}), 400
        workers = max(1, min(4, int(body.get("workers") or 2)))
        out = OUT / f"video_{time.strftime('%Y%m%d_%H%M%S')}.mp4"
        _render.update(state="running", progress=0.0, file="", error="", started=time.time())
        threading.Thread(target=_run, args=(cfg, out, workers), daemon=True, name="musicvideo-render").start()
    return jsonify(_render)


@bp.get("/api/musicvideo/render")
@require_admin
def render_status():
    return jsonify(_render)


@bp.get("/api/musicvideo/out/<name>")
@require_admin
def get_output(name: str):
    if name != Path(name).name or not (OUT / name).is_file():
        abort(404)
    return send_from_directory(OUT, name, as_attachment=request.args.get("download") == "1")
