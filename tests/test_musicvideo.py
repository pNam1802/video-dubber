"""Video nhạc: quyền admin, an toàn đường dẫn tư liệu, và engine dựng hình."""
from __future__ import annotations

import io
import math

import cv2
import numpy as np
import pytest

from app import musicvideo as mv
from core.musicvideo import Renderer, prepare_character


def _figure_png(path, with_star=True):
    """Nền trắng hơi nhiễu, một "người" tối ở giữa, một ngôi sao nhỏ tách rời ở góc."""
    rng = np.random.default_rng(0)
    img = np.full((400, 200, 3), 240, np.uint8) + rng.integers(0, 8, (400, 200, 3), dtype=np.uint8)
    cv2.rectangle(img, (80, 40), (120, 380), (60, 50, 70), -1)        # thân
    cv2.circle(img, (100, 40), 22, (180, 170, 200), -1)                # đầu
    cv2.circle(img, (100, 40), 22, (30, 30, 30), 2)
    if with_star:
        cv2.drawMarker(img, (25, 25), (0, 0, 0), cv2.MARKER_STAR, 14, 2)
    cv2.imwrite(str(path), img)


def _bg_png(path):
    img = np.zeros((300, 400, 3), np.uint8)
    img[:150] = (90, 60, 40); img[150:] = (40, 40, 40)
    cv2.imwrite(str(path), img)


def test_prepare_character_keeps_only_the_figure(tmp_path):
    src = tmp_path / "char.png"; _figure_png(src)
    out = prepare_character(src, tmp_path / "cache")
    rgba = cv2.imread(str(out), cv2.IMREAD_UNCHANGED)
    assert rgba.shape[2] == 4
    h, w = rgba.shape[:2]
    # cắt sát người (thân 40 px + viền), ngôi sao ở góc đã bị bỏ
    assert w < 70 and h > 350
    assert rgba[..., 3].max() == 255 and rgba[0, 0, 3] == 0
    # gọi lại dùng bản cache
    assert prepare_character(src, tmp_path / "cache") == out


def test_perspective_height_follows_feet_position(tmp_path):
    ch, bg = tmp_path / "c.png", tmp_path / "b.png"
    _figure_png(ch, with_star=False); _bg_png(bg)
    base = {"background": str(bg), "character": str(ch), "width": 400, "height": 300,
            "horizon_y": 0.5, "camera_height_m": 1.5, "person_height_m": 1.5, "rain": 0}
    near = Renderer({**base, "feet_y": 0.9}, tmp_path / "cache").layout()
    far = Renderer({**base, "feet_y": 0.7}, tmp_path / "cache").layout()
    # người cao bằng máy ảnh: đỉnh đầu nằm đúng đường chân trời, gần hay xa đều vậy
    assert near.ch == pytest.approx(0.4 * 300, abs=2)
    assert far.ch == pytest.approx(0.2 * 300, abs=2)
    r = Renderer({**base, "feet_y": 0.9, "label": "Bài hát", "show_dots": True}, tmp_path / "cache")
    frame = r.frame(1.0, total=5.0)
    assert frame.shape == (300, 400, 3) and frame.dtype == np.uint8


def test_pages_and_api_are_admin_only(as_user):
    assert as_user.get("/quan-tri/video-nhac").status_code == 403
    assert as_user.get("/api/musicvideo/project").status_code == 403
    assert as_user.get("/api/musicvideo/assets").status_code == 403


def test_admin_page_and_project_roundtrip(as_admin):
    assert as_admin.get("/quan-tri/video-nhac").status_code == 200
    res = as_admin.post("/api/musicvideo/project", json={"feet_y": 0.8, "flip": True, "background": "../../etc/passwd",
                                                          "unknown": 1})
    cfg = res.get_json()["config"]
    assert cfg["feet_y"] == 0.8 and cfg["flip"] is True
    assert cfg["background"] == "" and "unknown" not in cfg


def test_upload_and_serve_assets_stay_inside_folder(as_admin):
    bad = as_admin.post("/api/musicvideo/assets", data={"file": (io.BytesIO(b"x"), "evil.exe")},
                        content_type="multipart/form-data")
    assert bad.status_code == 400
    ok = as_admin.post("/api/musicvideo/assets", data={"file": (io.BytesIO(b"[]"), "../loi bai.json")},
                       content_type="multipart/form-data")
    assert ok.status_code == 200 and ok.get_json()["name"] == "loi_bai.json"
    assert (mv.ASSETS / "loi_bai.json").exists()
    assert as_admin.get("/api/musicvideo/assets/loi_bai.json").status_code == 200
    assert as_admin.get("/api/musicvideo/assets/..%2Fprojects%2Fdefault.json").status_code == 404


def test_face_estimate_finds_head_above_shoulders():
    from core.musicvideo.engine import face_estimate

    a = np.zeros((400, 200), np.float32)
    cv2.circle(a, (100, 40), 30, 1.0, -1)            # đầu: đỉnh y=10, cằm y=70
    a[70:400, 30:170] = 1.0                           # vai + thân rộng gấp ~2,3 lần đầu
    fx, fy, hh = face_estimate(a)
    assert fx == pytest.approx(0.5, abs=0.05)
    assert 10 / 400 < fy < 70 / 400
    assert hh * 400 == pytest.approx(55, abs=12)


def test_grade_desaturates(tmp_path):
    ch, bg = tmp_path / "c.png", tmp_path / "b.png"
    _figure_png(ch, with_star=False); _bg_png(bg)
    cfg = {"background": str(bg), "character": str(ch), "width": 400, "height": 300, "rain": 0, "grain": 0,
           "vignette": 0, "grade_saturation": 0.0}
    f = Renderer(cfg, tmp_path / "cache").frame(1.0).astype(int)
    assert np.abs(f[10, 10, 0] - f[10, 10, 2]) <= 2         # nền nâu thành xám


def test_rig_moves_head_keeps_feet():
    from core.musicvideo.rig import Rig, blink_curve

    a = np.zeros((400, 200), np.float32)
    cv2.circle(a, (100, 40), 30, 1.0, -1)
    a[70:400, 30:170] = 1.0
    joints = {"neck": [0.5, 0.19], "hips": [0.5, 0.55], "shoulder_l": [0.25, 0.22], "elbow_l": [0.2, 0.38],
              "hand_l": [0.2, 0.52], "shoulder_r": [0.75, 0.22], "elbow_r": [0.8, 0.38], "hand_r": [0.8, 0.52]}
    rig = Rig(a, joints, 60.0, (100.0, 40.0))
    amp = {"breathing": 1.0, "sway": 1.0, "head": 1.0, "arms": 1.0}
    moved = []
    for t in (0.7, 1.9, 3.1):
        mx, my, _ = rig.map(t, amp)
        assert abs(mx[395, 100] - 100) < 0.05 and abs(my[395, 100] - 395) < 0.05   # chân đứng yên
        moved.append(math.hypot(mx[20, 100] - 100, my[20, 100] - 20))
    assert max(moved) > 0.5                                                     # đỉnh đầu có chuyển động
    ks = [blink_curve(t / 30) for t in range(30 * 20)]
    assert max(ks) == 1.0 and sum(k > 0.5 for k in ks) < 0.1 * len(ks)          # có chớp, nhưng ít khi nhắm


def test_rig_guess_api_admin_only(as_user):
    assert as_user.get("/api/musicvideo/rig/x.png").status_code == 403


def test_default_motion_keeps_body_still(tmp_path):
    from core.musicvideo import DEFAULTS
    from core.musicvideo.hair import blink_rows

    assert DEFAULTS["breathing"] == DEFAULTS["sway"] == DEFAULTS["head_motion"] == DEFAULTS["arm_motion"] == 0
    assert DEFAULTS["camera_push"] == 0 and DEFAULTS["hair"] > 0
    y = np.arange(0, 100, dtype=np.float32)
    shut = blink_rows(y, 40, 60, 1.0)
    assert np.array_equal(shut[:23], y[:23]) and np.array_equal(shut[61:], y[61:])   # ngoài mắt + mí: giữ nguyên
    assert shut[50] < 41                                                          # giữa mắt lấy từ mí trên (da)


def test_char_glow_only_brightens(tmp_path):
    ch, bg = tmp_path / "c.png", tmp_path / "b.png"
    _figure_png(ch, with_star=False); _bg_png(bg)
    cfg = {"background": str(bg), "character": str(ch), "width": 400, "height": 300, "rain": 0, "grain": 0, "vignette": 0}
    plain = Renderer(cfg, tmp_path / "cache").frame(1.0).astype(int)
    glow = Renderer({**cfg, "char_glow": 1.0, "hair_swing": 1.0}, tmp_path / "cache").frame(1.0).astype(int)
    assert (glow >= plain - 2).all() and glow.sum() > plain.sum()


def test_find_light_and_defringe():
    from core.musicvideo.engine import defringe, find_light

    bg = np.full((300, 400, 3), 20, np.float32)
    cv2.circle(bg, (300, 60), 12, (255, 240, 200), -1)
    x, y, col = find_light(bg)
    assert abs(x - 300) < 20 and abs(y - 60) < 20 and col[0] > col[2]
    a = np.zeros((100, 100), np.float32); a[20:80, 20:80] = 1.0
    rgb = np.full((100, 100, 3), 255, np.float32); rgb[22:78, 22:78] = 30      # viền trắng 2 px quanh khối tối
    rgb2, a2 = defringe(rgb, a, 2.0)
    edge = (a2 > 0.3) & (a2 < 0.99)
    assert rgb2[edge].mean() < 150                                             # mép không còn trắng


def test_bangs_mask_stops_above_eyes():
    from core.musicvideo.hair import bangs_mask

    a = np.ones((400, 400), np.float32)
    rgb = np.full((400, 400, 3), 200, np.float32)                 # tóc xám nhạt khắp nơi
    eyes = [(160.0, 200.0, 12.0, 8.0), (240.0, 200.0, 12.0, 8.0)]
    m, s = bangs_mask(rgb, a, (200.0, 210.0), 200.0, eyes)
    assert m[200, 160] < 0.05 and m[200, 240] < 0.05            # mắt đứng yên
    assert m[130, 200] > 0.3                                      # trán có tóc mái
    assert s[100, 200] < s[160, 200]                              # ngọn (gần mắt) xa chân tóc hơn
