"""Video nhạc "nhân vật 2D giữa phố thật": ghép nhân vật anime đứng vào ảnh chụp,
khớp phối cảnh + ánh sáng, cho nhân vật "sống" bằng hiệu ứng chạy trên CPU."""

from core.musicvideo.engine import DEFAULTS, Renderer, prepare_character, render_still, render_video

__all__ = ["DEFAULTS", "Renderer", "prepare_character", "render_still", "render_video"]
