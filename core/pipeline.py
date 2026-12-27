"""
core/pipeline.py
Orchestrator: điều phối toàn bộ pipeline lồng tiếng từ đầu đến cuối.
Dùng được cả từ CLI lẫn Streamlit app.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, List, Optional

from config.settings import TEMP_DIR, OUTPUT_DIR
from core.audio_extractor import AudioExtractor
from core.transcriber import Transcriber, Segment
from core.translator import get_translator
from core.tts_engine import TTSEngine
from core.video_composer import VideoComposer
from core.video_retime import map_time, plan_retime
from utils.subtitle_utils import segments_to_srt
import uuid
import shutil


#: Thứ tự thử nhà cung cấp dự phòng khi engine chính lỗi — rẻ nhất trước.
FALLBACK_ORDER = ("deepseek", "gemini", "openai")

#: Whisper cho nguồn tiếng Việt. small/medium nghe sai dấu và từ gần âm rất
#: nhiều (đo 16/11/2026 trên một đoạn review manhwa 34 giây: small sai 7 chỗ
#: như "nhỏ bộ" thay "nhỏ bồ", "sinh đẹp" thay "xinh đẹp"; large-v3 sai 1).
#: Bản turbo gần bằng large-v3 nhưng nhanh hơn nhiều.
VIETNAMESE_WHISPER_MODEL = "large-v3-turbo"
_WEAK_WHISPER_MODELS = {"tiny", "base", "small", "medium"}


def vietnamese_whisper_model(chosen: str) -> str:
    """Model Whisper nên dùng khi nguồn là tiếng Việt: nâng các model nhỏ lên
    VIETNAMESE_WHISPER_MODEL, giữ nguyên nếu người dùng đã chọn model lớn."""
    return VIETNAMESE_WHISPER_MODEL if chosen in _WEAK_WHISPER_MODELS else chosen


@dataclass
class DubbingConfig:
    """Toàn bộ cấu hình cho một lần chạy pipeline.
    tts_engine: "vieneu" | "edge-tts" | "gemini" | "gtts"
    """
    translator_engine: str = "deepseek"     # "deepseek" | "gemini" | "openai"
    openai_api_key: str = ""
    openai_model: str = "gpt-4o"
    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.5-flash"
    deepseek_api_key: str = ""
    deepseek_model: str = "deepseek-flash"
    # Link YouTube: giai đoạn 1 tự tải video về trước khi xử lý (core/video_link.py).
    source_url: str = ""
    whisper_model: str = "base"
    # "auto" = Whisper tu nhan dang tu am thanh; hoac ma ISO cu the ("en",
    # "vi", "ja", "zh", "ko"...) khi nguoi dung tu chon vi tu nhan dang doan.
    source_language: str = "auto"
    # Ngon ngu DICH — Gemini/OpenAI deu dich duoc ca 4 (vi/ja/zh/ko), khong
    # con rang buoc nhu MarianMT (fine-tune rieng EN->VI) truoc day.
    target_language: str = "vi"
    compute_device: str = "auto"           # "auto" | "cuda" | "cpu"
    sentence_resegment: bool = True
    silence_threshold: float = 0.45         # split by pauses >= threshold (seconds)
    tts_engine: str = "edge-tts"            # khoá của config.settings.TTS_VOICES
    tts_voice: str = "female"               # khoá giọng trong engine đó
    # Giọng mẫu để VieNeu clone (giọng "mine"), đường dẫn trên volume dữ liệu.
    tts_ref_audio: Optional[str] = None
    # Tua nhanh hình ở khoảng lặng cho khớp giọng đọc, tối đa bấy nhiêu lần
    # (core/video_retime.py). <= 1 là tắt: hình giữ nguyên, giọng xếp theo hình.
    max_video_speed: float = 0.0
    # "Đọc kịch bản": ảnh minh hoạ, xem core/script_images.MODES.
    script_images: str = "none"
    # Kiểu nhân vật của chế độ "recap", xem core/script_images.RECAP_CHARACTER_STYLES.
    recap_style: str = "sunflower"
    # Nhịp đổi ảnh của "recap": "steady" ~6 giây/ảnh, "beat" theo từng câu có hình mới.
    recap_pacing: str = "steady"
    #: Âm thanh kiểu Người que: "full" hiệu ứng + nhạc, "sfx" chỉ hiệu ứng, "none".
    stickman_sound: str = "full"
    # "Đọc kịch bản": khung "16:9" | "9:16" (YouTube Shorts), và tự thêm nhạc nền nhẹ dưới giọng
    # đọc (core/shorts.py — Người que và Video giải thích có nhạc riêng nên không áp).
    video_aspect: str = "16:9"
    script_music: bool = False
    # Chế độ "explainer": bảng phân cảnh đã duyệt ở Xưởng kịch bản ([{"start": câu, "layout", ...}]).
    # None = để Gemini tự phân cảnh lúc render.
    explainer_board: Optional[list] = None
    # "Đọc kịch bản" bằng giọng tự thu: {"<số thứ tự đoạn>": đường dẫn bản thu} thay cho TTS.
    recorded_paragraphs: Optional[dict] = None
    # Video giải thích: "720p" | "1080p", và nhạc nền (đường dẫn file trên volume, None = không nhạc).
    # Kiểu khác bật script_music thì đây là bài người dùng tự tải lên (None = bản có sẵn).
    explainer_quality: str = "720p"
    background_music: Optional[str] = None
    # Chế độ "comic" (Review truyện, app/comic.py): ảnh của từng câu, {"shots": [[[ảnh, mốc 0-1], ...], ...],
    # "pictures": {"<ảnh>": {"path", "box", "focus"}}}.
    comic: Optional[dict] = None
    original_volume: float = 0.0            # 0.0 – 1.0
    subtitle_mode: str = "bilingual"        # "bilingual" | "target" | "source" | "none"
    # API dich hong thi lui ve MarianMT (chay offline) thay vi hong ca job.
    translator_fallback: bool = True
    # Kiểu dịch: "natural" | "localized" (core/translator/llm_common.TRANSLATION_STYLES).
    translation_style: str = "natural"
    output_dir: Path = field(default_factory=lambda: OUTPUT_DIR)


@dataclass
class DubbingResult:
    """Kết quả trả về sau khi pipeline hoàn thành."""
    output_video: Optional[Path] = None
    srt_path: Optional[Path] = None
    segments: List[Segment] = field(default_factory=list)
    #: Ma ngon ngu THAT SU da dung de nhan dang — luon la ma cu the (vd "en"),
    #: kha nang khac config.source_language khi nguoi dung de "auto".
    source_language_detected: str = ""
    #: Model Whisper đã dùng thật — khác config.whisper_model khi nguồn tiếng
    #: Việt được nâng lên VIETNAMESE_WHISPER_MODEL.
    whisper_model_used: str = ""
    elapsed_seconds: float = 0.0
    success: bool = False
    error: str = ""
    #: Thoi gian tung buoc, giay. Dung de biet nut that nam o dau.
    timings: dict = field(default_factory=dict)
    #: (bat dau, ket thuc) cua tung cau trong VIDEO DA LONG TIENG, cung thu tu
    #: voi segments — khac moc cau goc khi giong bi doi cho hoac hinh bi tua.
    play_timings: List[tuple] = field(default_factory=list)
    #: Engine da dung that su — khac translator_engine khi phai fallback.
    translator_used: str = ""
    #: Engine ban dau, chi set khi da fallback.
    fallback_from: str = ""
    #: Ten model THAT SU da dich (vd "gemini-3.6-flash") — dung de tra gia
    #: dung dong trong LLM_PRICING_PER_MILLION_TOKENS. Rong = khong dich
    #: qua API nao (vd job that bai truoc buoc dich).
    translate_model: str = ""
    #: So token that da dung qua API dich — xem core/translator/base.py.
    translate_prompt_tokens: int = 0
    translate_completion_tokens: int = 0
    #: Tóm tắt + bảng từ của bước đọc hiểu trước khi dịch — lưu vào job để
    #: "dịch lại câu này" ở bước duyệt vẫn hiểu đúng ngữ cảnh.
    translation_notes: str = ""
    #: Phần phụ hỏng nhưng job vẫn xong (vd không vẽ được ảnh minh hoạ).
    notice: str = ""


ProgressCallback = Callable[[int, str], None]  # (percent, message)


class DubbingPipeline:
    """
    Pipeline lồng tiếng end-to-end.

    Ví dụ sử dụng:
        config = DubbingConfig(translator_engine="openai", openai_api_key="sk-...")
        pipeline = DubbingPipeline(config)
        result = pipeline.run("my_video.mp4")
        print(result.output_video)
    """

    def __init__(self, config: DubbingConfig):
        self.config = config

    @staticmethod
    def _whisper_language_arg(source_language: str) -> str | None:
        """"auto" (mặc định, chọn qua UI) nghĩa là để Whisper tự nhận dạng —
        Whisper hiểu "tự nhận dạng" là language=None, không phải chuỗi "auto"."""
        return None if source_language == "auto" else source_language

    def _translate(
        self, segments, cfg: "DubbingConfig", progress, source_language: str = "en"
    ) -> tuple[list, str, str, object]:
        """Dịch, và lùi sang nhà cung cấp còn lại nếu API chính hỏng.

        Trả thêm translator (phần tử thứ 4) để nơi gọi đọc được
        usage_prompt_tokens/usage_completion_tokens/model — tính chi phí
        dịch THẬT (xem core/translator/llm_common.estimate_llm_cost()),
        khác hẳn ước lượng theo giây GPU vốn có sẵn từ trước.

        Trước đây lùi về MarianMT (chạy offline) khi Gemini/OpenAI hỏng —
        model đó đã bị khoá khỏi lựa chọn của người dùng (fine-tune riêng
        EN→VI, dịch sai trong im lặng khi nguồn không phải tiếng Anh hoặc
        đích không phải tiếng Việt). Giờ dự án dùng đầy đủ API key nên
        phương án dự phòng là nhà cung cấp KHÁC đầu tiên có key, theo thứ
        tự FALLBACK_ORDER — vẫn giữ đúng tinh thần ban đầu (một lần rate
        limit hay đổi model không nên làm hỏng cả job), chỉ đổi nơi lùi về.
        """
        target = cfg.target_language
        creds = {
            "deepseek": (cfg.deepseek_api_key, cfg.deepseek_model),
            "gemini": (cfg.gemini_api_key, cfg.gemini_model),
            "openai": (cfg.openai_api_key, cfg.openai_model),
        }

        def build(engine: str):
            api_key, model = creds[engine]
            return get_translator(
                engine, api_key=api_key, model=model,
                source_language=source_language, target_language=target,
                style=cfg.translation_style,
            )

        engine = cfg.translator_engine if cfg.translator_engine in creds else "deepseek"
        other = next((e for e in FALLBACK_ORDER if e != engine and creds[e][0]), None)

        try:
            translator = build(engine)
            return translator.translate_segments(segments), engine, "", translator
        except Exception as exc:
            # Không có key cho nhà cung cấp nào khác thì không có gì để lùi
            # về — để lỗi thật hiện ra còn hơn thử một engine chắc chắn hỏng.
            if not cfg.translator_fallback or other is None:
                raise
            print(f"[Pipeline] {engine} lỗi ({exc}). Chuyển sang {other}.")
            progress(50, f"{engine} gặp lỗi, đang chuyển sang {other}...")
            translator = build(other)
            return translator.translate_segments(segments), other, engine, translator

    @staticmethod
    def _progress_fn(progress_cb: Optional[ProgressCallback]) -> Callable[[int, str], None]:
        def _progress(pct: int, msg: str):
            if progress_cb:
                progress_cb(pct, msg)
            else:
                print(f"[{pct:3d}%] {msg}")
        return _progress

    def transcribe_and_translate(
        self,
        video_path: str | Path,
        progress_cb: Optional[ProgressCallback] = None,
    ) -> DubbingResult:
        """Nửa đầu pipeline: tách audio, nhận dạng giọng nói, dịch.

        Dừng lại ở đây thay vì chạy tiếp TTS/ghép video — tốn ít công sức và
        thời gian hơn hẳn (không có TTS/ffmpeg), hợp để người dùng dừng lại
        xem/sửa transcript trước khi tốn công đoạn tốn thời gian nhất.
        Không cần giữ lại audio đã tách: synthesize_and_compose() ở dưới đọc
        thẳng từ video_path gốc (composer tự trích audio gốc bằng ffmpeg),
        nên temp dir của bước này dọn ngay khi xong, không phải chờ tới
        giai đoạn 2 — có thể diễn ra rất lâu sau, ở container khác.
        """
        result = DubbingResult()
        t0 = time.time()
        _progress = self._progress_fn(progress_cb)

        job_temp_dir = None
        try:
            video_path = Path(video_path)
            cfg = self.config
            job_temp_dir = TEMP_DIR / uuid.uuid4().hex
            job_temp_dir.mkdir(parents=True, exist_ok=True)

            # ── Bước 1: Tách audio ─────────────────────────────────────
            _progress(10, "Tách audio từ video...")
            step_started = time.time()
            extractor = AudioExtractor()
            audio_path = extractor.extract(video_path, output_path=job_temp_dir / f"{video_path.stem}.wav")
            result.timings["extract"] = round(time.time() - step_started, 2)

            # ── Bước 2: Transcribe ─────────────────────────────────────
            step_started = time.time()
            whisper_language = self._whisper_language_arg(cfg.source_language)
            model = cfg.whisper_model
            if whisper_language == "vi":
                model = vietnamese_whisper_model(model)

            def run_whisper(model_size: str):
                _progress(25, f"Nhận dạng giọng nói (Whisper {model_size})...")
                return Transcriber(model_size=model_size, device=cfg.compute_device).transcribe(
                    audio_path,
                    language=whisper_language,
                    sentence_resegment=cfg.sentence_resegment,
                    silence_threshold=cfg.silence_threshold,
                )

            segments, result.source_language_detected = run_whisper(model)
            # Tự nhận dạng ra tiếng Việt: model nhỏ nghe sai dấu rất nhiều
            # ("bà chị" -> "ba chị" rồi dịch thành "three girls"), nhận dạng
            # lại bằng model lớn. Lượt đầu bằng model nhỏ nên tốn thêm ít.
            better = vietnamese_whisper_model(model)
            if result.source_language_detected == "vi" and better != model:
                print(f"[Whisper] Nguồn là tiếng Việt: nhận dạng lại bằng {better}.")
                segments, result.source_language_detected = run_whisper(better)
                model = better
            result.whisper_model_used = model
            result.timings["transcribe"] = round(time.time() - step_started, 2)
            _progress(40, f"Tìm thấy {len(segments)} segment ({result.source_language_detected}).")

            # ── Bước 3: Dịch ───────────────────────────────────────────
            _progress(45, "Đang đọc hiểu nội dung và dịch...")
            step_started = time.time()
            segments, result.translator_used, result.fallback_from, translator = self._translate(
                segments, cfg, _progress, source_language=result.source_language_detected
            )
            result.timings["translate"] = round(time.time() - step_started, 2)
            result.translate_model = getattr(translator, "model", "") or ""
            # MarianTranslator.model KHÔNG phải chuỗi tên model (là object
            # PyTorch đã nạp) — chỉ Gemini/OpenAI mới có .model dạng chuỗi,
            # đường dẫn duy nhất _translate() thực sự đi qua từ khi MarianMT
            # bị khoá khỏi lựa chọn của người dùng.
            if not isinstance(result.translate_model, str):
                result.translate_model = ""
            result.translate_prompt_tokens = getattr(translator, "usage_prompt_tokens", 0)
            result.translate_completion_tokens = getattr(translator, "usage_completion_tokens", 0)
            result.translation_notes = getattr(translator, "notes", "") or ""
            _progress(65, "Dịch hoàn tất, đang chờ duyệt.")

            result.segments = segments
            result.success = True

        except Exception as e:
            result.error = str(e)
            result.success = False
            _progress(0, f"❌ Lỗi: {e}")

        finally:
            result.elapsed_seconds = time.time() - t0
            if job_temp_dir is not None and job_temp_dir.exists():
                shutil.rmtree(job_temp_dir, ignore_errors=True)

        return result

    def synthesize_and_compose(
        self,
        video_path: str | Path,
        segments: List[Segment],
        progress_cb: Optional[ProgressCallback] = None,
    ) -> DubbingResult:
        """Nửa sau pipeline: TTS rồi ghép video, dùng `segments` đã có sẵn
        (từ transcribe_and_translate(), có thể đã được người dùng sửa tay).

        Không đụng tới translator ở đây — segments coi như bản dịch cuối
        cùng, đã qua bước duyệt. video_duration được ĐO LẠI từ video_path
        (ffprobe, rẻ) thay vì nhận qua tham số, vì lệnh gọi này có thể tới
        rất lâu sau transcribe_and_translate(), thậm chí ở container khác —
        không có gì đảm bảo giữ được biến số đó qua ranh giới đó.
        """
        result = DubbingResult()
        t0 = time.time()
        _progress = self._progress_fn(progress_cb)

        job_temp_dir = None
        try:
            video_path = Path(video_path)
            cfg = self.config
            job_temp_dir = TEMP_DIR / uuid.uuid4().hex
            job_temp_dir.mkdir(parents=True, exist_ok=True)

            video_duration = AudioExtractor().get_duration(video_path)

            # ── Bước 4: TTS ────────────────────────────────────────────
            _progress(70, "Tổng hợp giọng đọc...")
            step_started = time.time()
            tts = TTSEngine(engine=cfg.tts_engine, voice=cfg.tts_voice, tts_dir=job_temp_dir / "tts",
                            ref_audio=cfg.tts_ref_audio, language=cfg.target_language)
            synthesized = tts.synthesize_all(segments)
            retime = None
            if cfg.max_video_speed > 1.0 and video_duration:
                retime = plan_retime(
                    [(seg.start, seg.end) for seg, _ in synthesized],
                    [tts._duration(path) for _, path in synthesized],
                    video_duration,
                    max_speed=cfg.max_video_speed,
                )
                new_slots = [(map_time(retime, seg.start), map_time(retime, seg.end)) for seg, _ in synthesized]
                tts_results, start_times = tts.place_on_timeline(synthesized, slots=new_slots)
                print(f"[Retime] Video {video_duration:.1f}s -> {retime[-1].out_end:.1f}s")
            else:
                tts_results, start_times = tts.place_on_timeline(synthesized)
            tts_segments = [seg for seg, _ in tts_results]
            tts_paths = [path for _, path in tts_results]
            result.timings["tts"] = round(time.time() - step_started, 2)
            _progress(85, "Tổng hợp giọng xong.")

            # ── Bước 5: Ghép video ─────────────────────────────────────
            _progress(88, "Ghép audio vào video...")
            step_started = time.time()
            composer = VideoComposer()
            output_video = composer.compose(
                video_path=video_path,
                segments=tts_segments,
                tts_paths=tts_paths,
                original_volume=cfg.original_volume,
                video_duration=video_duration,
                start_times=start_times,
                retime=retime,
                content_end=max(
                    (start + tts._duration(path) for (_, path), start in zip(tts_results, start_times)),
                    default=None,
                ),
            )

            result.timings["compose"] = round(time.time() - step_started, 2)

            # Mốc từng câu trong video MỚI: lúc giọng đọc câu đó, hoặc mốc gốc
            # (đã quy đổi qua tua hình) với câu không tổng hợp được giọng.
            voiced = {
                id(seg): (start, start + tts._duration(path))
                for (seg, path), start in zip(tts_results, start_times)
            }
            to_out = (lambda t: map_time(retime, t)) if retime else (lambda t: t)
            result.play_timings = [
                voiced.get(id(seg), (to_out(seg.start), to_out(seg.end))) for seg in segments
            ]

            # ── Bước 6: Tạo phụ đề ────────────────────────────────────
            srt_path = None
            if cfg.subtitle_mode != "none":
                _progress(95, "Tạo file phụ đề...")
                srt_path = output_video.with_suffix(".srt")
                srt_segments = segments
                if retime:
                    # Hình đã tua: phụ đề theo đúng lúc giọng đọc câu đó.
                    srt_segments = [
                        Segment(start, start + tts._duration(path), seg.text, seg.translated)
                        for (seg, path), start in zip(tts_results, start_times)
                    ]
                segments_to_srt(srt_segments, mode=cfg.subtitle_mode, output_path=srt_path)

            # ── Hoàn thành ─────────────────────────────────────────────
            _progress(100, "✅ Hoàn tất!")
            result.output_video = output_video
            result.srt_path = srt_path
            result.segments = segments
            result.success = True

        except Exception as e:
            result.error = str(e)
            result.success = False
            _progress(0, f"❌ Lỗi: {e}")

        finally:
            result.elapsed_seconds = time.time() - t0
            if job_temp_dir is not None and job_temp_dir.exists():
                shutil.rmtree(job_temp_dir, ignore_errors=True)

        return result

    def synthesize_script(
        self,
        segments: List[Segment],
        progress_cb: Optional[ProgressCallback] = None,
    ) -> DubbingResult:
        """"Đọc kịch bản": đọc từng câu rồi nối thành một mp3 kèm SRT, không
        có video. `output_video` của kết quả là file mp3 đó."""
        from core.script_reader import assemble

        result = DubbingResult()
        t0 = time.time()
        _progress = self._progress_fn(progress_cb)

        job_temp_dir = None
        try:
            cfg = self.config
            job_temp_dir = TEMP_DIR / uuid.uuid4().hex
            job_temp_dir.mkdir(parents=True, exist_ok=True)

            if cfg.recorded_paragraphs:
                # Giọng tự thu (Xưởng kịch bản): cắt bản thu từng đoạn thành từng câu.
                from core.recorded_voice import synthesize_recorded

                _progress(10, f"Đang ghép giọng tự thu cho {len(segments)} câu...")
                synthesized = synthesize_recorded(segments, cfg.recorded_paragraphs, job_temp_dir / "recorded")
            else:
                _progress(10, f"Đang đọc {len(segments)} câu...")
                tts = TTSEngine(engine=cfg.tts_engine, voice=cfg.tts_voice, tts_dir=job_temp_dir / "tts",
                                ref_audio=cfg.tts_ref_audio, language=cfg.target_language)
                synthesized = tts.synthesize_all(segments)

            # Có ảnh minh hoạ thì còn các bước 75-95% (core/script_images.illustrate).
            _progress(70 if cfg.script_images != "none" else 90, "Ghép các câu thành một file âm thanh...")
            output_audio = cfg.output_dir / f"{uuid.uuid4().hex}_script.mp3"
            timings = assemble(synthesized, output_audio)
            voiced = {id(seg): timing for (seg, _), timing in zip(synthesized, timings)}
            # Câu không đọc được (kể cả qua giọng dự phòng) không có trong file.
            result.play_timings = [voiced.get(id(seg)) for seg in segments]

            srt_path = output_audio.with_suffix(".srt")
            segments_to_srt(
                [Segment(start, end, seg.text, seg.translated)
                 for (seg, _), (start, end) in zip(synthesized, timings)],
                mode="target", output_path=srt_path,
            )
            result.timings["tts"] = round(time.time() - t0, 2)

            output = output_audio
            if cfg.comic and timings:
                output = self._render_comic(segments, synthesized, timings, output_audio, job_temp_dir, _progress)
            elif cfg.script_images != "none" and timings:
                output = self._illustrate_script(synthesized, timings, output_audio, job_temp_dir, result, _progress)

            _progress(100, "✅ Hoàn tất!")
            result.output_video = output
            result.srt_path = srt_path
            result.segments = segments
            result.success = True

        except Exception as e:
            result.error = str(e)
            result.success = False
            _progress(0, f"❌ Lỗi: {e}")

        finally:
            result.elapsed_seconds = time.time() - t0
            if job_temp_dir is not None and job_temp_dir.exists():
                shutil.rmtree(job_temp_dir, ignore_errors=True)

        return result

    def _render_comic(self, segments, synthesized, timings, audio: Path, work_dir: Path, progress) -> Path:
        """Review truyện: ảnh người dùng tải lên + giọng đọc -> mp4. Lỗi thì hỏng cả job, vì mp3 trơn không dùng được."""
        from core.comic import render

        order = {id(seg): k for k, seg in enumerate(segments)}
        video = audio.with_suffix(".mp4")
        try:
            render([{"text": seg.translated or seg.text, "shots": self.config.comic["shots"][order[id(seg)]]}
                    for seg, _ in synthesized],
                   timings, {int(n): picture for n, picture in self.config.comic["pictures"].items()},
                   audio, video, work_dir / "comic", progress, language=self.config.target_language)
        except Exception:
            video.unlink(missing_ok=True)
            raise
        finally:
            audio.unlink(missing_ok=True)
        return video

    def _illustrate_script(self, synthesized, timings, audio: Path, work_dir: Path,
                           result: DubbingResult, progress) -> Path:
        """Thêm ảnh minh hoạ vào giọng đọc kịch bản, trả về mp4. Hỏng thì vẫn
        trả file mp3 kèm lời nhắn — không bỏ phí phần giọng đã đọc xong."""
        from core import shorts
        from core.script_images import illustrate

        video = audio.with_suffix(".mp4")
        sound = audio
        if shorts.wants_music(self.config.script_images, self.config.script_music):
            try:
                # background_music ở đây là bài người dùng tự tải lên (Video giải thích không qua nhánh này).
                sound = shorts.add_music(audio, work_dir / "voice_music.wav", self.config.background_music)
            except Exception as exc:  # thiếu nhạc vẫn ra được video, chỉ ghi lại
                print(f"[Nhạc nền] Không trộn được nhạc nền ({exc}), dùng giọng đọc trơn.")
        try:
            result.timings.update(illustrate(
                [(seg.translated or seg.text) for seg, _ in synthesized], timings, sound, video,
                work_dir / "images", self.config.script_images, progress,
                recap_style=self.config.recap_style, recap_pacing=self.config.recap_pacing,
                explainer_board=self.config.explainer_board,
                explainer_quality=self.config.explainer_quality, background_music=self.config.background_music,
                stickman_sound=self.config.stickman_sound, aspect=self.config.video_aspect,
            ))
        except Exception as exc:
            video.unlink(missing_ok=True)
            result.notice = f"Không tạo được ảnh minh hoạ: {exc}"
            return audio
        audio.unlink(missing_ok=True)
        return video

    def run(
        self,
        video_path: str | Path,
        progress_cb: Optional[ProgressCallback] = None,
    ) -> DubbingResult:
        """
        Chạy toàn bộ pipeline end-to-end, không dừng lại để duyệt — dùng cho
        CLI hay bất kỳ chỗ nào không cần bước duyệt transcript giữa chừng.
        Ghép kết quả của transcribe_and_translate() + synthesize_and_compose().

        Args:
            video_path:   Đường dẫn video đầu vào.
            progress_cb:  Hàm callback (percent, message) để cập nhật tiến trình.

        Returns:
            DubbingResult với thông tin kết quả.
        """
        first = self.transcribe_and_translate(video_path, progress_cb=progress_cb)
        if not first.success:
            return first

        second = self.synthesize_and_compose(video_path, first.segments, progress_cb=progress_cb)
        second.source_language_detected = first.source_language_detected
        second.translator_used = first.translator_used
        second.fallback_from = first.fallback_from
        second.elapsed_seconds += first.elapsed_seconds
        second.timings = {**first.timings, **second.timings}
        return second