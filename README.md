# Nora — AI video dubbing & script narration

Upload a video and get back a **dubbed** version (Vietnamese, English, Japanese, Chinese, Korean)
with subtitles — a smooth, continuous voice-over in the style of TikTok review videos, using a
free voice, an expressive AI voice, or a clone of your own voice. Or paste a script and get back
an mp3 narration, a **Manhwa recap video** with auto-generated illustrations, a stock-footage
video, or a 3Blue1Brown-style **animated explainer**. Admins also get the **Script Studio**: an
agent that plans a series, researches with real sources, writes scripts, remembers what earlier
episodes said, and publishes straight to YouTube.

**Live demo:** https://pnam1802--video-dubber-web.modal.run

## What it does

### Video dubbing

- **Automatic dubbing:** speech recognition, translation, voice synthesis and muxing back into
  the original video. An 11-minute video finishes in about 4–5 minutes with a free voice; Gemini
  voices take longer (about 10 minutes) because Gemini TTS is limited to 10 requests/minute.
- **Many language pairs:** source speech in English, Vietnamese, Japanese, Chinese, Korean (or
  auto-detect); target Vietnamese, English, Japanese, Chinese, Korean — including
  **Vietnamese → English**.
- **Natural translation for any genre** (films, stories, vlogs, lectures...): before translating,
  the LLM reads the whole transcript (summary + glossary of slang and proper names), so forms of
  address and names stay consistent across the video. Two styles: **Natural** or **Localized**
  (jokes and slang swapped for memes familiar in the target culture).
- **Review the dialogue before synthesis:** fix misheard or awkward lines, or re-translate a single
  line (still with whole-video context) — the voice and video are built from the approved version.
- **Many voices, with previews right in the form:**
  - Vietnamese default (VieNeu-TTS, open source): the **Nora** voice plus 6 built-in Vietnamese voices.
  - English default (Chatterbox-Turbo, open source): the storytelling **Narrator** voice plus one
    built-in female voice.
  - **Clone your own voice** (VieNeu for Vietnamese, Chatterbox for English) from 3–15 seconds of
    audio — upload a file or **record with the mic** on the page.
  - Free (edge-tts): HoaiMy, NamMinh, Vivienne, Seraphina (female), Florian (male); Aria/Guy for
    English targets.
  - Expressive (Gemini TTS): Leda (female), Charon (male) — suspenseful, emphasis that follows the content.
- **Continuous delivery:** whole sentences, short even pauses, no long silences; the last
  sentence is always read to the end (the final frame is held if needed).
- **Speed up the picture during silences** (on by default, up to 2×): Vietnamese is usually shorter
  than the source speech, so instead of leaving gaps the video is sped up to match the voice — the
  voice itself stays at natural speed.
- **Social-media loudness:** output is normalized to −14 LUFS like YouTube/TikTok.
- **Subtitles:** bilingual, target only, source only, or none; downloadable as `.srt`.

### Script narration

- Paste text (up to 20,000 characters, Vietnamese or English), pick a voice (cloned voices
  included), get a **continuous mp3 + SRT subtitles** — read verbatim, no translation.
- **Manhwa recap:** the LLM reads the whole script, builds a storyboard with fixed character
  designs, paints manhwa-style watercolor images (Z-Image-Turbo) roughly one every 6 seconds, and
  assembles a video with slow zoom over a blurred background. Choose the **Sunflower girl**
  (default) or **Dreamy** character style, with sample images to preview.
- **Stock footage:** matches Pixabay clips to each part of the narration — good for educational
  and how-to content. CPU only (enabled when `PIXABAY_API_KEY` is set).
- **Explainer video** (admin only): Manim animations — tokenization, attention, flow diagrams,
  code blocks... synced sentence by sentence to the narration, with per-series background music.

### Script Studio (admin only)

Where the AI explainer series for the YouTube channel are made, from idea to upload:

- **Plan a series** from a topic: title, tone, audience, episode list with goals and key points.
  Title and description can be edited at any time.
- **Every episode goes through 3 steps — write → translate → finalize:** the agent researches with
  Google Search (notes with **real sources**), writes an outline + Vietnamese script +
  self-check questions, reviews itself (technical errors, repeating earlier episodes, hard-to-read
  sentences), translates to English following the glossary, then finalizes the episode.
- **Series memory:** tone, glossary and summaries of finalized episodes go into every writing step —
  episode 7 knows which example episode 3 used to explain embeddings, and how "attention" was translated.
- **Daily ideas:** at 7 a.m. the agent reads AI news on the web (preferring Chinese sources such as
  机器之心, 量子位, Zhihu, Bilibili) and picks 3–6 ideas that fit the roadmap and don't duplicate
  existing episodes; every link is one it actually found. Hit **Search now** with your own topic,
  or turn an idea into a new episode.
- **Make the video inside the episode:** scene breakdown (each scene has a 15-second preview), pick
  an AI voice or **record your own voice** per paragraph with the mic, render Vietnamese and English videos.
- **Publish to YouTube:** connect the channel once, prepare the upload package (title, description,
  tags, chapters from the real narration timestamps, Vietnamese/English subtitles, auto-drawn
  thumbnail), upload, and add it to the series playlist (which can be created right in the Studio).
  Videos go up as private, with optional scheduled publishing.
- UI: series shown as a card grid with progress; each series has **Episodes / Ideas / Memory**
  tabs; each episode has **Overview / Script / Video / YouTube** tabs.

### Accounts & extras

- Login (including Google), password change, history with thumbnails, email notifications when a
  job needs review / finishes / fails, per-user quotas, and an admin dashboard with stats and user management.

## Demo

### Default Nora voice + picture speed-up

The 2.5-minute clip below (same clip as the voice comparison), **Nora** voice (VieNeu-TTS), picture
sped up during silences: the video is now **2:01**, with **0/26** pauses ≥ 0.5 s, and the voice at
natural speed (no sentence stretched). Without the speed-up the same clip has 21/26 pauses ≥ 0.5 s.

https://github.com/user-attachments/assets/567150fb-4758-4072-bada-550afae19ce2

File: [5_VieNeu_Nora_tua_hinh.mp4](demo/voices/5_VieNeu_Nora_tua_hinh.mp4)

### Voice comparison

The same 2.5-minute clip, translated with DeepSeek, continuous voice layout — only the voice differs
(each job is translated separately, so the wording may vary slightly). Watch the English original first:

| Video | Voice | Silences ≥ 0.8 s | Voice cost |
|---|---|---|---|
| [0_Goc_tieng_Anh.mp4](demo/voices/0_Goc_tieng_Anh.mp4) | **English original** | — | — |
| [1_Gemini_Leda_nu.mp4](demo/voices/1_Gemini_Leda_nu.mp4) | Gemini Leda (female) | 0 | ≈ $0.035 |
| [2_Gemini_Charon_nam.mp4](demo/voices/2_Gemini_Charon_nam.mp4) | Gemini Charon (male) | 4 | ≈ $0.033 |
| [3_Edge_HoaiMy_nu.mp4](demo/voices/3_Edge_HoaiMy_nu.mp4) | edge-tts HoaiMy (female) | 2 | Free |
| [4_Edge_Florian_nam.mp4](demo/voices/4_Edge_Florian_nam.mp4) | edge-tts Florian (male) | 4 | Free |

#### Original (English)

[▶ Watch the original](demo/voices/0_Goc_tieng_Anh.mp4)

#### Gemini Leda (female)

https://github.com/user-attachments/assets/7828d5d9-df73-46ab-b3ad-b27781d11006

#### Gemini Charon (male)

https://github.com/user-attachments/assets/d5559380-e327-43c0-ba26-4cd37f28e76a

#### edge-tts HoaiMy (female)

https://github.com/user-attachments/assets/1e4878cf-9b97-4537-b8cb-7934fdbe94c7

#### edge-tts Florian (male)

https://github.com/user-attachments/assets/44b4492c-fca9-4ca0-a7fc-d7be3dc0026b

> **Source:** excerpt 7:30–10:00 of *"Chap 6 — The Apocalypse Has Come"* from the **Manhwa
> Academy** channel. Copyright of the original content belongs to the channel and the comic's
> author. The excerpt is used only to illustrate dubbing quality for study / a university project,
> not commercially, and will be removed at the owner's request.

## Cost per video

API calls only (translation + voice), for an 11-minute video (~14,000 Vietnamese characters):

| Case | Translation | Voice | Total | Per video minute |
|---|---|---|---|---|
| **Cheapest** — DeepSeek off-peak + edge-tts | ≈ $0.004 | $0 | **≈ $0.004** | ≈ $0.0004 |
| DeepSeek peak hours + edge-tts | ≈ $0.0085 | $0 | **≈ $0.009** | ≈ $0.0008 |
| DeepSeek + Gemini TTS (Flash-Lite) | ≈ $0.0085 | ≈ $0.09 | **≈ $0.10** | ≈ $0.009 |
| **Most expensive** — DeepSeek fails, Gemini translation + Gemini TTS | ≈ $0.024 | ≈ $0.09 | **≈ $0.11** | ≈ $0.01 |

- **Compute** (Modal: GPU for recognition + CPU for voice/muxing) adds about **$0.015 / video**,
  not counting the always-on web container.
- DeepSeek peak hours: 01:00–04:00 and 06:00–10:00 UTC, Monday–Friday; half price outside them.
- **From 2027-01-01** Gemini TTS and `gemini-3.6-flash` double in price → the most expensive case
  becomes about $0.23/video. DeepSeek + edge-tts is unchanged.
- The real cost of each job is shown on the job page ("Compute cost", "Translation cost"). Bills:
  DeepSeek platform, [Google AI Studio](https://aistudio.google.com) → Billing, Modal → Usage.

## How to use

**Video dubbing**

1. Log in and pick a video (MP4, MOV, AVI, MKV, WEBM).
2. **Language:** check "Video language" (auto-detect by default), click a language card under "Translate to".
3. **Voice:** pick a voice card (click ▶ to preview). If you choose "Your voice", upload or record
   a sample right there.
4. "More options" (optional): subtitles, original audio level (0% by default), accuracy,
   translation style, picture speed-up; Whisper, translator and your own API keys are under
   "Technical settings".
5. Click **Start dubbing**. Once translation is done the job pauses at **Review dialogue** — edit
   lines if needed, then click **Confirm and generate voice**.
6. Download the video and subtitles from the result page; the transcript panel highlights the
   current line, click a line to seek.

**Script narration:** open **Script narration** in the sidebar, paste the text, pick language,
voice and character style, and start. The result (recap video or mp3 + SRT) appears in History
like a video job.

> The web UI is in Vietnamese.

---

# Technical details

## Pipeline

1. Extract audio with ffmpeg.
2. Speech recognition with Whisper (faster-whisper, falling back to openai-whisper), word-level
   timestamps, split into complete sentences. Vietnamese source audio always uses
   `large-v3-turbo` (smaller models hear "bà chị" as "3 chị" and the translation goes wrong).
3. **Comprehension:** the LLM reads the whole transcript, writes a summary + glossary of slang and
   names, stored on the job (`translation_notes`) so "re-translate this line" still has context.
   The translation prompt is also told the transcript is ASR output and may contain mishearings.
4. Batched translation with DeepSeek (default), falling back to Gemini then OpenAI; each batch
   carries the previously translated lines as context. Style `natural` or `localized`.
5. Pause for the user to review the dialogue.
6. Synthesize the voice (VieNeu / Chatterbox / edge-tts / Gemini TTS / gTTS) and lay it out
   continuously on the timeline.
7. Speed up the picture in silences (if enabled), mix the voice into the video with ffmpeg,
   normalize to −14 LUFS, export video + SRT.

Steps 1–4 run on a GPU container (T4), steps 6–7 on a CPU container (VieNeu/Chatterbox call their
own GPU containers) — see "Deploying on Modal".

## Voices

Two things decide whether a dub sounds "TikTok": reading **whole sentences** and reading **continuously**.

- **Word-level sentence splitting:** Whisper returns per-word timestamps and sentences are cut
  exactly at periods (only at commas past 12 seconds). Previously, merging by Whisper segment cut
  46/66 sentences in the middle, and the voice dropped its pitch as if a sentence ended mid-thought.
- **Continuous voice layout** ([`core/voice_timeline.py`](core/voice_timeline.py)): the next
  sentence starts as soon as the previous one ends (+0.25 s), and may start up to 2 s early; one
  global speed for the whole video so total Vietnamese speech matches the original speaking time,
  and sentences with room left read up to 10% slower. Voices never overlap. Measured on an
  11-minute video: silences ≥ 0.8 s went from 57 to 8.
- **Speed changes without distortion:** edge-tts re-synthesizes with its `rate` parameter;
  VieNeu/Gemini/gTTS use ffmpeg `atempo` on the existing audio (no extra API call). VieNeu is
  **never slowed down** (atempo stretching to ~0.79× sounds draggy), only sped up when a sentence
  overruns its frame.
- **Picture speed-up in silences** ([`core/video_retime.py`](core/video_retime.py), on by default):
  each sentence maps to a span of picture — from its start to the next sentence's start — which is
  sped up just enough for the Vietnamese sentence + a 0.25 s pause, at most 2×. The picture is
  never slowed; the intro before the first sentence is untouched. Speed is changed with **a single**
  piecewise `setpts` filter (decode once, keep source fps); the original audio is cut per span +
  `atempo` (pitch preserved) and concatenated; SRT timing follows the voice. Chap 6 clip (2:30):
  down to 2:01, pauses ≥ 0.5 s from 21/26 to 0/26, under 1 s extra muxing time. Output uses
  `+faststart` (plays while downloading). The `setpts` expression is built as a nested `if()` tree —
  a flat sum makes ffmpeg 5.1 on Modal fail with "Cannot allocate memory" from around 100 spans.
- **Never truncate the last sentence** ([`core/video_composer.py`](core/video_composer.py)): if the
  voice ends after the picture, `tpad` holds the last frame and `apad` extends the audio, plus
  0.6 s (`END_HOLD_SEC`).
- **−14 LUFS loudness** (`OUTPUT_LOUDNORM`): dubbed videos and narration mp3s both go through
  `loudnorm`, then a final stereo `aformat` because ffmpeg 5.1 can't pick a channel layout itself.
- **Broken audio guard:** TTS files abnormally short for their syllable count are regenerated
  (edge-tts sometimes returns a file with bytes but no sound).

| Engine | Voices | Cost | Notes |
|---|---|---|---|
| **VieNeu-TTS** (default, [open source, Apache 2.0](https://github.com/pnnbao97/VieNeu-TTS)) | **Nora** (female, default), Ngọc Huyền, Quỳnh Anh, Mỹ Duyên, Kim Thanh (female), Thiện Minh, Đức Trí (male), **Your voice** (clone) | Free (GPU only ≈ $0.01 / video) | Runs on its own T4 (`VoiceCloner`), reads the whole video in one pass: ≈ 25 s for 10 minutes of speech. Audio carries an AI watermark |
| **Chatterbox-Turbo** (English default, [open source, MIT](https://github.com/resemble-ai/chatterbox)) | **Narrator** (storytelling, default), built-in female voice, **Your voice** (clone) | Free (GPU only) | English only. Its own T4 container (`EnglishCloner`, torch 2.6, unlike Whisper/VieNeu); samples shorter than 5 s are looped |
| edge-tts | HoaiMy, NamMinh, Vivienne, Seraphina (female), Florian (male); Aria, Guy for English targets | Free | Vivienne/Seraphina/Florian are *Multilingual* voices that can read Vietnamese |
| Gemini TTS (`gemini-3.8-flash-lite-tts`) | Leda (female), Charon (male) | ≈ $0.09 / 10 min of speech (price through end of 2026) | Expressive via the `GEMINI_TTS_STYLE` instruction (per-language variants); 10 requests/minute on Tier 1 |
| gTTS | — | Free | Last-resort fallback |

VieNeu only reads Vietnamese and Chatterbox only reads English (`TTS_ENGINE_LANGUAGES`) — the form
and API reject engines that don't match the target language. If Gemini, VieNeu or Chatterbox fails,
that sentence falls back to edge-tts (a voice in the target language), then gTTS.

Each built-in voice has a preview file in `static/voices/<engine>/`, generated once with
`python scripts/make_voice_previews.py` (runs on Modal; pass an engine name to regenerate only that engine's voices).

**Voice cloning:** go to **Settings → Your voice** (or pick "Your voice" in the form), upload or
record 3–15 seconds of audio (clear speech, no background music), and confirm it is your voice or
that you have the speaker's consent. Each user has **one sample per language** — a clone keeps the
sample's accent, so a Vietnamese sample reading English sounds off: VieNeu clones from the
Vietnamese sample, Chatterbox from the English one (`CLONE_SAMPLE_LANGUAGE`).

The default **Nora** voice is also a clone, made from audio that VieNeu itself generated
([`core/voices/nora.wav`](core/voices/nora.wav)), not a real person. The English **Narrator** voice
is cloned from a 13.7 s sample ([`core/voices/narrator_en.wav`](core/voices/narrator_en.wav)) that
the project owner has the rights to use.

## Script narration

- [`core/script_reader.py`](core/script_reader.py): splits sentences by paragraph/punctuation
  (sentences over 250 characters are split further), synthesizes them and joins with 0.35 s pauses
  (0.9 s between paragraphs), exports a −14 LUFS mp3 + SRT. Limited to 20,000 characters
  (`SCRIPT_MAX_CHARS`); VIP and admin accounts get 100,000 (`SCRIPT_MAX_CHARS_UNLIMITED`). GPU
  voices are requested in batches so no single call reaches the 1800 s timeout of the cloners.
- [`core/script_images.py`](core/script_images.py): Gemini reads the whole script and builds a
  storyboard; character appearance is written **once** and inserted verbatim into every prompt so
  characters stay consistent; images change only at sentence boundaries. If Gemini fails, images
  are drawn directly from the narration.
- [`core/recap.py`](core/recap.py) — **Manhwa recap** mode (form default): 768×960 portrait images
  on a blurred background, about one every 6 seconds (max 150), slow zoom, 25 fps. A `grade()`
  post-process — lower brightness, more saturation, purple shadows / peach highlights, sharpening,
  bloom and sparkles — matches the sample images' look at no extra GPU cost.
- [`core/image_client.py`](core/image_client.py) calls `ImageGenerator` on Modal (L40S GPU):
  Z-Image-Turbo (Apache 2.0), about 3.2 s/image.
- [`core/explainer.py`](core/explainer.py) — **Explainer video** mode (admin only): 3Blue1Brown-style
  animation drawn with [Manim](https://www.manim.community/). Gemini (DeepSeek on failure) splits
  the script into ~8-second scenes and picks a preset layout for each, with on-screen text.
  "Drawn" layouts are preferred: tokenization, next-token probability chart, attention, a neural
  network with flowing signals, code blocks, timelines, big numbers, vector spaces, flow diagrams,
  comparisons, dialogues; text-only layouts (title, bullets, punchline) are capped at 1/4 of scenes.
  Elements appear exactly when the narration reaches the sentence that mentions them, and each scene
  fades into the next. The LLM only fills in data and generates no code: drawings are fixed in
  [`core/explainer_scene.py`](core/explainer_scene.py). Each scene renders in its own `manim`
  process and is trimmed to the exact frame count of its narration. Text uses Be Vietnam Pro, code
  uses JetBrains Mono (both OFL, `core/fonts/`). CPU only (~35–90 s to render a 7 s scene, same at
  720p or 1080p; 3 scenes in parallel — `EXPLAINER_WORKERS`). Optional per-series background music
  (uploaded by the user): looped to length, quiet, ducked under the voice (sidechain).
- [`core/stock_footage.py`](core/stock_footage.py) — **Stock footage** mode: Gemini (DeepSeek on
  failure) splits the script into ~5-second scenes and writes 2–3 keyword phrases describing
  *concrete visuals* ("person writing checklist", not "discipline"), searches Pixabay (24 h cache
  per the API terms), downloads the 1280×720 version to the volume for reuse, trims/loops each clip
  to fit its scene and concatenates. CPU only.
- **Hand-coded scenes per episode** ([`core/episodes/`](core/episodes/README.md)): an episode that
  needs its own visuals gets an `sXeYY.py` module with a `BOARD` (start sentence → draw function)
  and Manim functions that receive per-sentence timestamps (`sc.at(i)`), sharing building blocks in
  `_kit.py`, plus a `thumbnail()` function for YouTube. Episodes so far: s1e01, s1e02, s3e01,
  s4e01, s5e01. Preview locally without spending Modal credit:
  `python scripts/preview_episode.py s1e01 [--only scene_name | --board | --thumb --lang en]`.
- Older image modes (`none`, `few`, `scenes`, `manga`) are still accepted via API/CLI when sent
  explicitly. If image generation fails, the job still completes with the mp3 and reports why.

## Script Studio

- [`core/studio.py`](core/studio.py) — LLM logic with no database access (dicts in, dicts out,
  testable without Flask). Steps: `plan_series` → `research` (Gemini + Google Search, sources
  kept) → `write_script` → `review_script` → `translate` → `wrap_up`. DeepSeek if Gemini fails.
  Scripts target 1,100–1,500 words (~8–10 minutes of narration), up to 30 episodes per series.
- **Memory** lives in the `Series` table (tone, glossary) and `Episode` (summary of each finalized
  episode), assembled by `memory_context()` for every writing step — independent of any chat
  session. A series of a few dozen episodes still fits Gemini's context, so no vector search yet.
- [`core/ideas.py`](core/ideas.py) — a two-step agent: `search` (Gemini with Google Search writes
  notes with real web sources) then `pick` (chooses ideas and may only reference the previous
  step's sources by index, so it can't invent links). Runs daily via
  `modal.Cron("0 7 * * *", timezone="Asia/Ho_Chi_Minh")` (`daily_ideas` in `modal_app.py`), saved to the `Idea` table.
- [`app/studio.py`](app/studio.py) — the `/quan-tri/xuong-kich-ban` page and `/api/studio/...` API.
  Every LLM step runs in the background (`Composer.run_studio` on Modal, a thread locally) because it
  can exceed the web's 150 s limit; the page polls `Series.task` / `Episode.task`.
- [`core/recorded_voice.py`](core/recorded_voice.py) — self-recorded voice: one recording per
  script paragraph, split into sentences at breath pauses (ffmpeg `silencedetect`, choosing the
  silence nearest the position estimated from character counts) so subtitles and visuals still
  line up per sentence, then mixed through the same path as AI voices.
- [`core/youtube.py`](core/youtube.py) + [`app/youtube.py`](app/youtube.py) — YouTube Data API v3
  called directly with `requests`. One-time "offline" OAuth; the refresh token is stored encrypted
  in the DB (Fernet, key derived from `FLASK_SECRET_KEY`). Uploads the video, attaches subtitles
  (`captions.insert`), sets the thumbnail, adds to a playlist. API uploads from an unaudited Google
  Cloud project are locked to private, so uploads default to `private` (with `publishAt` when
  scheduled). Requires YouTube Data API v3 enabled, the redirect URI
  `.../quan-tri/youtube/callback`, and the scopes `youtube.upload` and `youtube.force-ssl`.

## Tech stack

- Python 3.12, ffmpeg/ffprobe
- faster-whisper (openai-whisper fallback) + torch
- DeepSeek / OpenAI (openai SDK), Gemini (google-genai)
- VieNeu-TTS, Chatterbox-Turbo, edge-tts, Gemini TTS, gTTS, pydub
- Z-Image-Turbo (images), Pillow (recap/manga frames), Manim (explainer videos)
- Pixabay API (stock clips), YouTube Data API v3, Gemini + Google Search (research, ideas)
- Flask, SQLAlchemy, Alembic; Postgres (Neon) on Modal
- Modal (T4 + L40S GPUs + CPU), Tailwind CSS

## Project layout

	app/                Flask application package
	  __init__.py       create_app() factory
	  models.py         User, Job, TranscriptSegment, Series, Episode, Idea
	  auth.py, oauth.py login / sign-up / Google / password change
	  main.py           main pages, file serving, /healthz
	  api.py            upload, script narration, progress, dialogue review, voice samples
	  jobs.py           job dispatch (local thread / Modal), progress written to the DB
	  voices.py         stores / validates users' clone samples
	  admin.py          stats, user management, system status
	  studio.py         Script Studio: pages, API, background agent steps
	  youtube.py        YouTube channel connection (OAuth)
	  permissions.py    require_role / require_admin
	  storage.py        Volume sync (commit / reload)
	  quota.py          per-user quotas
	  mailer.py         job status emails
	  cli.py            flask create-admin, flask set-role
	  errors.py         uniform JSON/HTML errors
	  extensions.py     shared Flask extensions (db, login, rate limiter...)
	  legal.py          privacy policy and terms of use
	core/               pipeline (no Flask dependency)
	  pipeline.py       orchestrates the two dubbing phases + script narration
	  transcriber.py    Whisper + word-timestamp sentence splitting
	  translator/       DeepSeek, Gemini, OpenAI (shared llm_common.py: comprehension, styles)
	  tts_engine.py     VieNeu, Chatterbox, edge-tts, Gemini TTS, gTTS + speed changes
	  vieneu_client.py  calls VieNeu-TTS (VoiceCloner GPU container)
	  chatterbox_client.py calls Chatterbox-Turbo (EnglishCloner GPU container)
	  voice_timeline.py continuous voice layout on the timeline
	  video_retime.py   speeds up the picture in silences to match the voice
	  video_composer.py mixes the voice into the video with ffmpeg, loudness normalization
	  script_reader.py  script → mp3 + SRT
	  script_images.py  storyboard + illustrations for a script
	  recap.py, manga.py Manhwa recap video / manga pages
	  image_client.py   calls Z-Image-Turbo (ImageGenerator GPU container)
	  stock_footage.py  stock-footage video from Pixabay clips
	  explainer.py      explainer videos (Manim); explainer_scene.py holds the shared layouts
	  episodes/         hand-coded Manim scenes per episode (sXeYY.py + script sXeYY_vi.txt)
	  studio.py         series-writing agent (plan, research, write, review, translate, finalize)
	  ideas.py          daily idea-finding agent
	  recorded_voice.py self-recorded voice: splits each paragraph recording into sentences
	  youtube.py        uploads video, subtitles, thumbnail, playlist to YouTube
	  fonts/            Be Vietnam Pro, JetBrains Mono (OFL)
	  voices/           sample files for the Nora and Narrator voices
	  voice_previews.py preview sentence for each voice
	config/settings.py  settings, read from environment variables
	utils/              ffmpeg runner with timeouts, audio / subtitle / file helpers
	scripts/            make_voice_previews.py — generates voice preview files
	                    preview_episode.py — previews an episode's hand-coded scenes locally
	                    stock_video_demo.py — local stock-footage prototype (edge-tts + Pixabay)
	static/voices/      per-voice preview files
	assets/             Tailwind source, Blender file for the landing-page hero
	demo/               demo videos (see Demo)
	migrations/         Alembic
	tests/              pytest suite
	modal_app.py        Modal deployment definition
	wsgi.py             WSGI entry point

## Local setup

Requirements: Python 3.10+, ffmpeg and ffprobe on PATH.

	pip install -r requirements.txt
	copy .env.example .env
	flask --app wsgi db upgrade
	flask --app wsgi create-admin

Set `DEEPSEEK_API_KEY` in `.env` (the default translator). `GEMINI_API_KEY` enables Gemini fallback
translation and Gemini TTS voices; `OPENAI_API_KEY` is the last fallback. The default database is
SQLite at `data/database.db`; set `DATABASE_URL` to a Postgres URL for production (required on Modal).

Run the web app (dev):

	python wsgi.py

Production (waitress):

	set APP_ENV=production
	set FLASK_SECRET_KEY=<random hex>
	waitress-serve --listen=0.0.0.0:8000 wsgi:app

`APP_ENV=production` requires `FLASK_SECRET_KEY`. Generate one with
`python -c "import secrets; print(secrets.token_hex(32))"`. `GET /healthz` returns 200 when the
database, ffmpeg and ffprobe are all available, 503 otherwise.

CLI (DeepSeek by default, key from `DEEPSEEK_API_KEY`):

	python cli.py path/to/video.mp4
	python cli.py path/to/video.mp4 --translator gemini --gemini-api-key AIza...
	python cli.py path/to/video.mp4 --translator openai --openai-api-key sk-...

Output goes to `data/outputs/*_dubbed.mp4` and `data/outputs/*_dubbed.srt`. The first run is slower
because the Whisper model has to be downloaded.

Run the tests (no torch/whisper needed):

	pip install -r requirements-dev.txt
	pytest

After changing Tailwind classes in the templates or JS, rebuild the stylesheet and commit
`static/css/app.css` (a test checks that it is up to date):

	npm install
	npm run build:css

## Deploying on Modal

```
     Browser
        │  upload / poll
        ▼
┌──────────────────────┐ spawn() ┌──────────────────────────┐
│  Web · CPU           │────────▶│  Dubber · GPU T4         │  phase 1:
│  @modal.wsgi_app()   │         │  Whisper loaded once     │  recognition + translation
│  min_containers=1    │         └────────────┬─────────────┘
│                      │ spawn() ┌──────────────────────────┐
│                      │────────▶│  Composer · CPU          │  phase 2:
└──────────┬───────────┘         │  region="us"             │  voice + muxing
           │                     └────────────┬─────────────┘
           ▼                                  ▼ progress / files
   ┌───────────────────┐              ┌────────────────────────┐
   │ Postgres (Neon)   │◀─────────────│ Modal Volume           │
   │ user · job · quota│              │ video, srt, model cache│
   └───────────────────┘              └────────────────────────┘
```

Everything is declared in [`modal_app.py`](modal_app.py): the web container (CPU) wraps Flask with
`@modal.wsgi_app()`; phase 1 (recognition + translation) runs on `Dubber` — `@app.cls(gpu="T4")`
with `@modal.enter()` loading models once; phase 2 (voice + muxing) runs on `Composer` — a **CPU**
container (`cpu=1.0`, `region="us"`), since this step doesn't use the GPU (it waits on the network
+ ffmpeg). Splitting them cut compute cost for an 11-minute video from ≈ $0.051 to ≈ $0.015. All
containers share one Volume for files and one Postgres for progress.

The other heavy models each get their own GPU container (different Python environments, started on
demand, `max_containers=1`, shut down after 60 s idle):

| Container | Hardware | Job |
|---|---|---|
| `Dubber` | T4 | Whisper + translation (phase 1) |
| `Composer` | CPU | voice, muxing, script narration (phase 2), Script Studio agent steps |
| `VoiceCloner` | T4 | VieNeu-TTS (Vietnamese, voice cloning) |
| `EnglishCloner` | T4 | Chatterbox-Turbo (English, voice cloning) |
| `ImageGenerator` | L40S | Z-Image-Turbo images for script narration |
| `daily_ideas` | CPU | 7 a.m. cron (Vietnam time): finds new ideas for each series |

Three Modal constraints drive the whole design:

| Constraint | Consequence |
|---|---|
| Ephemeral containers, run in parallel | No SQLite or on-disk `data/outputs` → hosted Postgres + Volume |
| Web endpoints are cut off at **150 s** | No SSE. Standard pattern: `spawn()` returns a call id → client polls |
| Billed per container-second (cold starts included) | `max_containers`, per-user quotas and cold-start tuning are mandatory |

One-time setup:

	pip install modal
	modal setup
	modal volume create dubber-data
	modal volume create dubber-models
	modal secret create video-dubber \
	    APP_ENV=production \
	    FLASK_SECRET_KEY=<random hex> \
	    DATABASE_URL=postgresql://... \
	    JOB_RUNNER=modal \
	    DATA_DIR=/data \
	    DEEPSEEK_API_KEY=... \
	    GEMINI_API_KEY=...

Optional secret entries: `GOOGLE_CLIENT_ID` / `GOOGLE_CLIENT_SECRET` (Google login and YouTube
connection), `PIXABAY_API_KEY` (stock footage), `SMTP_*` + `APP_BASE_URL` (job emails).

Every deploy:

	modal run modal_app.py::migrate     # flask db upgrade on Postgres
	modal deploy modal_app.py

Logs: `modal app logs video-dubber`.

### How the web app and workers talk

| | Mechanism |
|---|---|
| Dispatch | The web calls `Dubber().run.spawn(...)` (phase 1) / `Composer().run_phase2.spawn(...)` (phase 2) and stores `call.object_id` in `Job.modal_call_id` |
| Files | Everything mounts the `dubber-data` Volume at `/data`; writers `commit()`, readers `reload()` |
| Progress | Workers write straight to Postgres, the web only reads the DB — no Redis needed |
| Cancel | `modal.FunctionCall.from_id(call_id).cancel()` |
| Tracking | The client polls `GET /api/progress/<id>`; no HTTP request ever hits the 150 s limit |

Running locally is unchanged: `JOB_RUNNER` defaults to `thread`, jobs run in a background thread
of the web process and never touch Modal.

## Modal cost & accounts

- A student/academic account works fine for this project. Modal has a credit program for
  academics (see `modal.com/academics`), and new accounts get some free credit.
- Using GPUs requires a payment method on file, even with credit remaining.
- Set `max_containers` and a spending limit **before** opening the app to outsiders — one job
  failing in a loop or one user mass-uploading is enough to burn all the credit.
- If you plan to use it beyond study, read the academic credit program's terms carefully.

## Roadmap

### Phase 0 — Minimum safety ✅ (done)

- [x] Require `FLASK_SECRET_KEY` when `APP_ENV=production`, fail fast at startup
- [x] `SESSION_COOKIE_SECURE / HTTPONLY / SAMESITE` + 7-day sessions
- [x] `CSRFProtect` on every form (login, register, logout, upload)
- [x] Error handlers return JSON for `/api/*`, handle 413 payload too large
- [x] `GET /healthz` checks database + ffmpeg + ffprobe
- [x] Pin all of `requirements.txt`, add `Flask-WTF` and `waitress`

### Phase 1 — Data foundation ✅ (done)

- [x] Split `app.py` into an `app/` package with a `create_app()` factory and blueprints
- [x] Flask-Migrate + baseline migration (`migrations/versions/e05f1aec0495_*.py`)
- [x] `User`: add `role`, `is_active`, `created_at`
- [x] `Job`: add `status, progress, message, error, source_filename, file_size, translator_engine, tts_engine, whisper_model, duration_sec, elapsed_sec, segment_count, started_at, finished_at`
- [x] Drop the in-memory `JOBS` dict — state is read/written straight from the DB; unfinished jobs are marked `interrupted` on restart
- [x] CLI `flask create-admin` and `flask set-role`
- [x] Postgres support via `DATABASE_URL` (auto-rewrites `postgres://` → `postgresql+psycopg://`)
- [x] Add a `modal_call_id` column to `Job`

### Phase 2 — Pipeline on Modal GPUs ✅ (done, except R2)

- [x] `modal_app.py`: image (apt `ffmpeg` + requirements), `modal.Secret`, 2 `modal.Volume`s
- [x] Flask wrapped in `@modal.wsgi_app()` on a CPU container
- [x] Pipeline as `@app.cls(gpu="T4")` + `@modal.enter()` loading models once
- [x] Model cache on the Volume via `HF_HOME` / `XDG_CACHE_HOME`
- [x] `spawn()` → store `modal_call_id`; the GPU writes progress to Postgres; cancel via `FunctionCall.cancel()`
- [x] Configurable `DATA_DIR` pointing at the Volume mount
- [x] **Latency:** parallel TTS (`ThreadPoolExecutor`, `TTS_CONCURRENCY=8`) — 68.5 s → 6.1 s
- [x] **Latency:** `faster-whisper` as default backend, openai-whisper as fallback — 1.6–1.95× faster
- [x] `timeout=` on every ffmpeg/ffprobe call via `utils/proc.py` (`FFMPEG_TIMEOUT`, `FFPROBE_TIMEOUT`)
- [x] Retry with backoff for OpenAI/Gemini translation batches (`LLM_MAX_RETRIES`), transient errors only
- [x] **Automatic translator fallback** (DeepSeek → Gemini → OpenAI, first engine with a key) when one
      fails — a model change or rate limit no longer kills the whole job. (MarianMT used to be the fallback
      before multi-language support; it is now hidden from users because it only translates EN→VI.)
- [x] **Per-step timing** (`extract/transcribe/translate/tts/compose_sec`) — replaces manual stopwatch timing
- [x] **Queue position** in `/api/progress` while a job waits for a GPU container
- [x] Split phase 2 onto a CPU `Composer` container — compute cost per 11-minute video ≈ $0.051 → ≈ $0.015
- [ ] Push outputs to R2 + presigned URLs (currently served from the shared Volume — works, but every view goes through the web container)
- [x] **Deployed and verified for real** — https://pnam1802--video-dubber-web.modal.run
- [x] Two-way Volume sync: the web `commit()`s after saving uploads and `reload()`s when serving results (`app/storage.py`)

Real production run (86 s video, Whisper base + MarianMT + edge-tts):

| | GTX 1650 (local) | **T4 (Modal, warm container)** |
|---|---|---|
| Pipeline time | 63.2 s | **13.1 s** |
| Total including upload | — | 30.0 s |

### Phase 3 — API v1

- [ ] `/api/v1` blueprint returning plain JSON, Jinja templates kept in parallel
- [ ] `POST /auth/login|logout|register`, `GET /me`
- [ ] `POST /jobs` (202 + call id), paginated + filtered `GET /jobs`, `GET /jobs/<id>`, `DELETE`, `POST /jobs/<id>/cancel`
- [ ] Polling with backoff instead of SSE
- [ ] `GET /config` returning available engines/models (remove the hard-coded duplicates in the backend and templates)
- [ ] `GET /stats` for a dashboard
- [ ] Uniform error shape `{error, code, detail}`

### Phase 4 — Permissions & quotas ✅ (done)

- [x] `require_role()` in `app/permissions.py`, applied to every admin endpoint
- [x] Admin API: `GET /api/admin/users`, `PATCH /api/admin/users/<id>` (change role, disable, per-user quotas), `GET /api/admin/stats`
- [x] `GET /api/usage` so users can see their own usage
- [x] Per-user quotas: jobs/day, GPU seconds/day, storage — admins are unlimited
- [x] Quotas checked **before** writing files, using `Content-Length`
- [x] Flask-Limiter on login / register / upload
- [x] `ProxyFix` so rate limiting counts real client IPs instead of the Modal proxy's
- [x] `Job.estimated_cost_usd` + `User.quota_jobs_per_day`, migration `07861866bba4`

Default quotas (override with environment variables):

| Variable | Default | Meaning |
|---|---|---|
| `QUOTA_JOBS_PER_DAY` | 10 | Jobs per 24 hours |
| `QUOTA_GPU_SECONDS_PER_DAY` | 1800 | Total GPU seconds per 24 hours |
| `QUOTA_STORAGE_MB` | 5120 | Storage held by result videos |
| `GPU_COST_PER_SECOND` | 0.000164 | T4 unit price used for estimates |

> **`estimated_cost_usd` is a lower bound, not a bill.** It only counts pipeline run time.
> Modal also bills idle time after a job, cold starts, CPU, RAM and the web container — the
> real cost is several times higher. Use it to compare users and videos; for real numbers run
> `modal environment billing report`.

### Phase 5 — React frontend

- [ ] Vite + React + TypeScript + TanStack Query, static build served by Flask (same origin, no CORS)
- [ ] Auth flow + protected routes
- [ ] Drag-and-drop upload with real progress (XHR)
- [ ] Job page: polling, video preview, presigned-URL downloads, cancel
- [ ] History: filter, paginate, delete
- [ ] Dashboard: jobs per day, success rate, processing time, popular engines, GPU-seconds spent
- [ ] Admin pages, then remove the old `templates/` and `static/`

### Phase 6 — Deployment & operations (partly done)

- [ ] Separate dev/prod Modal apps, each with its own Secret
- [x] `flask db upgrade` runs as a Modal function before each deploy (`modal run modal_app.py::migrate`)
- [x] `min_containers=1` for the web container
- [x] `max_containers` on every GPU container + spending limit
- [ ] Custom domain, spending alerts
- [ ] Structured logging + request ids instead of `print()`, Sentry
- [ ] R2 file lifecycle, Postgres backups, remove the 2 `.mp4` files from git

### Phase 7 — Tests & CI ✅ (done)

- [x] **535 pytest tests** in `tests/`
- [x] API tests with the Flask test client, a fresh SQLite DB per test
- [x] Unit tests for the Flask-free core: translator fallback, external-command timeouts, API retries
- [x] GitHub Actions: run migrations on an empty DB, then the tests, on every push
- [x] `requirements-dev.txt` is enough to run the tests **without torch/whisper** — CI finishes in about a minute
- [ ] `modal run` smoke test with a 5-second video (nightly; costs GPU so not on every PR)

The suite also covers easy-to-miss security cases: other users can't view, cancel or delete your
jobs; an unverified Google email can't take over an account; quotas block uploads before anything
is written to disk.

## Latency optimizations & measurements

Ordered by improvement per unit of effort. The first two **don't depend on Modal**:

| Bottleneck | Fix | Notes |
|---|---|---|
| ~~Slow Whisper~~ ✅ **done** | `core/transcriber.py` has 2 backends; the default `WHISPER_BACKEND=auto` prefers faster-whisper (CUDA `float16`, CPU `int8`) and falls back to openai-whisper if it can't initialize | Measured **1.6–1.95×** on recognition (not the advertised 3–4×, possibly due to the 4 GB GPU) |
| ~~Sequential TTS calls~~ ✅ **done** | `synthesize_all()` runs in parallel with a `ThreadPoolExecutor`, 8 threads by default (`TTS_CONCURRENCY`) | Measured **68.5 s → 6.1 s**. Whole pipeline 114.2 s → 49.4 s |
| GPU container cold start | `@modal.enter()` loads models + Volume cache; a longer `scaledown_window` keeps containers warm between jobs | Model load time is billed too |
| ~~Web cold start~~ ✅ **done** | `min_containers=1` for the (cheap, CPU) web container | Removes the first-visit delay |
| Heavy imports + init | Enable Modal memory snapshots for imports/loading weights into RAM | Check whether the current version can snapshot GPU state |
| Sequential translation batches | Run a few translation batches in parallel (Gemini/OpenAI handle it) | Local Marian is GPU-bound and can't parallelize much |

### Real measurements (2026-08-29)

86 s video, Whisper `base`, MarianMT, edge-tts, dev machine: **GTX 1650 laptop, 4 GB VRAM**.

**Parallel TTS** — two back-to-back runs on the same machine:

| Step | Sequential | Parallel, 8 threads |
|---|---|---|
| Whisper | 26.3 s | 26.3 s |
| Translation (Marian) | 16.1 s | 14.1 s |
| TTS (11 segments) | **68.5 s** | **6.1 s** |
| ffmpeg mux | 2.0 s | 2.0 s |
| **Total** | **114.2 s** | **49.4 s** |

**faster-whisper vs openai-whisper** — recognition step only, three measurements:

| Condition | openai-whisper | faster-whisper | Ratio |
|---|---|---|---|
| Standalone, model freshly downloaded | 14.2 s | 7.3 s | 1.95× |
| Standalone, model cached | 11.1 s | 6.4 s | 1.73× |
| Inside the pipeline, machine hot | 65.9 s | 40.5 s | 1.63× |

> **Caveat on these numbers:** the dev machine is a 4 GB laptop GPU that throttles noticeably
> after a few consecutive runs — the same configuration gave 49.4 s cold and 125.5 s after many
> runs. **Only trust comparisons measured back to back**; don't compare totals from runs far
> apart. Numbers worth using for GPU choice come from Modal, where each job gets its own container.
>
> The parallel TTS gain also depends on segment length: with a few very short segments (~1 s)
> parallelism is no faster, even slightly slower due to thread overhead.

faster-whisper also segments slightly differently (12 segments instead of 11 on the same video),
with equivalent recognition content.

GPU choice: Whisper `base`/`small` run comfortably on a **T4** or **L4**. Only move to A10G/A100
if you really need `large` — much more expensive and not proportionally faster for small models.

## Old demo (MarianMT, before LLM translation)

The first-generation dub: translated with MarianMT (a custom fine-tuned EN→VI model), edge-tts voice
placed at each Whisper segment's timestamp. MarianMT is now hidden from users — it silently
mistranslates non-English sources and can't translate into Japanese/Chinese/Korean; the code is
kept for reference.

### Original video

https://github.com/user-attachments/assets/458dfa22-e69a-4aa6-b86b-cb6ddb3e952f

### Dubbed (MarianMT)

https://github.com/user-attachments/assets/3c90c685-9d6f-4107-a983-cd66ad8e9376

## Notes on demo videos in the repo

- Videos over 100 MB should use Git LFS or be attached to GitHub Releases.
- To play a video inline in the README: drag it into a GitHub editor box to get a
  `user-attachments` link, and put the link on its own line.
- `demo/` is not baked into the Modal image (see `SOURCE_IGNORE` in `modal_app.py`).
