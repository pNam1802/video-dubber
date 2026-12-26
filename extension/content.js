// Nora trên YouTube: đọc "Bản chép lời" của video, gửi về máy chủ Nora để dịch + đọc,
// rồi phát giọng khớp theo video đang xem. Không tải video.
(function () {
  const wait = function (ms) { return new Promise(function (r) { setTimeout(r, ms); }); };
  const call = function (msg) { return chrome.runtime.sendMessage(msg); };
  const videoId = function () { return location.pathname === "/watch" ? new URLSearchParams(location.search).get("v") : null; };

  let run = 0;            // tăng khi đổi video: việc đang dở của video cũ tự dừng
  let clips = [];         // [{start, end, text, audio}]
  let on = false, playing = null, timer = null, originalVolume = null;

  // ── Giao diện ────────────────────────────────────────
  const panel = document.createElement("div");
  panel.id = "nora-panel";
  panel.innerHTML =
    '<button type="button">Nghe tiếng Việt</button><div class="nora-status" role="status" hidden></div>' +
    '<label hidden>Tiếng gốc <input type="range" min="0" max="60" value="12"></label>' +
    '<label hidden>Hiện phụ đề Việt <input type="checkbox" checked></label>';
  const button = panel.querySelector("button"), status = panel.querySelector(".nora-status");
  const duck = panel.querySelector("input[type=range]"), showText = panel.querySelector("input[type=checkbox]");
  const caption = document.createElement("div");
  caption.id = "nora-caption";
  document.body.append(panel);

  function say(text, isError) {
    status.textContent = text || "";
    status.hidden = !text;
    status.classList.toggle("nora-error", Boolean(isError));
  }

  // ── Bản chép lời ─────────────────────────────────────
  const ROWS = "ytd-transcript-segment-renderer, transcript-segment-view-model";

  function parseRow(row) {
    const lines = row.innerText.split("\n").map(function (s) { return s.trim(); }).filter(Boolean);
    if (!/^\d+(:\d\d)+$/.test(lines[0] || "")) return null;
    const start = lines[0].split(":").reduce(function (sum, n) { return sum * 60 + Number(n); }, 0);
    // Dòng 2 có thể là nhãn cho trình đọc màn hình: "1 phút, 7 giây".
    const rest = lines.slice(lines.length > 2 && /^\d+ \D{2,12}(,? *\d+ \D{2,12})*$/.test(lines[1]) ? 2 : 1);
    return { start: start, text: rest.join(" ").replace(/\s+/g, " ") };
  }

  async function readTranscript() {
    let rows = document.querySelectorAll(ROWS);
    if (!rows.length) {
      const expand = document.querySelector("#description #expand, tp-yt-paper-button#expand");
      if (expand) expand.click();
      let open = null;
      for (let i = 0; i < 20 && !open; i++) {
        open = document.querySelector("ytd-video-description-transcript-section-renderer button");
        if (!open) await wait(300);
      }
      if (!open) throw new Error("Video này không có bản chép lời nên chưa nghe tiếng Việt được.");
      open.click();
      for (let i = 0; i < 40 && !rows.length; i++) { await wait(300); rows = document.querySelectorAll(ROWS); }
    }
    let count = -1;       // đợi danh sách nạp xong
    while (count !== rows.length) { count = rows.length; await wait(500); rows = document.querySelectorAll(ROWS); }
    const cues = Array.from(rows).map(parseRow).filter(function (c) { return c && c.text; });
    if (!cues.length) throw new Error("Không đọc được bản chép lời của video này.");
    const close = document.querySelector('ytd-engagement-panel-section-list-renderer[visibility="ENGAGEMENT_PANEL_VISIBILITY_EXPANDED"] #visibility-button button');
    if (close) close.click();
    return cues;
  }

  // ── Chuẩn bị giọng ───────────────────────────────────
  async function prepare() {
    const mine = ++run, id = videoId(), video = document.querySelector("#movie_player video");
    button.disabled = true;
    say("Đang đọc bản chép lời...");
    try {
      const cues = await readTranscript();
      let job = await call({ path: "/dub", body: { video_id: id, duration: video.duration, cues: cues } });
      while (!job.error && !job.clips) {
        if (mine !== run) return;
        say(job.message);
        await wait(1500);
        job = await call({ path: "/dub/" + id });
      }
      if (job.error) throw new Error(job.error);
      const loaded = [];
      for (const clip of job.clips) {
        const file = await call({ path: clip.audio, audio: true });
        if (mine !== run) return;
        if (file.error) throw new Error(file.error);
        const bytes = Uint8Array.from(atob(file.base64), function (c) { return c.charCodeAt(0); });
        loaded.push({ start: clip.start, end: clip.end, text: clip.text,
                      audio: new Audio(URL.createObjectURL(new Blob([bytes], { type: "audio/mpeg" }))) });
        say("Đang nạp giọng... " + loaded.length + "/" + job.clips.length);
      }
      clips = loaded;
      turn(true);
    } catch (err) {
      if (mine === run) say(err.message, true);
    } finally {
      if (mine === run) button.disabled = false;
    }
  }

  // ── Phát khớp video ──────────────────────────────────
  function stopClip() {
    if (playing) playing.audio.pause();
    playing = null;
  }

  function tick() {
    const player = document.querySelector("#movie_player"), video = player && player.querySelector("video");
    if (!video) return;
    if (player.classList.contains("ad-showing")) { stopClip(); caption.textContent = ""; return; }
    if (caption.parentElement !== player) player.append(caption);
    video.volume = duck.value / 100;
    const t = video.currentTime;
    const clip = clips.find(function (c) { return t >= c.start && t < c.end; }) || null;
    caption.textContent = clip && showText.checked ? clip.text : "";
    if (video.paused || video.readyState < 3) { if (playing) playing.audio.pause(); return; }
    if (clip !== playing) {
      stopClip();
      playing = clip;
      if (clip) clip.audio.currentTime = Math.max(0, t - clip.start);
    }
    if (!clip) return;
    const audio = clip.audio;
    audio.playbackRate = video.playbackRate;
    // Người xem tua trong cùng một câu, hoặc video khựng: kéo giọng về đúng chỗ.
    if (Math.abs(audio.currentTime - (t - clip.start)) > 0.6 && !audio.ended) audio.currentTime = Math.max(0, t - clip.start);
    if (audio.paused && !audio.ended) audio.play().catch(function () { say("Bấm vào trang một lần để bật tiếng.", true); });
  }

  function turn(value) {
    const video = document.querySelector("#movie_player video");
    if (value && !on && video) originalVolume = video.volume;
    if (!value && on && video && originalVolume !== null) video.volume = originalVolume;
    on = value;
    clearInterval(timer);
    stopClip();
    caption.textContent = "";
    if (on) timer = setInterval(tick, 100);
    button.textContent = on ? "Tắt giọng Việt" : "Nghe tiếng Việt";
    panel.querySelectorAll("label").forEach(function (el) { el.hidden = !on; });
    say(on ? "Đang đọc bằng giọng Nora (AI)." : "");
  }

  button.addEventListener("click", function () {
    if (clips.length) turn(!on); else prepare();
  });

  let current;            // YouTube bắn yt-navigate-finish cả khi vẫn ở video cũ
  function pageChanged() {
    if (videoId() === current) return;
    current = videoId();
    run++;
    turn(false);
    clips.forEach(function (c) { URL.revokeObjectURL(c.audio.src); });
    clips = [];
    button.disabled = false;
    panel.style.display = current ? "" : "none";
  }
  document.addEventListener("yt-navigate-finish", pageChanged);
  pageChanged();
})();
