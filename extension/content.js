// Nora trên YouTube: đọc "Bản chép lời" của video, gửi về máy chủ Nora để dịch + đọc,
// rồi phát giọng khớp theo video đang xem. Không tải video.
(function () {
  const wait = function (ms) { return new Promise(function (r) { setTimeout(r, ms); }); };
  const call = function (msg) { return chrome.runtime.sendMessage(msg); };
  const READING = "Đang đọc bằng giọng Nora (AI).";
  const videoId = function () { return location.pathname === "/watch" ? new URLSearchParams(location.search).get("v") : null; };

  let run = 0;            // tăng khi đổi video: việc đang dở của video cũ tự dừng
  let clips = [];         // [{start, end, text, audio}]
  let cues = null;        // bản chép lời của video đang mở
  let complete = false;   // đã nạp hết các phần chưa
  let holding = false;    // đang tạm dừng video để chờ Nora đọc tới
  let on = false, playing = null, timer = null, originalVolume = null;

  // ── Giao diện ────────────────────────────────────────
  const panel = document.createElement("div");
  panel.id = "nora-panel";
  panel.innerHTML =
    '<button type="button">Nghe tiếng Việt</button><div class="nora-status" role="status" hidden></div>' +
    '<button type="button" class="nora-login" hidden>Đăng nhập Nora</button>' +
    '<button type="button" class="nora-permission" hidden>Mở trang cấp quyền</button>' +
    '<label hidden>Tiếng gốc <input type="range" min="0" max="60" value="12"></label>' +
    '<label hidden>Hiện phụ đề Việt <input type="checkbox" checked></label>';
  const login = panel.querySelector(".nora-login"), permission = panel.querySelector(".nora-permission");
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

  // Bảng đã đóng vẫn còn dòng trong trang (có khi của video trước): chỉ tính dòng đang hiện.
  function shownRows() {
    return Array.from(document.querySelectorAll(ROWS)).filter(function (row) { return row.offsetParent; });
  }

  async function readTranscript() {
    let rows = shownRows();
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
      for (let i = 0; i < 40 && !rows.length; i++) { await wait(300); rows = shownRows(); }
    }
    let count = -1;       // đợi danh sách nạp xong
    while (count !== rows.length) { count = rows.length; await wait(500); rows = shownRows(); }
    const cues = rows.map(parseRow).filter(function (c) { return c && c.text; });
    if (!cues.length) throw new Error("Không đọc được bản chép lời của video này.");
    const close = document.querySelector('ytd-engagement-panel-section-list-renderer[visibility="ENGAGEMENT_PANEL_VISIBILITY_EXPANDED"] #visibility-button button');
    if (close) close.click();
    return cues;
  }

  // ── Chuẩn bị giọng ───────────────────────────────────
  // Mạng chập chờn thì thử lại vài lần, lỗi thật thì báo luôn.
  async function ask(msg) {
    let answer;
    for (let i = 0; i < 4; i++) {
      answer = await call(msg);
      if (!answer.offline) break;
      await wait(2000);
    }
    if (answer.login) login.hidden = false;
    if (answer.blocked) permission.hidden = false;
    if (answer.error) throw new Error(answer.error);
    return answer;
  }

  function addPart(part) {
    part.clips.forEach(function (clip) {
      const bytes = Uint8Array.from(atob(clip.audio), function (c) { return c.charCodeAt(0); });
      clips.push({ start: clip.start, end: clip.end, text: clip.text,
                   audio: new Audio(URL.createObjectURL(new Blob([bytes], { type: "audio/mpeg" }))) });
    });
  }

  async function prepare() {
    const mine = ++run, id = videoId(), video = document.querySelector("#movie_player video");
    const player = document.querySelector("#movie_player");
    button.disabled = true;
    login.hidden = permission.hidden = true;
    dropClips();
    say("Đang đọc bản chép lời...");
    try {
      // Lúc quảng cáo, video.duration là của quảng cáo; video chưa nạp thì là NaN.
      while (player.classList.contains("ad-showing") || !(video.duration > 0)) {
        if (mine !== run) return;
        say(player.classList.contains("ad-showing") ? "Đang chờ hết quảng cáo..." : "Đang chờ video tải...");
        await wait(500);
      }
      const read = cues || await readTranscript();
      if (mine !== run) return;
      cues = read;          // bấm lại (vd sau khi đăng nhập) thì khỏi mở bảng lần nữa
      const title = document.title.replace(/^\(\d+\) /, "").replace(/ - YouTube$/, "");
      let job = await ask({ path: "/api/watch", body: { video_id: id, title: title, duration: video.duration, cues: cues } });
      let loaded = 0;
      while (true) {
        while (loaded < job.parts) {
          const part = await ask({ path: "/api/watch/" + job.key + "/" + loaded });
          if (mine !== run) return;
          addPart(part);
          loaded++;
          if (loaded === 1) { button.disabled = false; turn(true); }
        }
        if (job.status === "done") break;
        if (!loaded) say(job.message);
        await wait(1500);
        if (mine !== run) return;
        job = await ask({ path: "/api/watch/" + job.key });
        if (mine !== run) return;
      }
      complete = true;
    } catch (err) {
      if (mine !== run) return;
      complete = true;      // không chờ thêm phần nào nữa
      say(clips.length ? "Nora dừng giữa chừng: " + err.message : err.message, true);
    } finally {
      if (mine === run) button.disabled = false;
    }
  }

  function dropClips() {
    clips.forEach(function (c) { URL.revokeObjectURL(c.audio.src); });
    clips = [];
    complete = false;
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
    // Xem tới chỗ Nora chưa đọc: dừng video chờ, như khi mạng tải chậm.
    const behind = !complete && t >= clips[clips.length - 1].end;
    if (behind && !video.paused) {
      holding = true;
      video.pause();
      say("Đang chờ Nora đọc tiếp...");
    } else if (!behind && holding) {
      holding = false;
      video.play();
      if (!status.classList.contains("nora-error")) say(READING);
    }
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
    if (!on && holding) { holding = false; if (video) video.play(); }
    say(on ? READING : "");
  }

  login.addEventListener("click", function () { call({ login: true }); });
  permission.addEventListener("click", function () { call({ permission: true }); });
  button.addEventListener("click", function () {
    if (clips.length) turn(!on); else prepare();
  });

  let current;            // YouTube bắn yt-navigate-finish cả khi vẫn ở video cũ
  function pageChanged() {
    if (videoId() === current) return;
    current = videoId();
    run++;
    cues = null;
    holding = false;
    turn(false);
    login.hidden = permission.hidden = true;
    dropClips();
    button.disabled = false;
    panel.style.display = current ? "" : "none";
  }
  document.addEventListener("yt-navigate-finish", pageChanged);
  pageChanged();
})();
