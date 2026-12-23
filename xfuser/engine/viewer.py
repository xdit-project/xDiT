"""The page that `xdit serve` serves at `/`: start a stream, watch it, steer it.

It uses the server's own endpoints: open a session, set it live, play its HLS playlist,
send prompts, and show its status. Browsers without native HLS use hls.js.
"""

VIEWER_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>xDiT stream viewer</title>
<script src="https://cdn.jsdelivr.net/npm/hls.js@1.5.17/dist/hls.min.js"></script>
<style>
  :root { --bg: #ffffff; --fg: #1d1d1f; --muted: #6e6e73; --panel: #f5f5f7; --accent: #0a66c2; --border: #d2d2d7; --bad: #b3261e; }
  @media (prefers-color-scheme: dark) {
    :root { --bg: #111214; --fg: #e8e8ea; --muted: #9a9aa0; --panel: #1c1d20; --accent: #5aa2f0; --border: #34353a; --bad: #f2867c; }
  }
  * { box-sizing: border-box; }
  body { margin: 0; background: var(--bg); color: var(--fg); font: 15px/1.45 system-ui, -apple-system, "Segoe UI", sans-serif; }
  main { max-width: 1100px; margin: 0 auto; padding: 20px 16px 40px; }
  h1 { font-size: 20px; margin: 0 0 4px; }
  .muted { color: var(--muted); }
  .grid { display: grid; grid-template-columns: 1fr; gap: 16px; margin-top: 16px; }
  @media (min-width: 900px) { .grid { grid-template-columns: 340px 1fr; } }
  .panel { background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 14px; }
  label { display: block; font-weight: 600; margin: 10px 0 6px; }
  textarea, input[type=text], select { width: 100%; background: var(--bg); color: var(--fg); border: 1px solid var(--border); border-radius: 8px; padding: 8px; font: inherit; }
  textarea { min-height: 170px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 13px; }
  button { background: var(--accent); color: #fff; border: 0; border-radius: 8px; padding: 8px 14px; font: inherit; cursor: pointer; margin: 8px 8px 0 0; }
  button.secondary { background: transparent; color: var(--fg); border: 1px solid var(--border); }
  button:disabled { opacity: 0.45; cursor: default; }
  video { width: 100%; background: #000; border-radius: 10px; aspect-ratio: 16 / 9; }
  .row { display: flex; gap: 8px; align-items: center; }
  .row input { flex: 1; }
  .row button { margin: 0; }
  #status { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 13px; white-space: pre-wrap; margin-top: 10px; }
  .error { color: var(--bad); }
</style>
</head>
<body>
<main>
  <h1 id="model">xDiT</h1>
  <div id="summary" class="muted"></div>
  <div class="grid">
    <section class="panel">
      <label for="options">Stream options (JSON)</label>
      <textarea id="options" spellcheck="false"></textarea>
      <button id="start">Start stream</button>
      <label for="existing">Or watch an open stream</label>
      <select id="existing"><option value="">(none)</option></select>
      <div id="message" class="muted"></div>
    </section>
    <section class="panel">
      <video id="video" controls muted playsinline></video>
      <div class="row" style="margin-top: 10px">
        <input id="prompt" type="text" placeholder="New prompt for the next chunks" disabled>
        <button id="steer" disabled>Steer</button>
      </div>
      <button id="live" class="secondary" disabled>Pause generation</button>
      <button id="close" class="secondary" disabled>Close stream</button>
      <div id="status" class="muted">No stream.</div>
    </section>
  </div>
</main>
<script>
const $ = (id) => document.getElementById(id);
let config = null, session = null, hls = null, poller = null, live = false;

async function api(method, path, body) {
  const response = await fetch(path, {
    method, headers: { "Content-Type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  const text = await response.text();
  let data;
  try { data = text ? JSON.parse(text) : {}; }
  catch (e) { data = { detail: text.slice(0, 300) }; }  // for example an error page of a proxy
  if (!response.ok) {
    const detail = typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail || data);
    throw new Error(`${response.status}: ${detail}`);
  }
  return data;
}

function say(text, bad) { $("message").textContent = text; $("message").className = bad ? "error" : "muted"; }

function stopPolling() { if (poller) { clearInterval(poller); poller = null; } }

function play(id) {
  const url = `/v1/sessions/${id}/stream.m3u8`;
  const video = $("video");
  if (hls) { hls.destroy(); hls = null; }
  if (window.Hls && Hls.isSupported()) {
    hls = new Hls({ startPosition: 0, manifestLoadingMaxRetry: 100, levelLoadingMaxRetry: 100, fragLoadingMaxRetry: 100 });
    hls.on(Hls.Events.MANIFEST_PARSED, () => video.play().catch(() => {}));
    hls.on(Hls.Events.ERROR, (event, data) => {
      if (!data.fatal) return;
      if (data.type === Hls.ErrorTypes.NETWORK_ERROR) hls.startLoad();
      else if (data.type === Hls.ErrorTypes.MEDIA_ERROR) hls.recoverMediaError();
      else say(`The player stopped: ${data.details}`, true);
    });
    hls.loadSource(url);
    hls.attachMedia(video);
  } else if (video.canPlayType("application/vnd.apple.mpegurl")) {
    video.src = url;
    video.play().catch(() => {});
  } else {
    say(`This browser plays HLS only with hls.js, which did not load (no internet access?). Open ${location.origin}${url} in VLC.`, true);
  }
}

function attach(id) {
  session = id;
  $("prompt").disabled = !config.steering;
  $("steer").disabled = !config.steering;
  $("live").disabled = !config.live;
  $("close").disabled = false;
  play(id);
  stopPolling();
  poller = setInterval(refresh, 1000);
  refresh();
}

async function refresh() {
  const id = session;
  if (!id) return;
  let s;
  try {
    s = await api("GET", `/v1/sessions/${id}`);
  } catch (e) {
    if (session !== id) return;
    $("status").textContent = `stream ${id.slice(0, 8)}: ${e.message}`;
    $("status").className = "error";
    stopPolling();
    return;
  }
  // Another stream was chosen, or this one was closed, while the call ran.
  if (session !== id) return;
  live = s.live;
  $("live").textContent = live ? "Pause generation" : "Resume generation";
  $("live").disabled = !config.live || s.done;
  const m = s.metadata || {};
  const lines = [
    `stream ${id.slice(0, 8)}  ${s.done ? "finished" : live ? "generating" : "paused"}`,
    `chunks: ${s.chunks}${m.chunks ? " of " + m.chunks : ""}` + (typeof m.time_s === "number" ? `   last chunk: ${m.time_s.toFixed(1)} s` : ""),
    `prompt: ${s.prompt || "(the opening prompt)"}`,
  ];
  if (s.pending_prompt) lines.push(`next prompt: ${s.pending_prompt}`);
  if (s.error) lines.push(`error: ${s.error}`);
  $("status").textContent = lines.join("\\n");
  $("status").className = s.error ? "error" : "muted";
  // A finished stream does not change any more.
  if (s.done) stopPolling();
}

async function loadExisting() {
  let sessions;
  try { ({ sessions } = await api("GET", "/v1/sessions")); } catch (e) { return say(e.message, true); }
  const select = $("existing");
  select.length = 1;
  for (const [id, s] of Object.entries(sessions)) {
    const option = document.createElement("option");
    option.value = id;
    option.textContent = `${id.slice(0, 8)}  ${s.done ? "finished" : s.live ? "generating" : "paused"}  ${s.chunks} chunks`;
    select.appendChild(option);
  }
}

$("start").onclick = async () => {
  let options;
  try { options = JSON.parse($("options").value || "{}"); } catch (e) { return say("The options are not valid JSON: " + e.message, true); }
  $("start").disabled = true;
  say("Opening the stream; the first chunk can take a while...");
  try {
    const { session_id } = await api("POST", "/v1/sessions", options);
    if (config.live) await api("POST", `/v1/sessions/${session_id}/live`, { live: true });
    say("");
    attach(session_id);
    loadExisting();
  } catch (e) { say(e.message, true); }
  $("start").disabled = false;
};

$("existing").onchange = () => { if ($("existing").value) attach($("existing").value); };

$("steer").onclick = async () => {
  const prompt = $("prompt").value.trim();
  if (!prompt || !session) return;
  try { await api("POST", `/v1/sessions/${session}/prompt`, { prompt }); $("prompt").value = ""; refresh(); }
  catch (e) { say(e.message, true); }
};
$("prompt").addEventListener("keydown", (event) => { if (event.key === "Enter") $("steer").click(); });

$("live").onclick = async () => {
  if (!session) return;
  try { await api("POST", `/v1/sessions/${session}/live`, { live: !live }); refresh(); } catch (e) { say(e.message, true); }
};

$("close").onclick = async () => {
  const id = session;
  if (!id) return;
  // From here on, answers that still come for this stream are ignored.
  session = null;
  stopPolling();
  if (hls) { hls.destroy(); hls = null; }
  ["prompt", "steer", "live", "close"].forEach((name) => ($(name).disabled = true));
  $("status").textContent = "No stream.";
  $("status").className = "muted";
  try { await api("DELETE", `/v1/sessions/${id}`); } catch (e) { say(e.message, true); }
  loadExisting();
};

(async () => {
  try {
    config = await api("GET", "/v1/viewer/config");
  } catch (e) {
    $("start").disabled = true;
    return say(`Cannot read the server config: ${e.message}`, true);
  }
  $("model").textContent = config.model;
  $("summary").textContent = config.summary;
  if (!config.sessions) { $("start").disabled = true; say("This model has no sessions, so it cannot stream.", true); }
  $("options").value = JSON.stringify(config.example_session || { prompt: "" }, null, 2);
  loadExisting();
})();
</script>
</body>
</html>
"""
