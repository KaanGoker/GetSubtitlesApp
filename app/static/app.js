"use strict";

const TOKEN = document.querySelector('meta[name="gs-token"]').content;
const $ = (id) => document.getElementById(id);

const ACTIVE = ["queued", "preparing", "loading_model", "downloading_model", "transcribing"];
const MODEL_ORDER = ["fast", "balanced", "turbo", "best"];
const MODELS = {   // name, what it is, the Whisper model behind it and its one-time download
  fast: ["Fast", "Shortest time, lower accuracy.", "Whisper small \u00b7 0.5 GB"],
  balanced: ["Balanced", "Longer time, better accuracy.", "Whisper medium \u00b7 1.5 GB"],
  turbo: ["Turbo", "Close to Best, much faster. Cannot translate.", "Whisper large-v3-turbo \u00b7 1.6 GB"],
  best: ["Best", "Highest accuracy. Slowest. On a GPU it needs about 5 GB of graphics memory.", "Whisper large-v2 \u00b7 3.1 GB"],
};
const APP_DOWNLOAD = "https://github.com/KaanGoker/GetSubtitlesApp/releases/latest";
const LINE_LIMIT = { default: { chars: 42, lines: 2 }, vertical: { chars: 38, lines: 1 }, reels: { chars: 16, lines: 1 } };
// Reels captions over the video: the numbers of app/ass.py, so the preview looks like the burned video.
const REELS = { fontHeight: 0.10, em: 1000 / 1336, charWidth: 0.58, chars: 16, side: 0.10,
                bottomTall: 0.30, bottomWide: 0.15, outline: 0.12, shadow: 0.04, litMaxWords: 8, litMaxChars: 64 };
const MAX_CPS = 17;    // reading speed in characters a second, for both styles (app/subtitles.py)
const LOW_CONFIDENCE = 0.6;
// A word the model gave less than even odds is marked: below 0.5 it found other words more likely
// than this one, while most words of clear speech score above 0.8, so few correct words are marked.
const UNSURE_BELOW = 0.5;
const LANGUAGES = {
  af: "Afrikaans", am: "Amharic", ar: "Arabic", as: "Assamese", az: "Azerbaijani", ba: "Bashkir",
  be: "Belarusian", bg: "Bulgarian", bn: "Bengali", bo: "Tibetan", br: "Breton", bs: "Bosnian",
  ca: "Catalan", cs: "Czech", cy: "Welsh", da: "Danish", de: "German", el: "Greek", en: "English",
  es: "Spanish", et: "Estonian", eu: "Basque", fa: "Persian", fi: "Finnish", fo: "Faroese",
  fr: "French", gl: "Galician", gu: "Gujarati", ha: "Hausa", haw: "Hawaiian", he: "Hebrew",
  hi: "Hindi", hr: "Croatian", ht: "Haitian", hu: "Hungarian", hy: "Armenian", id: "Indonesian",
  is: "Icelandic", it: "Italian", ja: "Japanese", jw: "Javanese", ka: "Georgian", kk: "Kazakh",
  km: "Khmer", kn: "Kannada", ko: "Korean", la: "Latin", lb: "Luxembourgish", ln: "Lingala",
  lo: "Lao", lt: "Lithuanian", lv: "Latvian", mg: "Malagasy", mi: "Maori", mk: "Macedonian",
  ml: "Malayalam", mn: "Mongolian", mr: "Marathi", ms: "Malay", mt: "Maltese", my: "Burmese",
  ne: "Nepali", nl: "Dutch", nn: "Nynorsk", no: "Norwegian", oc: "Occitan", pa: "Punjabi",
  pl: "Polish", ps: "Pashto", pt: "Portuguese", ro: "Romanian", ru: "Russian", sa: "Sanskrit",
  sd: "Sindhi", si: "Sinhala", sk: "Slovak", sl: "Slovenian", sn: "Shona", so: "Somali",
  sq: "Albanian", sr: "Serbian", su: "Sundanese", sv: "Swedish", sw: "Swahili", ta: "Tamil",
  te: "Telugu", tg: "Tajik", th: "Thai", tk: "Turkmen", tl: "Tagalog", tr: "Turkish", tt: "Tatar",
  uk: "Ukrainian", ur: "Urdu", uz: "Uzbek", vi: "Vietnamese", yi: "Yiddish", yo: "Yoruba",
  zh: "Chinese",
};

// ---------- small helpers ----------

function h(tag, attrs = {}, ...kids) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (key === "class") node.className = value;
    else if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else if (value !== false && value != null) node.setAttribute(key, value === true ? "" : value);
  }
  node.append(...kids);
  return node;
}

const pad = (n, width = 2) => String(n).padStart(width, "0");

function fmtClock(seconds) {
  const total = Math.max(0, Math.round(seconds || 0));
  const hours = Math.floor(total / 3600), m = Math.floor((total % 3600) / 60), s = total % 60;
  return hours ? `${hours}:${pad(m)}:${pad(s)}` : `${m}:${pad(s)}`;
}

function fmtTime(seconds) {
  const total = Math.max(0, Math.round(seconds * 1000));
  const hours = Math.floor(total / 3600000), m = Math.floor((total % 3600000) / 60000);
  const s = Math.floor((total % 60000) / 1000), ms = total % 1000;
  return (hours ? `${hours}:${pad(m)}` : `${m}`) + `:${pad(s)}.${pad(ms, 3)}`;
}

/** "1:02:03.456", "2:03,4" or "63.5" to seconds; null when it is not a time. */
function parseTime(text) {
  const parts = text.trim().replace(",", ".").split(":");
  if (!parts.length || parts.length > 3 || parts.some((p) => !/^\d+(\.\d+)?$/.test(p))) return null;
  if (parts.slice(0, -1).some((p) => p.includes("."))) return null;
  return parts.reduce((sum, part) => sum * 60 + Number(part), 0);
}

function fmtSize(bytes) {
  if (bytes == null) return "";
  if (bytes < 1024 * 1024) return `${Math.max(1, Math.round(bytes / 1024))} KB`;
  if (bytes < 1024 ** 3) return `${(bytes / 1024 ** 2).toFixed(1)} MB`;
  return `${(bytes / 1024 ** 3).toFixed(2)} GB`;
}

const langName = (code) => LANGUAGES[code] || (code || "unknown").toUpperCase();

/** Break one long line into two balanced lines when both fit the limit. */
function wrapTwo(text, limit) {
  const flat = text.replace(/\s+/g, " ").trim();
  if (flat.length <= limit) return flat;
  let best = null;
  for (let i = 0; i < flat.length; i++) {
    if (flat[i] !== " ") continue;
    const a = flat.slice(0, i), b = flat.slice(i + 1);
    if (a.length > limit || b.length > limit) continue;
    if (!best || Math.abs(a.length - b.length) < Math.abs(best[0].length - best[1].length)) best = [a, b];
  }
  return best ? best.join("\n") : flat;
}

function store(key, value) {
  try { localStorage.setItem(key, JSON.stringify(value)); } catch (e) { /* private mode */ }
}
function load(key, fallback) {
  try { return JSON.parse(localStorage.getItem(key)) || fallback; } catch (e) { return fallback; }
}

// ---------- state ----------

const state = {
  health: null,
  rows: [],          // one per file: its upload and its latest job
  open: null,        // the row shown in the editor
  cues: [],
  focused: null,     // the cue whose text field has the cursor
  lastFast: null,    // the too fast line "Show" went to last
  dragDepth: 0,
  closed: false,
  saveTimer: null,
  saving: null,
  known: [],         // the lists of lines the app may hold now: the last one it confirmed, then those sent since
  objectUrl: null,
  unplayable: false,
  lang: "",          // the language shown in the editor: "" for the original, else a translation
};
const settings = Object.assign({ language: "auto", task: "transcribe", style: "default", model: "fast", hotwords: "",
                                 translateTo: [] }, load("gs.settings", {}));
const TRANSLATING = ["queued", "downloading_model", "translating"];
let nextKey = 1;

function saveRows() {
  store("gs.rows", state.rows.filter((r) => r.uploadId).map((r) => ({
    name: r.name, size: r.size, uploadId: r.uploadId, tracks: r.tracks, track: r.track, jobId: r.jobId,
  })));
}

const isActive = (row) => Boolean(row.job && ACTIVE.includes(row.job.status));
const isDone = (row) => Boolean(row.job && row.job.status === "done");
const translationsOf = (row) => (row.job && row.job.translations) || [];
const isTranslating = (row) => translationsOf(row).some((t) => TRANSLATING.includes(t.status));
const canTranslate = () => Boolean(state.health && state.health.translation && state.health.translation.available);

function rowState(row) {
  if (row.error) return "error";
  if (!row.uploadId) return "uploading";
  return row.job ? row.job.status : "ready";
}

// ---------- server ----------

function setOffline(offline) {
  const banner = $("offline");
  if (banner) banner.hidden = !offline;
}

function call(method, url, body) {
  return send(method, url, body === undefined ? undefined : JSON.stringify(body));
}

/** A request with a body that is JSON already. */
async function send(method, url, body, options = {}) {
  const headers = {};
  if (TOKEN) headers["X-Token"] = TOKEN;
  if (body !== undefined) headers["Content-Type"] = "application/json";
  let response;
  try {
    response = await fetch(url, { method, headers, body, ...options });
  } catch (e) {
    if (!state.closed) setOffline(true);
    throw new Error("The app is not answering.");
  }
  setOffline(false);
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    if (response.status === 403 && data.error === "wrong token") location.reload();  // the app was restarted
    const error = new Error(data.error || `Error ${response.status}`);
    error.status = response.status;
    throw error;
  }
  return data;
}

function upload(row) {
  return new Promise((resolve) => {
    const xhr = new XMLHttpRequest();
    row.xhr = xhr;
    row.uploadPct = 0;
    row.error = null;
    xhr.open("POST", `/uploads?filename=${encodeURIComponent(row.name)}`);
    if (TOKEN) xhr.setRequestHeader("X-Token", TOKEN);
    xhr.upload.onprogress = (e) => {
      if (e.lengthComputable) row.uploadPct = Math.round((e.loaded / e.total) * 100);
      updateRow(row);
      refresh();
    };
    xhr.onload = () => {
      row.xhr = null;
      let data = {};
      try { data = JSON.parse(xhr.responseText); } catch (e) { /* not json */ }
      if (xhr.status === 200) {
        row.uploadId = data.upload_id;
        row.tracks = data.audio_tracks;
        const preferred = row.tracks.findIndex((t) => t.default);
        row.track = Math.max(preferred, 0);
        saveRows();
      } else {
        row.error = data.error || `The file could not be sent (error ${xhr.status}).`;
      }
      updateRow(row);
      refresh();
      resolve();
    };
    xhr.onerror = () => {
      row.xhr = null;
      row.error = "The file could not be sent to the app.";
      updateRow(row);
      refresh();
      resolve();
    };
    xhr.onabort = () => resolve();
    xhr.send(row.file);
  });
}

// ---------- files ----------

function addFiles(fileList) {
  for (const file of fileList) {
    const row = { key: nextKey++, file, name: file.name, size: file.size, uploadId: null, tracks: [],
                  track: 0, uploadPct: 0, error: null, jobId: null, job: null };
    state.rows.push(row);
    const health = state.health;
    if (health && health.demo && file.size > health.max_upload_mb * 1024 * 1024) {
      // the demo refuses it anyway: say so now instead of after sending it
      row.error = `This file is ${fmtSize(file.size)}. The demo takes files up to ${health.max_upload_mb} MB. ` +
        "Send only the audio, or use the desktop app.";
      buildRow(row);
      continue;
    }
    buildRow(row);
    upload(row);
  }
  refresh();
}

function trackLabel(track) {
  const parts = [`Track ${track.index + 1}`, track.language || "language not tagged"];
  if (track.title) parts.push(track.title);
  if (track.default) parts.push("default");
  return parts.join(", ");
}

function buildRow(row) {
  const name = h("div", { class: "row-name", title: row.name }, row.name);
  const meta = h("div", { class: "row-meta" });
  const select = h("select", { "aria-label": `Audio track of ${row.name}`,
                               onchange: () => { row.track = Number(select.value); saveRows(); } });
  const track = h("div", { class: "row-track", hidden: true }, "Audio track", select);
  const edit = h("button", { class: "btn", type: "button", onclick: () => openRow(row) }, "Edit");
  const formats = ["srt", "vtt", "txt", "ass"].map((format) => h("button", {
    class: "btn btn-small" + (format === "srt" ? " btn-main" : ""), type: "button",
    title: `Download .${format}`,
    onclick: () => download(`/jobs/${row.jobId}/subtitles?format=${format}`),
  }, `.${format}`));
  const remove = h("button", { class: "btn btn-quiet btn-x", type: "button", "aria-label": `Remove ${row.name}`,
                               title: "Remove", onclick: () => removeRow(row) }, "×");
  const done = h("span", { class: "row-done", hidden: true }, edit, ...formats);
  done.style.display = "contents";
  const bar = h("i");
  const node = h("li", { class: "row" }, name, meta,
                 h("div", { class: "row-actions" }, done, remove), track, h("div", { class: "row-bar" }, bar));
  row.dom = { node, meta, select, track, done, bar, tracksFor: null };
  $("rows").append(node);
  updateRow(row);
}

function metaText(row) {
  const size = fmtSize(row.size);
  const job = row.job;
  switch (rowState(row)) {
    case "error": return row.error;
    case "uploading": return row.uploadPct >= 100 ? `${size} · reading the file…` : `${size} · sending ${row.uploadPct}%`;
    case "ready": return `${size} · ready`;
    case "queued": return job.queue_position ? `waiting in line (${job.queue_position} ahead)` : "starting…";
    case "preparing": return "extracting the audio…";
    case "loading_model": return "loading the model\u2026";
    case "downloading_model":
      return `downloading the model: ${Math.round((job.download_progress || 0) * 100)}%. This happens once per model.`;
    case "transcribing": {
      const left = job.eta_sec != null ? ` · about ${fmtClock(job.eta_sec)} left` : "";
      if (job.progress < 0.01) return "listening\u2026 the first part takes longest";
      return `${Math.floor(job.progress * 100)}%${left}`;
    }
    case "done": {
      let language = langName(job.language);
      if (job.language_auto) language = `Detected: ${language} (${Math.round(job.language_probability * 100)}%)`;
      const parts = [language, MODELS[job.model_choice] ? MODELS[job.model_choice][0] : job.model_choice,
                     job.device === "cuda" ? "GPU" : "CPU", `done in ${fmtClock(job.elapsed_sec)}`];
      if (job.edited) parts.push("edited");
      const running = translationsOf(row).find((t) => TRANSLATING.includes(t.status));
      const ready = translationsOf(row).filter((t) => t.status === "done").map((t) => langName(t.language));
      if (running) parts.push(`translating to ${langName(running.language)}${translationPct(running)}`);
      else if (ready.length) parts.push(`also in ${ready.join(", ")}`);
      let text = parts.join(" · ");
      if (job.language_auto && job.language_probability < LOW_CONFIDENCE) {
        text += ". Not sure about the language: if it is wrong, choose it in the settings and create again.";
      }
      return text;
    }
    case "interrupted":
      return job.source_kept ? "stopped when the app closed"
        : "stopped when the app closed. The file is no longer kept: add it again.";
    default: return job && job.error ? job.error : "";
  }
}

function updateRow(row) {
  const dom = row.dom;
  if (!dom) return;
  const status = rowState(row);
  const busy = status === "uploading" || isActive(row);
  dom.node.className = "row" + (busy ? " is-busy" : "") + (status === "done" ? " is-done" : "") +
    (status === "error" ? " is-error" : "") + (state.open === row ? " is-open" : "") +
    (["queued", "preparing", "loading_model"].includes(status) ? " is-waiting" : "");
  const barWidth = { uploading: row.uploadPct, transcribing: row.job && row.job.progress * 100,
                     downloading_model: row.job && (row.job.download_progress || 0) * 100 }[status] || 0;
  dom.meta.textContent = status === "error" ? (row.error || (row.job && row.job.error) || "Failed.") : metaText(row);
  dom.done.hidden = status !== "done";
  dom.bar.style.width = `${barWidth}%`;

  const showTracks = row.tracks.length > 1 && !busy;
  dom.track.hidden = !showTracks;
  if (showTracks && dom.tracksFor !== row.uploadId) {
    dom.select.replaceChildren(...row.tracks.map((t) => h("option", { value: t.index }, trackLabel(t))));
    dom.tracksFor = row.uploadId;
  }
  if (showTracks) dom.select.value = String(row.track);
}

/** A finished or stopped file leaves the list but stays under Earlier work; anything else is deleted. */
async function removeRow(row) {
  if (state.open === row) await closeEditor();
  if (row.xhr) row.xhr.abort();
  const kept = keepsWork() && row.job && ["done", "interrupted"].includes(row.job.status);
  if (row.jobId && !kept) call("DELETE", `/jobs/${row.jobId}`).catch(() => {});
  state.rows = state.rows.filter((r) => r !== row);
  row.dom.node.remove();
  saveRows();
  refresh();
  showKept();
}

async function startJob(row, retried = false) {
  row.error = null;
  if (row.jobId) {
    call("DELETE", `/jobs/${row.jobId}`).catch(() => {});
    row.jobId = null;
    row.job = null;
  }
  try {
    const { job_id } = await call("POST", "/jobs", {
      upload_id: row.uploadId, language: settings.language, task: settings.task,
      model_choice: settings.model, style: settings.style, audio_track: row.track,
      hotwords: settings.hotwords, translate_to: canTranslate() ? settings.translateTo : [],
    });
    row.jobId = job_id;
    row.job = { status: "queued", queue_position: null, progress: 0 };
  } catch (e) {
    if (e.status === 404 && row.file && !retried) {      // the app no longer has the file: send it again
      row.uploadId = null;
      updateRow(row);
      await upload(row);
      if (row.uploadId) return startJob(row, true);
    } else {
      row.error = e.status === 404 ? "This file is no longer in the app. Add it again." : e.message;
    }
  }
  saveRows();
  updateRow(row);
}

async function createAll() {
  const targets = state.rows.filter((r) => r.uploadId && !isActive(r) && rowState(r) !== "uploading");
  if (!targets.length) return;
  if (targets.some((r) => r.job && r.job.edited) &&
      !confirm("This replaces the subtitles you edited. Continue?")) return;
  if (state.open) await closeEditor();
  for (const row of targets) await startJob(row);
  refresh();
  poll();
}

let polling = false;
let pollCount = 0;
async function poll() {
  if (polling || state.closed) return;
  polling = true;
  try {
    if (++pollCount % 7 === 0) {            // every few seconds: is the app still there, and on which device
      try { showDevice(await call("GET", "/health")); } catch (e) { return; }
    }
    for (const row of state.rows) {
      if (!row.jobId || !(isActive(row) || isTranslating(row))) continue;
      try {
        row.job = await call("GET", `/jobs/${row.jobId}`);
        if (state.open === row) showLangs();
        if (isDone(row)) showStorage();          // a model may have been downloaded for this job
      } catch (e) {
        if (e.status !== 404) continue;
        row.jobId = null;
        row.job = null;
        row.error = "This job is gone. Create the subtitles again.";
        saveRows();
      }
      updateRow(row);
      if (isDone(row) && state.rows.length === 1 && !state.open) openRow(row);
    }
    refresh();
  } finally {
    polling = false;
  }
}

/** After a page refresh or a cleanup: keep only what the app still has. */
async function validateRows(saved) {
  for (const item of saved) {
    const row = { key: nextKey++, file: null, uploadPct: 100, error: null, job: null, ...item };
    if (row.jobId) {
      try { row.job = await call("GET", `/jobs/${row.jobId}`); } catch (e) { row.jobId = null; }
    }
    let uploadThere = true;
    try { await call("GET", `/uploads/${row.uploadId}`); } catch (e) { uploadThere = false; }
    if (!uploadThere && !row.jobId) continue;
    state.rows.push(row);
    buildRow(row);
  }
  saveRows();
  refresh();
}

// ---------- earlier work: the app keeps finished jobs between runs, the demo does not ----------

let kept = [];
const keepsWork = () => Boolean(state.health && !state.health.demo);

async function showKept() {
  if (!keepsWork()) return;
  try { kept = await call("GET", "/jobs"); } catch (e) { return; }
  const stopped = kept.filter((j) => j.status === "interrupted" && j.source_kept);
  $("resume").hidden = !stopped.length;
  $("resume-text").textContent =
    `${stopped.length} ${stopped.length === 1 ? "file" : "files"} stopped when the app closed.`;
  const listed = new Set(state.rows.map((r) => r.jobId));
  const earlier = kept.filter((j) => !listed.has(j.job_id));
  $("recent").hidden = !earlier.length;
  $("recent-rows").replaceChildren(...earlier.map(keptItem));
  refresh();
}

function keptMeta(job) {
  const when = new Date(job.created_at * 1000).toLocaleString([], { day: "numeric", month: "short",
                                                                    hour: "2-digit", minute: "2-digit" });
  const what = { done: job.edited ? "subtitles, edited" : "subtitles", interrupted: "stopped when the app closed",
                 error: "failed" }[job.status] || "running";
  return [when, what, job.source_kept ? "" : "file no longer kept"].filter(Boolean).join(" · ");
}

function keptItem(job) {
  return h("li", { class: "row" },
    h("div", { class: "row-name", title: job.filename }, job.filename),
    h("div", { class: "row-meta" }, keptMeta(job)),
    h("div", { class: "row-actions" },
      h("button", { class: "btn", type: "button", onclick: () => reopen(job) }, "Open"),
      h("button", { class: "btn btn-quiet btn-x", type: "button", "aria-label": `Delete ${job.filename}`,
                    title: "Delete", onclick: () => forget(job) }, "×")));
}

/** A kept job back in the list of files. */
function rowOf(job) {
  const row = { key: nextKey++, file: null, name: job.filename, size: job.size_bytes, uploadId: job.upload_id,
                tracks: job.audio_tracks, track: job.audio_track, uploadPct: 100, error: null,
                jobId: job.job_id, job };
  state.rows.push(row);
  buildRow(row);
  return row;
}

function reopen(job) {
  const row = rowOf(job);
  saveRows();
  showKept();
  if (isDone(row)) openRow(row);
}

async function forget(job) {
  if (!confirm(`Delete ${job.filename} and its subtitles from the app?`)) return;
  await call("DELETE", `/jobs/${job.job_id}`).catch(() => {});
  showKept();
  showStorage();
}

/** Run again the files that were running or waiting when the app closed, in their first order. */
async function resumeAll() {
  $("resume").hidden = true;
  let resumed = [];
  try { ({ resumed } = await call("POST", "/jobs/resume")); } catch (e) { showKept(); return; }
  for (const id of resumed) {
    const job = kept.find((j) => j.job_id === id);
    const row = state.rows.find((r) => r.jobId === id) || (job && rowOf(job));
    if (!row) continue;
    row.job = { ...row.job, status: "queued", queue_position: null, progress: 0 };
    updateRow(row);
  }
  saveRows();
  await showKept();
  poll();
}

// ---------- the screen and its caption ----------

function setCaption(text, animate) {
  const caption = $("caption");
  reelsShown = null;
  if (caption.textContent === text) return;
  caption.textContent = text;
  if (animate) {
    caption.classList.remove("swap");
    void caption.offsetWidth;
    caption.classList.add("swap");
  }
}

function setupCaption() {
  if (state.dragDepth > 0) return "Let go.";
  const rows = state.rows;
  const running = rows.find((r) => ["preparing", "loading_model", "downloading_model", "transcribing"].includes(rowState(r)));
  if (running) {
    const status = rowState(running);
    if (status === "preparing") return "Extracting the audio…";
    if (status === "loading_model") return "Loading the model…";
    if (status === "downloading_model") return `Downloading the model\u2026 ${Math.round((running.job.download_progress || 0) * 100)}%`;
    if (running.job.progress < 0.01) return "Listening\u2026";
    return `Listening\u2026 ${Math.floor(running.job.progress * 100)}%`;
  }
  const queued = rows.find((r) => rowState(r) === "queued");
  if (queued && state.health && state.health.demo && queued.job.queue_position) {
    const ahead = queued.job.queue_position;
    return `Waiting in line.\n${ahead} ${ahead === 1 ? "file is" : "files are"} ahead of yours.`;
  }
  if (queued) return "Starting…";
  const sending = rows.find((r) => rowState(r) === "uploading");
  if (sending) return `Taking in ${sending.name}…`;
  if (!$("resume").hidden) return "Stopped when the app closed.\nResume to go on where it stopped.";
  if (rows.some((r) => rowState(r) === "ready")) return "Ready.\nChoose the settings, then create.";
  const done = rows.filter(isDone);
  if (done.length) return done.length === 1 ? "Done.\nOpen the file to check the subtitles." : `Done. ${done.length} files have subtitles.`;
  return "Drop a video or audio file here,\nor click to choose one.";
}

function refresh() {
  if (state.closed) return;
  const startable = state.rows.filter((r) => r.uploadId && !isActive(r) && rowState(r) !== "uploading");
  const create = $("create");
  create.disabled = !startable.length;
  create.textContent = startable.length && startable.every(isDone) ? "Create again with these settings" : "Create subtitles";
  $("rows-empty").hidden = state.rows.length > 0;
  $("zip").hidden = state.rows.filter(isDone).length < 2;
  $("turbo-note").hidden = !(settings.model === "turbo" && settings.task === "translate");
  if (!state.open) setCaption(setupCaption(), true);
}

// ---------- editor ----------

const player = $("player");

function cueAt(time) {
  return state.cues.find((c) => time >= c.start && time < c.end) || null;
}

function limitOf(row) {
  return LINE_LIMIT[(row.job && row.job.style) || "default"] || LINE_LIMIT.default;
}

async function openRow(row) {
  if (state.open === row) return;
  await flushSave();
  let cues;
  try {
    cues = await call("GET", `/jobs/${row.jobId}/cues`);
  } catch (e) {
    row.error = e.message;
    updateRow(row);
    return;
  }
  const previous = state.open;
  state.open = row;
  state.lang = "";
  setCues(cues);
  state.focused = null;
  if (previous) updateRow(previous);
  updateRow(row);

  $("settings").hidden = true;
  $("editor").hidden = false;
  $("editor-title").textContent = row.name;
  $("save-state").textContent = "";
  $("tool-note").textContent = "";
  $("drop").hidden = true;
  $("screen").classList.add("is-editing");
  $("caption").setAttribute("aria-live", "off");   // a screen reader should not read every line while it plays

  state.unplayable = false;
  if (state.objectUrl) URL.revokeObjectURL(state.objectUrl);
  state.objectUrl = row.file ? URL.createObjectURL(row.file) : null;
  $("screen").classList.remove("has-video");
  $("screen").style.aspectRatio = "";
  $("screen").style.maxWidth = "";
  player.hidden = false;
  player.src = state.objectUrl || `/uploads/${row.uploadId}/media`;
  $("screen").classList.toggle("is-reels", isReels());
  renderCues();
  tick();
  setupVideo(row);
  showLangs();
}

async function closeEditor() {
  await flushSave();
  const row = state.open;
  state.open = null;
  state.cues = [];
  player.pause();
  player.removeAttribute("src");
  player.load();
  player.hidden = true;
  if (state.objectUrl) URL.revokeObjectURL(state.objectUrl);
  state.objectUrl = null;
  $("screen").classList.remove("has-video");
  $("screen").style.aspectRatio = "";
  $("screen").style.maxWidth = "";
  $("transport").hidden = true;
  $("screen").classList.remove("is-editing", "is-reels");
  $("caption").setAttribute("aria-live", "polite");
  $("drop").hidden = false;
  $("editor").hidden = true;
  $("settings").hidden = false;
  if (row) updateRow(row);
  refresh();
}

/** The lines as the app keeps them: in time order, each as the text that is sent. */
function cueLines() {
  return [...state.cues].sort((a, b) => a.start - b.start).map((c) => JSON.stringify(cueOut(c)));
}

function setCues(cues) {
  state.cues = cues;
  state.known = [cueLines()];
}

function markDirty() {
  $("save-state").textContent = "Saving…";
  clearTimeout(state.saveTimer);
  state.saveTimer = setTimeout(() => { state.saveTimer = null; save(); }, 500);
}

/** After a change to every line, too large for a closing page to send: no wait for more typing. */
function saveNow() {
  markDirty();
  clearTimeout(state.saveTimer);
  state.saveTimer = null;
  save();
}

function save() {
  const row = state.open;
  if (!row) return Promise.resolve();
  const lines = cueLines();
  return sent(row, lines, send("PUT", `/jobs/${row.jobId}/cues${langQuery()}`, `[${lines.join(",")}]`));
}

/** Follow a save on its way: the list it carries counts as known by the app until it fails. */
function sent(row, lines, request) {
  const lang = state.lang;
  state.known.push(lines);
  state.saving = request.then(() => {
    if (state.known.includes(lines)) state.known = state.known.slice(state.known.indexOf(lines));
    const tr = translationsOf(row).find((t) => t.language === lang);
    if (tr) tr.edited = true; else row.job.edited = true;
    updateRow(row);
    if (!state.saveTimer) $("save-state").textContent = "Saved";
  }).catch((e) => {
    state.known = state.known.filter((known) => known !== lines);
    $("save-state").textContent = `Not saved: ${e.message}`;
  });
  return state.saving;
}

const KEEPALIVE_BYTES = 60000;      // a request that outlives its page may hold 64 KB

/** Send the last edit while the page goes away: only the lines that changed, as the words of a whole
 *  file are too large. The lines around them are the same in every list the app may hold, so this
 *  fits whether or not a save still on its way arrives. */
function sendLastEdit() {
  const row = state.open;
  if (!row || !state.known.length) return;
  const lines = cueLines();
  let at = lines.length, tail = lines.length, length = lines.length;
  for (const known of state.known) {
    length = Math.min(length, known.length);
    let i = 0;
    while (i < at && i < known.length && known[i] === lines[i]) i++;
    at = i;
    i = 0;
    while (i < tail && i < known.length && known[known.length - 1 - i] === lines[lines.length - 1 - i]) i++;
    tail = i;
  }
  if (state.known.every((known) => known.length === lines.length) && at === lines.length) return;
  tail = Math.min(tail, length - at);
  clearTimeout(state.saveTimer);
  state.saveTimer = null;
  const body = `{"at":${at},"tail":${tail},"cues":[${lines.slice(at, lines.length - tail).join(",")}]}`;
  const keepalive = new Blob([body]).size <= KEEPALIVE_BYTES;
  sent(row, lines, send("PATCH", `/jobs/${row.jobId}/cues${langQuery()}`, body, { keepalive })).then(() => {
    // Refused, and the page is still here: send the whole list.
    if (state.open === row && !state.saveTimer && !state.known.includes(lines)) save();
  });
}

async function flushSave() {
  if (state.saveTimer) {
    clearTimeout(state.saveTimer);
    state.saveTimer = null;
    await save();
  } else if (state.saving) {
    await state.saving;
  }
}

async function download(url) {
  await flushSave();
  const link = h("a", { href: url, download: "" });
  document.body.append(link);
  link.click();
  link.remove();
}

// ---------- languages: the original and its translations ----------

function langQuery(lang = state.lang) { return lang ? `?lang=${encodeURIComponent(lang)}` : ""; }

function translationPct(t) {
  if (t.status === "downloading_model") return ` (downloading the model ${Math.round((t.download_progress || 0) * 100)}%)`;
  if (t.status === "translating") return ` ${Math.floor((t.progress || 0) * 100)}%`;
  return t.status === "queued" ? " (waiting)" : "";
}

function langTab(label, lang, enabled, extra = {}) {
  return h("button", { class: "btn btn-small lang-tab" + (extra.error ? " is-error" : ""), type: "button", role: "tab",
                       "aria-selected": String(state.lang === lang), disabled: !enabled, title: extra.title || false,
                       "data-lang": lang, onclick: () => switchLang(lang) }, label);
}

/** The tabs above the lines: the original, each translation with its state, and Translate. */
function showLangs() {
  const row = state.open;
  if (!row || !row.job) return;
  const source = row.job.source_language || row.job.language;
  const translations = translationsOf(row);
  $("langs").replaceChildren(langTab(`Original · ${langName(source)}`, "", true),
    ...translations.map((t) => langTab(langName(t.language) + (t.status === "done" ? "" :
      t.status === "error" || t.status === "interrupted" ? " (failed)" : translationPct(t)),
    t.language, t.status === "done", { error: t.status === "error", title: t.error })));
  const offer = canTranslate() && (state.health.translation.sources || []).includes(source);
  $("translate-more").hidden = !offer;
  if (offer) {
    const taken = new Set(translations.filter((t) => t.status === "done" || TRANSLATING.includes(t.status))
      .map((t) => t.language));
    const choices = state.health.translation.targets.filter((c) => c !== source && !taken.has(c))
      .sort((a, b) => langName(a).localeCompare(langName(b)));
    const was = $("translate-to").value;
    $("translate-to").replaceChildren(h("option", { value: "" }, "Translate into…"),
      ...choices.map((c) => h("option", { value: c }, langName(c))));
    if (choices.includes(was)) $("translate-to").value = was;
  }
  const failed = translations.find((t) => t.status === "error" && t.error);
  $("lang-note").hidden = !failed;
  $("lang-note").textContent = failed ? `${langName(failed.language)}: ${failed.error}` : "";
  $("video-burn").textContent = state.lang ? `Video with burned-in subtitles (${langName(state.lang)})`
    : "Video with burned-in subtitles";
}

async function switchLang(lang) {
  const row = state.open;
  if (!row || lang === state.lang) return;
  await flushSave();
  let cues;
  try { cues = await call("GET", `/jobs/${row.jobId}/cues${langQuery(lang)}`); } catch (e) {
    $("save-state").textContent = e.message;
    return;
  }
  if (state.open !== row) return;
  state.lang = lang;
  setCues(cues);
  state.focused = null;
  $("save-state").textContent = "";
  $("tool-note").textContent = "";
  renderCues();
  tick();
  showLangs();
}

async function translateOpen() {
  const row = state.open, lang = $("translate-to").value;
  if (!row || !lang) return;
  try {
    const { translations } = await call("POST", `/jobs/${row.jobId}/translations`, { languages: [lang] });
    row.job.translations = translations;
  } catch (e) {
    $("lang-note").hidden = false;
    $("lang-note").textContent = e.message;
    return;
  }
  showLangs();
  updateRow(row);
  poll();
}

/** The languages chosen in the settings, to translate into once the subtitles are done. */
function showTranslateSettings() {
  const tr = state.health && state.health.translation;
  const on = canTranslate();
  $("translate-demo").hidden = on;
  $("translate-hint").hidden = !on;
  $("translate-add").disabled = !on;
  if (!tr) return;
  settings.translateTo = settings.translateTo.filter((c) => tr.targets.includes(c));
  $("translate-chips").replaceChildren(...(on ? settings.translateTo : []).map((c) => h("span", { class: "lang-chip" },
    langName(c), h("button", { type: "button", "aria-label": `Do not translate to ${langName(c)}`, title: "Remove",
      onclick: () => { settings.translateTo = settings.translateTo.filter((x) => x !== c); store("gs.settings", settings);
        showTranslateSettings(); } }, "×"))));
  const choices = tr.targets.filter((c) => !settings.translateTo.includes(c))
    .sort((a, b) => langName(a).localeCompare(langName(b)));
  $("translate-add").replaceChildren(h("option", { value: "" }, on ? "Add a language…" : "Desktop app only"),
    ...choices.map((c) => h("option", { value: c }, langName(c))));
}

$("translate-add").addEventListener("change", (e) => {
  e.stopPropagation();
  const c = $("translate-add").value;
  if (c && !settings.translateTo.includes(c)) settings.translateTo.push(c);
  store("gs.settings", settings);
  showTranslateSettings();
});
$("translate-go").addEventListener("click", translateOpen);

// ---------- videos made from the subtitles ----------

let videoFollow = 0;      // goes up when the editor changes, so an older follow loop stops

function videoUrl(row, kind) { return `/jobs/${row.jobId}/videos/${kind}`; }

function showVideo(render) {
  const status = $("video-status");
  const running = Boolean(render && ["queued", "running"].includes(render.status));
  const demo = Boolean(state.health && state.health.demo);
  status.hidden = !render || render.status === "none";
  status.className = "video-status" + (render && render.status === "error" ? " is-error" : "") +
    (running && (render.status === "queued" || render.kind === "track" || !render.progress) ? " is-waiting" : "");
  const text = $("video-text");
  text.replaceChildren();
  if (render) {
    switch (render.status) {
      case "queued": text.append("Waiting for another video to finish…"); break;
      case "running":
        text.append(render.kind === "track" ? "Making the video with a subtitle track…"
          : `Burning in the subtitles: ${Math.floor((render.progress || 0) * 100)}%`);
        break;
      case "done":
        text.append(`Done: ${render.filename} `,
          h("a", { href: `${videoUrl(state.open, render.kind)}/file`, download: "" }, "Download"));
        break;
      case "error": text.append(render.error || "The video could not be made."); break;
      case "cancelled": text.append("Cancelled."); break;
      default: break;
    }
  }
  $("video-bar").parentNode.hidden = !running;
  $("video-bar").style.width = running ? `${(render.progress || 0) * 100}%` : "0";
  $("video-cancel").hidden = !(running && render.kind === "burn");
  $("video-track").disabled = running;
  $("video-burn").disabled = running || demo;
}

async function followVideo(row, kind, ticket) {
  for (;;) {
    let render;
    try { render = await call("GET", videoUrl(row, kind)); } catch (e) { render = { kind, status: "error", error: e.message }; }
    if (ticket !== videoFollow || state.open !== row) return;
    showVideo(render);
    if (render.status === "done") { download(`${videoUrl(row, kind)}/file`); showStorage(); return; }
    if (!["queued", "running"].includes(render.status)) return;
    await new Promise((resolve) => setTimeout(resolve, 500));
    if (ticket !== videoFollow || state.open !== row) return;
  }
}

async function makeVideo(kind) {
  const row = state.open;
  if (!row) return;
  const ticket = ++videoFollow;
  showVideo({ kind, status: "running", progress: 0 });
  await flushSave();            // the video gets the subtitles as they are on screen
  try {
    await call("POST", videoUrl(row, kind) + (kind === "burn" ? langQuery() : ""));
  } catch (e) {
    if (ticket === videoFollow) showVideo({ kind, status: "error", error: e.message });
    return;
  }
  followVideo(row, kind, ticket);
}

async function cancelVideo() {
  const row = state.open;
  if (!row) return;
  ++videoFollow;
  await call("DELETE", videoUrl(row, "burn")).catch(() => {});
  if (state.open === row) showVideo({ kind: "burn", status: "cancelled" });
}

/** The video buttons for a file with a picture, and a video that is still being made or is ready. */
async function setupVideo(row) {
  const ticket = ++videoFollow;
  const out = $("video-out");
  out.hidden = !(row.job && row.job.has_video);
  $("video-burn-note").hidden = !(state.health && state.health.demo);
  showVideo(null);
  if (out.hidden) return;
  for (const kind of ["burn", "track"]) {
    const render = await call("GET", videoUrl(row, kind)).catch(() => null);
    if (ticket !== videoFollow || state.open !== row) return;
    if (render && ["queued", "running"].includes(render.status)) { showVideo(render); followVideo(row, kind, ticket); return; }
    if (render && render.status === "done") { showVideo(render); return; }
  }
}

function autosize(area) {
  area.style.height = "auto";
  area.style.height = `${area.scrollHeight + 2}px`;
}

function showCount(cue) {
  const limit = limitOf(state.open);
  const lines = cue.text.split("\n");
  const longest = Math.max(...lines.map((l) => l.length));
  cue.dom.count.textContent = `${longest}/${limit.chars}`;
  cue.dom.count.classList.toggle("is-over", longest > limit.chars || lines.length > limit.lines);
  cue.dom.count.title = `Longest line: ${longest} characters. Advice: at most ${limit.chars} per line, ${limit.lines} line${limit.lines > 1 ? "s" : ""}.`;
}

/** Characters a second: every character counts, a line break counts as one space. */
function cpsOf(cue) {
  const seconds = cue.end - cue.start;
  return seconds > 0 ? cue.text.replace(/\s+/g, " ").trim().length / seconds : Infinity;
}

const speedLimit = () => (isReels() ? Infinity : MAX_CPS);   // Reels captions follow the voice word by word
const isTooFast = (cue) => cpsOf(cue) > speedLimit();

function showSpeed(cue) {
  const speed = cpsOf(cue), fast = speed > speedLimit();
  cue.dom.cps.hidden = !fast;
  if (!fast) return;
  cue.dom.cps.textContent = `${Math.ceil(speed)} cps`;     // rounded up: 17.2 shows as 18
  cue.dom.cps.title = `Too fast to read: ${speed.toFixed(1)} characters a second. Advice: at most ${MAX_CPS}. ` +
    "Shorten the text or give the line more time.";
}

function showFastNote() {
  const fast = state.cues.filter(isTooFast).length;
  $("fast-note").hidden = !fast;
  $("fast-text").textContent = `${fast} ${fast === 1 ? "line is" : "lines are"} too fast to read ` +
    `(more than ${MAX_CPS} characters a second).`;
}

/** Go to the next line that is too fast, after the one being edited. */
function nextFast() {
  const from = state.cues.indexOf(state.lastFast);
  const order = [...state.cues.slice(from + 1), ...state.cues.slice(0, from + 1)];
  const cue = order.find(isTooFast);
  if (!cue) return;
  state.lastFast = cue;
  cue.dom.node.scrollIntoView({ block: "nearest" });
  cue.dom.area.focus();
}

function renderCues(focusIndex = -1) {
  const list = $("cues");
  const scroll = list.scrollTop;
  list.replaceChildren(...state.cues.map((cue, index) => buildCue(cue, index)));
  for (const cue of state.cues) autosize(cue.dom.area);
  showFastNote();
  list.scrollTop = scroll;
  showUnsureHint();
  if (focusIndex >= 0 && state.cues[focusIndex]) state.cues[focusIndex].dom.area.focus();
}

function buildCue(cue, index) {
  const timeInput = (key, label) => {
    const input = h("input", { type: "text", value: fmtTime(cue[key]), "aria-label": `${label} of line ${index + 1}`, spellcheck: "false" });
    input.addEventListener("change", () => {
      const value = parseTime(input.value);
      const start = key === "start" ? value : cue.start, end = key === "end" ? value : cue.end;
      if (value == null || end <= start) {
        input.classList.add("is-bad");
        return;
      }
      input.classList.remove("is-bad");
      cue[key] = value;
      input.value = fmtTime(value);
      showSpeed(cue);
      showFastNote();
      markDirty();
      if (key === "start") {
        state.cues.sort((a, b) => a.start - b.start);
        renderCues();
      }
      tick();
    });
    return input;
  };

  const area = h("textarea", { rows: "1", "aria-label": `Text of line ${index + 1}` });
  area.value = cue.text;
  area.addEventListener("input", () => {
    cue.text = area.value;
    autosize(area);
    showCount(cue);
    if (isReels()) {                           // the highlight follows the new words
      cue.words = retimeWords(cue);
      showUnsure(cue);
      showUnsureHint();
    } else if (cue.words && cue.words.length) {       // the user has read and corrected this line
      cue.words = [];
      showUnsure(cue);
      showUnsureHint();
    }
    showSpeed(cue);
    showFastNote();
    markDirty();
    tick();
  });
  area.addEventListener("focus", () => {
    state.focused = cue;
    if (player.paused && !state.unplayable && Number.isFinite(player.duration)) player.currentTime = cue.start + 0.01;
    tick();
  });
  area.addEventListener("blur", () => { if (state.focused === cue) state.focused = null; });

  const count = h("span", { class: "cue-count" });
  const unsure = h("span", { class: "cue-unsure" });
  const marks = h("div", { class: "cue-marks", "aria-hidden": "true" });
  const cps = h("span", { class: "cue-cps", hidden: true });
  const tools = h("span", { class: "cue-tools" },
    h("button", { type: "button", title: "Split this line at the cursor", onclick: () => splitCue(index) }, "Split"),
    index < state.cues.length - 1
      ? h("button", { type: "button", title: "Join with the next line", onclick: () => mergeCue(index) }, "Join") : "",
    h("button", { type: "button", title: "Delete this line", onclick: () => deleteCue(index) }, "Delete"));
  const number = h("button", { class: "cue-n", type: "button", title: "Play from here",
                               onclick: () => playFrom(cue) }, String(index + 1));
  const node = h("li", { class: "cue" }, number,
    h("div", { class: "cue-times" }, timeInput("start", "Start"), "›", timeInput("end", "End"), tools, unsure, cps, count),
    h("div", { class: "cue-text" }, marks, area));
  cue.dom = { node, area, count, unsure, marks, cps };
  showCount(cue);
  showUnsure(cue);
  showSpeed(cue);
  return node;
}

// ---------- words the model was unsure of ----------

const cueOut = (c) => ({ start: c.start, end: c.end, text: c.text, words: c.words || [] });

function wordSpans(text, words) {
  // Where each word of a cue sits in its text, found in order; a word no longer there is left out.
  const spans = [];
  let from = 0;
  for (const word of words || []) {
    const piece = word.text.trim();
    const at = piece ? text.indexOf(piece, from) : -1;
    if (at < 0) continue;
    from = at + piece.length;
    spans.push({ start: at, end: from, word });
  }
  return spans;
}

function unsureRanges(text, words) {
  return wordSpans(text, words).filter((s) => s.word.probability < UNSURE_BELOW);
}

function showUnsure(cue) {
  // The marks sit in a layer under the text field, letter for letter where the words are.
  const ranges = unsureRanges(cue.text, cue.words);
  const parts = [];
  let at = 0;
  for (const r of ranges) {
    parts.push(cue.text.slice(at, r.start), h("mark", { class: "unsure" }, cue.text.slice(r.start, r.end)));
    at = r.end;
  }
  parts.push(cue.text.slice(at) + "\n");
  cue.dom.marks.replaceChildren(...parts);
  cue.dom.unsure.textContent = ranges.length ? `${ranges.length} unsure` : "";
  cue.dom.unsure.title = ranges.length ? `Unsure: ${ranges.map((r) => r.word.text.trim()).join(", ")}` : "";
}

function showUnsureHint() {
  $("unsure-hint").hidden = !state.cues.some((c) => unsureRanges(c.text, c.words).length);
}

function nextUnsure() {
  // From the cursor on to the next unsure word, in this line or a later one; after the last, the first.
  const all = state.cues.flatMap((cue, index) => unsureRanges(cue.text, cue.words).map((r) => ({ cue, index, ...r })));
  if (!all.length) return;
  const here = state.focused ? state.cues.indexOf(state.focused) : -1;
  const caret = state.focused ? state.focused.dom.area.selectionEnd : 0;
  const next = all.find((w) => w.index > here || (w.index === here && w.start >= caret)) || all[0];
  const area = next.cue.dom.area;
  area.focus();
  area.setSelectionRange(next.start, next.end);
  next.cue.dom.node.scrollIntoView({ block: "nearest" });
  if (player.paused && !state.unplayable && Number.isFinite(player.duration)) player.currentTime = next.word.start;
  tick();
}

function playFrom(cue) {
  if (state.unplayable) return;
  player.currentTime = cue.start;
  player.play();
}

function splitCue(index) {
  const cue = state.cues[index];
  const area = cue.dom.area;
  let at = document.activeElement === area ? area.selectionStart : -1;
  if (at <= 0 || at >= cue.text.length) {
    const middle = Math.floor(cue.text.length / 2);
    const spaces = [...cue.text].map((ch, i) => (/\s/.test(ch) ? i : -1)).filter((i) => i > 0);
    if (!spaces.length) return;
    at = spaces.reduce((best, i) => (Math.abs(i - middle) < Math.abs(best - middle) ? i : best));
  }
  const first = cue.text.slice(0, at).trim(), second = cue.text.slice(at).trim();
  if (!first || !second) return;
  const spans = wordSpans(cue.text, cue.words);
  const after = spans.find((s) => s.start >= at);
  const cut = isReels() && after && after.word.start > cue.start && after.word.start < cue.end ? after.word.start
    : cue.start + (cue.end - cue.start) * (first.length / (first.length + second.length));
  state.cues.splice(index, 1,
    { start: cue.start, end: cut, text: first, words: spans.filter((s) => s.start < at).map((s) => s.word) },
    { start: cut, end: cue.end, text: second, words: spans.filter((s) => s.start >= at).map((s) => s.word) });
  renderCues(index + 1);
  markDirty();
}

function mergeCue(index) {
  const cue = state.cues[index], next = state.cues[index + 1];
  if (!next) return;
  const limit = limitOf(state.open);
  const joined = `${cue.text} ${next.text}`.replace(/\s+/g, " ").trim();
  const text = limit.lines > 1 ? wrapTwo(joined, limit.chars) : joined;
  state.cues.splice(index, 2, { start: cue.start, end: next.end, text, words: [...(cue.words || []), ...(next.words || [])] });
  renderCues(index);
  markDirty();
}

function deleteCue(index) {
  state.cues.splice(index, 1);
  renderCues(Math.min(index, state.cues.length - 1));
  markDirty();
}

function replaceAll() {
  const find = $("find").value;
  if (!find) return;
  let count = 0;
  for (const cue of state.cues) {
    const pieces = cue.text.split(find);
    if (pieces.length > 1) {
      count += pieces.length - 1;
      cue.text = pieces.join($("replace").value);
      cue.words = isReels() ? retimeWords(cue) : [];
    }
  }
  $("tool-note").textContent = count ? `Replaced ${count}.` : "Not found.";
  if (count) {
    renderCues();
    saveNow();
  }
}

function shiftAll() {
  const by = Number($("shift").value);
  if (!Number.isFinite(by) || by === 0) return;
  for (const cue of state.cues) {
    const length = cue.end - cue.start;
    const moved = Math.max(0, cue.start + by) - cue.start;
    cue.start += moved;
    cue.end = cue.start + length;
    for (const word of cue.words || []) {
      word.start = Math.max(0, word.start + moved);
      word.end = Math.max(word.start, word.end + moved);
    }
  }
  $("tool-note").textContent = `Moved every line by ${by} s.`;
  renderCues();
  saveNow();
  tick();
}

async function resetEdits() {
  const row = state.open;
  if (!row || !confirm("Undo every edit in this file?")) return;
  clearTimeout(state.saveTimer);
  state.saveTimer = null;
  state.known = [];        // nothing to send until the first result is back
  await call("DELETE", `/jobs/${row.jobId}/cues${langQuery()}`);
  setCues(await call("GET", `/jobs/${row.jobId}/cues${langQuery()}`));
  const tr = translationsOf(row).find((t) => t.language === state.lang);
  if (tr) tr.edited = false; else row.job.edited = false;
  updateRow(row);
  $("save-state").textContent = "";
  $("tool-note").textContent = "Edits undone.";
  renderCues();
  tick();
}

// ---------- Reels captions: big words, the spoken one lit ----------

function isReels() {
  return Boolean(state.open && state.open.job && state.open.job.style === "reels");
}

/** New words for an edited Reels caption. The same number of words keep their times; otherwise the
 *  time of the old words (or of the caption) is shared out by the length of each new word. */
function retimeWords(cue) {
  const tokens = cue.text.split(/\s+/).filter(Boolean);
  const old = cue.words || [];
  if (old.length === tokens.length) {
    return tokens.map((t, i) => ({ ...old[i], text: ` ${t}`, probability: old[i].text.trim() === t ? old[i].probability : 1 }));
  }
  const start = old.length ? old[0].start : cue.start;
  const end = old.length ? Math.max(old[old.length - 1].end, start) : cue.end;
  const total = tokens.reduce((n, t) => n + t.length, 0);
  let at = start;
  return tokens.map((t) => {
    const from = at;
    at += (end - start) * (t.length / total);
    return { text: ` ${t}`, start: from, end: at, probability: 1 };
  });
}

/** The word lit at this time: the last one that has started, the first from the start of the caption
 *  (as app/ass.py writes the events); -1 outside the caption. */
function litWord(cue, time) {
  if (!cue || time < cue.start || time >= cue.end) return -1;
  const spans = wordSpans(cue.text, cue.words);
  if (spans.length > REELS.litMaxWords || cue.text.length > REELS.litMaxChars) return -1;   // shown plain, as in the file
  let lit = spans.length ? 0 : -1;
  spans.forEach((s, i) => { if (i > 0 && s.word.start <= time) lit = i; });
  return lit;
}

let reelsShown = null;     // the caption the screen shows as words: { cue, text, spans }

function showReels(cue, time) {
  const caption = $("caption");
  if (!cue) {
    if (caption.textContent) caption.textContent = "";
    reelsShown = null;
    return;
  }
  if (!reelsShown || reelsShown.cue !== cue || reelsShown.text !== cue.text || reelsShown.words !== cue.words) {
    const spans = wordSpans(cue.text, cue.words)
      .map((s) => ({ ...s, node: h("span", { class: "w" }, cue.text.slice(s.start, s.end)) }));
    const nodes = [];       // the text between the words stays plain
    let at = 0;
    for (const s of spans) {
      nodes.push(cue.text.slice(at, s.start), s.node);
      at = s.end;
    }
    nodes.push(cue.text.slice(at));
    caption.replaceChildren(...nodes);
    reelsShown = { cue, text: cue.text, words: cue.words, spans };
  }
  const lit = litWord(cue, time);
  reelsShown.spans.forEach((s, i) => s.node.classList.toggle("is-lit", i === lit));
}

/** Size and place the caption like the burned video: the same parts of the picture as app/ass.py. */
function reelsLook() {
  const screen = $("screen");
  const width = screen.clientWidth, height = screen.clientHeight;
  if (!width || !height) return;
  const usable = width * (1 - 2 * REELS.side);
  const size = Math.min(height * REELS.fontHeight, usable / (REELS.chars * REELS.charWidth * REELS.em));
  screen.style.setProperty("--reels-font", `${size * REELS.em}px`);
  screen.style.setProperty("--reels-outline", `${Math.max(1, Math.round(size * REELS.outline))}px`);
  screen.style.setProperty("--reels-shadow", `${Math.round(size * REELS.shadow)}px`);
  screen.style.setProperty("--reels-side", `${REELS.side * 100}%`);
  screen.style.setProperty("--reels-bottom", `${(height > width ? REELS.bottomTall : REELS.bottomWide) * 100}%`);
}

if (window.ResizeObserver) new ResizeObserver(reelsLook).observe($("screen"));

// ---------- player ----------

let seeking = false;
let lastNow = null;

function tick() {
  if (!state.open) return;
  const time = player.currentTime || 0;
  const duration = Number.isFinite(player.duration) ? player.duration : 0;
  $("clock").textContent = `${fmtClock(time)} / ${fmtClock(duration)}`;
  if (!seeking && duration) $("seek").value = String(Math.round((time / duration) * 1000));

  const now = cueAt(time);
  const shown = !player.paused ? now : (state.focused || now);
  if (state.unplayable) {
    const why = state.open.job && state.open.job.source_kept === false
      ? "The file is no longer kept in the app." : "This file cannot be played here.";
    setCaption(state.focused ? state.focused.text : `${why}\nThe text can still be edited.`, false);
  } else if (isReels()) {
    showReels(shown, time);
  } else {
    setCaption(shown ? shown.text : "", false);
  }
  if (now !== lastNow) {
    if (lastNow && lastNow.dom) lastNow.dom.node.classList.remove("is-now");
    if (now && now.dom) {
      now.dom.node.classList.add("is-now");
      if (!player.paused && !$("cues").contains(document.activeElement)) {
        now.dom.node.scrollIntoView({ block: "nearest", behavior: "smooth" });
      }
    }
    lastNow = now;
  }
}

function frameLoop() {
  tick();
  if (!player.paused && state.open) requestAnimationFrame(frameLoop);
}

function togglePlay() {
  if (!state.open || state.unplayable) return;
  if (player.paused) player.play(); else player.pause();
}

player.addEventListener("loadedmetadata", () => {
  $("transport").hidden = false;
  const isVideo = player.videoWidth > 0;
  const screen = $("screen");
  screen.classList.toggle("has-video", isVideo);
  screen.style.aspectRatio = isVideo ? `${player.videoWidth} / ${player.videoHeight}` : "";
  // A tall video gets a narrow screen, so it is not a small picture between black bars.
  screen.style.maxWidth = isVideo ? `calc(68vh * ${player.videoWidth / player.videoHeight})` : "";
  reelsLook();
  tick();
});
player.addEventListener("error", () => {
  if (!state.open) return;
  state.unplayable = true;
  player.hidden = true;
  $("transport").hidden = true;
  tick();
});
player.addEventListener("play", () => { $("play").classList.add("is-playing"); $("play").setAttribute("aria-label", "Pause"); frameLoop(); });
player.addEventListener("pause", () => { $("play").classList.remove("is-playing"); $("play").setAttribute("aria-label", "Play"); tick(); });
player.addEventListener("timeupdate", tick);
player.addEventListener("click", togglePlay);
$("play").addEventListener("click", togglePlay);
$("seek").addEventListener("input", () => {
  seeking = true;
  if (Number.isFinite(player.duration)) player.currentTime = (Number($("seek").value) / 1000) * player.duration;
});
$("seek").addEventListener("change", () => { seeking = false; });

// ---------- wiring ----------

function chooseFiles() { $("file-input").click(); }
$("drop").addEventListener("click", chooseFiles);
$("add-files").addEventListener("click", chooseFiles);
$("file-input").addEventListener("change", (e) => {
  addFiles(e.target.files);
  e.target.value = "";
});

const hasFiles = (e) => e.dataTransfer && [...e.dataTransfer.types].includes("Files");
window.addEventListener("dragenter", (e) => {
  if (!hasFiles(e)) return;
  e.preventDefault();
  state.dragDepth++;
  $("screen").classList.add("is-over");
  refresh();
});
window.addEventListener("dragover", (e) => { if (hasFiles(e)) e.preventDefault(); });
window.addEventListener("dragleave", (e) => {
  if (!hasFiles(e)) return;
  state.dragDepth = Math.max(0, state.dragDepth - 1);
  if (!state.dragDepth) $("screen").classList.remove("is-over");
  refresh();
});
window.addEventListener("drop", (e) => {
  if (!hasFiles(e)) return;
  e.preventDefault();
  state.dragDepth = 0;
  $("screen").classList.remove("is-over");
  addFiles(e.dataTransfer.files);
});

window.addEventListener("keydown", (e) => {
  if (e.code !== "Space" || !state.open) return;
  if (["INPUT", "TEXTAREA", "SELECT", "BUTTON", "SUMMARY"].includes(e.target.tagName)) return;
  e.preventDefault();
  togglePlay();
});

window.addEventListener("keydown", (e) => {
  if (!state.open || e.code !== "KeyN" || !e.altKey || e.ctrlKey || e.metaKey || e.shiftKey) return;
  e.preventDefault();
  nextUnsure();
});

window.addEventListener("pagehide", sendLastEdit);
document.addEventListener("visibilitychange", () => {      // a phone may close a page in the background without pagehide
  if (document.visibilityState === "hidden") sendLastEdit();
});

$("settings").addEventListener("submit", (e) => { e.preventDefault(); createAll(); });
$("settings").addEventListener("change", () => {
  const form = $("settings");
  settings.language = $("language").value;
  settings.task = form.elements.task.value;
  settings.style = form.elements.style.value;
  settings.model = form.elements.model.value;
  settings.hotwords = $("hotwords").value;
  store("gs.settings", settings);
  refresh();
});

$("hotwords").addEventListener("input", () => {
  settings.hotwords = $("hotwords").value;
  store("gs.settings", settings);
});
$("editor-back").addEventListener("click", closeEditor);
$("resume-go").addEventListener("click", resumeAll);
$("fast-next").addEventListener("click", nextFast);
$("replace-all").addEventListener("click", replaceAll);
$("shift-apply").addEventListener("click", shiftAll);
$("reset-edits").addEventListener("click", resetEdits);
document.querySelector(".editor-foot").addEventListener("click", (e) => {
  const format = e.target.dataset.format;
  if (format && state.open) download(`/jobs/${state.open.jobId}/subtitles?format=${format}${langQuery().replace("?", "&")}`);
});
$("video-track").addEventListener("click", () => makeVideo("track"));
$("video-burn").addEventListener("click", () => makeVideo("burn"));
$("video-cancel").addEventListener("click", cancelVideo);
$("zip").addEventListener("click", () => {
  const ids = state.rows.filter(isDone).map((r) => r.jobId).join(",");
  download(`/zip?jobs=${ids}&format=srt`);
});

$("clear-all").addEventListener("click", async () => {
  if ((state.rows.length || kept.length) &&
      !confirm("Delete every file and all subtitles the app keeps, also the earlier work?")) return;
  if (state.open) await closeEditor();
  await call("POST", "/cleanup").catch(() => {});
  const saved = load("gs.rows", []);
  for (const row of state.rows) row.dom.node.remove();
  state.rows = [];
  await validateRows(saved);
  showKept();
  showStorage();
});

$("close-app").addEventListener("click", async () => {
  await flushSave();
  state.closed = true;
  await call("POST", "/shutdown").catch(() => {});
  document.body.replaceChildren(h("div", { class: "closed" },
    h("h1", { class: "brand" }, "GetSubtitles", h("span", {}, "App")),
    h("p", { class: "muted" }, "Closed. You can close this tab.")));
});

function showDevice(health) {
  const device = $("device");
  device.hidden = false;
  device.textContent = health.device === "cuda" ? "GPU" : "CPU";
  device.classList.toggle("chip-gpu", health.device === "cuda");
  device.title = health.demo ? "The demo runs on a shared processor, one file at a time."
    : health.device === "cuda" ? "The models run on your graphics card."
    : "The models run on the processor. Fast and Balanced are the practical choices.";
}

let gpuTimer = null;
function gpuText(gpu) {
  if (gpu.running && gpu.progress >= 0.99) return "Downloading GPU support\u2026 99%, unpacking the files.";
  if (gpu.running) return `Downloading GPU support\u2026 ${Math.floor(gpu.progress * 100)}%`;
  if (gpu.error) return gpu.error;
  if (gpu.installed) return "GPU support is downloaded, but the graphics card could not be used. " +
    "The app runs on the processor.";
  return "This computer has an NVIDIA graphics card. With GPU support the models run several times " +
    `faster. It is a ${fmtSize(gpu.download_bytes)} download, once.`;
}

async function showGpu() {
  clearTimeout(gpuTimer);
  let gpu;
  if (!TOKEN) { $("gpu-offer").hidden = true; return; }      // the demo and Docker have no GPU download
  try { gpu = await call("GET", "/gpu"); } catch (e) { $("gpu-offer").hidden = true; return; }
  if (gpu.running) gpuTimer = setTimeout(showGpu, 1000);   // first, so a later error cannot stop the updates
  $("gpu-offer").hidden = !gpu.present || (gpu.ready && !gpu.running);
  $("gpu-text").textContent = gpuText(gpu);
  $("gpu-install").hidden = gpu.running || (gpu.installed && !gpu.error);
  $("gpu-install").textContent = gpu.error ? "Try again" : "Download GPU support";
  if (gpu.ready && !gpu.running) showDevice(await call("GET", "/health").catch(() => state.health));
}

$("gpu-install").addEventListener("click", async () => {
  $("gpu-install").hidden = true;
  await call("POST", "/gpu/install").catch(() => {});
  showGpu();
});

async function showStorage() {
  let storage;
  if (!TOKEN) { $("storage").hidden = true; return; }        // only the desktop app has a storage folder
  try { storage = await call("GET", "/storage"); } catch (e) { $("storage").hidden = true; return; }
  $("storage").hidden = false;
  $("storage-path").textContent = storage.path;
  const beside = (storage.beside_app && storage.beside_app.models) || [];
  const size = {};                  // the copy the app uses: the one next to the app comes first
  for (const m of storage.models) size[m.model] = m.size_bytes;
  for (const m of beside) size[m.model] = m.size_bytes;
  const have = MODEL_ORDER.filter((m) => m in size);
  const spare = storage.models.filter((m) => beside.some((b) => b.model === m.model));
  let text = have.length
    ? `Models on this computer: ${have.map((m) => `${MODELS[m][0]} ${fmtSize(size[m])}`).join(", ")}.`
    : "No model is downloaded yet.";
  if (spare.length) {
    text += ` The app uses the ${spare.map((m) => MODELS[m.model][0]).join(" and ")} next to it, so the downloaded ` +
      `copy (${fmtSize(spare.reduce((n, m) => n + m.size_bytes, 0))}) is not needed.`;
  }
  $("storage-models").textContent = text;
  const work = storage.work, days = (n) => `${n} ${n === 1 ? "day" : "days"}`;
  $("storage-work").textContent = !work ? "" :
    `Your work: ${work.jobs} ${work.jobs === 1 ? "file" : "files"}, ${fmtSize(work.source_bytes + work.subtitle_bytes)}. ` +
    `The app keeps a copy of each file ${days(work.keep_source_days)} after you last use it, ` +
    `and the subtitles ${days(work.keep_subtitle_days)}.`;
  $("storage-beside").hidden = !beside.length;
  if (beside.length) $("beside-path").textContent = storage.beside_app.path;
}

$("open-storage").addEventListener("click", () => call("POST", "/storage/open").catch(() => {}));
$("open-beside").addEventListener("click", () => call("POST", "/storage/open?folder=beside_app").catch(() => {}));

function applyHealth(health) {
  state.health = health;
  const allowed = MODEL_ORDER.filter((m) => health.models.includes(m));
  if (!allowed.includes(settings.model)) settings.model = allowed[0];
  // The demo lists every model; the ones it does not run point to the app.
  const shown = health.demo ? MODEL_ORDER : allowed;
  $("models").replaceChildren(...shown.map((m) => {
    const off = !allowed.includes(m);
    return h("label", { class: off ? "model model-off" : "model" },
      h("input", { type: "radio", name: "model", value: m, checked: m === settings.model, disabled: off }),
      h("div", {}, h("b", {}, MODELS[m][0]),
        h("small", {}, MODELS[m][1], h("span", { class: "model-id" }, MODELS[m][2]),
          off ? h("span", { class: "model-get" }, "Not in the online demo. ",
            h("a", { href: APP_DOWNLOAD, target: "_blank", rel: "noopener" }, "Download the free app"),
            " to use it.") : "")));
  }));

  showDevice(health);
  $("demo").hidden = !health.demo;
  $("demo-limit").textContent = health.max_upload_mb;
  $("demo-minutes").textContent = health.max_audio_minutes ? ` and ${health.max_audio_minutes} minutes` : "";
  if (health.demo) {
    $("offline").textContent = "The demo is not answering. It may be restarting; this page continues by itself.";
  }
  $("privacy-demo").hidden = !health.demo;
  $("privacy-local").hidden = health.demo;
  $("clear-all").hidden = health.demo;
  $("close-app").hidden = !TOKEN;
  showTranslateSettings();
}

async function init() {
  const language = $("language");
  language.append(h("option", { value: "auto" }, "Detect automatically"),
    ...Object.entries(LANGUAGES).sort((a, b) => a[1].localeCompare(b[1]))
      .map(([code, name]) => h("option", { value: code }, name)));
  language.value = settings.language;
  const form = $("settings");
  form.elements.task.value = settings.task;
  form.elements.style.value = settings.style;
  $("hotwords").value = settings.hotwords;

  for (;;) {
    try {
      applyHealth(await call("GET", "/health"));
      break;
    } catch (e) {
      await new Promise((resolve) => setTimeout(resolve, 1500));
    }
  }
  showStorage();
  showGpu();
  await validateRows(load("gs.rows", []));
  await showKept();
  setInterval(poll, 700);
  if (!state.health.demo) new EventSource("/presence");   // tells the desktop app that a tab is open
}

window.GS = { state, settings, switchLang, fmtTime, parseTime, fmtClock, wrapTwo, unsureRanges, UNSURE_BELOW, retimeWords, litWord };
refresh();
init();
