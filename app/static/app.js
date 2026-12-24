const state = {
  capabilities: null,
  jobs: [],
  selectedId: null,
  voiceMode: "clone",
  ab: "dub",
  mediaUploadId: null,
  referenceUploadId: null,
  events: null,
  pollTimer: null,
  playerSrc: null,
  presets: [],
  preset: "neutral",
  previewUrl: null
};

const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

const STAGES = ["ingest", "transcript", "translate", "voices", "tts", "align", "subtitles", "mux"];
const REVOICE_STAGES = ["voices", "subtitles", "mux"];

function stagesFor(job) {
  const options = (job && job.spec && job.spec.options) || {};
  return options.revoice_from ? REVOICE_STAGES : STAGES;
}

/* ---------------- helpers ---------------- */
async function api(path, options = {}) {
  const response = await fetch(path, options);
  if (!response.ok) {
    let detail = response.statusText;
    try {
      const body = await response.json();
      detail = body.detail || JSON.stringify(body);
    } catch (_) { /* keep statusText */ }
    throw new Error(detail);
  }
  if (response.status === 204) return null;
  return response.json();
}

function fmtTime(seconds) {
  const s = Math.max(0, Number(seconds) || 0);
  const m = Math.floor(s / 60);
  const rest = Math.floor(s % 60);
  return `${String(m).padStart(2, "0")}:${String(rest).padStart(2, "0")}`;
}

function fmtBytes(bytes) {
  if (!bytes) return "";
  const units = ["B", "KB", "MB", "GB"];
  let value = bytes;
  let i = 0;
  while (value >= 1024 && i < units.length - 1) { value /= 1024; i += 1; }
  return `${value.toFixed(value < 10 && i > 0 ? 1 : 0)} ${units[i]}`;
}

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (key === "class") node.className = value;
    else if (key === "html") node.innerHTML = value;
    else if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else if (value !== null && value !== undefined) node.setAttribute(key, value);
  }
  for (const child of children.flat()) {
    if (child === null || child === undefined) continue;
    node.append(child.nodeType ? child : document.createTextNode(String(child)));
  }
  return node;
}

function showError(message) {
  const box = $("#form-error");
  box.textContent = message;
  box.hidden = !message;
}

/* ---------------- i18n ---------------- */
function applyLanguage() {
  document.documentElement.lang = window.currentLang;
  $$("[data-i18n]").forEach((node) => { node.textContent = t(node.dataset.i18n); });
  $$("[data-i18n-placeholder]").forEach((node) => { node.placeholder = t(node.dataset.i18nPlaceholder); });
  $$("[data-i18n-title]").forEach((node) => { node.title = t(node.dataset.i18nTitle); });
  $$("[data-ui-lang]").forEach((node) => {
    node.classList.toggle("is-active", node.dataset.uiLang === window.currentLang);
  });
  populateLanguages();
  renderPresetControls();
  renderQueue();
  if (state.selectedId) {
    const job = state.jobs.find((item) => item.id === state.selectedId);
    if (job) renderJob(job);
  }
}

/* ---------------- capabilities ---------------- */
async function loadCapabilities() {
  try {
    state.capabilities = await api("/api/capabilities");
    renderBadges();
    populateLanguages();
    const footBackend = $("#foot-backend");
    footBackend.textContent = `${state.capabilities.tts_backend} · ${state.capabilities.translator}`;
  } catch (error) {
    console.error(error);
  }
}

function renderBadges() {
  const caps = state.capabilities;
  if (!caps) return;
  const box = $("#badges");
  box.innerHTML = "";
  const engine = el("span", { class: `badge ${caps.voxcpm_installed ? "live" : "warn"}` },
    caps.voxcpm_installed ? "VoxCPM2" : `demo voice`);
  const trans = el("span", { class: "badge" }, `translate: ${caps.translator}`);
  const langs = el("span", { class: "badge" }, `${caps.languages.length} ${t("languages")}`);
  box.append(engine, trans, langs);
}

function populateLanguages() {
  const sourceSelect = $("#source-lang");
  const targetSelect = $("#target-lang");
  if (!state.capabilities || !sourceSelect || !targetSelect) return;
  const previousSource = sourceSelect.value;
  const previousTarget = targetSelect.value || "id";
  const key = window.currentLang === "id" ? "id" : "en";

  sourceSelect.innerHTML = "";
  sourceSelect.append(el("option", { value: "auto" }, t("autoDetect")));
  for (const lang of state.capabilities.languages) {
    sourceSelect.append(el("option", { value: lang.code }, `${lang[key]} (${lang.code})`));
  }
  targetSelect.innerHTML = "";
  for (const lang of state.capabilities.languages) {
    targetSelect.append(el("option", { value: lang.code }, `${lang[key]} (${lang.code})`));
  }
  sourceSelect.value = previousSource || "auto";
  targetSelect.value = previousTarget || "id";
  if (!targetSelect.value) targetSelect.value = "id";
}

/* ---------------- voice presets ---------------- */
function presetLabel(id) {
  const key = `preset_${id}`;
  const label = t(key);
  return label === key ? id : label;
}

async function loadVoicePresets() {
  try {
    const data = await api("/api/voice-presets");
    state.presets = data.presets || [];
    renderPresetControls();
  } catch (error) {
    console.error(error);
  }
}

function renderPresetControls() {
  const select = $("#voice-preset");
  if (select) {
    const current = select.value || "neutral";
    select.innerHTML = "";
    for (const preset of state.presets) {
      select.append(el("option", { value: preset.id }, presetLabel(preset.id)));
    }
    select.value = current;
  }
  const chips = $("#vc-presets");
  if (chips) {
    chips.innerHTML = "";
    for (const preset of state.presets) {
      chips.append(el("button", {
        type: "button",
        class: preset.id === state.preset ? "is-active" : "",
        onclick: () => { state.preset = preset.id; renderPresetControls(); }
      }, presetLabel(preset.id)));
    }
  }
}

/* ---------------- uploads ---------------- */
async function uploadFile(file, kind, group) {
  const form = new FormData();
  form.append("file", file);
  form.append("kind", kind);
  if (group) form.append("group", group);
  const meta = await api("/api/uploads", { method: "POST", body: form });
  return meta;
}

async function handleMediaFiles(files) {
  if (!files.length) return;
  const hint = $("#source-hint");
  hint.textContent = t("uploading");
  try {
    let group = null;
    const media = Array.from(files).find((file) => /\.(mp4|mkv|webm|mov|m4v|avi|mp3|m4a|wav|opus|flac)$/i.test(file.name));
    const subs = Array.from(files).filter((file) => /\.(srt|vtt)$/i.test(file.name));
    if (media) {
      const meta = await uploadFile(media, "media");
      group = meta.id;
      state.mediaUploadId = meta.id;
      $("#source").value = meta.id;
      hint.textContent = `${t("uploadDone")}: ${media.name}`;
    }
    for (const sub of subs) {
      const meta = await uploadFile(sub, "subtitle", group || state.mediaUploadId);
      hint.textContent = `${t("uploadSubs")}: ${sub.name}`;
      if (!group) state.mediaUploadId = meta.id;
    }
  } catch (error) {
    hint.textContent = t("sourceHint");
    showError(`${t("errorPrefix")}: ${error.message}`);
  }
}

async function handleReferenceFile(file) {
  if (!file) return;
  try {
    const meta = await uploadFile(file, "reference");
    state.referenceUploadId = meta.id;
    showError("");
  } catch (error) {
    showError(`${t("errorPrefix")}: ${error.message}`);
  }
}

/* ---------------- job submission ---------------- */
function buildSpec() {
  const source = $("#source").value.trim();
  if (!source) throw new Error(t("needSource"));
  if (state.voiceMode === "upload" && !state.referenceUploadId) throw new Error(t("needReference"));

  const options = {
    voice_mode: state.voiceMode,
    voice_description: $("#voice-desc").value.trim() || null,
    reference_upload_id: state.referenceUploadId,
    bilingual_subtitles: true,
    mix_original_gain: Number($("#mix").value || 0)
  };
  const timesteps = Number($("#timesteps").value || 0);
  const cfg = Number($("#cfg").value || 0);
  if (timesteps) options.inference_timesteps = timesteps;
  if (cfg) options.cfg_value = cfg;
  const backend = $("#backend").value;
  if (backend) options.tts_backend = backend;
  const preset = $("#voice-preset") ? $("#voice-preset").value : "neutral";
  const pitch = Number(($("#voice-pitch") && $("#voice-pitch").value) || 0);
  if (preset !== "neutral" || pitch) {
    options.voice_change = { preset, pitch_semitones: pitch || null };
  }

  return {
    source,
    source_lang: $("#source-lang").value || "auto",
    target_lang: $("#target-lang").value || "id",
    options
  };
}

async function submitJob(event) {
  event.preventDefault();
  showError("");
  const button = $("#submit-btn");
  let spec;
  try {
    spec = buildSpec();
  } catch (error) {
    showError(error.message);
    return;
  }
  button.disabled = true;
  try {
    const created = await api("/api/jobs", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(spec)
    });
    await loadJobs();
    selectJob(created.id);
  } catch (error) {
    showError(`${t("errorPrefix")}: ${error.message}`);
  } finally {
    button.disabled = false;
  }
}

/* ---------------- job list ---------------- */
async function loadJobs() {
  try {
    state.jobs = await api("/api/jobs?limit=40");
    renderQueue();
    if (state.selectedId) {
      const job = state.jobs.find((item) => item.id === state.selectedId);
      if (job) renderJob(job);
    }
  } catch (error) {
    console.error(error);
  }
}

function jobTitle(job) {
  if (job.result && job.result.title) return job.result.title;
  const source = job.spec.source || "";
  if (source.length > 60) return `${source.slice(0, 57)}…`;
  return source;
}

function renderQueue() {
  const list = $("#job-list");
  if (!list) return;
  list.innerHTML = "";
  $("#queue-empty").hidden = state.jobs.length > 0;
  for (const job of state.jobs) {
    const item = el("li", { class: `job-item ${job.id === state.selectedId ? "is-selected" : ""}`, onclick: () => selectJob(job.id) },
      el("div", { class: "ji-top" },
        el("span", { class: "ji-title" }, jobTitle(job)),
        el("span", { class: `status-pill ${job.status}` }, t(job.status))
      ),
      el("div", { class: "ji-meta" },
        el("span", {}, `${job.spec.source_lang || "auto"} → ${job.spec.target_lang}`),
        el("span", {}, t(`stage_${job.stage || "queued"}`)),
        el("span", {}, `${Math.round((job.progress || 0) * 100)}%`)
      ),
      el("div", { class: "ji-bar" }, el("i", { style: `width:${Math.round((job.progress || 0) * 100)}%` }))
    );
    list.append(item);
  }
}

/* ---------------- job detail ---------------- */
function selectJob(id, { scroll = true } = {}) {
  state.selectedId = id;
  const job = state.jobs.find((item) => item.id === id);
  if (job) renderJob(job);
  renderQueue();
  subscribe(id);
  $("#detail").hidden = false;
  if (scroll) $("#detail").scrollIntoView({ behavior: "smooth", block: "start" });
}

function subscribe(id) {
  if (state.events) {
    state.events.close();
    state.events = null;
  }
  const source = new EventSource(`/api/jobs/${id}/events`);
  source.addEventListener("job", (event) => {
    const job = JSON.parse(event.data);
    const index = state.jobs.findIndex((item) => item.id === job.id);
    if (index >= 0) state.jobs[index] = job; else state.jobs.unshift(job);
    if (job.id === state.selectedId) renderJob(job);
    renderQueue();
    if (["done", "failed", "canceled"].includes(job.status)) {
      source.close();
      state.events = null;
    }
  });
  source.onerror = () => {
    source.close();
    state.events = null;
    setTimeout(() => { if (state.selectedId === id) loadJobs(); }, 2000);
  };
  state.events = source;
}

function renderJob(job) {
  $("#detail-eyebrow").textContent = `${job.spec.source_lang} → ${job.spec.target_lang} · ${job.id}`;
  $("#detail-title").textContent = jobTitle(job);
  const meta = [];
  if (job.result && job.result.duration) meta.push(`${fmtTime(job.result.duration)}`);
  if (job.result && job.result.detected_lang) meta.push(`lang: ${job.result.detected_lang}`);
  if (job.result && job.result.transcript_source) meta.push(`transcript: ${job.result.transcript_source}`);
  if (job.result && job.result.uploader) meta.push(job.result.uploader);
  $("#detail-meta").textContent = meta.join(" · ");

  renderStageRail(job);
  const percent = Math.round((job.progress || 0) * 100);
  $("#progress-bar").style.width = `${percent}%`;
  $("#progress-label").textContent = `${percent}%`;
  $("#log-stage").textContent = t(`stage_${job.stage || "queued"}`);
  $("#cancel-btn").hidden = !["queued", "running"].includes(job.status);
  renderLogs(job);
  renderResult(job);
}

function renderStageRail(job) {
  const rail = $("#stage-rail");
  rail.innerHTML = "";
  const stages = stagesFor(job);
  const currentIndex = stages.indexOf(job.stage);
  const finished = ["done", "failed", "canceled"].includes(job.status);
  stages.forEach((stage, index) => {
    let cls = "stage";
    if (finished && job.status === "done") cls += " done";
    else if (index < currentIndex) cls += " done";
    else if (index === currentIndex && !finished) cls += " active";
    rail.append(el("span", { class: cls }, el("i"), t(`stage_${stage}`)));
  });
}

function renderLogs(job) {
  const box = $("#log");
  box.innerHTML = "";
  const logs = job.logs || [];
  if (!logs.length) {
    box.append(el("li", {}, el("span", {}, t("emptyLog"))));
    return;
  }
  for (const entry of logs.slice(-120)) {
    const time = (entry.t || "").slice(11, 19);
    box.append(el("li", { class: entry.level || "info" }, el("time", {}, time), el("span", {}, entry.message)));
  }
  box.scrollTop = box.scrollHeight;
}

function artifact(job, name) {
  return (job.result && job.result.artifacts || []).find((item) => item.name === name);
}

function artifactUrl(job, name) {
  return `/api/jobs/${job.id}/files/${encodeURIComponent(name)}`;
}

function renderResult(job) {
  const result = job.result;
  const downloadsPanel = $("#downloads-panel");
  const transcriptPanel = $("#transcript-panel");
  const players = $("#players");
  const player = $("#player");

  const voicePanel = $("#voice-panel");
  voicePanel.hidden = job.status !== "done";

  if (!result) {
    downloadsPanel.hidden = true;
    transcriptPanel.hidden = true;
    players.hidden = true;
    return;
  }

  const videoArtifacts = (result.artifacts || []).filter((item) => item.kind === "video" || item.kind === "audio");
  players.hidden = videoArtifacts.length === 0;
  if (videoArtifacts.length) {
    const dub = artifact(job, "dubbed.mp4") || artifact(job, "dubbed.m4a");
    const original = artifact(job, "original.mp4");
    const target = state.ab === "original" && original ? original : dub;
    if (target) {
      const url = artifactUrl(job, target.name);
      if (state.playerSrc !== url) {
        player.src = url;
        state.playerSrc = url;
      }
      $$("#ab-toggle button").forEach((button) => {
        button.classList.toggle("is-active", button.dataset.ab === state.ab);
        if (button.dataset.ab === "original") button.disabled = !original;
      });
    }
  }

  const stats = $("#stats");
  stats.innerHTML = "";
  const s = result.stats || {};
  const chips = [
    `${s.segments || 0} ${t("statSegments")}`,
    `${s.speech_seconds || 0}${t("statSpeech")}`,
    s.rtf ? `RTF ${s.rtf}` : null,
    `${t("statBackend")}: ${result.tts_backend || "-"}`,
    `${t("statTranslator")}: ${result.translator || "-"}`,
    `${t("statVoice")}: ${result.voice_mode || "-"}`
  ].filter(Boolean);
  for (const chip of chips) stats.append(el("span", { class: "stat" }, chip));

  downloadsPanel.hidden = false;
  const downloads = $("#downloads");
  downloads.innerHTML = "";
  for (const item of result.artifacts || []) {
    const icon = item.kind === "subtitle"
      ? `<path d="M4 5h16v11H9l-4 3V5z"/>`
      : item.kind === "data"
        ? `<path d="M8 4h8l4 4v12H4V4z"/><path d="M8 12h8M8 16h5"/>`
        : `<path d="M12 4v10m0 0 4-4m-4 4-4-4M4 18h16"/>`;
    downloads.append(el("a", { class: "download", href: artifactUrl(job, item.name), download: item.name },
      el("span", { html: `<svg viewBox="0 0 24 24" aria-hidden="true">${icon}</svg>` }),
      el("span", {}, item.label),
      el("span", { class: "size" }, fmtBytes(item.size))
    ));
  }

  transcriptPanel.hidden = !(result.segments || []).length;
  $("#segment-count").textContent = `${(result.segments || []).length} ${t("segmentsCount")}`;
  const transcript = $("#transcript");
  transcript.innerHTML = "";
  for (const segment of result.segments || []) {
    const speed = segment.speed && Math.abs(segment.speed - 1) > 0.02
      ? el("span", { class: "speed" }, `${segment.speed}×`)
      : null;
    transcript.append(el("div", { class: "trow" },
      el("span", { class: "t" }, `${fmtTime(segment.start)} → ${fmtTime(segment.end)}`),
      el("span", { class: "src" }, segment.text),
      el("span", { class: "dst" }, segment.translation, speed)
    ));
  }
}

/* ---------------- previews ---------------- */
async function previewVoice() {
  const button = $("#preview-voice");
  const original = button.textContent;
  showError("");
  if (state.voiceMode === "upload" && !state.referenceUploadId) {
    showError(t("needReference"));
    return;
  }
  button.disabled = true;
  button.textContent = t("previewLoading");
  try {
    const text = $("#tp-text").value.trim() || "Halo, ini contoh suara VoxTube Studio.";
    const response = await fetch("/api/preview/tts", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        text,
        language: $("#target-lang").value || "id",
        voice_mode: state.voiceMode,
        voice_description: $("#voice-desc").value.trim() || null,
        reference_upload_id: state.referenceUploadId
      })
    });
    if (!response.ok) {
      const body = await response.json().catch(() => ({ detail: response.statusText }));
      throw new Error(body.detail || response.statusText);
    }
    const blob = await response.blob();
    const audio = new Audio(URL.createObjectURL(blob));
    audio.play();
  } catch (error) {
    showError(`${t("errorPrefix")}: ${error.message}`);
  } finally {
    button.disabled = false;
    button.textContent = original;
  }
}

async function translatePreview() {
  const text = $("#tp-text").value.trim();
  if (!text) return;
  const out = $("#tp-out");
  out.textContent = t("tpLoading");
  try {
    const result = await api("/api/preview/translate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        text,
        source_lang: $("#source-lang").value || "auto",
        target_lang: $("#target-lang").value || "id"
      })
    });
    out.textContent = `${result.translated}  ·  ${result.provider}`;
  } catch (error) {
    out.textContent = `${t("errorPrefix")}: ${error.message}`;
  }
}

/* ---------------- events ---------------- */
function bindEvents() {
  $("#job-form").addEventListener("submit", submitJob);
  $("#swap-langs").addEventListener("click", () => {
    const source = $("#source-lang");
    const target = $("#target-lang");
    const sourceValue = source.value === "auto" ? "en" : source.value;
    const targetValue = target.value;
    source.value = targetValue;
    target.value = sourceValue;
  });
  $("#media-file").addEventListener("change", (event) => handleMediaFiles(event.target.files));
  $("#reference-file").addEventListener("change", (event) => handleReferenceFile(event.target.files[0]));
  $("#preview-voice").addEventListener("click", previewVoice);
  $("#tp-run").addEventListener("click", translatePreview);
  $("#refresh").addEventListener("click", loadJobs);
  $("#cancel-btn").addEventListener("click", async () => {
    if (!state.selectedId) return;
    try { await api(`/api/jobs/${state.selectedId}/cancel`, { method: "POST" }); } catch (error) { showError(error.message); }
    loadJobs();
  });
  $("#delete-btn").addEventListener("click", async () => {
    if (!state.selectedId) return;
    if (!confirm(t("confirmDelete"))) return;
    try {
      await api(`/api/jobs/${state.selectedId}`, { method: "DELETE" });
      state.selectedId = null;
      state.playerSrc = null;
      $("#detail").hidden = true;
      await loadJobs();
    } catch (error) { showError(error.message); }
  });

  $$("#voice-mode button").forEach((button) => {
    button.addEventListener("click", () => {
      state.voiceMode = button.dataset.mode;
      $$("#voice-mode button").forEach((item) => item.classList.toggle("is-active", item === button));
      $("#design-field").hidden = state.voiceMode !== "design";
      $("#reference-field").hidden = state.voiceMode !== "upload";
      $("#voice-hint").textContent = t(
        state.voiceMode === "design" ? "voiceDesignHint"
          : state.voiceMode === "upload" ? "voiceUploadHint" : "voiceCloneHint"
      );
    });
  });

  $$("#ab-toggle button").forEach((button) => {
    button.addEventListener("click", () => {
      state.ab = button.dataset.ab;
      state.playerSrc = null;
      const job = state.jobs.find((item) => item.id === state.selectedId);
      if (job) renderResult(job);
    });
  });

  const vcApply = $("#vc-apply");
  if (vcApply) vcApply.addEventListener("click", applyVoiceChange);
  const vcPreview = $("#vc-preview-btn");
  if (vcPreview) vcPreview.addEventListener("click", previewVoiceChange);
  const vcPitch = $("#vc-pitch");
  if (vcPitch) {
    vcPitch.addEventListener("input", () => {
      $("#vc-pitch-value").textContent = `${vcPitch.value} st`;
    });
  }

  $$("[data-ui-lang]").forEach((button) => {
    button.addEventListener("click", () => {
      window.currentLang = button.dataset.uiLang;
      localStorage.setItem("voxtube.lang", window.currentLang);
      applyLanguage();
      renderBadges();
    });
  });

  // Drag & drop onto the deck
  const deck = $(".deck");
  ["dragover", "drop"].forEach((type) => {
    deck.addEventListener(type, (event) => {
      event.preventDefault();
      if (type === "drop" && event.dataTransfer.files.length) handleMediaFiles(event.dataTransfer.files);
    });
  });
}

async function previewVoiceChange() {
  const job = state.jobs.find((item) => item.id === state.selectedId);
  if (!job) return;
  const preset = state.preset || "neutral";
  const pitch = Number($("#vc-pitch").value || 0);
  if (preset === "neutral" && !pitch) {
    showError(t("voiceChangerNeedChange"));
    return;
  }
  const button = $("#vc-preview-btn");
  const original = button.textContent;
  button.disabled = true;
  button.textContent = t("voiceChangerPreviewBusy");
  showError("");
  try {
    const response = await fetch(`/api/jobs/${job.id}/voice-preview`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ preset, pitch_semitones: pitch || null })
    });
    if (!response.ok) {
      const body = await response.json().catch(() => ({}));
      throw new Error(body.detail || response.statusText);
    }
    const blob = await response.blob();
    const player = $("#vc-preview");
    if (state.previewUrl) URL.revokeObjectURL(state.previewUrl);
    state.previewUrl = URL.createObjectURL(blob);
    player.src = state.previewUrl;
    player.hidden = false;
    await player.play().catch(() => {});
  } catch (error) {
    showError(`${t("errorPrefix")}: ${error.message}`);
  } finally {
    button.disabled = false;
    button.textContent = original;
  }
}

async function applyVoiceChange() {
  const job = state.jobs.find((item) => item.id === state.selectedId);
  if (!job) return;
  const preset = state.preset || "neutral";
  const pitch = Number($("#vc-pitch").value || 0);
  if (preset === "neutral" && !pitch) {
    showError(t("voiceChangerNeedChange"));
    return;
  }
  const button = $("#vc-apply");
  const hint = $("#vc-hint");
  const originalHint = hint.textContent;
  button.disabled = true;
  hint.textContent = t("voiceChangerBusy");
  showError("");
  try {
    const created = await api(`/api/jobs/${job.id}/revoice`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ preset, pitch_semitones: pitch || null })
    });
    await loadJobs();
    selectJob(created.id);
    hint.textContent = t("voiceChangerStarted");
  } catch (error) {
    hint.textContent = originalHint;
    showError(`${t("errorPrefix")}: ${error.message}`);
  } finally {
    button.disabled = false;
  }
}

function startPolling() {
  if (state.pollTimer) clearInterval(state.pollTimer);
  state.pollTimer = setInterval(() => {
    const active = state.jobs.some((job) => ["queued", "running"].includes(job.status));
    if (active || !state.selectedId) loadJobs();
  }, 6000);
}

async function init() {
  applyLanguage();
  bindEvents();
  await loadCapabilities();
  await loadVoicePresets();
  await loadJobs();
  startPolling();
  if (state.jobs.length) selectJob(state.jobs[0].id, { scroll: false });
}

document.addEventListener("DOMContentLoaded", init);
