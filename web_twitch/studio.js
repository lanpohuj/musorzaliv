"use strict";

const $ = (id) => document.getElementById(id);
const state = { token: "", id: null, job: null, draft: [], jobs: [], busy: false, generation: 0, names: {} };
const phases = {
  watching: "Наблюдение за эфиром", live_done: "Наблюдение завершено",
  created: "Подготовка", loading: "Загрузка исходника", source_ready: "Настройка задачи",
  analyzing: "Поиск моментов", review: "Отбор клипов", transcribing: "Распознавание речи", translating: "Адаптация",
  scripted: "Проверка дубляжа", preparing: "Сборка предпросмотра",
  preview: "Предпросмотр", exporting: "Экспорт", done: "Экспорт завершён", failed: "Этап прерван", paused: "Анализ на паузе",
};
const active = new Set(["watching", "loading", "analyzing", "transcribing", "translating", "preparing", "exporting"]);
const editPhases = new Set(["review", "scripted", "preview", "done"]);

function element(tag, properties = {}, children = []) {
  const node = document.createElement(tag);
  Object.assign(node, properties);
  node.append(...children);
  return node;
}

function button(text, handler, style = "secondary") {
  const node = element("button", { type: "button", className: "button " + style, textContent: text });
  node.addEventListener("click", handler);
  return node;
}

function errorMessage(message = "") {
  $("error").textContent = message;
  $("error").hidden = !message;
}

function stringifyError(detail) {
  if (typeof detail === "string") return detail;
  if (Array.isArray(detail)) return detail.map((part) => part.msg).join(". ");
  return "Запрос не выполнен.";
}

async function api(path, options = {}) {
  const headers = new Headers(options.headers || {});
  if (state.token) headers.set("x-twitch-token", state.token);
  if (options.json !== undefined) {
    headers.set("Content-Type", "application/json");
    options.body = JSON.stringify(options.json);
  }
  const response = await fetch("/api" + path, { ...options, headers });
  if (!response.ok) {
    const data = await response.json().catch(() => ({}));
    const fallback = response.status >= 500 ? "Сервер Studio не смог выполнить запрос. Обновите состояние задачи и повторите."
      : response.status === 403 ? "Доступ к запросу истёк. Обновите страницу Studio." : "Запрос не выполнен.";
    const detail = response.status === 403 ? fallback : (data.detail ? stringifyError(data.detail) : fallback);
    throw new Error(detail + " (HTTP " + response.status + ")");
  }
  return response;
}

const json = async (path, options) => (await api(path, options)).json();
const route = (suffix = "") => "/jobs/" + state.id + suffix;

function formatTime(value) {
  const seconds = Math.max(0, Math.floor(value || 0));
  const parts = [Math.floor(seconds / 60) % 60, seconds % 60].map((n) => String(n).padStart(2, "0"));
  if (seconds >= 3600) parts.unshift(String(Math.floor(seconds / 3600)));
  return parts.join(":");
}

async function catalogStatus() {
  const settings = await json("/status");
  state.fishPrice = settings.fish_price;
  state.token = settings.token;
  state.jobs = settings.jobs;
  const analysis = settings.analysis;
  $("services").replaceChildren(...[
    [analysis.provider, analysis.ready], ["Fish Audio", settings.fish],
  ].map(([name, ok]) => element("span", {
    className: "status-pill" + (ok ? " ready" : ""),
    textContent: name + (ok ? " · ключ задан" : " · нужен ключ"),
  })));
  renderJobs();
}

function renderJobs() {
  const items = state.jobs.map((job) => {
    const item = element("button", { type: "button", className: "job" }, [
      element("span", { textContent: job.label }),
      element("small", { textContent: phases[job.status] || job.status }),
    ]);
    item.setAttribute("aria-current", job.id === state.id ? "true" : "false");
    item.addEventListener("click", () => openJob(job.id));
    return item;
  });
  $("jobs").replaceChildren(...items);
}

async function openJob(id) {
  if (state.busy) {
    errorMessage("Предыдущий запрос ещё выполняется.");
    return;
  }
  const generation = ++state.generation;
  state.id = id;
  state.job = null;
  state.names = {};
  localStorage.setItem("twitch-job", id || "");
  errorMessage();
  if (!id) {
    $("start").hidden = false;
    $("project").hidden = true;
    renderJobs();
    return;
  }
  try {
    const job = await json("/jobs/" + id);
    if (generation === state.generation) apply(job);
  } catch (error) {
    if (generation === state.generation) errorMessage(error.message);
  }
}

function apply(job, keepDraft = false) {
  const same = state.job?.id === job.id;
  if (!same || (state.job.status !== job.status && job.status !== "source_ready")) {
    $("catalog").hidden = true;
    $("audio").pause();
    $("audio").hidden = true;
  }
  const voices = same && keepDraft ? getVoices() : job.voices || {};
  if (!same) {
    state.baseOrder = false;
    state.savedOnly = false;
  }
  if (!same || !keepDraft) state.draft = structuredClone(job.clips || []);
  if (!same || !keepDraft) {
    $("overlay-mode").value = job.overlay_mode || "subtitles_only";
    $("dubbing").checked = job.dubbing !== false;
    $("analysis-quality").value = job.analysis_quality || "standard";
    $("analysis-genre").value = job.editorial_genre || (job.vod ? "gameplay" : "other");
    loadTitleSettings(job.title_settings);
    $("title-style").hidden = $("overlay-mode").value === "subtitles_only";
  }
  state.id = job.id;
  state.job = job;
  state.jobs = [{ id: job.id, label: job.label, status: job.status },
    ...state.jobs.filter((previous) => previous.id !== job.id)];
  localStorage.setItem("twitch-job", job.id);
  $("start").hidden = true;
  $("project").hidden = false;
  $("phase").textContent = phases[job.status] || job.status;
  $("title").textContent = job.label;
  const progress = job.progress;
  $("progress").hidden = !progress;
  if (progress) {
    const counts = progress.total ? " · " + progress.done + "/" + progress.total : "";
    $("progress-text").textContent = progress.message + counts + analysisProgress(progress);
    const bar = $("progress").querySelector("progress");
    bar.max = Math.max(1, progress.total);
    if (job.status === "loading" || !progress.total) bar.removeAttribute("value");
    else bar.value = progress.done;
  }
  const note = $("state-note");
  const reserve = job.analysis_remaining || {};
  note.textContent = job.error || job.live_summary || (job.status === "review" && (reserve.candidates || reserve.windows)
    ? `В резерве ${reserve.candidates || 0} кандидатов и ${reserve.windows || 0} визуальных окон.` : "");
  if (["failed", "paused", "review"].includes(job.status) && job.analysis_stats)
    note.textContent = [note.textContent, analysisProgress(job.analysis_stats).replace(/^ · /, "")].filter(Boolean).join(" · ");
  note.hidden = !note.textContent;
  const setup = $("setup");
  setup.hidden = !job.source_info || active.has(job.status) || job.status === "done" || job.status === "failed";
  if (!setup.hidden) {
    $("source-image").src = "/api" + route("/source.jpg");
    const info = job.source_info;
    $("source-details").textContent = formatTime(info.duration) + " · " + info.width + "×" + info.height
      + (info.audio ? "" : " · без исходного звука");
    $("analysis-quality").disabled = job.status !== "source_ready";
    $("analysis-genre").hidden = job.status !== "source_ready";
    document.querySelector('label[for="analysis-genre"]').hidden = job.status !== "source_ready";
    renderEstimates();
    renderDubbing();
    for (const role of ["streamer", "guest"]) {
      $(role).value = voices[role] ?? "";
      $(role + "-name").textContent = state.names[$(role).value] || "";
    }
    $("ad-name").textContent = job.ad ? job.ad.label + " · " + job.ad.info.duration.toFixed(1) + " с" : "Без рекламы";
  }
  renderJobs();
  renderClips();
  renderActions();
  $("exports").hidden = job.status !== "done";
  if (job.status === "done") {
    $("folder").textContent = job.output;
    $("files").replaceChildren(...job.files.map((file) => element("li", { textContent: file })));
  }
}

const titleStyleInputs = {
  font_family: ["title-font", "Dela Gothic One"], font_size: ["title-size", 62], top_margin: ["title-top", 210], outline_width: ["title-outline", 7],
  duration: ["title-duration", 4], font_color: ["title-color", "&H00FFFFFF"],
  outline_color: ["title-border", "&H00000000"], animation: ["title-animation", true],
};
function assColor(rgb) {
  return "&H00" + rgb.slice(1).match(/../g).reverse().join("").toUpperCase();
}
function titleSettings() {
  return Object.fromEntries(Object.entries(titleStyleInputs).map(([key, [id]]) => {
    const el = $(id);
    return [key, el.type === "checkbox" ? el.checked : el.type === "color" ? assColor(el.value) : el.tagName === "SELECT" ? el.value : el.valueAsNumber];
  }));
}
function loadTitleSettings(settings) {
  for (const [key, [id, fallback]] of Object.entries(titleStyleInputs)) {
    const el = $(id);
    const value = settings?.[key] ?? fallback;
    if (el.type === "checkbox") el.checked = value;
    else if (el.type === "color") el.value = "#" + value.slice(4).match(/../g).reverse().join("");
    else el.value = value;
  }
}

function getVoices() {
  return { streamer: $("streamer").value.trim(), guest: $("guest").value.trim() };
}

function editedClips() {
  return state.draft.map((clip) => ({
    overlay_title: clip.titleDraft ?? null, regenerate_title: Boolean(clip.regenerate_title),
    id: clip.id, selected: clip.selected, start: clip.start, end: clip.end,
    camera_mode: clip.camera_mode, camera_box: clip.camera_box, ad_enabled: clip.ad_enabled !== false,
    ad_at: Number.isFinite(clip.ad_at) ? clip.ad_at : null,
    speech_reviewed: Boolean(clip.speech_reviewed),
    turns: clip.scripted ? clip.turns.map(({ start, end, role, russian }) => ({ start, end, role, russian })) : null,
  }));
}

async function perform(operation) {
  if (state.busy) return;
  state.busy = true;
  errorMessage();
  const generation = state.generation;
  const buttons = [...document.querySelectorAll("button:not(:disabled)")];
  buttons.forEach((btn) => { btn.disabled = true; });
  try {
    await operation(generation);
  } catch (error) {
    if (generation === state.generation) errorMessage(error.message);
  } finally {
    buttons.forEach((btn) => { btn.disabled = false; });
    state.busy = false;
  }
}

function analysisNote() {
  const job = state.job;
  const quality = $("analysis-quality").value;
  const estimate = job.analysis_estimates?.[quality];
  if (!estimate) return "";
  const costs = estimate.estimated_usd == null ? "Тариф модели уточняйте у провайдера."
    : `Ориентир API ≈ $${estimate.estimated_usd.toFixed(3)} за проход. При тяжёлых ответах расход может превысить $${estimate.approximate_upper_usd.toFixed(3)}.`;
  return `${estimate.coarse_windows} базовых окон, до ${estimate.dense_windows} плотных окон и ${estimate.reviews} глубоких проверок за проход. ${costs}`;
}

function renderEstimates() {
  $("estimate").textContent = state.job && ["source_ready", "review", "paused"].includes(state.job.status) ? analysisNote() : "";
}

function renderDubbing() {
  const enabled = $("dubbing").checked;
  $("dubbing-help").textContent = enabled
    ? "Вкл. — перевод и озвучка на русский через Fish Audio (может быть платно)"
    : "Выкл. — оригинальная звуковая дорожка";
  $("dubbing-voices").hidden = !enabled;
  const selected = state.draft.filter(c => c.selected);
  const clips = selected.filter(c => !c.dub_original);
  const turns = clips.flatMap(c => c.turns || []);
  const bytes = turns.reduce((total, turn) => total + new TextEncoder().encode(
    (turn.emotion && turn.emotion !== "neutral" ? "[" + turn.emotion + "] " : "") + turn.russian).length, 0);
  const price = state.job?.fish_price || state.fishPrice;
  const rate = price?.usd_per_million_utf8_bytes;
  $("dubbing-cost").textContent = !enabled ? "" : selected.length && !clips.length
    ? "Исходная речь уже русская. Fish Audio не нужен."
    : !bytes
    ? "Смета Fish Audio появится после подготовки перевода. Русскоязычные реплики сохранятся в оригинале."
    : `Fish Audio · ${turns.length} реплик · ${bytes.toLocaleString("ru-RU")} байт`
      + (rate == null ? " · уточните тариф модели" : ` · ≈ $${(bytes*rate/1e6).toFixed(4)} без повторов`);
}

function analysisProgress(stats) {
  if (!Number.isFinite(stats?.elapsed_seconds)) return "";
  const cost = stats.priced_responses ? " · River ≈ $" + stats.estimated_usd.toFixed(3) : "";
  return " · " + formatTime(stats.elapsed_seconds)
    + " · уникальных событий " + (stats.unique_candidates || 0)
    + " · проверено глубоко " + (stats.deep_checked || 0)
    + " · запросы River " + (stats.river_requests || 0)
    + " · повторы " + ((stats.transport_retries || 0) + (stats.schema_retries || 0))
    + " · таймауты " + (stats.timeouts || 0)
    + " · сохранено " + (stats.cache_saved || 0) + ", из кеша " + (stats.cache_hit || 0) + cost;
}

function confirmAnalysis(label, run, note = analysisNote()) {
  if (!note) return run();
  const panel = element("div", {id: "analysis-confirmation", className: "panel", role: "group"});
  panel.setAttribute("aria-label", "Подтверждение оценки анализа");
  const confirm = button(label, () => {
    panel.remove();
    run();
  }, "primary");
  panel.append(element("p", {textContent: note}), confirm, button("Отмена", () => panel.remove()));
  $("analysis-confirmation")?.remove();
  $("actions").append(panel);
  confirm.focus();
}

function action(name, confirmed = false, riverConfirmation = null) {
  const pending = state.job?.river_uncertain;
  if (!confirmed && pending && ["analyze", "retry", "script", "preview"].includes(name)) {
    confirmAnalysis("Повторить запрос River", () => action(name, true, pending.token),
      "River мог списать средства за потерянный ответ. Повтор этой проверки может быть оплачен отдельно. "
      + "Сохранённые результаты будут взяты из кеша, затем Studio продолжит оставшиеся этапы. "
      + analysisNote());
    return;
  }
  const stage = name === "retry" ? state.job?.operation : name;
  if (!confirmed && state.job?.manual_mode && ["script", "preview"].includes(stage)) {
    const chosen = state.draft.filter(clip => clip.selected);
    const seconds = chosen.reduce((total, clip) => total + clip.end-clip.start, 0);
    const words = chosen.reduce((total, clip) => total + (clip.local_asr?.words || 0), 0);
    const note = stage === "script"
      ? `River · ${chosen.length} эпизодов, ${words || "ожидается"} слов. Ориентир $0.02–$${(seconds/3500+.11).toFixed(2)} за анализ, перевод, проверку смысла и заголовки. Зависит от токенов и повторов.`
      : $("dubbing-cost").textContent + " · При необходимости новые заголовки готовит River.";
    confirmAnalysis("Подтвердить смету и начать", () => action(name, true, riverConfirmation), note);
    return;
  }
  if (!confirmed && ["analyze", "more"].includes(name)) {
    confirmAnalysis(name === "more" ? "Запустить проверку резерва" : "Запустить анализ",
      () => action(name, true));
    return;
  }
  perform(async () => {
    if (name === "export" && state.job.previewDirty) throw new Error("Соберите актуальный предпросмотр.");
    const job = await json(route("/action"), { method: "POST", json: {
      action: name,
      river_confirmation: riverConfirmation,
      confirm_manual_cost: confirmed,
      analysis_quality: $("analysis-quality").value,
      editorial_genre: $("analysis-genre").value,
      overlay_mode: $("overlay-mode").value,
      dubbing: $("dubbing").checked,
      title_settings: titleSettings(),
      voices: $("dubbing").checked && ["analyze", "script", "preview"].includes(name) ? getVoices() : null,
      clips: ["script", "preview"].includes(name) ? editedClips() : null,
    } });
    apply(editPhases.has(job.status) ? await json(route()) : job);
  });
}

async function importManualAnnotations(annotation, source = null) {
  const response = await fetch("/api" + route("/manual-annotations"), {method: "POST",
    headers: {"Content-Type": "application/json", "x-twitch-token": state.token},
    body: JSON.stringify({annotation, confirmed_source_id: source})});
  const result = await response.json();
  if (response.status === 409 && result.source_id) {
    const panel = $("actions");
    const offer = element("div", {className: "panel", id: "manual-source-confirmation"}, [
      element("p", {textContent: result.detail + " · " + result.duration + " с (в JSON " + result.annotation_duration + " с)."}),
      element("small", {textContent: "В видео: " + result.source_id + " · В JSON: " + result.annotation_source_id}),
      button("Подтверждаю, что это тот же исходник", () =>
        perform(() => importManualAnnotations(annotation, result.source_id))),
      button("Отмена", () => offer.remove()),
    ]);
    $("manual-source-confirmation")?.remove();
    panel.append(offer);
    return;
  }
  if (!response.ok) throw new Error(stringifyError(result.detail));
  apply(await json("/jobs/" + encodeURIComponent(result.id)));
}

function manualActions(panel) {
  const picker = element("input", {type: "file", accept: ".json,application/json", hidden: true});
  picker.addEventListener("change", () => {
    const file = picker.files[0];
    if (!file) return;
    perform(async () => {
      if (file.size > 2_000_000) throw new Error("Файл разметки слишком большой.");
      let data;
      try { data = JSON.parse(await file.text()); } catch { throw new Error("Файл разметки не является JSON."); }
      await importManualAnnotations(data);
    });
  });
  panel.append(picker, button("Создать клипы по моей разметке", () => picker.click()),
    button("Выбрать интервалы вручную", () => perform(() => importManualAnnotations(null))));
}

function renderActions() {
  const job = state.job;
  const panel = $("actions");
  state.actionSignature = actionSignature();
  panel.replaceChildren();
  const add = (label, name, style) => panel.append(button(label, () => action(name), style));
  for (const [id, batch] of Object.entries(job.batches_stats || {})) {
    if (!batch.highlight_trace) continue;
    const link = document.createElement("a");
    link.href = "/api" + route("/highlights?batch=" + encodeURIComponent(id));
    link.textContent = "Журнал окна " + id;
    panel.append(link);
  }
  if (job.source_info && !active.has(job.status)) {
    panel.append(element("a", {href: "/ui/annotate.html?job=" + encodeURIComponent(job.id) + "&build=1",
      textContent: "Ручная разметка видео"}));
  }
  if (job.highlight_trace) {
    const link = document.createElement("a");
    link.href = "/api" + route("/highlights");
    link.textContent = "Скачать журнал отбора";
    panel.append(link);
  }
  if (job.status === "watching") panel.append(button("Завершить наблюдение", () =>
    perform(async () => apply(await json(route("/stop-live"), {method: "POST"})))));
  for (const [i, id] of (job.batches || []).entries())
    panel.append(button("Подборка " + (i+1), () => openJob(id)));
  if (job.status === "analyzing") {
    if (job.pause_requested) panel.append(element("span", { textContent: "Останавливаю анализ · готовые результаты сохранены" }));
    else add("Остановить анализ", "pause", "secondary");
  }
  if (job.status === "paused") add("Продолжить анализ", "retry", "primary");
  if (job.status === "review" && (job.analysis_remaining?.candidates || job.analysis_remaining?.windows))
    add("Проверить резерв", "more", "secondary");
  if (job.status === "source_ready" && !job.manual_mode) add("Найти моменты", "analyze", "primary");
  if (!job.manual_mode && job.source_info && ["source_ready", "review", "scripted", "preview", "done"].includes(job.status))
    manualActions(panel);
  if (job.manual_mode && job.status === "review" && job.clips.some(clip => clip.selected && !clip.local_asr?.warnings))
    add("Распознать речь локально", "manual-asr", "secondary");
  if (job.status === "review" && job.clips.length) {
    if ($("dubbing").checked) add("Подготовить перевод", "script", "primary");
    else add("Собрать предпросмотр", "preview", "primary");
  }
  if (["scripted", "preview"].includes(job.status)) {
    const needsScript = $("dubbing").checked && state.draft.some((clip) => clip.selected && !clip.scripted);
    if (needsScript) add("Подготовить перевод", "script", "primary");
    else {
      add("Собрать предпросмотр", "preview", job.status === "preview" ? "secondary" : "primary");
      if ($("dubbing").checked) add("Проверить перевод", "script", "secondary");
    }
  }
  if (job.status === "preview" && !job.previewDirty) add("Экспортировать клипы", "export", "primary");
  if (!job.manual_mode && ["review", "scripted", "preview", "done"].includes(job.status))
    panel.append(button("Повторить поиск в новой задаче", () =>
      confirmAnalysis("Запустить повторный поиск", () => perform(async () =>
        apply(await json(route("/rescan"), {method: "POST"})))), "secondary"));
  if (job.status === "created") {
    if (job.source) add("Проверить исходник", "load", "primary");
    else panel.append(button("Выбрать исходное видео", () => $("local").click(), "primary"));
  }
  if (job.status === "failed") {
    if (job.operation !== "export" || job.manual_mode) add("Вернуться к настройкам", "back", "secondary");
    add(job.operation === "analyze" ? "Продолжить анализ" : "Повторить этап", "retry", "primary");
  }
  if (job.status === "done" || job.status === "failed" && job.manual_mode && job.files?.length) {
    panel.append(button("Открыть папку", () => perform(() => json(route("/open"), { method: "POST" })),
      job.status === "done" ? "primary" : "secondary"));
  }
}

function actionSignature() {
  return [$("dubbing").checked, state.job.status, state.job.highlight_trace, state.job.river_uncertain?.token, state.job.pause_requested, Object.keys(state.job.batches_stats || {}).length, state.job.batches?.length, !!state.job.previewDirty,
    state.draft.some((clip) => clip.selected && !clip.scripted)].join(":");
}

function dirty() {
  if (state.job?.status === "preview" && !state.job.previewDirty) {
    state.job.previewDirty = true;
    document.querySelectorAll("video.portrait").forEach((video) => { video.pause(); video.hidden = true; });
  }
  if (state.job && state.actionSignature !== actionSignature()) renderActions();
}

function newFile(file) {
  perform(async () => {
    const job = state.job?.status === "created" && !state.job?.vod ? state.job
      : await json("/jobs", { method: "POST", json: { label: file.name, overlay_mode: $("new-overlay").value } });
    apply(job);
    $("progress").hidden = false;
    $("progress").querySelector("progress").removeAttribute("value");
    $("progress-text").textContent = "Копирование видео на диск…";
    try {
      apply(await json(route("/asset/source?name=" + encodeURIComponent(file.name)), {
        method: "PUT", body: file, headers: { "Content-Type": "application/octet-stream" },
      }));
    } finally {
      if (state.job?.status === "created") $("progress").hidden = true;
    }
  });
}

function input(label, value, handler, options = {}) {
  const control = element("input", { type: "number", value: value ?? "", step: ".001", ...options });
  control.setAttribute("aria-label", label);
  control.addEventListener("change", () => {
    handler(control.value === "" ? null : Number(control.value));
    dirty();
  });
  return element("div", {}, [element("label", {}, [label, control])]);
}

function checkbox(label, checked, handler) {
  const control = element("input", { type: "checkbox", checked });
  control.addEventListener("change", () => { handler(control.checked); dirty(); });
  return element("label", { className: "checkbox" }, [control, label]);
}

function select(label, options, value, handler) {
  const control = element("select", {}, options.map(([id, name]) => element("option", { value: id, textContent: name })));
  control.setAttribute("aria-label", label);
  control.value = value;
  control.addEventListener("change", () => { handler(control.value); dirty(); });
  return element("div", {}, [element("label", {}, [label, control])]);
}

function roleSelect(turn) {
  return select("Голос", [["streamer", "Стример"], ["guest", "Собеседник"], ["unknown", "Не определён · выберите голос"]],
    turn.role, (role) => { turn.role = role; });
}

function sourcePlayback(start, stopAt = () => Infinity) {
  const player = element("video", { controls: true, preload: "none", playsInline: true });
  const source = "/api" + route("/source");
  const fallback = "/api" + route("/source-window");
  let offset = 0;
  let target = start;
  let useWindows = false;
  let pendingPlay = false;
  let loadingWindow = false;
  const duration = state.job.source_info.duration;

  function seek(seconds, play = false) {
    target = Math.max(0, Math.min(duration - .02, seconds));
    pendingPlay = play;
    if (useWindows) {
      const index = Math.floor(target / 120);
      offset = index * 120;
      const path = fallback + "?index=" + index;
      if (!player.src.endsWith(path)) {
        loadingWindow = true;
        player.src = path;
        player.load();
        return;
      }
    }
    if (player.readyState) {
      player.currentTime = target - offset;
      if (pendingPlay) player.play().catch(() => {});
    }
  }
  player.addEventListener("loadedmetadata", () => {
    loadingWindow = false;
    player.currentTime = target - offset;
    if (pendingPlay) player.play().catch(() => {});
  });
  player.addEventListener("play", () => { pendingPlay = false; });
  player.addEventListener("ended", () => {
    const next = offset + 120;
    if (useWindows && next < Math.min(duration, stopAt())) seek(next, true);
  });
  player.addEventListener("error", () => {
    if (!useWindows) {
      useWindows = true;
      seek(target, pendingPlay);
    }
  });
  function load() {
    if (!player.src) {
      player.src = source;
      player.preload = "metadata";
    }
  }
  return { player, load, seek, time: () => loadingWindow ? target : offset + player.currentTime };
}

async function curate(action, args = {}, focus = null) {
  await perform(async (generation) => {
    await json(route("/curation"), { method: "POST", json: { action, clips: editedClips(), ...args } });
    const job = await json(route());
    if (generation === state.generation) {
      apply(job);
      if (focus) focusEpisode(focus);
    }
  });
}

function sourceEditor() {
  const duration = state.job.source_info?.duration;
  const panel = element("details", {className: "panel"}, [
    element("summary", {textContent: "Редактор исходного видео"}),
  ]);
  if (!duration) return panel;
  let start = 0;
  let end = Math.min(duration, 60);
  const source = sourcePlayback(start);
  const title = element("input", {type: "text", maxLength: 110, placeholder: "Название клипа"});
  const from = input("Начало, сек.", start, value => { start = value; source.seek(value); }, {min: 0, max: duration});
  const to = input("Конец, сек.", end, value => { end = value; source.seek(value); }, {min: 0, max: duration});
  function readTime(field) {
    const time = Number(source.time().toFixed(3));
    const control = field.querySelector("input");
    control.value = time;
    control.dispatchEvent(new Event("change"));
  }
  panel.addEventListener("toggle", () => panel.open ? source.load() : source.player.pause());
  panel.append(source.player, element("div", {className: "controls-row"}, [
    input("Перейти к позиции, сек.", 0, value => source.seek(value), {min: 0, max: duration}),
    from, to, button("Начало из плеера", () => readTime(from)), button("Конец из плеера", () => readTime(to)),
    element("label", {}, ["Название", title]),
    button("Добавить свой момент", () => curate("add", {start, end, title: title.value})),
  ]), button("Сохранить правки клипов", () => curate("save")));

  const clips = [...state.draft].sort((a, b) => a.start - b.start);
  if (clips.length) {
    let current = clips[0].id;
    const pick = select("Клип для разделения или объединения",
      clips.map(c => [c.id, formatTime(c.start) + " · " + c.title]), current, value => { current = value; });
    panel.append(element("div", {className: "controls-row"}, [
      pick, button("Разделить в позиции плеера", () => curate("split", { ids: [current], start: source.time() })),
      button("Объединить со следующим", () => {
        const ordered = [...state.draft].sort((a, b) => a.start - b.start);
        const next = ordered[ordered.findIndex(clip => clip.id === current) + 1];
        if (!next) return errorMessage("После выбранного клипа нет следующего эпизода.");
        curate("merge", { ids: [current, next.id] });
      }),
    ]));
  }
  return panel;
}

const positiveReasons = [["humor", "Юмор"], ["surprise", "Неожиданность"], ["story", "История"],
  ["emotion", "Эмоциональная реакция"], ["spectacle", "Зрелищность"], ["useful", "Полезная информация"]];
const negativeReasons = [["bored", "Скучный эпизод"], ["weak_hook", "Слабое начало"],
  ["no_payoff", "Нет развязки"], ["cut_early", "Обрезано слишком рано"], ["too_long", "Слишком длинный"],
  ["context", "Недостаточно контекста"], ["uninteresting", "Неинтересный момент"], ["duplicate", "Дубликат"], ["other", "Другая причина"]];
const genreOptions = [["other", "Другое"], ["gameplay", "Игровой момент"], ["guide", "Гайд или разбор"], ["talk", "Разговор"]];
const episodeKey = (row) => row.candidate_id || row.id;

function orderedEpisodes(rows, order) {
  if (state.baseOrder || !state.job.personalization?.active) return rows;
  const positions = new Map((order || []).map((id, index) => [id, index]));
  return [...rows].sort((a, b) => (positions.get(episodeKey(a)) ?? Infinity) - (positions.get(episodeKey(b)) ?? Infinity));
}

async function refreshEditorial() {
  if (!state.id) return;
  const next = await json(route());
  if (next.id !== state.id) return;
  Object.assign(state.job, {feedback: next.feedback, personalization: next.personalization});
  renderClips();
}

function editEpisode(row) {
  const key = episodeKey(row);
  const current = state.draft.find(clip => episodeKey(clip) === key);
  if (!current) {
    return curate("restore", {ids: [key]}, key);
  }
  focusEpisode(key);
}

function focusEpisode(key) {
  const clip = [...document.querySelectorAll("[data-edit-episode]")].find(el => el.dataset.editEpisode === key);
  if (clip) {
    clip.open = true;
    clip.querySelector('input[type="number"]')?.focus();
  }
}

function feedbackControls(row, fromLibrary = false) {
  const key = episodeKey(row);
  const current = state.job.feedback?.[key] || {};
  const wrap = element("div", {className: "feedback-controls"});
  const controls = element("div", {className: "controls-row"});
  const update = (values) => perform(async () => {
    await json(route("/feedback/" + encodeURIComponent(key)), {method: "PUT", json: values});
    await refreshEditorial();
    if (!$("preferences").hidden) await loadPreferences();
  });
  const toggle = (label, pressed, action) => {
    const control = button(label, action, pressed ? "primary" : "secondary");
    control.setAttribute("aria-pressed", String(Boolean(pressed)));
    return control;
  };
  controls.append(toggle("Нравится — хороший момент", current.vote === "like",
    () => update({vote: current.vote === "like" ? null : "like", reasons: []})),
  toggle("Не нравится — плохой момент", current.vote === "dislike",
    () => update({vote: current.vote === "dislike" ? null : "dislike", reasons: []})),
  toggle(current.saved ? "Сохранено для просмотра" : "Сохранить для просмотра", current.saved,
    () => update({saved: !current.saved})));
  if (fromLibrary) controls.append(button("Изменить границы", () => editEpisode(row)));
  wrap.append(controls);
  if (current.vote) {
    const reasons = element("div", {className: "controls-row"});
    for (const [id, label] of current.vote === "like" ? positiveReasons : negativeReasons) {
      const chosen = current.reasons?.includes(id);
      reasons.append(toggle(label, chosen, () => {
        const selected = new Set(current.reasons || []);
        if (chosen) selected.delete(id);
        else selected.add(id);
        update({vote: current.vote, reasons: [...selected]});
      }));
    }
    wrap.append(element("p", {className: "muted", textContent: current.vote === "like" ? "Что понравилось" : "Причина оценки (необязательно)"}), reasons);
  }
  if (fromLibrary) {
    const options = state.job.editorial_titles?.[key]?.variants || [];
    const title = element("input", {type: "text", maxLength: 90, value: current.corrected_title || "",
      placeholder: "Ваш заголовок"});
    wrap.append(element("div", {className: "controls-row"}, [
      button("Перегенерировать заголовок", () => perform(async () => {
        const answer = await json(route("/editorial-title/" + encodeURIComponent(key)), {method: "POST"});
        state.job.editorial_titles = {...state.job.editorial_titles, [key]: answer};
        renderClips();
      })),
      element("label", {}, ["Заголовок", title]),
      button("Сохранить заголовок", () => perform(async () => {
        const feedback = await json(route("/feedback/" + encodeURIComponent(key)), {
          method: "PUT", json: {corrected_title: title.value.trim() || null},
        });
        const clip = state.draft.find(item => episodeKey(item) === key);
        if (clip && feedback.corrected_title) {
          clip.titleDraft = feedback.corrected_title;
          dirty();
        }
        await refreshEditorial();
      })),
    ]));
    if (options.length) wrap.append(select("Новые варианты", [["", "Выберите заголовок"], ...options.map(title => [title, title])],
      "", value => { if (value) title.value = value; }));
  }
  return wrap;
}

function candidateLibrary() {
  const rows = orderedEpisodes(state.job.candidate_library || [], state.job.personalization?.candidate_order);
  const draftIds = new Set(state.draft.map(clip => clip.candidate_id));
  const saved = rows.filter(row => state.job.feedback?.[episodeKey(row)]?.saved);
  const expanded = new Set([...document.querySelectorAll("[data-feedback-episode][open]")].map(el => el.dataset.feedbackEpisode));
  const panel = element("details", {className: "panel", id: "candidate-library",
    open: Boolean($("candidate-library")?.open)}, [
    element("summary", {textContent: "Все кандидаты · " + rows.length}),
  ]);
  if (!rows.length) panel.append(element("p", {textContent: "Список появится после анализа в новой версии Studio."}));
  if (rows.length) panel.append(button(state.savedOnly ? "Показать всех" : "Только сохранённые · " + saved.length, () => {
    state.savedOnly = !state.savedOnly;
    renderClips();
  }));
  const statuses = {recommended: "Рекомендован", rejected: "Отклонён AI", reserve: "В резерве"};
  for (const row of state.savedOnly ? saved : rows) {
    const story = row.story || {};
    const item = element("details", {className: "panel", open: expanded.has(episodeKey(row))}, [
      element("summary", {textContent: formatTime(row.start) + "–" + formatTime(row.end) + " · " + row.title
        + " · " + statuses[row.status] + (Number.isFinite(row.score) ? " · " + row.score + "/100" : "")}),
      element("p", {textContent: row.review_reason}),
      element("p", {className: "muted", textContent: "Исходное предложение · "
        + formatTime(row.source_start) + "–" + formatTime(row.source_end)}),
    ]);
    item.dataset.feedbackEpisode = episodeKey(row);
    const source = sourcePlayback(row.start, () => row.end);
    source.player.addEventListener("timeupdate", () => {
      if (!source.player.paused && source.time() >= row.end) source.player.pause();
    });
    item.addEventListener("toggle", () => item.open ? source.load() : source.player.pause());
    item.append(source.player);
    const lines = [["Хук", story.hook], ["Контекст", story.setup], ["Развитие", story.development],
      ["Развязка", story.payoff || row.evidence], ["Конец", story.ending], ["Аудио", story.audio_evidence],
      ["Видео", story.video_evidence], ["Уверенность", Number.isFinite(story.confidence) ? story.confidence + "%" : ""],
      ["Длительность", story.duration_explanation], ["Проверка финального начала", story.exact_review?.opening],
      ["Проверка финальной развязки", story.exact_review?.payoff]];
    for (const [label, text] of lines) {
      if (text) item.append(element("p", {textContent: label + " · " + text}));
    }
    if (!draftIds.has(row.candidate_id)) item.append(button("Добавить в клипы",
      () => curate("restore", {ids: [row.candidate_id]})));
    item.append(feedbackControls(row, true));
    if (item.open && panel.open) source.load();
    panel.append(item);
  }
  return panel;
}

function referencePlayer(clip, panel) {
  const wrap = element("div", { className: "crop-wrap" });
  let playClip = false;
  const source = sourcePlayback(clip.start, () => playClip ? clip.end : Infinity);
  const player = source.player;
  const layer = element("div", { className: "crop-overlay", hidden: true, ariaHidden: "true" });
  const rect = element("div", { className: "crop-rect", hidden: true });
  layer.append(rect);
  wrap.append(player, layer);
  player.addEventListener("timeupdate", () => {
    if (playClip && source.time() >= clip.end) {
      playClip = false;
      player.pause();
    }
  });
  panel.addEventListener("toggle", () => panel.open ? source.load() : player.pause());
  if (panel.open) source.load();

  let origin = null;
  let box = null;
  function point(event) {
    const bounds = layer.getBoundingClientRect();
    const size = (at, start, span) => Math.max(0, Math.min(1, (at - start) / span));
    return [size(event.clientX, bounds.left, bounds.width), size(event.clientY, bounds.top, bounds.height)];
  }
  function draw(value) {
    rect.hidden = !value;
    if (!value) return;
    [rect.style.left, rect.style.top, rect.style.width, rect.style.height] = value.map((n) => n * 100 + "%");
  }
  function finish() {
    origin = null;
    layer.hidden = true;
    player.controls = true;
  }
  layer.addEventListener("pointerdown", (event) => {
    if (event.button !== 0) return;
    layer.setPointerCapture(event.pointerId);
    origin = point(event);
    box = null;
  });
  layer.addEventListener("pointermove", (event) => {
    if (!origin) return;
    const [x, y] = point(event);
    box = [Math.min(x, origin[0]), Math.min(y, origin[1]), Math.abs(x - origin[0]), Math.abs(y - origin[1])];
    draw(box);
  });
  const tools = element("div", { className: "controls-row" });
  const mode = select("Кадрирование", [["auto", "Вебка автоматически"], ["manual", "Ручная вебка"], ["off", "Только стрим"]],
    clip.camera_mode, (value) => {
      if (value === "manual" && !clip.camera_box) {
        mode.querySelector("select").value = clip.camera_mode;
        pick();
      } else {
        clip.camera_mode = value;
      }
    });
  function pick() {
    load();
    player.pause();
    player.controls = false;
    layer.hidden = false;
    draw(clip.camera_box || clip.cameras?.find((span) => span.end >= clip.start)?.box);
  }
  layer.addEventListener("pointerup", () => {
    if (origin && box && Math.min(box[2], box[3]) >= .03) {
      clip.camera_mode = "manual";
      clip.camera_box = box;
      mode.querySelector("select").value = "manual";
      dirty();
    }
    finish();
  });
  layer.addEventListener("pointercancel", finish);
  tools.append(mode, button("Выделить вебку мышью", pick), button("Смотреть клип", () => {
    playClip = true;
    source.seek(clip.start, true);
  }));
  return { wrap, tools, player, time: source.time, seek: source.seek };
}

function titleComposition(clip, reference) {
  const canvas = element("canvas", {width: 540, height: 960, className: "title-composition",
    ariaLabel: "Кадр с черновым оформлением заголовка"});
  const details = element("details", {className: "title-composition-panel"}, [
    element("summary", {textContent: "Настроить заголовок на кадре"}),
    canvas, element("small", {className: "muted", textContent: "Перетащите заголовок вверх или вниз. Итоговый вид проверяется в предпросмотре."}),
  ]);
  const controls = element("div", {className: "controls-row"});
  const fields = new Map();
  for (const [id, label] of [["title-font", "Шрифт"], ["title-size", "Размер"], ["title-top", "Отступ сверху"],
      ["title-outline", "Обводка"], ["title-color", "Текст"], ["title-border", "Цвет обводки"]]) {
    const field = $(id).cloneNode(true);
    field.removeAttribute("id");
    field.addEventListener("input", () => {
      if (field.value === "") return;
      $(id).value = field.value;
      $(id).dispatchEvent(new Event("input"));
    });
    fields.set(id, field);
    controls.append(element("label", {}, [label, field]));
  }
  details.append(controls);
  const context = canvas.getContext("2d");

  function draw() {
    if (!details.open || !context) return;
    const [width, height] = [canvas.width, canvas.height];
    const size = Math.min(76, Math.max(26, $("title-size").valueAsNumber || 62));
    const margin = Math.min(450, Math.max(140, $("title-top").valueAsNumber || 210));
    const title = (clip.titleDraft ?? clip.overlay_title?.text ?? "").trim();
    const band = title ? (margin+5*size+20)/2 : 0;
    context.fillStyle = "#171820";
    context.fillRect(0, 0, width, height);
    const player = reference.player;
    if (player.readyState >= 2 && player.videoWidth && player.videoHeight) {
      const ratio = Math.min(width/player.videoWidth, (height-band)/player.videoHeight);
      const [w, h] = [player.videoWidth*ratio, player.videoHeight*ratio];
      context.drawImage(player, (width-w)/2, band+(height-band-h)/2, w, h);
    }
    if (!title) return;
    context.font = "bold " + size/2 + "px " + JSON.stringify($("title-font").value) + ", sans-serif";
    context.textAlign = "center";
    context.textBaseline = "top";
    context.strokeStyle = $("title-border").value;
    context.fillStyle = $("title-color").value;
    context.lineWidth = Math.max(0, $("title-outline").valueAsNumber || 0);
    context.lineJoin = "round";
    const rows = [];
    for (const word of title.split(/\s+/)) {
      const previous = rows.at(-1);
      if (previous && context.measureText(previous + " " + word).width <= width-140) {
        rows[rows.length-1] = previous + " " + word;
      } else rows.push(word);
    }
    rows.forEach((row, index) => {
      const y = margin/2+index*size*.6;
      if (context.lineWidth > 0) context.strokeText(row, width/2-10, y, width-140);
      context.fillText(row, width/2-10, y, width-140);
    });
  }
  const move = event => {
    const bounds = canvas.getBoundingClientRect();
    $("title-top").value = Math.round(Math.min(450, Math.max(140, (event.clientY-bounds.top)*1920/bounds.height)));
    $("title-top").dispatchEvent(new Event("input"));
  };
  canvas.addEventListener("pointerdown", event => {
    if (event.button !== 0 || !(clip.titleDraft ?? clip.overlay_title?.text ?? "").trim()) return;
    const bounds = canvas.getBoundingClientRect();
    if ((event.clientY-bounds.top)*1920/bounds.height > 450+5*76) return;
    canvas.setPointerCapture(event.pointerId);
    move(event);
  });
  canvas.addEventListener("pointermove", event => {
    if (canvas.hasPointerCapture(event.pointerId)) move(event);
  });
  for (const event of ["timeupdate", "seeked", "loadeddata"]) reference.player.addEventListener(event, draw);
  const refresh = () => {
    fields.forEach((field, id) => { if (field.value !== $(id).value) field.value = $(id).value; });
    draw();
  };
  details.addEventListener("toggle", refresh);
  details.addEventListener("title-style", refresh);
  return { details, draw };
}

function renderClips() {
  const root = $("clips");
  const interrupted = ["paused", "failed"].includes(state.job.status)
    && ((state.job.operation === "analyze" && state.job.candidate_library?.length) || state.job.manual_mode);
  root.hidden = !editPhases.has(state.job.status) && !interrupted;
  if (root.hidden) return;
  const comparison = button(state.baseOrder ? "Персональный порядок" : "Сравнить с базовым порядком", () => {
    state.baseOrder = !state.baseOrder;
    renderClips();
  });
  const personalization = state.job.personalization;
  const controls = element("div", {className: "panel"}, [
    select("Тип содержимого", genreOptions, personalization?.genre || state.job.editorial_genre || "other", genre =>
      perform(async () => {
        await json(route("/editorial-genre"), {method: "PUT", json: {genre}});
        await refreshEditorial();
      })),
  ]);
  if (personalization?.active) controls.append(comparison, element("p", {className: "muted",
    textContent: state.baseOrder ? "Базовый порядок для этой подборки."
      : personalization.changed ? "Порядок учитывает оценки на других видео (" + personalization.evidence_sources + ")."
      : "Для этой подборки получилось то же расположение, что и в базовом порядке."}));
  const sections = [controls, sourceEditor(), ...(state.job.manual_mode ? [] : [candidateLibrary()]),
    element("h3", {textContent: "Подборка для экспорта"})];
  if (!state.draft.length) {
    const {covered_windows, candidates, finalists} = state.job;
    const counts = Number.isInteger(finalists)
      ? `Первичный поиск дал ${candidates ?? 0} кандидатов из ${covered_windows ?? 0} окон. Подробно проверено ${finalists}.`
      : `Просмотрено окон записи: ${covered_windows ?? 0}.`;
    root.replaceChildren(...sections, element("div", { className: "panel muted", textContent:
      "Готовых клипов нет. " + counts + " Ни один эпизод не прошёл проверку начала и развязки." }));
    return;
  }
  root.replaceChildren(...sections, ...orderedEpisodes(state.draft, personalization?.order).map((clip, index) => {
    const panel = element("details", { className: "panel clip", open: index === 0 });
    panel.dataset.editEpisode = episodeKey(clip);
    const original = state.job.clips.find((item) => item.id === clip.id);
    const summary = element("summary", {}, [
      element("strong", { textContent: clip.title }),
      element("span", { textContent: formatTime(clip.start) + "–" + formatTime(clip.end) + (Number.isFinite(clip.score) ? " · " + clip.score + "/100" : "") }),
    ]);
    const reference = referencePlayer(clip, panel);
    const preview = element("video", { controls: true, preload: "none", className: "portrait", playsInline: true });
    const hasPreview = !state.job.previewDirty && (state.job.status === "preview" || state.job.manual_mode && ["failed", "done", "scripted"].includes(state.job.status))
      && clip.selected && !!original.preview_key;
    const media = element("div");
    if (hasPreview) {
      preview.src = "/api" + route("/media/" + clip.id + "/preview") + "?v=" + original.preview_key;
      const source = element("details", {}, [
        element("summary", { textContent: "Исходный кадр и вебка" }), reference.wrap,
      ]);
      media.append(preview, source);
      source.addEventListener("toggle", () => { if (source.open) preview.pause(); });
      panel.addEventListener("toggle", () => { if (!panel.open) preview.pause(); });
    } else {
      media.append(reference.wrap);
    }
    const controls = element("div", { className: "clip-controls" }, [
      element("p", { textContent: clip.reason }),
      element("p", { className: "muted", textContent: clip.evidence }),
      checkbox("Включить в пачку", clip.selected, (value) => {
        clip.selected = value;
        renderDubbing();
        const regenerate = panel.querySelector("[data-title-regenerate]");
        if (regenerate) regenerate.disabled = !value;
      }),
      element("div", { className: "controls-row" }, [
        input("Начало VOD, сек.", clip.start, (value) => { clip.start = value; clip.scripted = false; clip.ad_at = null; },
          { min: 0, max: state.job.source_info.duration }),
        input("Конец VOD, сек.", clip.end, (value) => { clip.end = value; clip.scripted = false; clip.ad_at = null; },
          { min: 0, max: state.job.source_info.duration }),
      ]),
      reference.tools, feedbackControls(clip),
    ]);
    if (state.job.manual_mode) {
      const stage = original.manual_stage || {};
      const labels = [["asr", "ASR"], ["translation", "Перевод"], ["tts", "TTS"], ["sync", "Синхронизация"],
                      ["preview", "Предпросмотр"], ["export", "Экспорт"]];
      controls.prepend(element("p", {className: "muted", textContent: labels
        .map(([key, name]) => name + (stage[key] ? " ✓" : " —")).join(" · ")}));
      if (clip.manual_error) controls.prepend(element("p", {className: "notice error", textContent: clip.manual_error}));
      if (original.tts_issues?.length) {
        const issues = original.tts_issues.map(issue => element("li", {textContent:
          formatTime(issue.source_s) + " · " + issue.message + " Текст: " + issue.expected
          + (issue.recognized == null ? "" : " Распознано: " + (issue.recognized || "речь отсутствует"))}));
        controls.prepend(element("details", {className: "panel"}, [
          element("summary", {textContent: "Реплики для проверки · " + issues.length}), element("ul", {}, issues),
        ]));
      }
      const warnings = original.local_asr?.warnings || [];
      if (warnings.length && !clip.scripted && !hasPreview) {
        const list = element("ul", {className: "local-asr-warnings"}, warnings.map(warning =>
          element("li", {}, [
            button(formatTime(warning.source_start),
              () => reference.seek(Math.max(clip.start, warning.source_start-.25), true)),
            element("span", {textContent: warning.message}),
          ])));
        controls.prepend(element("details", {className: "panel"}, [
          element("summary", {textContent: "Проверить распознавание · " + warnings.length}),
          list,
        ]));
      }
    }
    if ($("overlay-mode").value !== "subtitles_only") {
      const composition = state.job.manual_mode ? titleComposition(clip, reference) : null;
      const title = element("input", { type: "text", maxlength: 90, value: clip.titleDraft ?? clip.overlay_title?.text ?? "",
        placeholder: "AI подготовит заголовок при сборке" });
      title.addEventListener("input", () => {
        clip.titleDraft = title.value;
        clip.regenerate_title = false;
        dirty();
        composition?.draw();
      });
      controls.append(element("label", {}, ["Заголовок в кадре", title]));
      if (clip.overlay_title?.variants?.length) {
        controls.append(select("Варианты AI", [["", "Выберите вариант"], ...clip.overlay_title.variants.map(v => [v, v])],
          title.value, (value) => {
            if (value) {
              title.value = clip.titleDraft = value;
              clip.regenerate_title = false;
              composition?.draw();
            }
          }));
        controls.append(element("small", {className: "muted", textContent: clip.overlay_title.reason}));
      }
      const regenerate = button("Перегенерировать заголовок", () => {
        clip.regenerate_title = true;
        dirty();
        if (!$("dubbing").checked || state.draft.every(c => !c.selected || c.scripted)) action("preview");
        else action("script");
      }, "secondary");
      regenerate.dataset.titleRegenerate = "";
      regenerate.disabled = !clip.selected;
      controls.append(regenerate);
      if (composition) controls.append(composition.details);
    }
    if (Number.isFinite(clip.hook_time)) controls.prepend(element("small", {className: "muted",
      textContent: "Хук на " + (clip.hook_time - original.start).toFixed(1) + " с · развязка на "
        + (clip.peak - original.start).toFixed(1) + " с от начала предложенной нарезки"}));
    if (clip.audience_views) controls.prepend(element("small", {className: "muted",
      textContent: "Зрительский клип Twitch · " + clip.audience_views.toLocaleString("ru-RU") + " просмотров"}));
    if (state.job.ad && (state.job.status !== "review" || !$("dubbing").checked)) {
      controls.append(element("div", { className: "controls-row" }, [
        checkbox("Рекламная пауза", clip.ad_enabled !== false, (value) => { clip.ad_enabled = value; }),
        input("Пауза от начала клипа, сек.", clip.ad_at, (value) => { clip.ad_at = value; },
          { min: .034, max: clip.end - clip.start }),
      ]), button("Взять точку из исходного плеера", () => {
        const point = Number((reference.time() - clip.start).toFixed(3));
        if (point <= 0 || point >= clip.end - clip.start) {
          errorMessage("Перейдите к паузе между репликами внутри выбранного клипа.");
          return;
        }
        clip.ad_at = point;
        const fields = controls.querySelectorAll('input[type="number"]');
        fields[fields.length - 1].value = point;
        errorMessage();
        dirty();
      }));
    }
    if (clip.scripted && clip.speech_warnings?.length) {
      controls.append(element("p", {textContent: clip.speech_warnings.join(" ")}),
        checkbox("Сверил речь и перевод с исходным видео", Boolean(clip.speech_reviewed),
          (value) => { clip.speech_reviewed = value; }));
    }
    panel.append(summary, element("div", { className: "clip-body" }, [media, controls]));
    if (clip.scripted && clip.turns.length) {
      const lines = element("details", { className: "turn-list" }, [
        element("summary", { textContent: "Реплики · " + clip.turns.length }),
      ]);
      clip.turns.forEach((turn, i) => {
        const text = element("textarea", { value: turn.russian, rows: 2, maxLength: 400 });
        text.addEventListener("input", () => { turn.russian = text.value; dirty(); renderDubbing(); });
        const spoken = original.spoken?.[i]?.russian;
        const row = element("div", { className: "turn" }, [
          element("p", { className: "turn-source", textContent: turn.english }),
          element("label", {}, ["Русская реплика", text]),
          element("div", { className: "controls-row" }, [
            roleSelect(turn),
            input("С, сек.", turn.start, (value) => { turn.start = value; }, { min: 0 }),
            input("До, сек.", turn.end, (value) => { turn.end = value; }, { min: 0 }),
          ]),
        ]);
        if (hasPreview && spoken && spoken !== turn.russian) {
          row.append(element("small", { textContent: "В предпросмотре: " + spoken }));
        }
        lines.append(row);
      });
      panel.append(lines);
    }
    return panel;
  }));
}

let catalogPage = 1;
let voiceQuery = "";
let sampleUrl;
async function playVoice(id, publicSample) {
  if (!/^[a-f0-9]{32}$/i.test(id)) throw new Error("Сначала выберите голос или введите ID.");
  const audio = $("audio");
  if (sampleUrl) URL.revokeObjectURL(sampleUrl);
  if (publicSample) {
    audio.src = publicSample;
  } else {
    const response = await api("/voice-sample/" + id, { method: "POST" });
    sampleUrl = URL.createObjectURL(await response.blob());
    audio.src = sampleUrl;
  }
  audio.hidden = false;
  await audio.play().catch(() => {});
}

async function loadCatalog(reset) {
  if (reset) {
    catalogPage = 1;
    voiceQuery = $("voice-query").value.trim();
    $("catalog-list").replaceChildren(element("p", { className: "muted", textContent: "Загрузка голосов…" }));
  }
  const data = await json("/voices?page=" + catalogPage + "&q=" + encodeURIComponent(voiceQuery));
  if (reset) $("catalog-list").replaceChildren();
  for (const voice of data.voices) {
    state.names[voice.id] = voice.title;
    const assign = (role) => {
      $(role).value = voice.id;
      $(role + "-name").textContent = voice.title;
      dirty();
    };
    $("catalog-list").append(element("div", { className: "voice-result" }, [
      element("span", { className: "voice-title", textContent: voice.title }),
      button("▶", () => perform(() => playVoice(voice.id, voice.sample))),
      button("Стример", () => assign("streamer")),
      button("Собеседник", () => assign("guest")),
    ]));
  }
  if (reset && !data.voices.length) $("catalog-list").textContent = "Голоса не найдены.";
  $("catalog-more").hidden = !data.more;
  catalogPage += 1;
}

$("new").addEventListener("click", () => openJob(null));
$("url-form").addEventListener("submit", (event) => {
  event.preventDefault();
  perform(async () => { apply(await json("/jobs", { method: "POST", json: { url: $("url").value, overlay_mode: $("new-overlay").value } })); });
});
$("local").addEventListener("change", (event) => {
  const file = event.target.files[0];
  event.target.value = "";
  if (file) newFile(file);
});
$("ad-file").addEventListener("change", (event) => {
  const file = event.target.files[0];
  event.target.value = "";
  if (!file) return;
  perform(async () => apply(await json(route("/asset/ad?name=" + encodeURIComponent(file.name)), {
    method: "PUT", body: file, headers: { "Content-Type": "application/octet-stream" },
  }), true));
});
$("catalog-toggle").addEventListener("click", () => {
  $("catalog").hidden = !$("catalog").hidden;
  if (!$("catalog").hidden) perform(() => loadCatalog(true));
});
$("voice-search").addEventListener("submit", (event) => { event.preventDefault(); perform(() => loadCatalog(true)); });
$("catalog-more").addEventListener("click", () => perform(() => loadCatalog(false)));
document.querySelectorAll(".voice-test").forEach((node) => {
  node.addEventListener("click", () => perform(() => playVoice($(node.dataset.role).value.trim())));
});
for (const role of ["streamer", "guest"]) {
  $(role).addEventListener("input", () => {
    $(role + "-name").textContent = state.names[$(role).value] || "";
    dirty();
  });
}

async function loadPreferences() {
  const profile = await json("/editorial/preferences");
  $("preferences-enabled").checked = profile.settings.enabled;
  $("preferences-ai").checked = profile.settings.ai_examples;
  const labels = new Map([...positiveReasons, ...negativeReasons]);
  const counts = values => Object.entries(values).sort((a, b) => b[1]-a[1])
    .map(([key, n]) => (labels.get(key) || key) + " (" + n + ")").join(", ") || "пока нет";
  $("preferences-summary").replaceChildren(
    element("span", {textContent: "Оценённых видео " + profile.rated_videos + " · нравится " + profile.likes
      + " · не нравится " + profile.dislikes + " · сохранено " + profile.saved}),
    element("p", {textContent: "Часто одобряется: " + counts(profile.liked_types)}),
    element("p", {textContent: "Причины отклонений: " + counts(profile.issues)}),
    element("p", {textContent: "Правки границ: " + profile.boundary_examples
      + " · начало раньше " + profile.start_earlier + ", позже " + profile.start_later
      + " · конец позже " + profile.end_later + ", раньше " + profile.end_earlier}),
    element("p", {textContent: !profile.settings.enabled ? "Персонализация отключена." : profile.ready
      ? "Порядок учитывает похожие оценённые эпизоды с других исходников."
      : "Базовый порядок до накопления 6 оценок на 3 видео, включая хотя бы две оценки каждого знака."}),
  );
}

$("preferences-toggle").addEventListener("click", () => {
  $("preferences").hidden = !$("preferences").hidden;
  if (!$("preferences").hidden) perform(loadPreferences);
});
for (const id of ["preferences-enabled", "preferences-ai"]) {
  $(id).addEventListener("change", () => perform(async () => {
    await json("/editorial/preferences", {method: "PUT", json: {
      enabled: $("preferences-enabled").checked, ai_examples: $("preferences-ai").checked,
    }});
    await loadPreferences();
    await refreshEditorial();
  }));
}
$("preferences-export").addEventListener("click", () => perform(async () => {
  const archive = await json("/editorial/export");
  const contents = JSON.stringify(archive, null, 2);
  const fallback = $("preferences-export-text");
  fallback.hidden = false;
  fallback.value = contents;
  const url = URL.createObjectURL(new Blob([contents], {type: "application/json"}));
  element("a", {href: url, download: "editorial-feedback.json"}).click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}));
$("preferences-import").addEventListener("change", event => {
  const file = event.target.files[0];
  event.target.value = "";
  if (file) perform(async () => {
    const result = await json("/editorial/import", {method: "POST", body: file, headers: {"Content-Type": "application/json"}});
    await loadPreferences();
    $("preferences-summary").append(element("p", {textContent: "Импортировано записей: " + result.imported}));
    await refreshEditorial();
  });
});

catalogStatus().then(() => {
  const previous = new URLSearchParams(location.search).get("job") || localStorage.getItem("twitch-job");
  if (previous && state.jobs.some((job) => job.id === previous)) openJob(previous);
}).catch((error) => errorMessage(error.message));

let polling = false;
setInterval(async () => {
  if (polling || state.busy || !state.job || !active.has(state.job.status)) return;
  const generation = state.generation;
  const id = state.id;
  polling = true;
  try {
    const job = await json("/jobs/" + id);
    if (!state.busy && generation === state.generation && id === state.id) {
      errorMessage();
      apply(job);
    }
  } catch (error) {
    if (generation === state.generation) errorMessage(error.message);
  } finally {
    polling = false;
  }
}, 1250);

for (const id of ["overlay-mode", "dubbing", ...Object.values(titleStyleInputs).map(([id]) => id)]) {
  $(id).addEventListener("change", () => {
    dirty();
    if (id === "dubbing") {
      if (!$("dubbing").checked) { $("audio").pause(); $("catalog").hidden = true; }
      renderDubbing();
    }
    if (id === "overlay-mode") {
      $("title-style").hidden = $("overlay-mode").value === "subtitles_only";
    }
    if (state.job && ["overlay-mode", "dubbing"].includes(id)) renderClips();
  });
}
for (const [id] of Object.values(titleStyleInputs)) {
  $(id).addEventListener("input", () => {
    for (const panel of document.querySelectorAll(".title-composition-panel[open]"))
      panel.dispatchEvent(new Event("title-style"));
    dirty();
  });
}

$("analysis-quality").addEventListener("change", renderEstimates);
