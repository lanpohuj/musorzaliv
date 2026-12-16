"use strict";

const $ = (id) => document.getElementById(id);
const state = { token: "", id: null, job: null, draft: [], jobs: [], busy: false, generation: 0, names: {} };
const phases = {
  automating: "Обработка видео", watching: "Наблюдение за эфиром", live_done: "Наблюдение завершено",
  created: "Подготовка", loading: "Загрузка исходника", source_ready: "Исходник готов",
  analyzing: "Поиск моментов", review: "Отбор клипов", transcribing: "Распознавание речи", translating: "Адаптация",
  scripted: "Проверка дубляжа", preparing: "Сборка предпросмотра",
  preview: "Предпросмотр", rebuilding: "Пересборка оформления", exporting: "Экспорт", done: "Экспорт завершён", failed: "Этап прерван", paused: "На паузе",
};
const active = new Set(["automating", "watching", "loading", "analyzing", "transcribing", "translating", "preparing", "rebuilding", "exporting"]);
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

class StudioRequestError extends Error {
  constructor(message, code) {
    super(message);
    this.code = code;
  }
}

async function api(path, options = {}) {
  const headers = new Headers(options.headers || {});
  if (state.token) headers.set("x-twitch-token", state.token);
  if (options.json !== undefined) {
    headers.set("Content-Type", "application/json");
    options.body = JSON.stringify(options.json);
  }
  let response;
  try {
    response = await fetch("/api" + path, { ...options, headers });
  } catch {
    if (options.signal?.aborted) {
      throw new StudioRequestError("Локальный сервер Studio не ответил вовремя.", "timeout");
    }
    throw new StudioRequestError("Связь с локальным сервером Studio прервалась. Проверьте, запущена ли Studio.", "connection");
  }
  if (!response.ok) {
    const data = await response.json().catch(() => ({}));
    const stale = response.headers.get("X-Studio-Error") === "stale-token";
    const fallback = response.status >= 500 ? "Сервер Studio не смог выполнить запрос. Обновите состояние задачи и повторите."
      : stale ? "Сеанс Studio устарел. Обновите страницу Studio."
      : response.status === 403 ? "Локальный сервер отклонил запрос."
      : response.status === 400 ? "Проверьте ссылку и настройки новой задачи." : "Запрос не выполнен.";
    const detail = response.status === 403 || response.status >= 500 ? fallback
      : data.source_error ? sourceFailure(data.source_error) : data.detail ? stringifyError(data.detail) : fallback;
    throw new StudioRequestError(detail + " (HTTP " + response.status + ")", stale ? "stale-token" : response.status);
  }
  return response;
}

function sourceFailure(error) {
  const stage = {url: "Проверка ссылки", dependencies: "Проверка зависимостей", metadata: "Получение метаданных",
    download: "Загрузка", merge: "Объединение дорожек", probe: "Проверка файла",
    thumbnail: "Подготовка контрольного кадра", load: "Подготовка исходника"}[error.stage] || "Подготовка исходника";
  return stage + " · " + error.message + " " + error.action + " Код: " + error.code
    + (error.exit_code != null ? ", yt-dlp: " + error.exit_code : "") + " · Журнал: " + error.diagnostic_id;
}

async function json(path, options = {}) {
  const {timeoutMs, ...request} = options;
  const controller = timeoutMs ? new AbortController() : null;
  const timer = controller && setTimeout(() => controller.abort(), timeoutMs);
  try {
    const params = controller ? {...request, signal: controller.signal} : request;
    let response;
    try {
      response = await api(path, params);
    } catch (error) {
      if (error.code !== "stale-token" || path === "/jobs") throw error;
      const settings = await json("/status", {timeoutMs: 1500});
      if (typeof settings.token !== "string") throw error;
      state.token = settings.token;
      response = await api(path, params);
    }
    try {
      return await response.json();
    } catch (error) {
      if (controller?.signal.aborted)
        throw new StudioRequestError("Ответ локального сервера Studio не получен вовремя.", "timeout");
      if (error instanceof TypeError)
        throw new StudioRequestError("Ответ локального сервера Studio прервался.", "connection");
      throw new StudioRequestError("Локальный сервер Studio вернул некорректный ответ.", "invalid-response");
    }
  } finally {
    if (timer) clearTimeout(timer);
  }
}
const route = (suffix = "") => "/jobs/" + state.id + suffix;

function formatTime(value) {
  const seconds = Math.max(0, Math.floor(value || 0));
  const parts = [Math.floor(seconds / 60) % 60, seconds % 60].map((n) => String(n).padStart(2, "0"));
  if (seconds >= 3600) parts.unshift(String(Math.floor(seconds / 3600)));
  return parts.join(":");
}

function sourceProgress(progress) {
  const {downloaded_bytes: downloaded, total_bytes: total, total_estimated: estimated, speed, eta} = progress;
  const mib = bytes => (bytes / 1048576).toLocaleString("ru", {maximumFractionDigits: 1}) + " МиБ";
  const details = [progress.message];
  if (Number.isFinite(downloaded)) {
    if (total > 0) details.push(Math.min(100, 100 * downloaded / total).toFixed(1) + "%");
    details.push(mib(downloaded) + (total > 0 ? " / " + (estimated ? "≈" : "") + mib(total) : ""));
  }
  if (speed > 0) details.push(mib(speed) + "/с");
  if (Number.isFinite(eta) && eta > 0) details.push("Осталось " + formatTime(eta));
  return details.join(" · ");
}

function applyNewPreset() {
  const preset = state.newPresets?.[$("new-preset").value];
  $("new-overlay").value = preset?.overlay_mode || "title_only";
}

function resetNewPreset() {
  if (!state.defaultPreset) return;
  $("new-preset").value = state.defaultPreset;
  applyNewPreset();
}

$("new-preset").addEventListener("change", applyNewPreset);

async function catalogStatus() {
  const settings = await json("/status", {timeoutMs: 5000});
  state.fishPrice = settings.fish_price;
  state.token = settings.token;
  state.sourceRequestVersion = settings.source_request_version;
  state.jobs = settings.jobs;
  const analysis = settings.analysis;
  $("services").replaceChildren(...[
    [analysis.provider === "River" ? "River · DeepSeek V4.1 Flash 1017" : analysis.provider,
      analysis.ready, analysis.error || ""], ["Fish Audio", settings.fish, ""],
  ].map(([name, ok, error]) => element("span", {
    className: "status-pill" + (ok ? " ready" : ""),
    textContent: name + (error ? " · " + error : ok ? " · ключ задан" : " · нужен ключ"),
  })));
  const presets = await json("/appearance/presets");
  $("new-preset").replaceChildren(...Object.keys(presets).map(name => new Option(name, name)));
  state.newPresets = presets;
  state.defaultPreset = presets[settings.default_preset] ? settings.default_preset :
    Object.keys(presets).find(name => name.toLocaleLowerCase("ru") === "гташка") || "TikTok Yellow Bold";
  resetNewPreset();
  renderJobs();
}

function renderJobs() {
  const root = $("jobs");
  const query = $("history-search").value.trim().toLocaleLowerCase("ru");
  const jobs = state.jobs.filter(job =>
    [job.source_title, job.label, job.id].some(value => value?.toLocaleLowerCase("ru").includes(query)))
    .slice().sort((a,b) => (b.created_at || 0) - (a.created_at || 0));
  const nodes = new Map(Array.from(root.children, item => [item.dataset.jobId, item]));
  for (const [index, job] of jobs.entries()) {
    let item = nodes.get(job.id);
    if (!item) {
      item = element("button", {type: "button", className: "job"}, [element("span"), element("small")]);
      item.dataset.jobId = job.id;
      item.addEventListener("click", () => openJob(job.id));
    }
    nodes.delete(job.id);
    const title = shortJobLabel(job.source_title || job.label);
    if (item.firstChild.textContent !== title) item.firstChild.textContent = title;
    const phase = job.auto_finished ? (job.auto_issues ? "Есть замечания" : "Готово")
      : job.status === "paused" && job.operation === "analyze" ? "Анализ на паузе"
      : job.status === "paused" && job.production_status === "waiting_for_provider" ? "Ожидает провайдера"
      : job.status === "paused" && ["assemble", "prepare"].includes(job.operation) ? "Сборка приостановлена"
      : phases[job.status] || job.status;
    const date = job.created_at ? new Date(job.created_at * 1000).toLocaleDateString("ru-RU") : "";
    const info = [date, job.clip_count ? job.clip_count + " MP4" : "", phase].filter(Boolean).join(" · ");
    if (item.lastChild.textContent !== info) item.lastChild.textContent = info;
    const current = job.id === state.id ? "true" : "false";
    if (item.getAttribute("aria-current") !== current) item.setAttribute("aria-current", current);
    if (root.children[index] !== item) root.insertBefore(item, root.children[index] || null);
  }
  for (const node of nodes.values()) node.remove();
}

function shortJobLabel(label) {
  return label.replace(/(?: · (?:новый отбор|Автомонтаж|Мои метки|сюжетная карта))+$/i, "") || label;
}

async function openJob(id) {
  if (state.busy) {
    errorMessage("Предыдущий запрос ещё выполняется.");
    return;
  }
  disposeStudioEditor();
  for (const id of ["studio-export-player","studio-compare","studio-diagnostics","studio-confirm"])
    if ($(id).open) $(id).close();
  pauseInlineExports();
  const generation = ++state.generation;
  state.id = id;
  state.job = null;
  state.names = {};
  localStorage.setItem("twitch-job", id || "");
  errorMessage();
  if (!id) {
    resetNewPreset();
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

function apply(job, keepDraft = false, fromPoll = false) {
  const same = state.job?.id === job.id;
  const progressOnly = fromPoll && same && state.job.status === job.status;
  if (!same || (state.job.status !== job.status && job.status !== "source_ready")) {
    $("catalog").hidden = true;
    $("audio").pause();
    $("audio").hidden = true;
  }
  const voices = same && keepDraft ? getVoices() : job.voices || {};
  if (!same) {
    $("advanced-editor").open = localStorage.getItem("studio-diagnostics-" + job.id) === "open";
    state.baseOrder = false;
    state.savedOnly = false;
    state.storyBest = false;
    state.openClips = new Map();
  }
  if (!same || !keepDraft && !progressOnly) state.draft = structuredClone(job.clips || []);
  if (!same || !keepDraft && !progressOnly) {
    $("overlay-mode").value = job.overlay_mode || "subtitles_only";
    $("dubbing").checked = job.dubbing !== false;
    $("analysis-quality").value = job.analysis_quality || "standard";
    $("analysis-mode").value = job.analysis_mode || "highlights";
    $("narrative-genre").value = job.narrative_genre || "auto";
    $("story-visual").checked = Boolean(job.story_visual);
    $("analysis-genre").value = job.editorial_genre || (job.vod ? "gameplay" : "other");
  }
  state.id = job.id;
  state.job = job;
  const history = state.jobs.find(item => item.id === job.id);
  const summary = {id: job.id, label: job.label, status: job.status,
    source_title: job.source_title, created_at: job.created_at || history?.created_at,
    operation: job.operation, production_status: job.production_status,
    clip_count: job.exports?.filter(row => row.current !== false).length ?? (job.files?.length || 0),
    auto_finished: job.auto_stage === "finished", auto_issues: Boolean(job.auto_issues?.length)};
  if (history) Object.assign(history, summary);
  else state.jobs.unshift(summary);
  localStorage.setItem("twitch-job", job.id);
  $("start").hidden = true;
  $("project").hidden = false;
  const autoPhases = { analysis: "Поиск сюжетов", script: "Переводим речь", preview: "Создаём русский дубляж",
    recovery: "Автоматически исправляем проблемные реплики", export: "Проверяем готовые MP4" };
  const scheduledRetry = job.status === "paused" && job.provider_retry?.next_retry_at;
  const automaticLabel = job.status === "automating" ? autoPhases[job.auto_stage]
    : job.auto_stage === "finished" ? (job.auto_issues?.length ? "Часть клипов требует исправления" : "Готово")
    : null;
  $("phase").textContent = (scheduledRetry ? "Ожидаем автоматического продолжения" :
    job.production_status === "recovery_queued" ? "Восстановление продолжится автоматически" :
    job.production_status === "partial_result" ? "Часть клипов готова" :
    job.production_status === "waiting_for_resources" ? "Достигнут бюджет проекта" : null)
    || ((job.automatic_mode || job.operation === "assemble") && automaticLabel) || (job.status === "analyzing" && job.analysis_mode === "stories"
    ? "Построение сюжетной карты" : phases[job.status] || job.status);
  $("title").textContent = shortJobLabel(job.source_title || job.label);
  const progress = job.progress;
  $("progress").hidden = !progress;
  if (progress) {
    const counts = progress.total ? " · " + progress.done + "/" + progress.total : "";
    const batchPosition = progress.total ? " · " + Math.min(progress.done+1,progress.total) + " из " + progress.total : "";
    const batchSelection = job.clips?.filter(c => c.selected) || [];
    const batchReady = batchSelection.filter(c => c.appearance_current).length;
    const batchSummary = batchSelection.length ? " · Готово " + batchReady + " из " + batchSelection.length : "";
    $("progress-text").textContent = job.status === "loading" ? sourceProgress(progress)
      : job.operation === "assemble" ? progress.message + batchPosition + batchSummary
      : job.automatic_mode ? (automaticLabel || progress.message) + counts
      : progress.message + counts + analysisProgress(progress);
    const bar = $("progress").querySelector("progress");
    bar.max = Math.max(1, progress.total || 0);
    if (job.status === "loading" && progress.total_bytes > 0 && Number.isFinite(progress.downloaded_bytes)) {
      bar.max = progress.total_bytes;
      bar.value = Math.min(progress.downloaded_bytes, progress.total_bytes);
    } else if (job.status === "loading" || !progress.total) bar.removeAttribute("value");
    else bar.value = progress.done;
  }
  const note = $("state-note");
  const reserve = job.analysis_remaining || {};
  note.textContent = (job.source_error ? sourceFailure(job.source_error) : job.error) || job.live_summary || (job.status === "review" && (reserve.candidates || reserve.windows)
    ? `В резерве ${reserve.candidates || 0} кандидатов и ${reserve.windows || 0} визуальных окон.` : "");
  if (!job.automatic_mode && ["failed", "paused", "review"].includes(job.status) && job.analysis_stats)
    note.textContent = [note.textContent, analysisProgress(job.story_map
      ? {...job.analysis_stats, story_parts: job.story_map.parts.length} : job.analysis_stats).replace(/^ · /, "")]
      .filter(Boolean).join(" · ");
  const batchResult = job.operation === "assemble" && ["review", "paused", "failed"].includes(job.status);
  if (scheduledRetry) note.textContent = [note.textContent, job.provider_retry.kind === "source"
    ? "Studio автоматически попробует продолжить загрузку."
    : "Следующая безопасная попытка после " + new Date(scheduledRetry * 1000).toLocaleTimeString("ru-RU")
      + ". Неопределённые запросы проверяются отдельно."].filter(Boolean).join(" ");
  if (batchResult && job.clips.some(clip => clip.selected)) {
    note.textContent = studioBatchNote(note.textContent, job.auto_issues?.length);
  }
  note.hidden = !note.textContent || Boolean((job.clips?.length || job.story_map?.parts?.length)
    && !job.source_error && !batchResult && !scheduledRetry);
  const setup = $("setup");
  setup.hidden = !job.source_info || active.has(job.status) || job.status === "done" || job.status === "failed";
  if (!setup.hidden) {
    $("source-image").src = "/api" + route("/source.jpg");
    const info = job.source_info;
    $("source-details").textContent = formatTime(info.duration) + " · " + info.width + "×" + info.height
      + (info.audio ? "" : " · без исходного звука");
    $("analysis-quality").disabled = job.status !== "source_ready";
    const choosingMode = job.status === "source_ready" && !job.manual_mode;
    $("analysis-mode").hidden = !choosingMode;
    document.querySelector('label[for="analysis-mode"]').hidden = !choosingMode;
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
  if (!progressOnly) {
    renderClips();
    renderActions();
  } else if (state.actionSignature !== actionSignature()) {
    renderActions();
  }
  renderExports(job);
  renderWorkspace(job);
}

function pauseInlineExports() {
  $("files").querySelectorAll("video").forEach(video => video.pause());
}

function renderExports(job) {
  const rows = (job.exports || (job.files || []).map(file => ({file,title:file})))
    .slice().sort((a,b) => Number(Boolean(b.current))-Number(Boolean(a.current)) ||
      Number(Boolean(b.parts))-Number(Boolean(a.parts)) || (b.version || 1)-(a.version || 1));
  $("exports").hidden = !rows.length;
  const drafts = job.preliminary_exports || [];
  const signature = JSON.stringify([job.id,rows,drafts,job.tip_alternatives,active.has(job.status),
    job.clips.map(c => [c.id,c.selected,c.restyle_ready,c.appearance_current])]);
  if (state.exportsSignature === signature) return;
  state.exportsSignature = signature;
  $("preliminary").hidden = !drafts.length;
  $("preliminary-files").replaceChildren(...drafts.map(row => {
    const details = element("details", {}, [element("summary", {textContent: row.title + (row.audio === "mixed" ? " · частичный дубляж с оригиналом" : " · оригинальный звук")})]);
    details.addEventListener("toggle", () => {
      if (details.open) details.append(element("video", {controls: true, preload: "metadata",
        className: "portrait", src: "/api" + route("/preliminary/" + encodeURIComponent(row.file))}));
      else details.querySelector("video")?.remove();
    });
    return element("li", {}, [details]);
  }));
  pauseInlineExports();
  const grouped = new Map();
  const members = new Set(rows.flatMap(row => row.parts || []));
  const components = new Set(rows.filter(row => members.has(row.file)).map(row => row.clip_id));
  const currentIds = new Set(rows.filter(row => row.current).map(row => row.clip_id));
  for (const [id, longer] of Object.entries(job.tip_alternatives || {})) {
    if (currentIds.has(longer)) components.add(id);
  }
  for (const clip of job.clips) {
    if (clip.scene_parent && currentIds.has(clip.id)) components.add(clip.scene_parent);
  }
  for (const row of rows) {
    const key = row.clip_id || row.file;
    if (!grouped.has(key)) grouped.set(key,[]);
    grouped.get(key).push(row);
  }
  const versionText = row => "Версия " + (row.version || 1);
  const uri = row => "/api" + route("/exports/" + encodeURIComponent(row.file));
  const movie = row => element("video",{controls:true,preload:"metadata",playsInline:true,
    className:"portrait",src:uri(row),"ariaLabel":versionText(row)});
  const open = row => button("Открыть файл",() =>
    perform(() => json(route("/open?file="+encodeURIComponent(row.file)),{method:"POST"})));
  function metadata(row) {
    const date = row.created_at ? new Date(row.created_at*1000).toLocaleDateString("ru-RU") : "";
    return [versionText(row),date,Number.isFinite(row.duration) ? formatTime(row.duration) : "",
      row.appearance_preset || (row.appearance ? "Свой стиль" : ""),
      row.qa_status === "passed" ? "Проверен" : "Сохранённый экспорт"].filter(Boolean).join(" · ");
  }
  function expand(row) {
    pauseInlineExports();
    $("studio-export-heading").textContent = row.title + " · " + versionText(row);
    $("studio-export-screen").replaceChildren(movie(row));
    $("studio-export-player").showModal();
  }
  function preview(row, archived = false) {
    const details = element("details",{className:"studio-inline-export"},[
      element("summary",{textContent:archived ? "Посмотреть" : "Предпросмотр"})]);
    details.addEventListener("toggle",() => {
      if (!details.open) {
        details.querySelector("video")?.pause();
        details.querySelector(".studio-inline-media")?.remove();
        return;
      }
      pauseInlineExports();
      for (const other of $("files").querySelectorAll(".studio-inline-export[open]"))
        if (other !== details) other.open = false;
      if (!details.querySelector("video")) {
        const video = movie(row);
        details.append(element("div",{className:"studio-inline-media"},[
          video,button("Развернуть",() => expand(row)),
        ]));
      }
    });
    return details;
  }
  function actions(row, archived) {
    const controls = element("div",{className:"studio-version-actions"},[open(row)]);
    if (archived && row.clip_id && row.appearance && job.clips.some(c => c.id === row.clip_id)) {
      const restore = button("Использовать этот стиль",async () => {
        if (!await confirmStudio("Восстановить оформление?", "В редакторе появятся стиль и заголовок выбранной версии.")) return;
        return perform(async () => {
          await json(route("/appearance"),{method:"PUT",json:{clip_id:row.clip_id,restore_version:row.version}});
          apply(await json(route()));
          workspace.drafts.delete(job.id+":"+row.clip_id);
          if (workspace.editor?.clipId === row.clip_id) workspace.editor.reset();
          studioOpenClip(row.clip_id);
        });
      });
      restore.disabled = active.has(job.status);
      controls.append(restore);
    }
    if (!archived && row.clip_id && !active.has(job.status)
        && job.clips.some(c => c.id===row.clip_id && c.selected && c.restyle_ready && !c.appearance_current)) {
      controls.append(button("Пересобрать клип",() =>
        studioRefresh(() => studioAction("rebuild",{restyle_clip:row.clip_id}))));
    }
    return controls;
  }
  function compare(versions) {
    pauseInlineExports();
    const dialog = $("studio-compare");
    const content = $("studio-compare-players");
    const options = index => versions.map((row,i) =>
      new Option(versionText(row)+" · "+(row.appearance_preset || "Свой стиль"),String(i),false,index===i));
    const create = index => {
      const selector = element("select",{},options(index));
      selector.setAttribute("aria-label",index ? "Вторая версия" : "Первая версия");
      const view = element("div",{},[selector,movie(versions[index])]);
      selector.addEventListener("change",() => {
        view.querySelector("video").pause();
        view.lastChild.replaceWith(movie(versions[Number(selector.value)]));
      });
      return view;
    };
    content.replaceChildren(create(0),create(1));
    dialog.showModal();
  }
  const cards = [], originals = [];
  for (const versions of grouped.values()) {
    const [latest,...older] = versions;
    const commands = actions(latest,false);
    if (older.length) commands.append(button("Сравнить версии",() => compare(versions)));
    const history = element("details",{className:"studio-version-history"},[
      element("summary",{textContent:"История версий · "+older.length})]);
    history.addEventListener("toggle", () => {
      if (!history.open) {
        history.querySelectorAll("video").forEach(video => video.pause());
        history.querySelectorAll(".studio-inline-export[open]").forEach(details => { details.open = false; });
      }
    });
    for (const row of older) history.append(element("article",{className:"studio-version-row"},[
      element("strong",{textContent:row.title}),element("small",{textContent:metadata(row)}),preview(row,true),actions(row,true),
    ]));
    const thumb = latest.thumbnail_id || latest.clip_id;
    const section = components.has(latest.clip_id) ? originals : cards;
    section.push(element("li",{className:"studio-export-group"},[
      element("div",{className:"studio-export-cover"},[...(thumb ? [
        element("img",{src:studioThumb(thumb),alt:"",loading:"lazy"})] : [])]),
      element("div",{className:"studio-export-info"},[
        element("h3",{textContent:latest.title}),element("small",{textContent:metadata(latest)}),
        preview(latest),commands,...(older.length ? [history] : []),
      ]),
    ]));
  }
  if (originals.length) cards.push(element("li",{},[element("details",{},[
    element("summary",{textContent:"Исходные ролики · "+originals.length}),
    element("ul",{},originals)
  ])]));
  $("files").replaceChildren(...cards);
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
    translation: clip.translation_blocks?.filter(b => b.edited).map(b => ({
      id: b.id, text: b.adapted_text, start: b.start, end: b.end, speaker: b.speaker, confirmed: Boolean(b.confirmed),
    })) || null,
    turns: clip.scripted && !clip.translation_blocks ? clip.turns.map(({ start, end, role, russian }) => ({ start, end, role, russian })) : null,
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
    const current = state.job?.clips?.find(c => c.id === workspace.editor?.clipId);
    if (current) workspace.editor.refresh(current);
  }
}

function analysisNote() {
  const job = state.job;
  const quality = $("analysis-quality").value;
  if ($("analysis-mode").value === "stories" && (job.status === "source_ready" || job.story_map)) {
    if (!$("story-visual").checked) return "Карта всей записи по локальной речи, главам и монтажным границам. Запросов River: 0.";
    const budget = job.story_budget;
    const reviews = budget?.reviews[quality];
    const estimated = reviews && budget.estimated_per_review ? reviews * budget.estimated_per_review : null;
    return "После локальной карты River проверит до " + (budget?.reviews[quality] ?? "нескольких")
      + " спорных границ и частей. Будут отправлены кадры и реплики этих интервалов. "
      + (estimated != null ? "Ориентир без повторов ≈ $" + estimated.toFixed(3) + ". " : "")
      + (budget?.usd != null ? "Бюджет задачи $" + budget.usd.toFixed(2) + ". " : "")
      + "Фактическая стоимость зависит от токенов. Повторы и расходы видны в журнале.";
  }
  const estimate = job.analysis_estimates?.[quality];
  if (!estimate) return "";
  const costs = estimate.estimated_usd == null ? "Тариф модели уточняйте у провайдера."
    : `Ориентир API ≈ $${estimate.estimated_usd.toFixed(3)} за проход. При тяжёлых ответах расход может превысить $${estimate.approximate_upper_usd.toFixed(3)}.`;
  return `${estimate.coarse_windows} базовых окон, до ${estimate.dense_windows} плотных окон и ${estimate.reviews} глубоких проверок за проход. ${costs}`;
}

function renderEstimates() {
  const localStoryChoice = state.job?.status === "source_ready" && $("analysis-mode").value === "stories";
  $("narrative-genre").hidden = !localStoryChoice;
  $("narrative-genre-label").hidden = !localStoryChoice;
  $("story-visual-option").hidden = !localStoryChoice;
  $("story-visual").disabled = !state.job?.story_visual_available;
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
  const counts = Number.isFinite(stats.story_parts) ? " · частей на карте " + stats.story_parts
    : " · уникальных событий " + (stats.unique_candidates || 0) + " · проверено глубоко " + (stats.deep_checked || 0);
  return " · " + formatTime(stats.elapsed_seconds)
    + counts
    + " · запросы River " + (stats.river_requests || 0)
    + " · повторы " + ((stats.transport_retries || 0) + (stats.schema_retries || 0))
    + " · таймауты " + (stats.timeouts || 0)
    + " · ответов AI сохранено " + (stats.cache_saved || 0) + ", из кеша " + (stats.cache_hit || 0) + cost;
}

function confirmStudio(title,note) {
  const dialog = $("studio-confirm");
  if (dialog.open) return Promise.resolve(false);
  $("studio-confirm-heading").textContent = title;
  $("studio-confirm-note").textContent = note;
  dialog.returnValue = "";
  return new Promise(resolve => {
    dialog.addEventListener("close",() => resolve(dialog.returnValue === "yes"),{once:true});
    dialog.showModal();
  });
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

function action(name, confirmed = false, riverConfirmation = null, translationClip = null, previewClip = null) {
  const pending = state.job?.river_uncertain;
  if (!confirmed && pending && ["analyze", "retry", "script", "preview"].includes(name)) {
    confirmAnalysis("Повторить запрос River", () => action(name, true, pending.token, translationClip, previewClip),
      "River мог списать средства за потерянный ответ. Повтор этой проверки может быть оплачен отдельно. "
      + "Сохранённые результаты будут взяты из кеша, затем Studio продолжит оставшиеся этапы. "
      + analysisNote());
    return;
  }
  const stage = name === "retry" ? state.job?.operation : name;
  if (!confirmed && (stage === "script" || stage === "preview" && ($("dubbing").checked || state.job?.manual_mode))) {
    const focused = translationClip || previewClip;
    const chosen = state.draft.filter(clip => focused ? clip.id === focused : clip.selected);
    const seconds = chosen.reduce((total, clip) => total + clip.end-clip.start, 0);
    const words = chosen.reduce((total, clip) => total + (clip.local_asr?.words || 0), 0);
    const note = stage === "script"
      ? `Перевод и сверка · ${chosen.length} эпизодов, ${Math.round(seconds)} с, ${words || "ожидается"} слов. Провайдер может списать средства за новые запросы. Готовые блоки берутся из кеша.`
      : $("dubbing-cost").textContent + " · При необходимости новые заголовки готовит River.";
    confirmAnalysis("Подтвердить смету и начать", () => action(name, true, riverConfirmation, translationClip, previewClip), note);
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
      translation_clip: translationClip,
      preview_clip: previewClip,
      confirm_manual_cost: confirmed,
      analysis_quality: $("analysis-quality").value,
      analysis_mode: $("analysis-mode").value,
      narrative_genre: $("narrative-genre").value,
      story_visual: $("story-visual").checked,
      editorial_genre: $("analysis-genre").value,
      overlay_mode: $("overlay-mode").value,
      dubbing: $("dubbing").checked,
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
  const primary = $("actions");
  const advanced = $("advanced-actions");
  const hasClips = Boolean(job.clips?.length || job.story_map?.parts?.length || job.exports?.length);
  let panel = hasClips ? advanced : primary;
  state.actionSignature = actionSignature();
  primary.replaceChildren();
  advanced.replaceChildren();
  const add = (label, name, style) => panel.append(button(label, () => action(name), style));
  if (job.status === "paused" && (job.provider_retry?.next_retry_at || job.production_status === "recovery_queued")) {
    add("Приостановить автоматический повтор", "pause");
    return;
  }
  if (job.automatic_mode && !["review","finished"].includes(job.auto_stage) && job.source_info && ["review", "source_ready", "failed", "paused"].includes(job.status)) {
    if (job.automatic_mode === "manual" && !job.clips?.length) {
      manualActions(panel);
      return;
    }
    if (job.status === "source_ready" && job.start_when_ready) return;
    const pending = job.river_uncertain;
    const label = pending ? "Подтвердить повтор запроса River"
      : job.auto_stage ? "Продолжить обработку" : "Создать нарезки";
    panel.append(button(label, () => perform(async () => {
      apply(await json(route("/action"), {method:"POST", json:{action:"automatic",
        river_confirmation: pending?.token || null}}));
    }), "primary"));
    return;
  }
  if (job.status === "automating") {
    if (!job.pause_requested) add("Приостановить после текущей операции", "pause");
    return;
  }
  if (job.auto_stage === "finished") {
    // Details and targeted retries belong to the clip workspace.
  } else if (!job.automatic_mode && job.source_info && ["source_ready", "review", "scripted", "preview", "done"].includes(job.status)) {
    if (job.manual_mode && job.clips.some(clip => clip.selected)) {
      panel.append(button("Создать нарезки", () => perform(async () => {
        apply(await json(route("/action"), {method:"POST", json:{
          action:"automatic", dubbing:job.dubbing !== false,
        }}));
      }), "primary"));
    } else if (!job.manual_mode) {
      panel.append(button("Создать нарезки из этого видео", () => perform(async () => {
        apply(await json(route("/rescan?automatic=true"), {method:"POST"}));
      }), "primary"));
    }
  } else if (job.status === "watching") {
    primary.append(button("Завершить наблюдение", () =>
      perform(async () => apply(await json(route("/stop-live"), {method:"POST"})))));
  }
  if (!$("advanced-editor").open && !["analyzing", "paused", "failed", "created", "live_done"].includes(job.status)) return;
  if ($("advanced-editor").open) panel = advanced;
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
  for (const [i, id] of (job.batches || []).entries())
    panel.append(button("Подборка " + (i+1), () => openJob(id)));
  if (job.status === "analyzing") {
    if (job.pause_requested) panel.append(element("span", { textContent: "Останавливаю анализ · готовые результаты сохранены" }));
    else add("Остановить анализ", "pause", "secondary");
  }
  if (job.status === "paused") add("Продолжить анализ", "retry", "primary");
  if (["paused", "failed"].includes(job.status) && job.operation === "analyze" && job.story_map)
    add("Продолжить с сохранённой картой", "story-local", "secondary");
  if (job.status === "review" && (job.analysis_remaining?.candidates || job.analysis_remaining?.windows))
    add("Проверить резерв", "more", "secondary");
  if (job.status === "source_ready" && !job.manual_mode)
    add($("analysis-mode").value === "stories" ? "Построить сюжетную карту" : "Найти моменты", "analyze", "primary");
  if (!job.manual_mode && job.source_info && ["source_ready", "review", "scripted", "preview", "done"].includes(job.status))
    manualActions(panel);
  if (job.manual_mode && job.status === "review" && job.clips.some(clip => clip.selected && !clip.local_asr?.warnings))
    add("Распознать речь локально", "manual-asr", "secondary");
  if (job.status === "review" && job.clips.length) {
    if ($("dubbing").checked) {
      add("Подготовить перевод", "script", "primary");
      if (state.draft.some(clip => clip.selected && clip.scripted))
        add("Предпросмотр готовых клипов", "preview", "secondary");
    } else add("Собрать предпросмотр", "preview", "primary");
  }
  if (["scripted", "preview"].includes(job.status)) {
    const needsScript = $("dubbing").checked && state.draft.some((clip) => clip.selected && !clip.scripted);
    if (needsScript) add("Подготовить перевод", "script", "primary");
    else {
      add("Собрать предпросмотр", "preview", job.status === "preview" ? "secondary" : "primary");
      if ($("dubbing").checked) add("Проверить перевод", "script", "secondary");
    }
  }
  if (["done", "preview", "scripted"].includes(job.status) && job.clips.some(clip => clip.preview_key))
    add("Пересобрать оформление локально", "restyle", "secondary");
  if (job.status === "preview" && !job.previewDirty && !job.appearance_stale) add("Экспортировать клипы", "export", "primary");
  if (job.status === "review" && !job.previewDirty && $("dubbing").checked &&
      job.clips.some(clip => clip.selected && clip.preview_key && (clip.dub_original || clip.dub_status === "ready" || clip.dub_status === "audition")))
    add("Экспортировать готовые клипы", "export", "secondary");
  if (!job.manual_mode && ["review", "scripted", "preview", "done"].includes(job.status))
    panel.append(button("Повторить поиск в новой задаче", () =>
      confirmAnalysis("Запустить повторный поиск", () => perform(async () =>
        apply(await json(route("/rescan"), {method: "POST"}))),
        "Запустится прежний поиск хайлайтов. Смета на основе длительности исходника и настроек провайдера. "
        + (job.estimate?.usd != null ? "Ориентир первого прохода $" + job.estimate.usd : "")), "secondary"));
  if (!job.manual_mode && !job.story_map?.classification && ["review", "scripted", "preview", "done"].includes(job.status))
    panel.append(button("Построить сюжетную карту в новой задаче", () =>
      perform(async () => apply(await json(route("/rescan?mode=stories"), {method: "POST"}))), "secondary"));
  if (job.status === "created") {
    if (job.source) add("Проверить исходник", "load", "primary");
    else panel.append(button("Выбрать исходное видео", () => $("local").click(), "primary"));
  }
  if (job.status === "failed") {
    if (job.operation !== "export" || job.manual_mode) add("Вернуться к настройкам", "back", "secondary");
    if (job.source_error?.retryable !== false)
      add(job.operation === "analyze" ? "Продолжить анализ" : "Повторить этап", "retry", "primary");
  }
}

function actionSignature() {
  return [$("dubbing").checked, state.job.status, state.job.highlight_trace, state.job.river_uncertain?.token, state.job.pause_requested, state.job.provider_retry?.next_retry_at, Object.keys(state.job.batches_stats || {}).length, state.job.batches?.length, !!state.job.previewDirty,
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
      : await json("/jobs", { method: "POST", json: { label: file.name, ...newOptions() } });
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

function speechReview(summary, intervals, clipId = null) {
  const panel = element("section", {className: "panel"}, [
    element("h3", {textContent: "Проверка исходной речи"}),
    element("p", {textContent: "Подтверждено ASR " + Number(summary.confirmed_seconds || 0).toFixed(2)
      + " с · отмечено VAD " + Number(summary.vad_seconds || 0).toFixed(2)
      + " с · попыток ASR " + (summary.attempts || 0) + " · участков для проверки " + intervals.length}),
  ]);
  if (summary.segment_only)
    panel.append(element("p", {textContent: "Сегментов с текстом и без меток отдельных слов · " + summary.segment_only}));
  if (intervals.some(issue => ["vad_without_asr", "unconfirmed_retry"].includes(issue.reason)))
    panel.append(element("p", {textContent: "Обнаружена возможная речь, но Whisper не смог надёжно распознать слова. "
      + "Сюжетная карта и исходный звук доступны. Сверьте отмеченные участки перед дубляжом."}));
  const clock = at => formatTime(at) + "." + String(Math.round(at*1000)%1000).padStart(3, "0");
  intervals.forEach((issue, index) => {
    const {source_start: start, source_end: end} = issue;
    const item = element("details", {}, [
      element("summary", {textContent: clock(start) + " – " + clock(end) + " по исходнику"}),
    ]);
    if (issue.message) item.append(element("p", {textContent: issue.message}));
    for (const alternative of issue.alternatives || [])
      item.append(element("p", {textContent: "Неподтверждённый вариант Whisper · " + alternative}));
    const playback = sourcePlayback(start, () => end);
    playback.player.hidden = true;
    playback.player.addEventListener("timeupdate", () => {
      if (playback.time() >= end) playback.player.pause();
    });
    const transcript = element("div");
    const controls = element("div", {className: "controls-row"}, [
      button("Прослушать участок", () => {
        playback.player.hidden = false;
        playback.load();
        playback.seek(start, true);
      }),
      button("Проверить транскрипт", () => perform(async () => {
        const query = "?index=" + index + (clipId ? "&clip_id=" + encodeURIComponent(clipId) : "");
        const {rows} = await json(route("/asr-context" + query));
        transcript.replaceChildren(...(rows.length ? rows.map(row => element("p", {
          textContent: clock(row.start) + " · " + row.text,
        })) : [element("p", {textContent: "На этом участке нет сохранённого текста ASR."})]));
      })),
    ]);
    let chunk = 0;
    const chunkCount = Math.ceil((end-start)/24);
    if (chunkCount > 1)
      controls.append(select("Часть для повтора", Array.from({length: chunkCount}, (_, n) =>
        [String(n), clock(start+n*24) + " – " + clock(Math.min(end, start+(n+1)*24))]), "0", value => { chunk = Number(value); }));
    controls.append(button("Повторить распознавание", () => perform(async (generation) => {
      const job = await json(route("/action"), {method: "POST", json: {
        action: "asr-retry", speech_index: index, speech_clip: clipId, speech_offset: chunk,
      }});
      if (generation === state.generation) {
        apply(job, true);
      }
    })));
    item.append(controls, playback.player, transcript);
    for (const result of Object.values(state.job.asr_retry_results || {})) {
      if (result.start < start || result.start >= end) continue;
      item.append(element("p", {textContent: "Локальный повтор " + clock(result.start) + " – " + clock(result.end)
        + " · попыток " + result.review.attempts + " · "
        + ({success: "получен текст для сверки", uncertain: "осталась неопределённость",
            no_speech_confirmed: "речь не подтверждена", retryable_failure: "ошибка распознавания"}[result.review.status])}));
      for (const row of result.rows)
        item.append(element("p", {textContent: clock(row.start) + " · " + row.text}));
    }
    panel.append(item);
  });
  return panel;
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
  Object.assign(state.job, {feedback: next.feedback, personalization: next.personalization,
    story_personal_order: next.story_personal_order, story_boundary_preference: next.story_boundary_preference});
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

function storyTimeline(storyMap) {
  const editable = ["review", "scripted", "preview", "done"].includes(state.job.status);
  const time = value => Number(value.toFixed(3)) + " с";
  const categories = {recommended: "Рекомендован AI", potential: "Возможный сюжет",
    transition: "Переход", advertising: "Реклама", intro: "Заставка", repeat: "Повтор",
    filler: "Неинформативно", uncertain: "Требует просмотра"};
  const decisions = {approved: "Одобрено вами", rejected: "Отклонено вами"};
  const genreLabels = {auto: "Автоматически", gameplay: "Геймплей или стрим", commentary: "Видеоразбор",
    interview: "Интервью или подкаст", comedy: "Реакции и юмор", mixed: "Смешанный тип"};
  const grades = {evidence: "Есть речевые признаки", missing_evidence: "Требует проверки", unverified: "Не проверено",
    candidate: "Есть кандидат", context_needed: "Зависит от контекста", contested: "Спорная",
    provisional: "Предварительная", verified: "Подтверждено", strong: "Сильный", moderate: "Средний", weak: "Слабый"};
  function edit(action, row, payload = {}) {
    return perform(async () => {
      await json(route("/story-map"), {method: "POST", json: {
        action, revision: storyMap.revision, story_id: row?.story_id, ...payload,
      }});
      apply(await json(route()));
    });
  }
  let best = storyMap.parts.filter(row => row.category === "recommended" && row.decision !== "rejected")
    .sort((a, b) => b.score-a.score || a.start-b.start);
  best = orderedEpisodes(best.map(row => ({...row, candidate_id: row.story_id})), state.job.story_personal_order);
  const panel = element("section", {className: "panel"}, [
    element("h3", {textContent: "Сюжетная карта"}),
    element("div", {className: "controls-row"}, [
      button("Все сюжетные части · " + storyMap.parts.length, () => { state.storyBest = false; renderClips(); },
        state.storyBest ? "secondary" : "primary"),
      button("Лучшие по мнению AI · " + best.length, () => { state.storyBest = true; renderClips(); },
        state.storyBest ? "primary" : "secondary"),
    ]),
    element("p", {className: "muted", textContent: "Вся шкала · " + time(storyMap.duration) + " · River: "
      + (storyMap.statistics?.river_requests ?? 0) + " запросов в этом запуске"
      + (storyMap.statistics?.estimated_usd != null ? " · ≈ $" + storyMap.statistics.estimated_usd.toFixed(3) : "")}),
  ]);
  if (storyMap.notice) panel.append(element("p", {textContent: storyMap.notice}));
  if (storyMap.classification) {
    const detected = storyMap.classification;
    panel.append(element("p", {className: "muted", textContent: "Тип повествования · " + genreLabels[detected.kind]
      + (detected.ambiguous ? " · есть признаки нескольких жанров" : "")}));
    if (editable) {
      let genre = state.job.narrative_genre || "auto";
      panel.append(element("div", {className: "controls-row"}, [
        select("Тип для повторного анализа", Object.entries(genreLabels), genre, value => { genre = value; }),
        button("Пересчитать в новой задаче", () => perform(async () =>
          apply(await json(route("/rescan?mode=stories&genre=" + encodeURIComponent(genre)), {method: "POST"})))),
      ]));
    }
  }
  const [earlier, later] = state.job.story_boundary_preference || [0, 0];
  if (!state.baseOrder && (earlier || later)) panel.append(element("p", {className: "muted", textContent:
    "По вашим правкам других источников при просмотре проверьте до " + earlier + " с перед началом и до "
      + later + " с после конца. Границы карты сохранены."}));
  if (state.storyBest && !best.length) panel.append(element("p", {textContent:
    "Подтверждённых рекомендаций AI пока нет. Все части доступны для просмотра и выбора."}));
  if (editable && !state.storyBest) {
    let start = 0, end = Math.min(storyMap.duration, 45);
    panel.append(element("div", {className: "controls-row"}, [
      input("Начало, сек.", start, value => { start = value; }, {min: 0, max: storyMap.duration, step: .001}),
      input("Конец, сек.", end, value => { end = value; }, {min: 0, max: storyMap.duration, step: .001}),
      button("Восстановить фрагмент на карте", () => edit("recover", null, {start, end})),
    ]));
  }
  for (const row of state.storyBest ? best : storyMap.parts) {
    const arc = row.narrative;
    const speechIssues = (storyMap.asr_intervals || []).filter(issue =>
      issue.source_start < row.end && issue.source_end > row.start).length;
    const needsReview = arc?.status === "NEEDS_REVIEW" && row.decision !== "approved";
    const item = element("details", {className: "panel"}, [
      element("summary", {textContent: time(row.start) + " – " + time(row.end) + " · " + row.title
        + " · " + (needsReview ? "Требует проверки" : categories[row.category])
        + (!arc && row.score != null ? " · " + row.score + "/100" : "")
        + (row.decision ? " · " + decisions[row.decision] : "")
        + (speechIssues ? " · речь требует сверки" : "")}),
    ]);
    let stopAt = row.end;
    const player = sourcePlayback(row.start, () => stopAt);
    player.player.addEventListener("timeupdate", () => {
      if (player.time() >= stopAt) player.player.pause();
    });
    item.addEventListener("toggle", () => item.open ? player.load() : player.player.pause());
    function playback(from, until) {
      stopAt = until;
      player.load();
      player.seek(from, true);
    }
    item.append(player.player, element("div", {className: "controls-row"}, [
      button("Посмотреть", () => playback(row.start, row.end)),
      ...(row.start > 0 ? [button("Контекст до клипа", () => playback(Math.max(0, row.start-32), row.start))] : []),
      ...(row.end < storyMap.duration ? [button("Контекст после клипа", () => playback(row.end, Math.min(storyMap.duration, row.end+32)))] : []),
    ]));
    if (arc) {
      for (const [label, quote] of [["Тезис", arc.thesis], ["Объяснение или доказательство", arc.supporting?.[0]],
        ["Пример", arc.examples?.[0]], ["Вывод", arc.conclusion], ["Реплика после клипа", arc.after]]) {
        if (quote) item.append(element("p", {textContent: label + " · " + time(quote.start) + " · " + quote.text}));
      }
      for (const [key, label] of [["story_completeness", "Завершённость"], ["hook_quality", "Качество хука"],
        ["standalone_clarity", "Самостоятельность"], ["retention_potential", "Потенциал удержания"],
        ["boundary_confidence", "Уверенность в границах"]]) {
        item.append(element("p", {textContent: label + " · " + (grades[arc.metrics[key]] || "Не проверено")}));
      }
    }
    for (const [label, value] of [["Длительность", time(row.duration)], ["Описание", row.story_summary],
      ["Границы", row.boundary_reason], ["Рекомендация", row.recommendation_reason], ["Исключение", row.duration_explanation],
      ["Начало выбрано", row.start_reason], ["Конец выбран", row.end_reason],
      ["Хук", row.hook_time == null ? "" : time(row.hook_time)], ["Начало", row.setup], ["Развитие", row.development],
      ["Развязка", row.payoff], ["Финал", row.ending], ["Предыдущая часть", row.connection_to_previous],
      ["Следующая часть", arc?.next_link || row.connection_to_next], ["Темы по речи", (row.topics || []).join(", ")],
      ["Рекламная пауза", row.recommended_ad_point == null
        ? "Выберите вручную или отключите вставку." : time(row.recommended_ad_point) + " на исходной шкале"]]) {
      if (value) item.append(element("p", {textContent: label + " · " + value}));
    }
    if (editable) {
      let start = row.start, end = row.end, at = (row.start+row.end)/2;
      const controls = element("div", {className: "controls-row"}, [
        button("Одобрить", () => edit("approve", row)), button("Отклонить", () => edit("reject", row)),
        input("Начало, сек.", start, value => { start = value; }, {min: 0, max: storyMap.duration, step: .001}),
        input("Конец, сек.", end, value => { end = value; }, {min: 0, max: storyMap.duration, step: .001}),
        button("Изменить границы", () => edit("bounds", row, {start, end})),
        input("Точка разделения, сек.", at, value => { at = value; }, {min: row.start, max: row.end, step: .001}),
        button("Разделить на две", () => edit("split", row, {at})),
      ]);
      if (row.connection_to_next) controls.append(button("Объединить со следующей", () => edit("merge", row)));
      if (row.start > 0) controls.append(button("Объединить с предыдущей", () => edit("merge_previous", row)));
      if (arc?.extend_to) controls.append(button("Расширить до конца мысли · " + time(arc.extend_to), () => edit("extend", row)));
      for (const point of row.split_alternatives || []) controls.append(button("Разделить по смыслу · " + time(point.at),
        () => edit("split", row, {at: point.at})));
      for (const point of row.end_alternatives || []) controls.append(button("Альтернативный конец · " + time(point.at),
        () => edit("bounds", row, {start: row.start, end: point.at})));
      item.append(controls);
    }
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

const appearanceFonts = ["Dela Gothic One", "Montserrat ExtraBold", "Obelix Pro", "DejaVu Sans", "Arial", "Helvetica"];
const appearanceFields = {
  video: [
    ["safe_area", "Безопасные поля", [["universal", "Общие"], ["tiktok", "TikTok"], ["shorts", "YouTube Shorts"]]],
    ["position_x", "Положение видео X", 0, 1080], ["position_y", "Положение видео Y", 0, 1920],
    ["center_x", "Обрезка X", 0, 1080], ["center_y", "Обрезка Y", 240, 1680],
    ["height", "Макс. высота видео", 300, 1920], ["blur", "Размытие", 0, 24],
    ["background_offset_x", "Сдвиг фона X", -1920, 1920], ["background_offset_y", "Сдвиг фона Y", -1920, 1920],
    ["background", "Яркость фона", -.65, .15, .01], ["webcam", "Высота вебки, %", 25, 60],
    ["webcam_position", "Вебка", [["top", "Сверху"], ["bottom", "Снизу"]]],
  ],
  title: [
    ["font", "Шрифт", appearanceFonts.map(font => [font, font])], ["size", "Размер", 24, 110],
    ["color", "Цвет текста", "color"], ["border_color", "Цвет обводки", "color"],
    ["border", "Обводка", 0, 14], ["x", "Центр по горизонтали", 200, 880], ["y", "Отступ сверху", 200, 1520],
    ["width", "Ширина блока", 340, 900], ["line_spacing", "Межстрочный интервал", 1, 1.5, .01],
    ["rows", "Макс. строк", 1, 3],
    ["placement", "Расположение", [["seam", "Между панелями или сверху"], ["top", "Сверху"], ["manual", "Ручная позиция"]]],
    ["timing", "Показ", [["full", "Весь ролик"], ["first", "Первые N секунд"], ["range", "Диапазон"], ["hidden", "Скрыть"]]],
    ["start", "Начало, с", 0, 3600, .1], ["end", "Конец / первые N, с", .1, 3600, .1],
    ["uppercase", "Крупные буквы", "checkbox"], ["animated", "Анимация", "checkbox"],
  ],
  captions: [
    ["font", "Шрифт", appearanceFonts.map(font => [font, font])], ["size", "Размер", 24, 110],
    ["color", "Цвет текста", "color"], ["active", "Активное слово", "color"],
    ["border_color", "Цвет обводки", "color"], ["border", "Обводка", 0, 14],
    ["x", "Положение X", 48, 1010], ["y", "Положение Y", 260, 1520],
    ["words", "Слов в группе", 1, 10], ["lines", "Макс. строк", 1, 3],
    ["animated", "Анимация", "checkbox"],
  ],
};

function translationReview(clip) {
  const status = {equivalent: "Смысл подтверждён проверкой", human_verified: "Сверено вручную",
    suspected: "Замечание проверки", pending_review: "Ожидает сверки", missing: "Нет русского текста", ready: "Время задано",
    overlap: "Реплики перекрываются", unknown_speaker: "Укажите говорящего",
    misaligned: "Сверьте время с источником", tts_review: "Длительность или текст озвучки требуют проверки"};
  const list = element("details", {className: "turn-list", open: clip.translation_status === "NEEDS_TRANSLATION_REVIEW"}, [
    element("summary", {textContent: "Смысловые блоки · " + clip.translation_blocks.length}),
    element("p", {textContent: "Без русского текста · " + (clip.translation_missing || 0)
      + " · ожидают сверки · " + (clip.translation_pending || 0)
      + " · подозрения проверки · " + (clip.translation_suspicions || 0)}),
  ]);
  for (const block of clip.translation_blocks) {
    const row = element("div", {className: "turn"});
    const text = element("textarea", {value: block.adapted_text, rows: 2, maxLength: 400});
    const mark = () => { block.edited = true; dirty(); };
    const ok = element("input", {type: "checkbox", checked: Boolean(block.confirmed)});
    ok.addEventListener("change", () => { block.confirmed = ok.checked; mark(); });
    text.addEventListener("input", () => {
      block.adapted_text = text.value;
      block.confirmed = ok.checked = false;
      mark();
    });
    row.append(
      element("p", {textContent: (clip.start + block.source_start).toFixed(3) + " – "
        + (clip.start + block.source_end).toFixed(3) + " с · "
        + status[block.coverage_status] + " · " + (block.timing_status === "NEEDS_TIMING_REVIEW" ? "нужно проверить время" : status[block.timing_status])}),
      element("p", {className: "turn-source", textContent: block.source_text}),
      element("label", {}, ["Текст для озвучки", text]),
      element("label", {}, [ok, " Сверил смысл с английским оригиналом"]),
      element("div", {className: "controls-row"}, [
        select("Говорящий", [["streamer", "Рассказчик"], ["guest", "Собеседник"], ["unknown", "Не определён"]],
          block.speaker, value => { block.speaker = value; mark(); }),
        input("С, сек. клипа", block.start, value => { block.start = value; mark(); }, {min: 0, step: .001}),
        input("До, сек. клипа", block.end, value => { block.end = value; mark(); }, {min: 0, step: .001}),
      ]),
    );
    if (block.translated_text && block.translated_text !== block.adapted_text)
      row.append(element("p", {textContent: "Полный перевод · " + block.translated_text}));
    if (block.reason || block.timing_reason)
      row.append(element("small", {textContent: [block.reason, block.timing_reason].filter(Boolean).join(" · ")}));
    if (block.tts_recognized)
      row.append(element("small", {textContent: "В озвучке распознано · " + block.tts_recognized}));
    list.append(row);
  }
  list.append(element("div", {className: "controls-row"}, [
    button("Сохранить сверку", () => curate("save", {}, episodeKey(clip))),
    button("Перепроверить перевод этого клипа", () => action("script", false, null, clip.id)),
    ...(clip.scripted ? [button("Пересобрать дубляж этого клипа", () => action("preview", false, null, null, clip.id))] : []),
  ]));
  return list;
}

function renderClips() {
  const root = $("clips");
  const interrupted = ["paused", "failed"].includes(state.job.status)
    && ((state.job.operation === "analyze" && state.job.candidate_library?.length) || state.job.story_map || state.job.manual_mode);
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
  const library = state.job.story_map ? storyTimeline(state.job.story_map) : candidateLibrary();
  const mapReview = state.job.story_map?.asr_summary;
  const sections = [controls, sourceEditor(),
    ...(mapReview ? [speechReview(mapReview, state.job.story_map.asr_intervals || [])] : []),
    ...(state.job.manual_mode ? [] : [library]),
    element("h3", {textContent: "Подборка для экспорта"})];
  if (!state.draft.length) {
    if (state.job.story_map) {
      root.replaceChildren(...sections, element("div", {className: "panel muted", textContent:
        "Выберите сюжетную часть и добавьте её в экспорт."}));
      return;
    }
    const {covered_windows, candidates, finalists} = state.job;
    const counts = Number.isInteger(finalists)
      ? `Первичный поиск дал ${candidates ?? 0} кандидатов из ${covered_windows ?? 0} окон. Подробно проверено ${finalists}.`
      : `Просмотрено окон записи: ${covered_windows ?? 0}.`;
    root.replaceChildren(...sections, element("div", { className: "panel muted", textContent:
      "Готовых клипов нет. " + counts + " Ни один эпизод не прошёл проверку начала и развязки." }));
    return;
  }
  root.replaceChildren(...sections, ...orderedEpisodes(state.draft, personalization?.order).map((clip, index) => {
    const panel = element("details", { className: "panel clip", open: state.openClips.get(clip.id) ?? index === 0 });
    panel.addEventListener("toggle", () => {
      if (panel.isConnected) state.openClips.set(clip.id, panel.open);
    });
    panel.dataset.editEpisode = episodeKey(clip);
    const original = state.job.clips.find((item) => item.id === clip.id);
    const summary = element("summary", {}, [
      element("strong", { textContent: clip.title }),
      element("span", { textContent: formatTime(clip.start) + "–" + formatTime(clip.end) + (Number.isFinite(clip.score) ? " · " + clip.score + "/100" : "") }),
    ]);
    const reference = referencePlayer(clip, panel);
    const preview = element("video", { controls: true, preload: "none", className: "portrait", playsInline: true });
    const hasPreview = !state.job.previewDirty && (["preview", "review", "done"].includes(state.job.status)
      || state.job.manual_mode && ["failed", "scripted"].includes(state.job.status))
      && (state.job.dubbing === false || clip.translation_status !== "NEEDS_TRANSLATION_REVIEW")
      && !!original.preview_key;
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
      if (clip.manual_error) {
        const message = original.tts_issues?.length
          ? "Озвучка не прошла проверку. Подробности по репликам ниже."
          : clip.manual_error;
        controls.prepend(element("p", {className: "notice error", textContent: message}));
      }
      if (original.tts_issues?.length) {
        const issues = original.tts_issues.map(issue => element("li", {textContent:
          formatTime(issue.source_s) + " · " + issue.message + " Текст: " + issue.expected
          + (issue.recognized == null ? "" : " Распознано: " + (issue.recognized || "речь отсутствует"))
          + (issue.diagnostic?.cause ? " · " + issue.diagnostic.cause : "")}));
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
      const title = element("input", { type: "text", maxlength: 90, value: clip.titleDraft ?? clip.overlay_title?.text ?? "",
        placeholder: "AI подготовит заголовок при сборке" });
      title.addEventListener("input", () => {
        clip.titleDraft = title.value;
        clip.regenerate_title = false;
        dirty();
      });
      controls.append(element("label", {}, ["Заголовок в кадре", title]));
      if (clip.overlay_title?.variants?.length) {
        controls.append(select("Варианты AI", [["", "Выберите вариант"], ...clip.overlay_title.variants.map(v => [v, v])],
          title.value, (value) => {
            if (value) {
              title.value = clip.titleDraft = value;
              clip.regenerate_title = false;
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
    if (clip.asr_review)
      controls.append(speechReview(clip.asr_review, clip.asr_review.intervals, clip.id));
    if (clip.dub_gaps?.length)
      controls.append(element("p", {textContent: "Прослушайте паузы дубляжа на фоне исходной речи · от начала клипа: "
        + clip.dub_gaps.map(([start, end]) => start.toFixed(2) + "–" + end.toFixed(2) + " с").join(", ")}));
    if (clip.speech_warnings?.length)
      controls.append(element("p", {textContent: clip.speech_warnings.join(" ")}));
    if (clip.asr_review?.intervals.length || clip.scripted && clip.speech_warnings?.length)
      controls.append(checkbox(clip.scripted ? "Сверил речь и перевод с исходным видео"
        : "Прослушал спорные места и проверил полноту исходных реплик", Boolean(clip.speech_reviewed),
        (value) => { clip.speech_reviewed = value; }));
    panel.append(summary, element("div", { className: "clip-body" }, [media, controls]));
    if (clip.translation_blocks?.length) panel.append(translationReview(clip));
    if (!clip.translation_blocks && clip.scripted && clip.turns.length) {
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
async function playVoice(id, publicSample, styled = false) {
  if (!/^[a-f0-9]{32}$/i.test(id)) throw new Error("Сначала выберите голос или введите ID.");
  const audio = $(styled ? "dub-preview-audio" : "audio");
  $(styled ? "audio" : "dub-preview-audio").pause();
  if (sampleUrl) URL.revokeObjectURL(sampleUrl);
  if (publicSample) {
    audio.src = publicSample;
  } else {
    const response = await api("/voice-sample/" + id + (styled ? "?styled=true" : ""), { method: "POST" });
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
for (const [dialog,content] of [["studio-compare","studio-compare-players"],["studio-export-player","studio-export-screen"]]) {
  $(dialog).addEventListener("close",() => {
    $(content).querySelectorAll("video").forEach(video => video.pause());
    $(content).replaceChildren();
  });
}
$("open-exports").addEventListener("click", () => perform(() => json(route("/open"), {method: "POST"})));
$("fish-credit").addEventListener("click", () => perform(async () => {
  $("fish-credit-result").textContent = "";
  const value = await json("/fish/credit", {method: "POST"});
  $("fish-credit-result").textContent = "Кредит API · " + value.credit;
}));
let pendingFile = null;
const pendingSourceKey = "studio-pending-source";
const uncertainCreate = new Set(["connection", "timeout", "invalid-response", 500, 502, 503, 504]);

async function createLinkedJob(payload) {
  // A channel starts a live session. Its existing server guard owns that lifecycle.
  const channel = /^https:\/\/(?:www\.)?twitch\.tv\/[A-Za-z0-9_]{2,25}\/?(?:[?#].*)?$/.test(payload.url.trim());
  const fingerprint = JSON.stringify(payload);
  const pending = JSON.parse(sessionStorage.getItem(pendingSourceKey) || "null");
  const requestId = channel || state.sourceRequestVersion !== 1 ? null
    : pending?.fingerprint === fingerprint ? pending.id : crypto.randomUUID();
  if (requestId) sessionStorage.setItem(pendingSourceKey, JSON.stringify({id: requestId, fingerprint}));
  const submit = async () => {
    const job = await json("/jobs", {method: "POST", timeoutMs: 10000, json: {...payload, request_id: requestId}});
    if (!job || !/^[a-f0-9]{12}$/.test(job.id) || typeof job.status !== "string")
      throw new StudioRequestError("Локальный сервер Studio вернул некорректное состояние задачи.", "invalid-response");
    if (requestId) sessionStorage.removeItem(pendingSourceKey);
    return job;
  };
  try {
    return await submit();
  } catch (error) {
    if (!uncertainCreate.has(error.code) && error.code !== "stale-token") {
      if (requestId) sessionStorage.removeItem(pendingSourceKey);
      throw error;
    }
    for (const delay of [0, 500, 1200]) {
      if (delay) await new Promise(resolve => setTimeout(resolve, delay));
      let settings;
      try {
        settings = await json("/status", {timeoutMs: 1500});
      } catch {
        continue;
      }
      if (!settings || typeof settings.token !== "string" || !Array.isArray(settings.jobs)) throw error;
      state.token = settings.token;
      state.sourceRequestVersion = settings.source_request_version;
      state.jobs = settings.jobs;
      renderJobs();
      if ((requestId && settings.source_request_version === 1) || error.code === "stale-token") return submit();
      throw error;
    }
    const recovery = " Локальный сервер сейчас недоступен. В приложении нажмите ⌘R, чтобы восстановить подключение.";
    throw new StudioRequestError(error.message + recovery, error.code);
  }
}

function newOptions(youtube = false) {
  return {overlay_mode: $("new-overlay").value, automatic_mode: $("new-mode").value,
    dubbing: $("new-dub").checked, preset: $("new-preset").value,
    youtube_quality: $("new-youtube-quality").value,
    start_when_ready: $("new-auto-start").checked, review_before_preparation:
      !youtube || $("new-mode").value === "manual" || $("new-review").checked,
    budget_usd: $("new-budget").value === "" ? null : $("new-budget").valueAsNumber};
}
$("advanced-editor").addEventListener("toggle", () => { if (state.job) renderActions(); });
$("url-form").addEventListener("submit", event => {
  event.preventDefault();
  if (pendingFile) {
    newFile(pendingFile);
    pendingFile = null;
    $("local-name").textContent = "MP4, MOV, MKV или WebM";
  } else if ($("url").value.trim()) {
    const url = $("url").value.trim();
    const youtube = /^(?:https?:\/\/)?(?:[\w-]+\.)?(?:youtube\.com|youtu\.be)\//i.test(url);
    perform(async () => apply(await createLinkedJob({url, ...newOptions(youtube)})));
  } else errorMessage("Вставьте ссылку или выберите файл.");
});
$("url").addEventListener("input", () => { pendingFile = null; $("local-name").textContent = "MP4, MOV, MKV или WebM"; });
$("local").addEventListener("change", event => {
  const file = event.target.files[0];
  event.target.value = "";
  if (!file) return;
  if (state.job?.status === "created") newFile(file);
  else { pendingFile = file; $("url").value = ""; $("local-name").textContent = file.name; }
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
  const [profile, dub] = await Promise.all([json("/editorial/preferences"),json("/editorial/narration")]);
  for (const [key,value] of Object.entries(dub)) {
    const input = $("dub-" + key);
    input.value = value;
    input.disabled = false;
  }
  $("dub-preview").disabled = false;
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

const narrationControls = ["delivery","slang","profanity"];
for (const key of narrationControls) {
  $("dub-" + key).addEventListener("change",() => perform(async () => {
    const controls = narrationControls.map(name => $("dub-" + name));
    controls.forEach(input => { input.disabled = true; });
    try {
      await json("/editorial/narration",{
        method:"PUT",json:Object.fromEntries(narrationControls.map((name,index) => [name,controls[index].value])),
      });
    } finally {
      controls.forEach(input => { input.disabled = false; });
    }
  }));
}
$("dub-preview").addEventListener("click",() => perform(() =>
  playVoice(state.job?.voices?.streamer || $("streamer").value.trim(),null,true)));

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
  const requested = new URLSearchParams(location.search).get("job");
  const previous = state.jobs.find(job => job.id === localStorage.getItem("twitch-job"));
  if (requested && state.jobs.some(job => job.id === requested)) openJob(requested);
  else if (previous) openJob(previous.id);
}).catch((error) => errorMessage(error.message));

$("history-search").addEventListener("input", renderJobs);
$("advanced-editor").addEventListener("toggle", () => {
  if (state.job) localStorage.setItem("studio-diagnostics-" + state.job.id, $("advanced-editor").open ? "open" : "closed");
});

let polling = false;
setInterval(async () => {
  if (polling || state.busy || !state.job ||
      (!active.has(state.job.status) && !state.job.provider_retry?.next_retry_at)) return;
  const generation = state.generation;
  const id = state.id;
  polling = true;
  try {
    const job = await json("/jobs/" + id);
    if (!state.busy && generation === state.generation && id === state.id) {
      errorMessage();
      const nextDraft = state.job.operation === "asr-retry" && active.has(job.status);
      apply(job, nextDraft, true);
    }
  } catch (error) {
    if (generation === state.generation) errorMessage(error.message);
  } finally {
    polling = false;
  }
}, 1250);

for (const id of ["overlay-mode", "dubbing"]) {
  $(id).addEventListener("change", () => {
    if (id === "overlay-mode" && state.job) {
      const jobId = state.job.id;
      const mode = $(id).value;
      studioRefresh(() => json(route("/overlay-mode/"+mode),{method:"PUT"})).finally(() => {
        if (state.job?.id === jobId && $(id).value === mode) $(id).value = state.job.overlay_mode;
      });
      return;
    }
    dirty();
    if (id === "dubbing") {
      if (!$("dubbing").checked) { $("audio").pause(); $("catalog").hidden = true; }
      renderDubbing();
    }
    if (state.job && ["overlay-mode", "dubbing"].includes(id)) renderClips();
  });
}
$("analysis-quality").addEventListener("change", renderEstimates);
$("analysis-mode").addEventListener("change", () => { renderEstimates(); renderActions(); });
$("story-visual").addEventListener("change", renderEstimates);
