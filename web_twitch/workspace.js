"use strict";

const workspace = { jobId: null, clipId: null, tab: "clips", cards: "", nav: "", editor: null, request: null,
  drafts: new Map() };

function studioAction(action, fields = {}) {
  return json(route("/action"), {method: "POST", json: {action, ...fields}});
}

async function studioRefresh(operation) {
  return perform(async () => {
    await operation();
    apply(await json(route()));
  });
}

function studioItems(job) {
  const clips = new Map(job.clips.map(clip => [clip.story_id || clip.id, clip]));
  const stories = job.story_map?.parts || [];
  const items = stories.map(story => ({key: story.story_id, story, clip: clips.get(story.story_id)}));
  items.push(...job.clips.filter(c => !stories.some(s => s.story_id === c.story_id))
    .map(clip => ({key: clip.id, clip})));
  return items;
}

function studioTitle(item) {
  return item.clip?.overlay_title?.text || item.clip?.title || item.story.title;
}

function studioExport(clip) {
  return clip && state.job.exports?.find(row => row.clip_id === clip.id && row.current);
}

function studioBatchSummary(ready, saved, total) {
  if (!total) return "Подборка пуста";
  return saved > ready
    ? `Сохранено ${saved} из ${total} · С текущим оформлением ${ready} из ${total}`
    : `Готово ${ready} из ${total}`;
}

function studioBatchNote(message, issueCount) {
  if (issueCount > 0 && /^Готово \d+ из \d+\. Требуют исправления: \d+$/.test(message)) {
    return "Замечания к клипам: " + issueCount;
  }
  // The last run may refer to a subset or a previous design.
  return message.replace(/^Готово \d+ из \d+\.\s*/, "");
}

function studioThumb(id) {
  return "/api" + route("/thumbnail/" + id);
}

function studioTab(tab) {
  workspace.tab = tab;
  if (workspace.jobId) localStorage.setItem("studio-tab-" + workspace.jobId, tab);
  for (const current of ["clips", "editor", "ready"]) {
    const visible = current === tab;
    $("workspace-" + current).hidden = !visible;
    document.querySelector('[data-studio-tab="' + current + '"]').setAttribute("aria-pressed", String(visible));
  }
  if (tab !== "editor") workspace.editor?.suspend();
  if (tab !== "ready") pauseInlineExports();
  if (tab === "editor") showStudioEditor();
  if (tab === "ready" && !state.busy) {
    const id = state.id;
    const generation = state.generation;
    json(route()).then(job => {
      if (!state.busy && workspace.tab === "ready" && state.id === id && state.generation === generation)
        apply(job, true, true);
    }).catch(error => { if (state.id === id) errorMessage(error.message); });
  }
}

document.querySelectorAll("[data-studio-tab]").forEach(control => {
  control.addEventListener("click", () => studioTab(control.dataset.studioTab));
});

function studioOpenClip(clipId) {
  workspace.clipId = clipId;
  localStorage.setItem("studio-clip-" + workspace.jobId, clipId);
  workspace.nav = "";
  studioTab("editor");
  renderStudioNav();
}

function studioSelect(item) {
  return studioRefresh(() => {
    const selected = !item.clip?.selected;
    if (item.story) return json(route("/story-map"), {method: "POST", json: {
      action: selected ? "approve" : "reject", story_id: item.story.story_id, revision: state.job.story_map.revision,
    }});
    return json(route("/selection"), {method: "PUT", json: {clip_id: item.clip.id, selected}});
  });
}

const mixedPreview = $("mixed-preview");
mixedPreview.checked = localStorage.getItem("studio-mixed-preview") === "yes";
mixedPreview.addEventListener("change", () =>
  localStorage.setItem("studio-mixed-preview", mixedPreview.checked ? "yes" : "no"));

function studioAssemble(ids) {
  const mode = $("overlay-mode").value;
  return studioRefresh(async () => {
    const request = {prepare_clip_ids:ids, allow_mixed_preview:mixedPreview.checked};
    if (mode !== state.job.overlay_mode) request.overlay_mode = mode;
    errorMessage();
    $("progress-text").textContent = "Запускаем подготовку " + ids.length + " клипов";
    $("progress").hidden = false;
    $("progress").querySelector("progress").removeAttribute("value");
    await studioAction("assemble",request);
  });
}

function studioDiagnostics() {
  const dialog = $("studio-diagnostics");
  if (!dialog.open) dialog.showModal();
}

$("open-diagnostics").addEventListener("click",studioDiagnostics);

function studioTechnical(clip) {
  if (!clip) return "Не подготовлен";
  if (clip.appearance_current) return "Готов";
  if (active.has(state.job.status) && state.job.prepare_focus_ids?.includes(clip.id)) {
    if (state.job.batch_active_clip === clip.id)
      return {script:"Готовлю перевод и заголовок",preview:"Озвучка и субтитры",
        export:"Сборка и проверка MP4"}[state.job.auto_stage] || "В работе";
    return "В очереди";
  }
  if (clip.title_error) return "Не подготовлен заголовок";
  if (clip.asr_review?.intervals?.length && !clip.scripted) return "Нужно уточнить исходную речь";
  if (!clip.scripted && clip.translation_status && clip.dub_status !== "tts_review") return "Не готов перевод";
  if (clip.dub_status === "tts_review") return "Ошибка проверки русского голоса";
  if (clip.dub_gaps?.length) return "Озвучка требует исправления";
  if (clip.manual_error) {
    if (/субтитр|события речи/i.test(clip.manual_error)) return "Субтитры требуют проверки";
    if (/ffmpeg|mp4/i.test(clip.manual_error)) return "MP4 требует проверки";
    return state.job.studio_finalized ? "Требуется исправление" : "Нужна подготовка звука";
  }
  if (studioExport(clip)) return "Есть сохранённый MP4";
  if (clip.audio_ready ?? clip.restyle_ready) return "Звук готов";
  if (state.job.auto_issues?.some(row => row.id === clip.id)) return "Требуется исправление";
  return "Не подготовлен";
}

function studioRanges(clip) {
  const stamp = value => formatTime(value) + "." + String(Math.round(value * 1000) % 1000).padStart(3, "0");
  return stamp(clip.start) + "–" + stamp(clip.end) + " · " + (clip.end - clip.start).toFixed(1) + " с";
}

function studioCard(item, busy) {
  const {clip, story} = item;
  const ready = studioExport(clip);
  const status = studioTechnical(clip);
  const img = element("img", {src: studioThumb(item.key), loading: "lazy", alt: ""});
  img.addEventListener("error", () => img.remove(), {once:true});
  const choose = button(clip?.selected ? "Убрать из подборки" : "Выбрать", () => studioSelect(item),
    clip?.selected ? "secondary" : "primary");
  choose.disabled = busy || !editPhases.has(state.job.status);
  choose.title = choose.disabled ? "Дождитесь завершения текущего этапа" : "";
  const edit = button("Редактировать", () => studioOpenClip(clip.id));
  edit.disabled = !clip;
  edit.title = edit.disabled ? "Сначала добавьте историю в подборку" : "";
  const review = clip?.selected ? (story?.decision === "approved" ? "Выбран вами"
      : story?.category === "recommended" ? "Выбран · рекомендация AI" : "Выбран")
      : story?.decision === "rejected" ? "Отклонён вами" : "Не выбран";
  const controls = element("div", {className:"workspace-card-actions"}, [choose, edit]);
  return element("article", {className:"workspace-card"}, [
    element("div", {className:"workspace-cover"}, [img,
      element("span", {className:"workspace-status" + (ready ? " is-ready" : ""), textContent:status})]),
    element("div", {className:"workspace-card-body"}, [
      element("h2", {textContent:studioTitle(item)}),
      element("p", {className:"workspace-meta", textContent:studioRanges(clip || story)}),
      element("small", {textContent:review}), controls,
    ]),
  ]);
}

function renderStudioNav() {
  const clips = state.job.clips.slice().sort((a,b) => a.start-b.start);
  const signature = JSON.stringify([workspace.clipId, clips.map(c => [c.id,c.selected,c.title,c.overlay_title?.text,
    studioTechnical(c),Boolean(workspace.drafts.get(state.id+":"+c.id)?.values)])]);
  if (workspace.nav === signature) return;
  workspace.nav = signature;
  const root = $("workspace-clip-nav");
  const entries = new Map(Array.from(root.children, item => [item.dataset.editorClip,item]));
  for (const [index,clip] of clips.entries()) {
    let item = entries.get(clip.id);
    if (!item) {
      item = element("button", {type:"button", className:"job studio-clip-nav-item"}, [
        element("img",{src:studioThumb(clip.story_id || clip.id),loading:"lazy",alt:""}),
        element("span",{},[element("strong"),element("small")]),
      ]);
      item.dataset.editorClip = clip.id;
      item.addEventListener("click", () => studioOpenClip(clip.id));
    }
    entries.delete(clip.id);
    item.setAttribute("aria-current", String(clip.id === workspace.clipId));
    const info = item.lastChild;
    info.firstChild.textContent = clip.overlay_title?.text || clip.title;
    const technical = studioTechnical(clip);
    info.lastChild.textContent = (clip.end-clip.start).toFixed(1)+" с · "+technical;
    item.classList.toggle("has-draft", Boolean(workspace.drafts.get(state.id+":"+clip.id)?.values));
    if (root.children[index] !== item) root.insertBefore(item, root.children[index] || null);
  }
  for (const item of entries.values()) item.remove();
}

function renderWorkspace(job) {
  const available = Boolean(job.clips?.length || job.story_map?.parts?.length || job.exports?.length);
  $("workspace").hidden = !available;
  if (!available) { $("project-summary").hidden = true; return; }
  const first = workspace.jobId !== job.id;
  if (first) {
    workspace.jobId = job.id;
    workspace.clipId = localStorage.getItem("studio-clip-" + job.id);
    workspace.cards = workspace.nav = "";
    disposeStudioEditor();
    workspace.tab = localStorage.getItem("studio-tab-" + job.id) || "clips";
  }
  if (!job.clips.some(c => c.id === workspace.clipId)) {
    workspace.clipId = job.clips.find(c => studioExport(c))?.id || job.clips.find(c => c.selected)?.id || job.clips[0]?.id;
  }
  const items = studioItems(job);
  const busy = active.has(job.status);
  const selected = job.clips.filter(c => c.selected);
  const ready = selected.filter(c => c.appearance_current);
  const saved = selected.filter(c => studioExport(c));
  const pending = selected.filter(c => c.can_prepare);
  const availableToRender = selected.filter(c => c.restyle_ready && !c.appearance_current);
  const attention = selected.filter(c => !studioExport(c) && !c.can_prepare && !c.restyle_ready);
  const retryScheduled = job.status === "paused" && Boolean(job.provider_retry?.next_retry_at);
  const inProduction = selected.filter(c => !c.appearance_current &&
    (job.prepare_focus_ids == null || job.prepare_focus_ids.includes(c.id)));
  const counts = ["Найдено: " + items.length, "Выбрано: " + selected.length, "Готово: " + ready.length];
  if (inProduction.length && job.status === "automating") counts.push("В обработке: " + inProduction.length);
  if (inProduction.length && retryScheduled) counts.push("Ожидают продолжения: " + inProduction.length);
  const alternatives = job.clips.filter(c => c.scene_parent && studioExport(c));
  if (alternatives.length) counts.push("Отдельных монтажей: " + alternatives.length);
  const countText = counts.join(" · ");
  if ($("workspace-counts").textContent !== countText) $("workspace-counts").textContent = countText;
  $("project-summary").hidden = false;
  $("project-summary").textContent = studioBatchSummary(ready.length, saved.length, selected.length);
  if (!busy && ["review","scripted","preview","done"].includes(job.status) &&
      !["completed","partial_result","unresolved"].includes(job.production_status)) $("phase").textContent = "Подборка клипов";
  $("workspace-empty").hidden = Boolean(job.exports?.length);
  const issues = new Map();
  for (const row of job.auto_issues || []) issues.set(row.id,[row.title,row.reason]);
  for (const c of job.clips) {
    const reason = c.manual_error || job.restyle_issues?.[c.id];
    if (reason && !issues.has(c.id)) issues.set(c.id,[c.overlay_title?.text || c.title,reason]);
  }
  const signature = JSON.stringify([busy, retryScheduled, items.map(i => [i.key,i.story?.decision,studioTitle(i),
    i.clip?.selected,i.clip?.start,i.clip?.end,Boolean(i.clip?.appearance),studioTechnical(i.clip),i.clip?.can_prepare,studioExport(i.clip)?.file]),
    [...issues], availableToRender.map(c => c.id), job.status]);
  if (workspace.cards !== signature) {
    workspace.cards = signature;
    $("workspace-grid").replaceChildren(...items.map(item => studioCard(item,busy)));
    const details = [...issues.values()].map(([title,reason]) => element("article", {className:"studio-diagnostic-item"},[
      element("strong",{textContent:title}),element("p",{textContent:reason})]));
    $("workspace-diagnostics").replaceChildren(...(details.length ? details
      : [element("p",{className:"muted",textContent:"Нет замечаний к клипам."})]));
    const actions = [];
    const edit = button("Оформить " + selected.length + " клипов",() =>
      studioOpenClip(selected.find(c => c.id === workspace.clipId)?.id || selected[0].id));
    edit.disabled = !selected.length;
    actions.push(edit);
    if (selected.some(c => !c.appearance_current)) {
      const build = button("Подготовить и собрать выбранные",() =>
        studioAssemble(selected.map(c => c.id)),"primary");
      build.disabled = busy || retryScheduled;
      actions.push(build);
    }
    if (issues.size || attention.length) actions.push(button("Подробнее",studioDiagnostics));
    const selection = action => studioRefresh(() => json(route("/selection/batch"),{method:"POST",json:{action}}));
    const showSuitable = items.some(i => !i.clip?.selected && (i.story
      ? i.story.decision === "approved" || i.story.decision !== "rejected" && i.story.category === "recommended"
        && i.story.narrative?.status === "VERIFIED" : i.clip));
    const all = button("Выбрать все пригодные",() => selection("suitable"));
    const clear = button("Снять выделение",() => selection("clear"));
    all.disabled = busy || !showSuitable || !editPhases.has(job.status);
    clear.disabled = busy || !selected.length || !editPhases.has(job.status);
    const batchTools = element("details",{className:"studio-batch-menu"},[
      element("summary",{textContent:"Выбор"}),element("div",{},[all,clear])]);
    $("workspace-batch").replaceChildren(...actions,batchTools);
    const note = $("workspace-pending");
    const failures = selected.filter(c => !c.appearance_current && issues.has(c.id));
    note.textContent = [saved.length>ready.length ? "Прежние версии: "+(saved.length-ready.length) : "",
      job.studio_finalized && failures.length
        ? "Готово "+ready.length+" из "+selected.length+" · Требуют исправления: "+failures.length : "",
      !job.studio_finalized && pending.length ? "Ожидают подготовки: "+pending.length : "",
      !job.studio_finalized && attention.length ? "Требуют исправления: "+attention.length : "",
      availableToRender.length ? "Звук готов: "+availableToRender.length : ""].filter(Boolean).join(" · ");
    note.hidden = !note.textContent;
  }
  renderStudioNav();
  if (first) studioTab(workspace.tab);
  else if (workspace.tab === "editor") showStudioEditor();
}

function disposeStudioEditor() {
  workspace.request?.abort();
  workspace.request = null;
  workspace.editor?.dispose();
  workspace.editor = null;
  $("workspace-stage").replaceChildren();
  $("workspace-style").replaceChildren();
}

function showStudioEditor() {
  const clip = state.job.clips.find(c => c.id === workspace.clipId);
  if (workspace.editor && workspace.editor.clipId === clip?.id) {
    workspace.editor.refresh(clip);
    return;
  }
  disposeStudioEditor();
  if (!clip) {
    $("workspace-stage").textContent = "Добавьте историю в подборку.";
    return;
  }
  const request = new AbortController();
  workspace.request = request;
  const jobId = state.id;
  json("/appearance/presets", {signal:request.signal}).then(presets => {
    if (!request.signal.aborted && state.id === jobId && workspace.clipId === clip.id)
      workspace.editor = studioEditor(clip, presets);
  }).catch(error => { if (!request.signal.aborted) errorMessage(error.message); });
}

function studioEditor(clip, presets) {
  let current = clip;
  const draftKey = state.id + ":" + clip.id;
  const draft = workspace.drafts.get(draftKey);
  let values, original, timer, frameUrl, sampleUrl, point = draft?.point || 0;
  let captionEdits = [];
  let editedCaptionWords = {base:null, edits:null, words:null};
  let config, generation = 0, queued = false, frameBusy = false, drawing = 0;
  let presentedFrame = false;
  const clipPoster = new Image();
  let playingDraft = true, sampleStart = 0;
  let past = draft?.past || [], future = draft?.future || [], lastEdit = null;
  const lifetime = new AbortController();
  let sampleRequest;
  let rangeStart = current.start, rangeEnd = current.end;
  const duration = () => config?.duration || current.end-current.start;
  let openAdvanced = Boolean(draft?.advanced);
  const video = element("video", {preload:"auto", playsInline:true, poster:studioThumb(clip.id)});
  const voiceAudio = element("audio",{preload:"auto",hidden:true});
  video.setAttribute("aria-label", "Вертикальный предпросмотр");
  const image = element("img", {className:"studio-exact-frame", hidden:true, alt:"Кадр оформления FFmpeg"});
  const canvas = element("canvas", {width:540,height:960,className:"studio-live-canvas",ariaHidden:"true"});
  const draftBuffer = element("canvas",{width:canvas.width,height:canvas.height});
  const safeGuide = element("div", {className:"studio-safe-guide", hidden:true});
  const resize = element("span",{className:"studio-resize-handle",ariaHidden:"true",hidden:true});
  const handle = element("div", {className:"studio-drag-handle", hidden:true},[resize]);
  const player = element("div", {className:"workspace-player"}, [video,voiceAudio,canvas,image,safeGuide,handle]);
  const toolBar = element("div", {className:"studio-tools"});
  const guideButton = button("Безопасная зона", () => {
    guideButton.setAttribute("aria-pressed", String(guideButton.getAttribute("aria-pressed") !== "true"));
    paint();
  });
  guideButton.setAttribute("aria-pressed", "false");
  let tool = null, boxes, drag;
  const titleTool = button("Режим перемещения заголовка", () => selectTool("title"));
  const gameTool = button("Режим перемещения видео", () => selectTool("game"));
  titleTool.textContent = "Заголовок";
  titleTool.setAttribute("aria-label","Режим перемещения заголовка");
  gameTool.textContent = "Видео";
  gameTool.setAttribute("aria-label","Режим перемещения видео");
  const panTool = button("Сдвинуть внутри кадра", () => selectTool("pan"));
  const backgroundTool = button("Фон", () => selectTool("background"));
  const webcamTool = button("Вебка", () => selectTool("webcam"));
  const captionTool = button("Субтитры", () => selectTool("captions"));
  const adTool = button("Реклама", () => {
    if (!config?.ad_at && config?.ad_at !== 0) return;
    seekTo(100*(config.ad_at+.1)/duration());
    status.textContent = "Рекламная вставка · точный предпросмотр";
  });
  adTool.hidden = true;
  const zoom = element("select", {}, [new Option("100%", "1"), new Option("85%", ".85"), new Option("70%", ".7")]);
  zoom.setAttribute("aria-label","Масштаб предпросмотра");
  zoom.addEventListener("change", () => player.style.setProperty("--view-zoom",zoom.value));
  toolBar.append(titleTool,gameTool,panTool,backgroundTool,webcamTool,captionTool,adTool,guideButton,element("label",{className:"studio-view-zoom"},[
    element("span",{textContent:"Масштаб предпросмотра"}),zoom
  ]));
  const audioNote = element("small", {className:"muted", textContent:"Исходный звук"});
  const clock = element("output",{className:"workspace-meta"});
  const jump = element("input",{type:"number",min:0,step:.1,className:"studio-jump",placeholder:"Сек."});
  jump.setAttribute("aria-label","Перейти к секунде");
  jump.addEventListener("change",() => {
    if (Number.isFinite(jump.valueAsNumber)) seekTo(jump.valueAsNumber/duration()*100);
  });
  const play = button("Воспроизвести", () => video.paused ? video.play().catch(() => {}) : video.pause());
  const volume = element("input", {type:"range", min:0, max:100, value:100});
  volume.setAttribute("aria-label","Громкость");
  volume.addEventListener("input", () => { video.volume = voiceAudio.volume = Number(volume.value)/100; });
  const status = element("p",{className:"muted",role:"status"});
  const lastFrame = button("Последний точный кадр",() => { image.hidden = !image.hidden; });
  lastFrame.hidden = true;
  const loop = button("Повтор фрагмента",() => {
    video.loop = !video.loop;
    loop.setAttribute("aria-pressed",String(video.loop));
  });
  loop.hidden = true;
  loop.setAttribute("aria-pressed","false");
  const captionNote = element("small",{className:"muted",hidden:true});
  const title = element("input", {type:"text", maxLength:90});
  let requestedTitles = state.job.public_title_variants?.[clip.id];
  const variants = element("select");
  function updateTitleVariants() {
    const suggestions = requestedTitles || current.overlay_title;
    variants.replaceChildren(new Option("Выберите вариант",""),
      ...(suggestions?.variants || []).map(text => new Option(text,text)));
  }
  variants.addEventListener("change", () => {
    if (!variants.value) return;
    remember("title.text");
    title.value = variants.value;
    schedule();
  });
  const otherTitles = button("Другие варианты",async () => {
    otherTitles.disabled = true;
    try {
      requestedTitles = await json(route("/public-title/"+clip.id),{method:"POST"});
      updateTitleVariants();
      variants.focus();
    } catch (error) {
      status.textContent = error.message;
    } finally {
      otherTitles.disabled = false;
    }
  });
  const mainFields = element("div", {className:"workspace-fields"});
  const moreFields = element("div", {className:"workspace-fields"});
  const controls = new Map();
  const propertyGroups = new Set(draft?.groups || ["Заголовок"]);
  const sample = button("Посмотреть 10 секунд", () => requestSample(false));
  const full = button("Просмотреть весь клип", () => requestSample(true));
  const seek = element("input", {type:"range", min:0, max:100, step:.01, value:0});
  seek.setAttribute("aria-label", "Перемотка");
  const preset = element("select");
  const gallery = element("div",{className:"studio-layout-gallery"});
  const layouts = Object.entries(presets).filter(([,style]) => style.video.fit && style.video.fit !== "auto")
    .filter(([name]) => ["Классическое игровое","Игра и вебка сверху","Игра и вебка снизу",
      "Вертикальное кадрирование","Чистый заголовок","Сохранение исходного кадра"].includes(name))
    .map(([name,style]) => {
      const thumb = element("canvas",{width:90,height:160,ariaHidden:"true"});
      const control = element("button",{type:"button",className:"studio-layout-tile"},[
        thumb,element("span",{textContent:name}),element("small",{hidden:true}),
      ]);
      control.addEventListener("click",() => selectPreset(name));
      gallery.append(control);
      return {name,style,thumb,control};
    });
  const settings = element("details", {className:"workspace-more"}, [element("summary", {textContent:"Точные параметры"}), moreFields]);
  settings.addEventListener("toggle", () => { openAdvanced = settings.open; });
  const save = button("Сохранить оформление", () => commit(false), "primary");
  const build = button("Пересобрать клип", () => studioRefresh(() => studioAction("rebuild",{restyle_clip:clip.id})));
  const buildBatch = button("Подготовить и собрать выбранные", () =>
    studioAssemble(state.job.clips.filter(c => c.selected).map(c => c.id)),"primary");
  const applySelected = button("Применить к выбранным", () => commit(true));
  const undo = button("Отменить правку", () => stepHistory(past,future));
  const redo = button("Повторить правку", () => stepHistory(future,past));
  const savedState = element("p",{className:"studio-save-state",role:"status"});
  const cancel = button("Отменить изменения", () => { remember(); resetValues(); schedule(0); });
  const restore = button("Вернуть предыдущий стиль", () => updateStyle({clip_id:clip.id, restore:true}));
  const inherit = button("Сбросить к общему стилю", () => updateStyle({clip_id:clip.id}));
  const custom = element("input", {type:"text", maxLength:70, placeholder:"Название пресета"});
  const personal = button("Сохранить пресет",async () => {
    const name = custom.value.trim();
    if (!name) { custom.focus(); return; }
    if (presets[name] && !await confirmStudio("Заменить пресет?", "Сохранённые параметры «"+name+"» будут обновлены.")) return;
    return perform(async () => {
      presets = await json("/appearance/presets",{method:"PUT",json:{name,appearance:values}});
      fillPresets(name);
      status.textContent = "Пресет сохранён.";
    });
  });

  function field(label, input) {
    input.setAttribute("aria-label", label);
    return element("label", {}, [element("span", {textContent:label}), input]);
  }

  function fillPresets(selected) {
    preset.replaceChildren(new Option("Свои параметры", ""), ...Object.keys(presets).map(name => new Option(name,name)));
    preset.value = selected || "";
    updateGallery();
  }

  function resetValues() {
    values = structuredClone(current.appearance || state.job.appearance || presets["TikTok Yellow Bold"]);
    const name = current.appearance_preset || Object.keys(presets).find(name => JSON.stringify(presets[name]) === JSON.stringify(values));
    fillPresets(name);
    title.value = current.overlay_title?.text || current.title;
    captionEdits = structuredClone(current.caption_edits || []);
    original = draftState();
    lastEdit = null;
    styleFields();
  }

  function sourceTime(outputTime) {
    const ad = config?.ad_at;
    const inserted = duration() - (rangeEnd-rangeStart);
    if (ad == null) return outputTime;
    return outputTime < ad ? outputTime : Math.max(ad-1/30,outputTime-inserted);
  }

  function previewClock(mediaTime = video.currentTime) {
    const offset = playingDraft ? mediaTime-rangeStart : mediaTime+sampleStart;
    if (!playingDraft || config?.ad_at == null || offset < config.ad_at) return offset;
    return offset+duration()-(rangeEnd-rangeStart);
  }

  function paint() {
    if (!playingDraft || !values) return;
    const outputTime = duration() * point / 100;
    const seconds = studioClamp(sourceTime(outputTime),0,Math.max(0,rangeEnd-rangeStart-1/30));
    const inserted = duration() - (rangeEnd-rangeStart);
    const showingAd = config?.ad_at != null && outputTime >= config.ad_at && outputTime < config.ad_at+inserted;
    // A video frame can become temporarily unavailable between readyState
    // and drawImage (notably while WebKit seeks). Commit only complete draws.
    const ctx = draftBuffer.getContext("2d");
    ctx.save();
    try {
      const next = studioLiveCanvas(draftBuffer, presentedFrame ? video : clipPoster, config && {...config,showingAd,outputTime,captions:previewWords()},
        values, title.value, seconds);
      if (!next) return false;
      canvas.getContext("2d").drawImage(draftBuffer,0,0);
      canvas.dataset.drawn = "true";
      boxes = next;
      placeGuides();
      return true;
    } catch {
      return false;
    } finally {
      ctx.restore();
    }
  }

  function placeGuides() {
    if (!boxes) return;
    const [left,right,top,bottom] = boxes.safe;
    Object.assign(safeGuide.style, {left:left/10.8+"%", top:top/19.2+"%",
      width:(right-left)/10.8+"%", height:(bottom-top)/19.2+"%"});
    const box = tool && boxes[tool === "pan" ? "game" : tool];
    safeGuide.hidden = tool !== "captions" && guideButton.getAttribute("aria-pressed") !== "true";
    handle.hidden = !box;
    if (!box) return;
    resize.hidden = tool === "pan";
    const visibleWidth = Math.min(studioCanvasWidth,box.width);
    Object.assign(handle.style, {left:Math.max(0,box.x-visibleWidth/2)/10.8+"%", top:Math.max(0,box.y)/19.2+"%",
      width:visibleWidth/10.8+"%", height:box.height/19.2+"%"});
  }

  function selectTool(next, toggle = true) {
    tool = toggle && tool === next ? null : next;
    if (tool && !playingDraft) { showSource(); seekTo(point,false); }
    if (tool) video.pause();
    titleTool.setAttribute("aria-pressed",String(tool === "title"));
    gameTool.setAttribute("aria-pressed",String(tool === "game"));
    panTool.setAttribute("aria-pressed",String(tool === "pan"));
    backgroundTool.setAttribute("aria-pressed",String(tool === "background"));
    webcamTool.setAttribute("aria-pressed",String(tool === "webcam"));
    captionTool.setAttribute("aria-pressed",String(tool === "captions"));
    const panel = {title:"Заголовок",game:"Видео",pan:"Видео",background:"Фон",webcam:"Вебка",captions:"Субтитры"}[tool];
    if (panel && controls.has(panel)) controls.get(panel).open = true;
    paint();
    if (tool && !boxes?.[tool === "pan" ? "game" : tool])
      status.textContent = tool === "title" ? "Покажите заголовок в этой точке шкалы." : "В этом макете положение видео фиксировано.";
  }

  function syncControl(group, key) {
    const name = group+"."+key;
    const value = ["video.zoom","video.background_zoom"].includes(name)
      ? Math.round((values[group][key] ?? 1)*100) : controlValue(group,key);
    for (const suffix of ["",".slider"]) {
      const input = controls.get(name+suffix);
      if (input) input.value = value;
    }
  }

  function controlValue(group,key) {
    const fallback = {position_x:540,position_y:values.video.center_y,center_x:540,background_offset_x:0,background_offset_y:0};
    const captionDefaults = {x:490,lines:2};
    return values[group][key] ?? (group === "video" ? fallback[key] : group === "captions" ? captionDefaults[key] : "");
  }

  function freeVideo() {
    if (values.video.framing && values.video.framing !== "layout") return;
    const cover = values.video.fit === "cover";
    values.video.framing = cover ? "crop" : "contain";
    values.video.crop_target = cover ? "area" : "width";
    if (!cover) values.video.zoom = Math.min(1,values.video.zoom);
  }

  player.addEventListener("pointerdown", event => {
    if (!event.isPrimary || event.button !== 0 || !playingDraft || !boxes) return;
    const resizing = event.target === resize;
    if (event.target !== handle && !resizing) {
      const rect = player.getBoundingClientRect();
      const x = (event.clientX-rect.left)*1080/rect.width;
      const y = (event.clientY-rect.top)*1920/rect.height;
      const hit = ["title","captions","webcam","game","background"].find(layer => {
        const area = boxes[layer];
        return area && Math.abs(x-area.x) < area.width/2 && y >= area.y && y <= area.y+area.height;
      });
      if (!hit) return;
      selectTool(hit,false);
    }
    const box = boxes?.[tool === "pan" ? "game" : tool];
    if (!box) return;
    event.preventDefault();
    remember();
    const transform = {title:["title","size"],game:["video","zoom"],background:["video","background_zoom"],
      webcam:["video","webcam"],captions:["captions","size"]}[tool];
    drag = {tool, id:event.pointerId, left:event.clientX, top:event.clientY,
      x:box.x, y:box.y, width:box.width, height:box.height, viewport:player.getBoundingClientRect(),
      panX:box.panX, panY:box.panY, offsetX:box.offsetX,offsetY:box.offsetY,
      centerX:values.video.center_x ?? 540, centerY:values.video.center_y,
      transform:resizing ? transform : null, scale:transform ? values[transform[0]][transform[1]] ?? 1 : 1};
    clearTimeout(timer);
    generation++;
    image.hidden = true;
    player.setPointerCapture(event.pointerId);
  });
  player.addEventListener("pointermove", event => {
    if (!drag || drag.id !== event.pointerId) return;
    const dx = (event.clientX-drag.left) * studioCanvasWidth / drag.viewport.width;
    const dy = (event.clientY-drag.top) * studioCanvasHeight / drag.viewport.height;
    if (drag.transform) {
      const [group,key] = drag.transform;
      if (drag.tool === "game") freeVideo();
      const proportional = 1+Math.max(-.9,dx/Math.max(64,drag.width)+dy/Math.max(64,drag.height));
      const percent = key === "zoom" || key === "background_zoom" ? 100 : 1;
      const input = controls.get(group+"."+key);
      const max = key === "zoom" && values.video.framing === "contain" ? 100 : Number(input.max);
      values[group][key] = Math.round(studioClamp(drag.scale*proportional*percent,Number(input.min),max))/percent;
      syncControl(group,key);
      updateLayoutControls();
    } else if (drag.tool === "title") {
      const [left,right,top,bottom] = boxes.safe;
      values.title.placement = "manual";
      values.title.free_x = true;
      values.title.x = Math.round(studioClamp(drag.x+dx,Math.max(200,left+boxes.title.width/2),
        Math.min(880,right-boxes.title.width/2)));
      values.title.y = Math.round(studioClamp(drag.y+dy,Math.max(200,top),Math.min(1520,bottom-drag.height)));
      for (const key of ["placement","x","y"]) syncControl("title",key);
    } else if (drag.tool === "pan") {
      if (drag.panX) values.video.center_x = Math.round(studioClamp(drag.centerX+dx*1080/drag.panX,0,1080));
      if (drag.panY) {
        values.video.position_y ??= Math.round(drag.y+drag.height/2);
        values.video.center_y = Math.round(studioClamp(drag.centerY+dy*1440/drag.panY,240,1680));
      }
      syncControl("video","center_x");
      syncControl("video","center_y");
      syncControl("video","position_y");
    } else if (drag.tool === "background") {
      for (const [key,delta,offset,margin] of [
        ["background_offset_x",dx,drag.offsetX,drag.panX],["background_offset_y",dy,drag.offsetY,drag.panY],
      ]) {
        const limit = Math.min(1920,Math.floor(margin));
        values.video[key] = Math.round(studioClamp(offset+delta,-limit,limit));
        syncControl("video",key);
      }
    } else if (drag.tool === "captions") {
      const [left,right,top,bottom] = boxes.safe;
      values.captions.x = Math.round(studioClamp(drag.x+dx,left+drag.width/2,right-drag.width/2));
      values.captions.y = Math.round(studioClamp(drag.y+drag.height/2+dy,
        Math.max(260,top+drag.height/2),Math.min(1520,bottom-drag.height/2)));
      syncControl("captions","x");
      syncControl("captions","y");
    } else if (drag.tool === "webcam") {
      values.video.webcam_position = drag.y+drag.height/2+dy < 960 ? "top" : "bottom";
      syncControl("video","webcam_position");
    } else {
      freeVideo();
      values.video.position_x = Math.round(studioClamp(drag.x+dx,drag.width/2,1080-drag.width/2));
      values.video.position_y = Math.round(studioClamp(drag.y+drag.height/2+dy,drag.height/2,1920-drag.height/2));
      syncControl("video","position_x");
      syncControl("video","position_y");
      updateLayoutControls();
    }
    preset.value = "";
    markDraft();
    paint();
  });
  for (const event of ["pointerup","pointercancel","lostpointercapture"]) player.addEventListener(event, () => {
    if (!drag) return;
    drag = null;
    schedule(80);
  });

  const draftState = () => JSON.stringify([values,title.value,captionEdits]);
  const changedCaptions = () => JSON.stringify(captionEdits) !== JSON.stringify(JSON.parse(original)[2])
    ? captionEdits : undefined;
  const snapshot = () => ({values:structuredClone(values), title:title.value, preset:preset.value,
    captionEdits:structuredClone(captionEdits)});

  function previewWords() {
    const base = config?.captions || [];
    if (!captionEdits.length) return base;
    if (editedCaptionWords.base !== base || editedCaptionWords.edits !== captionEdits) {
      const words = base.slice();
      for (const edit of captionEdits) {
        if (!words[edit.index] || ["text","start","end"].some(key => edit.base[key] !== words[edit.index][key])) continue;
        words[edit.index] = {text:edit.text,start:edit.start,end:edit.end};
      }
      editedCaptionWords = {base,edits:captionEdits,words};
    }
    return editedCaptionWords.words;
  }

  function remember(key) {
    const at = performance.now();
    if (!key || lastEdit?.key !== key || at-lastEdit.at > 550) {
      past.push(snapshot());
      if (past.length > 35) past.shift();
    }
    lastEdit = key ? {key,at} : null;
    future.length = 0;
  }

  function stepHistory(from,to) {
    if (!from.length) return;
    to.push(snapshot());
    const entry = from.pop();
    values = entry.values;
    title.value = entry.title;
    captionEdits = entry.captionEdits || [];
    preset.value = entry.preset;
    lastEdit = null;
    styleFields();
    schedule(0);
  }

  function markDraft() {
    const dirty = original !== draftState();
    const item = $("workspace-clip-nav").querySelector('[data-editor-clip="'+clip.id+'"]');
    item?.classList.toggle("has-draft",dirty);
    const busy = active.has(state.job.status);
    const picked = state.job.clips.filter(c => c.selected);
    const selected = picked.length;
    buildBatch.hidden = !selected || !picked.every(c => c.appearance) || picked.every(c => c.appearance_current);
    buildBatch.disabled = busy || dirty;
    applySelected.textContent = "Применить ко всем выбранным" + (selected ? " · " + selected : "");
    save.disabled = busy || !dirty;
    applySelected.disabled = busy || !selected;
    build.disabled = busy || dirty || current.appearance_current || !current.selected || !current.restyle_ready;
    build.title = dirty ? "Сначала сохраните оформление" : current.appearance_current ? "Сохранённый стиль уже собран"
      : !current.restyle_ready ? "Подготовьте звук этого клипа в разделе «Клипы»" : "";
    cancel.disabled = !dirty;
    undo.disabled = !past.length;
    redo.disabled = !future.length;
    const mode = values.overlay_mode || config?.project_overlay_mode;
    const enabled = mode !== "title_only" && (values.video.fit !== "preserve" || values.captions.enabled);
    captionNote.hidden = !config || !enabled;
    captionNote.textContent = !config ? "" : config.caption_source_preview
      ? "Черновик из сохранённых меток исходной речи. Русский дубляж и экспортные субтитры пока недоступны."
      : config.captions.length
      ? "Подписи используют сохранённые метки речи. Проверьте, что они не перекрывают встроенный текст и игровой интерфейс."
      : config.cues.length ? "Сохранены времена реплик. Подсветка отдельных слов недоступна."
      : "Пример стиля на холсте. Подготовленных меток речи пока нет.";
    savedState.textContent = state.job.status === "rebuilding" ? "Сборка видео…"
      : dirty ? "Есть несохранённые изменения."
      : current.appearance_current ? "Текущая версия готова."
      : current.restyle_ready ? "Дизайн сохранён. Видео можно собрать."
      : "Дизайн сохранён. Подготовьте звук перед экспортом.";
  }

  function positionControl() {
    seek.value = point;
    clock.textContent = formatTime(duration()*point/100) + " / " + formatTime(duration());
    jump.max = duration();
    if (document.activeElement !== jump) jump.value = (duration()*point/100).toFixed(1);
  }

  function seekTo(next, confirmFrame = true) {
    point = studioClamp(next,0,100);
    positionControl();
    const offset = duration()*point/100;
    if (!playingDraft && (offset < sampleStart || offset > sampleStart+video.duration)) showSource();
    if (video.readyState >= 1) {
      video.currentTime = playingDraft
        ? Math.min(rangeEnd-1/30,rangeStart+sourceTime(offset))
        : Math.min(video.duration,offset-sampleStart);
    }
    if (confirmFrame && video.paused && playingDraft) schedule();
  }

  function showSource() {
    playingDraft = true;
    video.loop = false;
    loop.hidden = true;
    loop.setAttribute("aria-pressed","false");
    canvas.hidden = false;
    image.hidden = true;
    const url = "/api" + route("/source");
    if (video.getAttribute("src") !== url) {
      presentedFrame = false;
      video.src = url;
    }
    video.muted = Boolean(config?.voice);
    if (config?.voice && !voiceAudio.getAttribute("src"))
      voiceAudio.src = "/api" + route("/appearance/"+clip.id+"/voice");
    audioNote.textContent = config?.voice ? "Сохранённый русский дубляж · полный микс в видеопредпросмотре"
      : "Исходный звук · русский дубляж ещё не подготовлен";
    if (sampleUrl) URL.revokeObjectURL(sampleUrl);
    sampleUrl = null;
  }

  function schedule(delay = 260) {
    clearTimeout(timer);
    if (sampleRequest) {
      sampleRequest.abort();
      sampleRequest = null;
      sample.disabled = full.disabled = false;
    }
    if (!playingDraft) {
      const resume = !video.paused;
      showSource();
      seekTo(point,false);
      if (resume) video.play().catch(() => {});
    }
    lastFrame.hidden = true;
    generation++;
    markDraft();
    updateGallery();
    if (paint()) image.hidden = true;
    if (!video.paused) return;
    status.textContent = "Обновляю контрольный кадр…";
    queued = false;
    timer = setTimeout(() => { queued = true; renderFrame(); }, delay);
  }

  async function renderFrame() {
    if (frameBusy || !queued || !video.isConnected || workspace.tab !== "editor") return;
    queued = false;
    frameBusy = true;
    const wanted = generation;
    const capturedPoint = point;
    try {
      const response = await api(route("/appearance/" + clip.id + "/frame"), {
        method:"POST", signal:lifetime.signal, json:{appearance:values, title:title.value,
          position:capturedPoint,caption_edits:changedCaptions()}});
      const blob = await response.blob();
      if (wanted !== generation || lifetime.signal.aborted) return;
      const url = URL.createObjectURL(blob);
      const decoded = new Image();
      decoded.src = url;
      try {
        await decoded.decode();
      } catch (error) {
        URL.revokeObjectURL(url);
        throw error;
      }
      if (wanted !== generation || lifetime.signal.aborted) {
        URL.revokeObjectURL(url);
        return;
      }
      const previous = frameUrl;
      frameUrl = url;
      image.src = frameUrl;
      if (previous) URL.revokeObjectURL(previous);
      image.hidden = !video.paused || !playingDraft || workspace.tab !== "editor";
      status.textContent = "Контрольный кадр · " + Math.round(capturedPoint) + "%";
    } catch (error) {
      if (wanted === generation && !lifetime.signal.aborted) {
        if (canvas.dataset.drawn !== "true" && frameUrl) image.hidden = false;
        lastFrame.hidden = !frameUrl;
        status.textContent = "Точный кадр недоступен. Черновик остаётся видимым.";
      }
    } finally {
      frameBusy = false;
      if (queued) renderFrame();
    }
  }

  async function requestSample(whole) {
    clearTimeout(timer);
    generation++;
    queued = false;
    sampleRequest?.abort();
    sampleRequest = new AbortController();
    const signal = sampleRequest.signal;
    sample.disabled = full.disabled = true;
    status.textContent = whole ? "Готовлю видеопредпросмотр…" : "Готовлю 10 секунд вокруг указателя…";
    const requestedPoint = point;
    try {
      const response = await api(route("/appearance/" + clip.id + "/sample"), {
        method:"POST", signal, json:{appearance:values, title:title.value, position:point,
          sample_length:10,full:whole,caption_edits:changedCaptions()}});
      const blob = await response.blob();
      if (signal.aborted || !video.isConnected) return;
      sampleStart = Number(response.headers.get("X-Studio-Start")) || 0;
      const audio = response.headers.get("X-Studio-Audio");
      if (sampleUrl) URL.revokeObjectURL(sampleUrl);
      sampleUrl = URL.createObjectURL(blob);
      playingDraft = false;
      loop.hidden = whole;
      video.loop = false;
      loop.setAttribute("aria-pressed","false");
      lastFrame.hidden = true;
      canvas.hidden = image.hidden = handle.hidden = true;
      voiceAudio.pause();
      video.muted = false;
      video.src = sampleUrl;
      if (whole) video.addEventListener("loadedmetadata", () => seekTo(requestedPoint,false), {once:true});
      audioNote.textContent = {dub:"Проверенный русский дубляж",source:"Исходный звук · русский дубляж ещё не подготовлен",
        silent:"В исходнике нет звука"}[audio] || "Звук предпросмотра";
      status.textContent = whole ? "Видеопредпросмотр" : "Черновой фрагмент со звуком";
      video.play().catch(() => {});
    } catch (error) {
      if (!signal.aborted) status.textContent = error.message;
    } finally {
      if (!signal.aborted) {
        sampleRequest = null;
        sample.disabled = full.disabled = false;
      }
    }
  }

  function captionCorrectionPanel() {
    const source = config?.caption_source_preview ? [] : config?.captions || [];
    const options = source.flatMap((word,index) => {
      const display = normalizeCaptionDisplayText(word.text);
      return display ? [new Option(word.start.toFixed(2)+" с · "+display,String(index))] : [];
    });
    const select = element("select",{},options);
    const text = element("input",{type:"text",maxLength:160});
    const start = element("input",{type:"number",min:0,step:"any"});
    const end = element("input",{type:"number",min:0,step:"any"});
    const feedback = element("p",{className:"muted",role:"status"});
    const pick = () => {
      const word = previewWords()[Number(select.value)];
      if (select.selectedIndex < 0 || !word) return;
      text.value = normalizeCaptionDisplayText(word.text);
      start.value = word.start;
      end.value = word.end;
      feedback.textContent = "";
    };
    select.addEventListener("change",pick);
    pick();
    function update(edits) {
      remember();
      captionEdits = edits;
      pick();
      schedule();
    }
    const actions = [
      button("Слово у указателя",() => {
        const at = sourceTime(duration()*point/100);
        const index = previewWords().findIndex((word, index) => word.start <= at && at < word.end &&
          options.some(option => Number(option.value) === index));
        if (index < 0) {
          feedback.textContent = "В этой точке нет сохранённой метки слова.";
          return;
        }
        select.value = String(index);
        pick();
      }),
      button("Применить правку к черновику",() => {
        const index = Number(select.value);
        const words = previewWords();
        const base = source[index];
        if (select.selectedIndex < 0 || !base) return;
        const display = normalizeCaptionDisplayText(text.value);
        const word = {text:display === normalizeCaptionDisplayText(words[index].text) ? words[index].text : text.value.trim(),
          start:start.valueAsNumber,end:end.valueAsNumber};
        const changeTiming = word.start !== base.start || word.end !== base.end;
        const lo = words[index-1]?.end ?? 0;
        const hi = words[index+1]?.start ?? rangeEnd-rangeStart;
        if (!display || changeTiming && !(lo <= word.start && word.start < word.end && word.end <= hi)) {
          feedback.textContent = "Введите текст и укажите интервал между соседними словами.";
          return;
        }
        const edits = captionEdits.filter(edit => edit.index !== index);
        if (changeTiming || word.text !== base.text) edits.push({index,base,...word});
        update(edits.sort((a,b) => a.index-b.index));
      }),
      button("Вернуть исходную метку",() => update(captionEdits.filter(edit => edit.index !== Number(select.value)))),
    ];
    return element("details",{className:"studio-caption-correction",hidden:!options.length},[
      element("summary",{textContent:"Исправить слово и интервал"}),
      field("Метка слова",select),field("Текст слова",text),field("Начало слова, с",start),field("Конец слова, с",end),
      ...actions,feedback,
    ]);
  }

  function styleFields() {
    controls.clear();
    const main = {
      "Видео":["video.position_x","video.position_y","video.center_x","video.center_y","video.height","video.safe_area"],
      "Фон":["video.blur","video.background","video.background_offset_x","video.background_offset_y"],
      "Вебка":["video.webcam","video.webcam_position"],
      "Заголовок":appearanceFields.title.filter(([key]) => !["x","y"].includes(key)).map(([key]) => "title."+key),
      "Субтитры":appearanceFields.captions.map(([key]) => "captions."+key),
    };
    const buckets = Object.fromEntries(Object.keys(main).map(key => [key,[]]));
    const advanced = [];
    for (const [group, definitions] of Object.entries(appearanceFields)) {
      for (const [key, label, kind, max, step] of definitions) {
        const name = group+"."+key;
        const isSelect = Array.isArray(kind);
        const type = isSelect ? null : typeof kind === "number" ? "number" : kind;
        const input = isSelect ? element("select", {}, kind.map(([val,name]) => new Option(name,val)))
          : element("input", {type});
        controls.set(name,input);
        if (type === "number") Object.assign(input, {min:kind,max,step:step || 1});
        if (type === "checkbox") input.checked = values[group][key];
        else input.value = controlValue(group,key);
        input.addEventListener(isSelect ? "change" : "input", () => {
          if (!input.checkValidity() || type === "number" && input.value === "") return;
          remember(name);
          if (group === "video" && key.startsWith("position_")) freeVideo();
          if (name === "video.center_y") values.video.position_y ??= values.video.center_y;
          values[group][key] = type === "number" ? input.valueAsNumber : type === "checkbox" ? input.checked : input.value;
          if (name === "title.x" && values.title.placement === "manual") values.title.free_x = true;
          syncControl(group,key);
          preset.value = "";
          updateTiming();
          updateLayoutControls();
          schedule();
        });
        const displayed = {"title.end":"Длительность титра / конец показа",
          "title.placement":"Положение заголовка"}[name]
          || (group === "captions" ? label + " · субтитры" : label);
        const bucket = Object.keys(main).find(key => main[key].includes(name));
        const sliderNames = {"title.size":"Размер заголовка", "video.position_y":"Сдвиг видео",
          "video.webcam":"Высота вебки", "video.blur":"Размытие фона", "video.background":"Яркость фона"};
        if (sliderNames[name]) {
          const slider = element("input",{type:"range",min:kind,max,step:step || 1,value:controlValue(group,key)});
          controls.set(name+".slider",slider);
          slider.addEventListener("input",() => {
            input.value = slider.value;
            input.dispatchEvent(new Event("input"));
          });
          buckets[bucket].push(field(sliderNames[name],slider));
          (name === "video.position_y" ? buckets[bucket] : advanced).push(field(displayed,input));
        } else {
          (bucket ? buckets[bucket] : advanced).push(field(displayed,input));
        }
      }
    }
    function changeVideo(next, key) {
      remember(key);
      Object.assign(values.video,next);
      syncControl("video","center_y");
      preset.value = "";
      updateLayoutControls();
      schedule();
    }

    function scaleField(key, label) {
      const name = "video."+key;
      const input = element("input",{type:"number",step:1});
      const slider = element("input",{type:"range",step:1});
      slider.setAttribute("aria-label",label);
      controls.set(name,input);
      controls.set(name+".slider",slider);
      for (const field of [input,slider]) {
        field.addEventListener("input",() => {
          if (field.value && field.checkValidity()) changeVideo({[key]:field.valueAsNumber/100},name);
        });
      }
      const reset = button("100%",() => changeVideo({[key]:1}));
      reset.setAttribute("aria-label","Сбросить: "+label);
      controls.set(name+".reset",reset);
      return element("div",{className:"studio-scale"},[
        field(label+" (%)",input),reset,slider
      ]);
    }

    const framing = element("select",{},[new Option("Как в макете","layout"),
      new Option("Вписать целиком","contain"),new Option("Увеличить с обрезкой","crop")]);
    framing.addEventListener("change", () => changeVideo({framing:framing.value, crop_target:"width",
      zoom:framing.value === "contain" ? Math.min(1,values.video.zoom) : values.video.zoom}));
    controls.set("video.framing",framing);
    const framingField = field("Кадрирование",framing);
    framingField.classList.add("studio-scale-mode");
    const shortcuts = element("div",{className:"studio-scale-actions"},[
      button("Вписать",() => changeVideo({framing:"contain",zoom:1,center_x:540,center_y:960,position_x:null,position_y:null})),
      button("Заполнить ширину",() => changeVideo({framing:"crop",crop_target:"width",zoom:1,center_x:540,center_y:960,position_x:null,position_y:null})),
      button("Заполнить область",() => changeVideo({framing:"crop",crop_target:"area",zoom:1,center_x:540,center_y:960,position_x:null,position_y:null})),
      button("По центру",() => changeVideo({center_x:540,center_y:960,position_x:null,position_y:null})),
      button("Сбросить масштаб",() => changeVideo({zoom:1})),
    ]);
    const framingNote = element("small",{className:"studio-scale-note"});
    const webcamNote = element("small",{className:"studio-scale-note"});
    const backgroundNote = element("small",{className:"studio-scale-note"});
    controls.set("framingNote",framingNote);
    controls.set("webcamNote",webcamNote);
    controls.set("backgroundNote",backgroundNote);
    buckets["Видео"].unshift(framingField, framingNote,
      scaleField("zoom","Масштаб игрового видео"),shortcuts);
    buckets["Вебка"].push(webcamNote);
    buckets["Фон"].unshift(scaleField("background_zoom","Масштаб фона"),backgroundNote);
    buckets["Фон"].push(button("Сбросить фон",() => changeVideo({
      background_zoom:1,background_offset_x:0,background_offset_y:0,blur:10,background:-.16
    })));
    const mode = element("select",{},[new Option("Как в проекте",""),new Option("Только заголовок","title_only"),
      new Option("Только субтитры","subtitles_only"),new Option("Заголовок + субтитры","subtitles_and_title")]);
    mode.value = values.overlay_mode || "";
    const showCaptions = element("input",{type:"checkbox"});
    function setMode(next) {
      remember();
      values.overlay_mode = next || null;
      values.captions.enabled = ["subtitles_only","subtitles_and_title"].includes(next);
      updateLayoutControls();
      preset.value = "";
      schedule(0);
    }
    mode.addEventListener("change",() => setMode(mode.value));
    showCaptions.addEventListener("change",() => setMode(showCaptions.checked ? "subtitles_and_title" : "title_only"));
    controls.set("captionMode",mode);
    controls.set("showCaptions",showCaptions);
    const captionPresets = {
      "TikTok Bold": {font:"Dela Gothic One",size:78,color:"#FFFFFF",active:"#FFD400",border:7,animated:false},
      "Gaming Yellow": {font:"Obelix Pro",size:74,color:"#FFD400",active:"#FFFFFF",border:7,animated:false},
      "Clean White": {font:"Montserrat ExtraBold",size:65,color:"#FFFFFF",active:"#FFEAA3",border:4,animated:false},
      "Minimal": {font:"Montserrat ExtraBold",size:48,color:"#FFFFFF",active:"#FFFFFF",border:2,animated:false},
    };
    const captionPreset = element("select",{},[new Option("Выбрать стиль",""),
      ...Object.keys(captionPresets).map(name => new Option(name,name))]);
    captionPreset.addEventListener("change",() => {
      const style = captionPresets[captionPreset.value];
      if (!style) return;
      remember();
      Object.assign(values.captions,style,{enabled:true,border_color:"#000000"});
      if (mode.value !== "subtitles_only") values.overlay_mode = "subtitles_and_title";
      for (const key of [...Object.keys(style),"border_color"]) syncControl("captions",key);
      controls.get("captions.animated").checked = values.captions.animated;
      updateLayoutControls();
      preset.value = "";
      schedule(0);
    });
    buckets["Субтитры"].unshift(field("Показывать субтитры",showCaptions),field("Слои на видео",mode),
      field("Стиль субтитров",captionPreset),captionNote);
    buckets["Субтитры"].push(button("Субтитры по центру",() => {
      remember();
      values.captions.x = 540;
      syncControl("captions","x");
      preset.value = "";
      schedule();
    }));
    const corrections = captionCorrectionPanel();
    controls.set("captionCorrections",corrections);
    buckets["Субтитры"].push(corrections);
    buckets["Заголовок"].push(button("Выровнять по центру", () => {
      remember();
      values.title.x = 520;
      syncControl("title","x");
      preset.value = "";
      schedule();
    }), button("Вернуть позицию", () => {
      remember();
      const base = presets[preset.value] || presets["TikTok Yellow Bold"];
      for (const key of ["x","y","placement","free_x"]) {
        values.title[key] = base.title[key];
        syncControl("title",key);
      }
      schedule();
    }));
    updateTitleVariants();
    buckets["Заголовок"].unshift(field("Текст заголовка",title),field("Варианты заголовка",variants),otherTitles);
    mainFields.replaceChildren(...Object.entries(buckets).map(([name,fields]) => {
      const details = element("details",{className:"studio-property-group",open:propertyGroups.has(name)},[
        element("summary",{textContent:name}),element("div",{className:"workspace-fields"},fields)]);
      details.addEventListener("toggle",() => {
        if (details.open) propertyGroups.add(name);
        else propertyGroups.delete(name);
      });
      controls.set(name,details);
      return details;
    }));
    moreFields.replaceChildren(...advanced);
    settings.open = openAdvanced;
    updateTiming();
    updateLayoutControls();
  }

  function updateLayoutControls() {
    const {fit,framing = "layout",crop_target} = values.video;
    const mode = values.overlay_mode || config?.project_overlay_mode || state.job.overlay_mode;
    controls.get("captionMode").value = values.overlay_mode || "";
    controls.get("showCaptions").checked = mode !== "title_only" && (fit !== "preserve" || Boolean(values.captions.enabled));
    captionTool.disabled = !controls.get("showCaptions").checked;
    const solid = fit === "clean" || fit === "preserve";
    const preserve = framing === "contain" || framing === "layout" &&
      (solid || (mode === "title_only" && !["cover","camera"].includes(fit)));
    const hasWebcam = Boolean(config?.cameras.length);
    const webcam = framing === "layout" && hasWebcam && !preserve && !["classic","cover"].includes(fit);
    const onlyWebcam = webcam && config.cameras[0][0] === 0
      && config.cameras.at(-1)[1] >= config.duration - 1/30
      && config.cameras.every(([start],index) => index === 0 || config.cameras[index-1][1] === start);
    controls.get("video.framing").value = framing;
    for (const key of ["position_x","position_y","center_x","center_y"]) {
      const input = controls.get("video."+key);
      const cropOnly = key.startsWith("center_");
      input.disabled = cropOnly ? framing !== "crop" : onlyWebcam;
      input.closest("label").hidden = input.disabled;
      syncControl("video",key);
    }
    panTool.disabled = framing !== "crop";
    controls.get("framingNote").textContent = framing === "crop" || framing === "layout" && fit === "cover"
      ? "При обрезке элементы игры и встроенные субтитры могут выйти за границы."
      : preserve ? "Края кадра сохраняются. Для масштаба выше 100% включите обрезку."
      : "Режим «Как в макете» использует исходные настройки.";
    const fullArea = framing === "crop" && crop_target === "area" && values.video.height === 1920;
    const inapplicable = solid || fit === "cover" || onlyWebcam || fullArea;
    for (const [key,min,max,disabled] of [
      ["zoom",(framing === "layout" && fit === "cover" || framing === "crop" && crop_target === "area") ? 100 : 50,
        preserve ? 100 : 180,onlyWebcam],
      ["background_zoom",100,250,inapplicable],
    ]) {
      for (const suffix of ["",".slider"]) Object.assign(controls.get("video."+key+suffix),{min,max,disabled});
      controls.get("video."+key+".reset").disabled = disabled;
      const visible = studioClamp(Math.round((values.video[key] ?? 1)*100),min,max);
      controls.get("video."+key).value = controls.get("video."+key+".slider").value = visible;
    }
    const webcamNote = controls.get("webcamNote");
    webcamNote.hidden = webcam;
    webcamTool.hidden = !webcam;
    webcamNote.textContent = hasWebcam ? "Отдельная панель вебки доступна в совместимом макете в режиме «Как в макете»."
      : "Для этого клипа область вебки не задана.";
    for (const name of ["video.webcam","video.webcam.slider","video.webcam_position"]) {
      const input = controls.get(name);
      input.disabled = !webcam;
      input.closest("label").hidden = !webcam;
    }
    controls.get("backgroundNote").textContent = fullArea ? "Игровое видео закрывает весь фон."
      : inapplicable ? "В этом макете фон отсутствует. Выберите «Классическое игровое», чтобы настроить фон." : "";
    backgroundTool.disabled = inapplicable;
    for (const wrap of controls.get("Фон").querySelector(".workspace-fields").children)
      if (wrap !== controls.get("backgroundNote")) wrap.hidden = inapplicable;
    for (const key of ["background_offset_x","background_offset_y"]) {
      const input = controls.get("video."+key);
      input.disabled = inapplicable;
      input.closest("label").hidden = inapplicable;
      syncControl("video",key);
    }
    for (const name of ["video.blur","video.background"]) for (const suffix of ["",".slider"]) {
      const input = controls.get(name+suffix);
      input.disabled = inapplicable;
      input.closest("label").hidden = inapplicable;
      input.title = input.disabled ? "У этого макета фон фиксирован" : "";
    }
  }

  function updateTiming() {
    const showRange = values.title.timing === "range";
    const showEnd = showRange || values.title.timing === "first";
    for (const [name,visible] of [["title.start",showRange],["title.end",showEnd]]) {
      const input = controls.get(name);
      input.disabled = !visible;
      input.closest("label").hidden = !visible;
    }
  }

  async function updateStyle(payload) {
    return perform(async () => {
      clearTimeout(timer);
      generation++;
      queued = false;
      const pendingTitle = payload.scope === "selected" && title.value !== JSON.parse(original)[1] ? title.value : null;
      const pendingEdits = payload.scope === "selected" ? captionEdits : null;
      await json(route("/appearance"), {method:"PUT", json:payload});
      const result = await json(route());
      current = result.clips.find(c => c.id === clip.id);
      resetValues();
      past = [];
      future = [];
      if (pendingTitle !== null) title.value = pendingTitle;
      if (pendingEdits !== null) {
        captionEdits = pendingEdits;
        styleFields();
      }
      apply(result);
      markDraft();
      if (payload.scope === "selected")
        status.textContent = "Оформление сохранено для " + payload.clip_ids.length + " клипов.";
    });
  }

  async function commit(batch) {
    const picked = state.job.clips.filter(c => c.selected);
    const saved = JSON.parse(original)[0];
    const before = JSON.stringify(saved) === JSON.stringify(values)
      ? current.previous_style?.appearance || saved : saved;
    const fields = [];
    if (batch && !preset.value) {
      for (const group of ["video","title","captions"]) {
        for (const [key,value] of Object.entries(values[group])) {
          if (value !== before[group]?.[key]) fields.push(group+"."+key);
        }
      }
      if (values.overlay_mode !== before.overlay_mode) fields.push("overlay_mode");
      if (fields.some(path => ["video.zoom","video.position_x","video.position_y","video.center_x","video.center_y"].includes(path))
          && values.video.framing && values.video.framing !== "layout") {
        fields.push("video.framing","video.crop_target");
      }
    }
    if (batch && picked.some(c => c.appearance && JSON.stringify(c.appearance) !== JSON.stringify(values))) {
      if (!await confirmStudio("Применить стиль к подборке?",
        fields.length ? "У выбранных клипов изменятся только отредактированные параметры. Заголовки сохранятся."
          : "Индивидуальное оформление выбранных клипов будет заменено. Заголовки сохранятся.")) return;
    }
    const payload = {appearance:values,preset:preset.value || null};
    if (batch) Object.assign(payload,{scope:"selected",clip_ids:picked.map(c => c.id),overwrite:true});
    else Object.assign(payload,{clip_id:clip.id,title:title.value,caption_edits:changedCaptions()});
    if (fields.length) payload.appearance_fields = [...new Set(fields)];
    return updateStyle(payload);
  }

  function refresh(updated) {
    const wasDirty = original !== draftState();
    const changed = JSON.stringify([updated.appearance,updated.overlay_title,updated.caption_edits])
      !== JSON.stringify([current.appearance,current.overlay_title,current.caption_edits]);
    current = updated;
    if (changed && !wasDirty) resetValues();
    const busy = active.has(state.job.status);
    restore.disabled = busy || !current.previous_style;
    inherit.disabled = busy;
    personal.disabled = busy;
    markDraft();
  }

  function updateGallery() {
    for (const {name,style,control} of layouts) {
      const cameraMissing = style.video.fit === "camera" && !config?.cameras.length;
      control.disabled = cameraMissing;
      control.setAttribute("aria-pressed",String(preset.value === name));
      control.setAttribute("aria-label",name);
      control.lastChild.hidden = !cameraMissing;
      control.lastChild.textContent = cameraMissing ? "Нет вебки" : "";
      control.title = cameraMissing ? "В этом клипе нет сохранённой области вебки"
        : ["cover","camera"].includes(style.video.fit) ? "Макет обрезает часть исходного кадра" : "";
    }
  }

  function paintGallery() {
    if (!playingDraft) return;
    const seconds = Math.max(0,sourceTime(duration()*point/100));
    for (const {style,thumb} of layouts) {
      try { studioLiveCanvas(thumb,presentedFrame ? video : clipPoster,config,style,title.value,seconds); }
      catch { /* The next decoded source frame will populate the gallery. */ }
    }
  }

  function selectPreset(name) {
    if (!presets[name]) return;
    if (presets[name].video.fit === "camera" && !config?.cameras.length)
      status.textContent = "Область вебки не сохранена. Будет показано только исходное видео.";
    remember();
    values = structuredClone(presets[name]);
    preset.value = name;
    updateGallery();
    styleFields();
    schedule(0);
  }

  preset.addEventListener("change", () => selectPreset(preset.value));
  title.addEventListener("beforeinput", () => remember("title.text"));
  title.addEventListener("input", () => schedule());
  $("workspace-style").addEventListener("keydown", historyKey);
  function historyKey(event) {
    if (!(event.metaKey || event.ctrlKey) || event.key.toLowerCase() !== "z") return;
    event.preventDefault();
    if (event.shiftKey) stepHistory(future,past);
    else stepHistory(past,future);
  }
  seek.addEventListener("input", () => seekTo(Number(seek.value)));
  video.addEventListener("error",() => {
    if (!lifetime.signal.aborted) status.textContent = playingDraft
      ? "Исходное видео не воспроизводится. Откройте контрольный кадр или видеопредпросмотр."
      : "Видеопредпросмотр недоступен. Создайте его повторно.";
  });
  video.addEventListener("loadedmetadata", () => { if (playingDraft) seekTo(point,false); });
  video.addEventListener("loadeddata", () => { paint(); paintGallery(); });
  function syncVoice(mediaTime = video.currentTime, force = false) {
    if (!playingDraft || !config?.voice || voiceAudio.readyState < 1) return;
    const expected = studioClamp(mediaTime-rangeStart,0,voiceAudio.duration);
    if (force || Math.abs(voiceAudio.currentTime-expected) > .14) voiceAudio.currentTime = expected;
    if (!video.paused && voiceAudio.paused) voiceAudio.play().catch(() => {
      audioNote.textContent = "Дубляж доступен в коротком видеопредпросмотре.";
    });
  }
  voiceAudio.addEventListener("loadedmetadata",() => syncVoice(video.currentTime,true));
  voiceAudio.addEventListener("error",() => {
    if (playingDraft) audioNote.textContent = "Дубляж недоступен в черновике. Откройте видеопредпросмотр.";
  });
  video.addEventListener("seeked", () => { syncVoice(video.currentTime,true); paint(); paintGallery(); });
  video.addEventListener("seeking", () => voiceAudio.pause());
  video.addEventListener("waiting", () => voiceAudio.pause());
  video.addEventListener("playing", () => syncVoice(video.currentTime,true));
  video.addEventListener("play", () => {
    clearTimeout(timer);
    queued = false;
    generation++;
    image.hidden = true;
    play.textContent = "Пауза";
    const scheduleDraw = callback => video.requestVideoFrameCallback
      ? video.requestVideoFrameCallback(callback) : requestAnimationFrame(callback);
    function animate(_, metadata) {
      if (video.paused) return;
      if (playingDraft && video.currentTime >= rangeEnd-1/30) {
        video.pause();
        return;
      }
      if (!presentedFrame && playingDraft) {
        presentedFrame = true;
        paintGallery();
      }
      point = studioClamp(100*previewClock(metadata?.mediaTime)/duration(),0,100);
      syncVoice(metadata?.mediaTime);
      positionControl();
      paint();
      drawing = scheduleDraw(animate);
    }
    drawing = scheduleDraw(animate);
  });
  video.addEventListener("pause", () => {
    voiceAudio.pause();
    if (video.cancelVideoFrameCallback) video.cancelVideoFrameCallback(drawing);
    else cancelAnimationFrame(drawing);
    play.textContent = "Воспроизвести";
    if (playingDraft && workspace.tab === "editor") schedule();
  });
  const stage = $("workspace-stage");
  stage.append(toolBar,player,
    seek, element("div",{className:"workspace-transport"},[play,clock,jump,volume]),
    element("div", {className:"workspace-frame-actions"}, [
      ...[0,25,50,75,100].map(value => button(value+"%", () => { seekTo(value,false); schedule(0); })),
      button("Исходное видео", () => { showSource(); seekTo(point,false); status.textContent = "Визуальный черновик"; }),
      sample,full,loop,
    ]), audioNote, status,lastFrame);
  json(route("/appearance/" + clip.id + "/draft"), {signal:lifetime.signal}).then(data => {
    if (lifetime.signal.aborted) return;
    config = data;
    adTool.hidden = data.ad_at == null;
    const corrections = captionCorrectionPanel();
    controls.get("captionCorrections").replaceWith(corrections);
    controls.set("captionCorrections",corrections);
    updateLayoutControls();
    if (playingDraft) showSource();
    positionControl();
    markDraft();
    updateGallery();
    paint();
    paintGallery();
    if (video.paused) schedule(0);
  }).catch(error => { if (!lifetime.signal.aborted) status.textContent = error.message; });
  document.fonts?.ready.then(() => { if (!lifetime.signal.aborted) { paint(); paintGallery(); } });
  const galleryPanel = element("details",{className:"studio-property-group studio-gallery",open:draft?.gallery ?? true},[
    element("summary",{textContent:"Макеты"}),gallery,field("Пресет оформления",preset)]);
  $("workspace-style").append(element("h2",{textContent:"Оформление"}), galleryPanel,
    mainFields, savedState, element("div",{className:"workspace-save"},[save,applySelected,buildBatch]),
    element("div",{className:"workspace-save studio-history-controls"},[undo,redo,cancel]),settings,
    element("details", {className:"workspace-more"}, [element("summary", {textContent:"Сброс и свои пресеты"}),
      restore, inherit, build, field("Свой пресет",custom), personal]));
  resetValues();
  if (draft) {
    if (draft.original === original && draft.values) {
      values = draft.values;
      title.value = draft.title;
      captionEdits = draft.captionEdits || [];
      fillPresets(draft.preset);
      styleFields();
      schedule();
    }
  }
  clipPoster.onload = () => {
    if (!lifetime.signal.aborted) {
      paint();
      paintGallery();
    }
  };
  clipPoster.src = studioThumb(clip.id);
  showSource();
  positionControl();
  markDraft();
  refresh(clip);
  function suspend() {
    video.pause();
    voiceAudio.pause();
    clearTimeout(timer);
    generation++;
    queued = false;
    sampleRequest?.abort();
    sampleRequest = null;
    sample.disabled = full.disabled = false;
  }

  return {clipId:clip.id,refresh,suspend,reset() { resetValues(); past=[]; future=[]; schedule(0); },dispose() {
    const dirty = original !== draftState();
    workspace.drafts.set(draftKey, {original, values:dirty ? values : null, title:title.value,
      preset:preset.value, captionEdits, advanced:settings.open, point, past, future,
      groups:[...propertyGroups], gallery:galleryPanel.open});
    $("workspace-style").removeEventListener("keydown",historyKey);
    lifetime.abort();
    sampleRequest?.abort();
    voiceAudio.pause();
    voiceAudio.removeAttribute("src");
    video.pause();
    clearTimeout(timer);
    cancelAnimationFrame(drawing);
    if (frameUrl) URL.revokeObjectURL(frameUrl);
    if (sampleUrl) URL.revokeObjectURL(sampleUrl);
  }};
}
