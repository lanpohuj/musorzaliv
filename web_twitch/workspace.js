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
  if (tab !== "editor") $("workspace-stage").querySelector("video")?.pause();
  if (tab !== "ready") document.querySelectorAll("#files video").forEach(player => player.pause());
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

function studioPrepare(ids, retryFailed = false) {
  const pending = state.job.river_uncertain;
  if (pending) {
    confirmAnalysis("Подтвердить повтор запроса", () => studioRefresh(() =>
      studioAction("prepare", {prepare_clip_ids: ids, retry_failed:retryFailed, river_confirmation: pending.token})),
      "Предыдущий запрос мог быть оплачен. Подтвердите повтор только этого запроса.");
    return;
  }
  return studioRefresh(() => studioAction("prepare", {prepare_clip_ids: ids, retry_failed:retryFailed}));
}

function studioDiagnostics() {
  $("advanced-editor").open = true;
  $("advanced-editor").querySelector("summary").focus();
}

function studioRanges(clip) {
  const stamp = value => formatTime(value) + "." + String(Math.round(value * 1000) % 1000).padStart(3, "0");
  return stamp(clip.start) + "–" + stamp(clip.end) + " · " + (clip.end - clip.start).toFixed(1) + " с";
}

function studioCard(item, busy) {
  const {clip, story} = item;
  const ready = studioExport(clip);
  const problem = clip?.manual_error || clip?.dub_gaps?.length
    || state.job.restyle_issues?.[clip?.id] || state.job.auto_issues?.find(r => r.id === clip?.id)?.reason;
  const status = ready ? (clip?.restyle_ready && !clip.preview_current ? "Есть правки" : "Готов")
    : problem ? "Нужна проверка" : clip?.selected ? "Ожидает сборки" : "Не выбран";
  const img = element("img", {src: studioThumb(item.key), loading: "lazy", alt: ""});
  img.addEventListener("error", () => img.remove(), {once:true});
  const choose = button(clip?.selected ? "Убрать из подборки" : "Выбрать", () => studioSelect(item),
    clip?.selected ? "secondary" : "primary");
  choose.disabled = busy || !editPhases.has(state.job.status);
  choose.title = choose.disabled ? "Дождитесь завершения текущего этапа" : "";
  const edit = button("Редактировать", () => studioOpenClip(clip.id));
  edit.disabled = !clip;
  edit.title = edit.disabled ? "Сначала добавьте историю в подборку" : "";
  const review = story?.decision === "approved" ? "Одобрено вами"
    : story?.decision === "rejected" ? "Отклонено вами"
    : Number.isFinite(story?.score ?? clip?.score) ? "AI " + (story?.score ?? clip.score) + "/100" : "";
  const controls = element("div", {className:"workspace-card-actions"}, [choose, edit]);
  if (problem && !ready && clip?.selected && !clip.restyle_ready && !clip.dub_gaps?.length) {
    const retry = button("Повторить", () => studioPrepare([clip.id], true));
    retry.disabled = busy;
    controls.append(retry);
  }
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
  const clips = state.job.clips;
  const signature = JSON.stringify([workspace.clipId, clips.map(c => [c.id,c.selected,c.title,c.overlay_title?.text])]);
  if (workspace.nav === signature) return;
  workspace.nav = signature;
  const root = $("workspace-clip-nav");
  const entries = new Map(Array.from(root.children, item => [item.dataset.editorClip,item]));
  for (const [index,clip] of clips.entries()) {
    let item = entries.get(clip.id);
    if (!item) {
      item = element("button", {type:"button", className:"job"}, [element("strong"), element("small")]);
      item.dataset.editorClip = clip.id;
      item.addEventListener("click", () => studioOpenClip(clip.id));
    }
    entries.delete(clip.id);
    item.setAttribute("aria-current", String(clip.id === workspace.clipId));
    item.firstChild.textContent = clip.overlay_title?.text || clip.title;
    item.lastChild.textContent = studioRanges(clip);
    if (root.children[index] !== item) root.insertBefore(item, root.children[index] || null);
  }
  for (const item of entries.values()) item.remove();
}

function renderWorkspace(job) {
  const available = Boolean(job.clips?.length || job.story_map?.parts?.length || job.exports?.length);
  $("workspace").hidden = !available;
  if (!available) return;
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
  const ready = selected.filter(c => studioExport(c));
  const pending = selected.filter(c => !studioExport(c) && !c.restyle_ready && !c.dub_gaps?.length);
  const availableToRender = selected.filter(c => c.restyle_ready);
  const counts = "Найдено: " + items.length + " · Выбрано: " + selected.length + " · Готово: " + ready.length
    + " · Ожидают сборки: " + (selected.length-ready.length);
  if ($("workspace-counts").textContent !== counts) $("workspace-counts").textContent = counts;
  $("workspace-empty").hidden = Boolean(job.exports?.length);
  const details = [job.error, ...(job.auto_issues || []).map(r => r.title + " · " + r.reason),
    ...Object.values(job.restyle_issues || {})].filter(Boolean).join("\n");
  $("workspace-diagnostics").textContent = details;
  const signature = JSON.stringify([busy, items.map(i => [i.key, i.story?.decision, studioTitle(i), i.clip?.selected,
    i.clip?.start, i.clip?.end, Boolean(i.clip?.restyle_ready), Boolean(i.clip?.preview_current), i.clip?.manual_error,
    i.clip?.dub_gaps, studioExport(i.clip)?.file]), details, availableToRender.length, job.status]);
  if (workspace.cards !== signature) {
    workspace.cards = signature;
    $("workspace-grid").replaceChildren(...items.map(item => studioCard(item,busy)));
    const actions = [];
    if (details) actions.push(button("Подробнее", studioDiagnostics));
    if (pending.length) {
      const prepare = button("Подготовить клипы · " + pending.length, () => studioPrepare(pending.map(c => c.id)), "primary");
      prepare.disabled = busy;
      actions.push(prepare);
    }
    if (availableToRender.length) {
      const build = button("Пересобрать выбранные клипы", () => studioRefresh(() => studioAction("rebuild")));
      build.disabled = busy;
      actions.push(build);
    }
    $("workspace-batch").replaceChildren(...actions);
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
  let values, original, timer, request, frameUrl, sampleUrl, point = 0;
  let rangeStart = null, rangeEnd = null;
  let openAdvanced = Boolean(draft?.advanced);
  const video = element("video", {controls:true, preload:"metadata", playsInline:true, poster:studioThumb(clip.id)});
  video.setAttribute("aria-label", "Вертикальный предпросмотр");
  const image = element("img", {hidden:true, alt:"Кадр оформления FFmpeg"});
  const status = element("p", {className:"muted", role:"status"});
  const title = element("input", {type:"text", maxLength:90});
  const mainFields = element("div", {className:"workspace-fields"});
  const moreFields = element("div", {className:"workspace-fields"});
  const sample = button("6 с со звуком", () => requestSample());
  const seek = element("input", {type:"range", min:0, max:100, value:0});
  seek.setAttribute("aria-label", "Перемотка");
  const scope = element("select", {}, [new Option("Текущему клипу","clip"), new Option("Всем выбранным клипам","selected")]);
  const preset = element("select");
  const settings = element("details", {className:"workspace-more"}, [element("summary", {textContent:"Дополнительные настройки"}), moreFields]);
  settings.addEventListener("toggle", () => { openAdvanced = settings.open; });
  const save = button("Сохранить оформление", () => commit(false), "primary");
  const build = button("Сохранить и пересобрать", () => commit(true));
  const cancel = button("Отменить изменения", () => { resetValues(); status.textContent = "Черновик отменён."; schedule(0); });
  const restore = button("Вернуть предыдущий стиль", () => updateStyle({clip_id:clip.id, restore:true}));
  const inherit = button("Сбросить к общему стилю", () => updateStyle({clip_id:clip.id}));
  const custom = element("input", {type:"text", maxLength:70, placeholder:"Название пресета"});
  const personal = button("Сохранить пресет", () => perform(async () => {
    presets = await json("/appearance/presets", {method:"PUT", json:{name:custom.value, appearance:values}});
    fillPresets(custom.value.trim());
    status.textContent = "Пресет сохранён.";
  }));

  function field(label, input) {
    input.setAttribute("aria-label", label);
    return element("label", {}, [element("span", {textContent:label}), input]);
  }

  function fillPresets(selected) {
    preset.replaceChildren(new Option("Свои параметры", ""), ...Object.keys(presets).map(name => new Option(name,name)));
    preset.value = selected || "";
  }

  function resetValues() {
    values = structuredClone(current.appearance || state.job.appearance || presets["TikTok Yellow Bold"]);
    const name = current.appearance_preset || Object.keys(presets).find(name => JSON.stringify(presets[name]) === JSON.stringify(values));
    fillPresets(name);
    title.value = current.overlay_title?.text || current.title;
    original = JSON.stringify([values, title.value]);
    styleFields();
  }

  function setVideo(url, from = null, until = null) {
    if (video.getAttribute("src") === url) return;
    rangeStart = from;
    rangeEnd = until;
    if (from === null) video.removeAttribute("poster");
    else video.poster = studioThumb(clip.id);
    video.src = url;
  }

  function savedVideo() {
    const latest = studioExport(current);
    if (current.preview_current && current.preview_key && !active.has(state.job.status)) {
      setVideo("/api" + route("/media/" + current.id + "/preview?v=" + current.preview_key));
    } else if (latest) {
      setVideo("/api" + route("/exports/" + encodeURIComponent(latest.file)));
    } else {
      setVideo("/api" + route("/source") + "#t=" + current.start + "," + current.end, current.start, current.end);
    }
    image.hidden = true;
  }

  function schedule(delay = 320) {
    clearTimeout(timer);
    request?.abort();
    timer = setTimeout(() => renderDraft(false), delay);
  }

  async function renderDraft(withSound) {
    if (!video.isConnected || workspace.tab !== "editor") return;
    request?.abort();
    request = new AbortController();
    const signal = request.signal;
    status.textContent = withSound ? "Готовлю фрагмент со звуком…" : "Обновляю кадр…";
    try {
      const response = await api(route("/appearance/" + clip.id + (withSound ? "/sample" : "/frame")), {
        method:"POST", signal, json:{appearance:values, title:title.value, position:point}});
      const blob = await response.blob();
      if (signal.aborted || !video.isConnected) return;
      if (withSound) {
        if (sampleUrl) URL.revokeObjectURL(sampleUrl);
        sampleUrl = URL.createObjectURL(blob);
        setVideo(sampleUrl);
        image.hidden = true;
        video.play().catch(() => {});
      } else {
        if (frameUrl) URL.revokeObjectURL(frameUrl);
        frameUrl = URL.createObjectURL(blob);
        image.src = frameUrl;
        video.pause();
        image.hidden = false;
      }
      status.textContent = withSound ? "Черновой фрагмент со звуком" : "Контрольный кадр · " + point + "%";
    } catch (error) {
      if (!signal.aborted) status.textContent = error.message;
    }
  }

  function requestSample() {
    clearTimeout(timer);
    return renderDraft(true);
  }

  function styleFields() {
    const essentials = new Set(["title.font","title.size","title.color","title.border_color","title.border","title.placement",
      "title.timing","title.end","video.center_y"]);
    const groups = {video:"Композиция", title:"Заголовок", captions:"Речевые субтитры"};
    const essentialsNodes = [];
    const advanced = [];
    for (const [group, definitions] of Object.entries(appearanceFields)) {
      const fields = [];
      for (const [key, label, kind, max, step] of definitions) {
        const isSelect = Array.isArray(kind);
        const type = isSelect ? null : typeof kind === "number" ? "number" : kind;
        const input = isSelect ? element("select", {}, kind.map(([val,name]) => new Option(name,val)))
          : element("input", {type});
        if (type === "number") Object.assign(input, {min:kind, max, step:step || 1});
        if (type === "checkbox") input.checked = values[group][key];
        else input.value = values[group][key];
        input.addEventListener(isSelect ? "change" : "input", () => {
          if (!input.checkValidity() || type === "number" && input.value === "") return;
          values[group][key] = type === "number" ? input.valueAsNumber : type === "checkbox" ? input.checked : input.value;
          preset.value = "";
          schedule();
        });
        const displayed = {"title.end":"Длительность титра / конец показа",
          "video.center_y":"Положение видео","title.placement":"Положение заголовка"}[group+"."+key]
          || (group === "captions" ? label + " · субтитры" : label);
        (essentials.has(group+"."+key) ? essentialsNodes : fields).push(field(displayed,input));
      }
      advanced.push(element("fieldset", {}, [element("legend", {textContent:groups[group]}), ...fields]));
    }
    mainFields.replaceChildren(...essentialsNodes);
    moreFields.replaceChildren(...advanced);
    settings.open = openAdvanced;
  }

  async function updateStyle(payload, rebuild = false) {
    return perform(async () => {
      clearTimeout(timer);
      request?.abort();
      await json(route("/appearance"), {method:"PUT", json:payload});
      if (rebuild) {
        await studioAction("rebuild", {restyle_clip:payload.scope === "selected" ? null : clip.id});
      }
      const result = await json(route());
      current = result.clips.find(c => c.id === clip.id);
      resetValues();
      apply(result);
      status.textContent = rebuild ? "Пересборка запущена." : "Оформление сохранено.";
    });
  }

  function commit(rebuild) {
    const batch = scope.value === "selected";
    if (batch && state.job.clips.some(c => c.selected && c.appearance && JSON.stringify(c.appearance) !== JSON.stringify(values))) {
      if (!window.confirm("Заменить индивидуальное оформление выбранных клипов? Заголовки сохранятся.")) return;
    }
    const payload = {appearance:values, preset:preset.value || null};
    if (batch) Object.assign(payload, {scope:"selected",overwrite:true});
    else Object.assign(payload, {clip_id:clip.id,title:title.value});
    return updateStyle(payload, rebuild);
  }

  function refresh(updated) {
    const wasDirty = original !== JSON.stringify([values, title.value]);
    const saved = JSON.stringify([current.appearance, current.overlay_title]);
    const dirtyBefore = JSON.stringify([updated.appearance, updated.overlay_title]) !== saved;
    current = updated;
    if (dirtyBefore && !wasDirty) resetValues();
    const busy = active.has(state.job.status);
    sample.disabled = !current.restyle_ready || busy;
    sample.title = sample.disabled ? "Нужны подготовленные дорожки" : "";
    save.disabled = busy;
    build.disabled = busy || (scope.value === "selected"
      ? !state.job.clips.some(c => c.selected && c.restyle_ready) : !current.selected || !current.restyle_ready);
    build.title = build.disabled ? "Для пересборки нужны готовые дорожки выбранного клипа" : "";
    restore.disabled = busy || !current.previous_style;
    inherit.disabled = busy;
    personal.disabled = busy;
    if (!busy && !wasDirty && !sampleUrl && image.hidden) savedVideo();
  }

  preset.addEventListener("change", () => {
    if (!presets[preset.value]) return;
    values = structuredClone(presets[preset.value]);
    styleFields();
    schedule(0);
  });
  title.addEventListener("input", () => schedule());
  scope.addEventListener("change", () => refresh(current));
  seek.addEventListener("input", () => {
    if (!Number.isFinite(video.duration)) return;
    if (rangeStart != null) video.currentTime = rangeStart + (rangeEnd-rangeStart)*seek.value/100;
    else video.currentTime = video.duration*seek.value/100;
    image.hidden = true;
  });
  video.addEventListener("timeupdate", () => {
    if (rangeEnd != null && video.currentTime >= rangeEnd) video.pause();
    const start = rangeStart ?? 0;
    const span = (rangeEnd ?? video.duration)-start;
    if (span > 0) seek.value = Math.max(0, Math.min(100, (video.currentTime-start)/span*100));
  });
  $("workspace-stage").append(element("div", {className:"workspace-player"}, [video,image]),
    seek, element("div", {className:"workspace-frame-actions"}, [
      ...[0,25,50,75,100].map(value => button(value+"%", () => { point=value; schedule(0); })),
      button("Видео", () => {
        clearTimeout(timer);
        request?.abort();
        savedVideo();
        if (sampleUrl) URL.revokeObjectURL(sampleUrl);
        sampleUrl = null;
      }), sample,
    ]), status);
  $("workspace-style").append(field("Пресет оформления",preset), field("Текст заголовка",title),
    mainFields, field("Применить к",scope), element("div", {className:"workspace-save"}, [save,build,cancel]), settings,
    element("details", {className:"workspace-more"}, [element("summary", {textContent:"Сброс и свои пресеты"}),
      restore, inherit, field("Свой пресет",custom), personal]));
  resetValues();
  if (draft) {
    scope.value = draft.scope;
    if (draft.original === original && draft.values) {
      values = draft.values;
      title.value = draft.title;
      fillPresets(draft.preset);
      styleFields();
      schedule();
    }
  }
  savedVideo();
  refresh(clip);
  return {clipId:clip.id, refresh, dispose() {
    const dirty = original !== JSON.stringify([values, title.value]);
    workspace.drafts.set(draftKey, {original, values:dirty ? values : null, title:title.value,
      preset:preset.value, advanced:settings.open, scope:scope.value});
    clearTimeout(timer);
    request?.abort();
    video.pause();
    if (frameUrl) URL.revokeObjectURL(frameUrl);
    if (sampleUrl) URL.revokeObjectURL(sampleUrl);
  }};
}
