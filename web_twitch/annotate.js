"use strict";

const $ = id => document.getElementById(id);
const job = new URLSearchParams(location.search).get("job") || "";
const path = "/api/jobs/" + encodeURIComponent(job);
const video = $("source");
const fields = {start: "from", end: "to", strength: "strength", hook: "hook", payoff: "payoff", notes: "notes"};
let gold, storageKey, editing, pending, offset = 0, fallback = false, changing = false;

function position() {
  return changing ? pending : offset + video.currentTime;
}

function seek(at, play = false) {
  pending = Math.max(0, Math.min(gold.duration - .01, at));
  if (fallback) {
    const index = Math.floor(pending / 120);
    offset = index * 120;
    const next = path + "/source-window?index=" + index;
    if (video.getAttribute("src") !== next) {
      changing = true;
      video.src = next;
      if (play) video.addEventListener("canplay", () => video.play().catch(() => {}), {once: true});
      return;
    }
  }
  if (video.readyState) video.currentTime = pending - offset;
}

function updateClock() {
  const at = position();
  $("pos").textContent = Math.floor(at / 60) + ":" + (at % 60).toFixed(2).padStart(5, "0");
  if (document.activeElement !== $("seek")) $("seek").value = at;
}

function store() {
  localStorage.setItem(storageKey, JSON.stringify(gold));
}

function render() {
  $("annotator").value = gold.annotator;
  $("verified").checked = gold.reviewed;
  $("marks").replaceChildren(...[...gold.events].sort((a, b) => a.start-b.start).map(row => {
    const item = document.createElement("li");
    const open = document.createElement("button");
    const remove = document.createElement("button");
    open.className = remove.className = "button secondary";
    open.textContent = row.start.toFixed(2) + "–" + row.end.toFixed(2) + " с · " + (row.hook || row.strength);
    remove.textContent = "Удалить метку";
    open.onclick = () => {
      editing = row.id;
      for (const [key, id] of Object.entries(fields)) $(id).value = row[key] ?? "";
      $("standalone").checked = row.independent_story !== false;
      seek(row.start);
      $("from").focus();
    };
    remove.onclick = () => {
      gold.events = gold.events.filter(other => other.id !== row.id);
      gold.reviewed = false;
      if (editing === row.id) reset();
      store();
      render();
    };
    item.append(open, " ", remove);
    return item;
  }));
}

function reset() {
  editing = null;
  $("mark").reset();
}

async function start() {
  if (!/^[a-f0-9]{12}$/.test(job)) throw new Error("Откройте ручную разметку из задачи Studio.");
  $("return").href = "/?job=" + encodeURIComponent(job);
  const response = await fetch(path + "/annotation-source");
  if (!response.ok) throw new Error("Исходник недоступен.");
  const source = await response.json();
  storageKey = "highlight-gold:" + source.source_id;
  gold = JSON.parse(localStorage.getItem(storageKey) || "null") || {...source, reviewed: false, annotator: "", events: []};
  $("seek").max = gold.duration;
  $("seek").value = 0;
  pending = 0;
  video.src = path + "/source";
  video.addEventListener("error", () => {
    if (fallback) {
      $("notice").textContent = "Плеер не смог прочитать окно исходника.";
      return;
    }
    fallback = true;
    seek(pending);
  });
  video.addEventListener("loadedmetadata", () => {
    video.currentTime = Math.max(0, pending-offset);
    changing = false;
    updateClock();
  });
  video.addEventListener("timeupdate", updateClock);
  video.addEventListener("ended", () => { if (fallback && offset+120 < gold.duration) seek(offset+120, true); });
  $("seek").oninput = event => seek(Number(event.target.value));
  $("seek").onchange = updateClock;
  $("back").onclick = () => seek(position()-5);
  $("forward").onclick = () => seek(position()+5);
  $("start-now").onclick = () => { $("from").value = position().toFixed(3); };
  $("end-now").onclick = () => { $("to").value = position().toFixed(3); };
  $("reset-mark").onclick = reset;
  $("annotator").onchange = () => { gold.annotator = $("annotator").value.trim(); store(); };
  $("verified").onchange = () => { gold.reviewed = $("verified").checked; store(); };
  $("mark").onsubmit = event => {
    event.preventDefault();
    const row = {id: editing || crypto.randomUUID(), independent_story: $("standalone").checked};
    for (const [key, id] of Object.entries(fields)) row[key] = $(id).value;
    row.start = Number(row.start);
    row.end = Number(row.end);
    if (!(0 <= row.start && row.start < row.end && row.end <= gold.duration)) {
      $("notice").textContent = "Укажите начало и конец внутри исходника.";
      return;
    }
    gold.events = gold.events.filter(other => other.id !== row.id).concat(row);
    gold.reviewed = false;
    store();
    reset();
    render();
    $("notice").textContent = "Метка сохранена.";
  };
  $("build").onclick = async () => {
    if (!gold.reviewed || !gold.events.length) {
      $("notice").textContent = "Отметьте завершение разметки и сохраните хотя бы одну метку.";
      return;
    }
    $("build").disabled = true;
    try {
      const {token} = await (await fetch("/api/status")).json();
      const response = await fetch(path + "/manual-annotations", {method: "POST",
        headers: {"Content-Type": "application/json", "x-twitch-token": token},
        body: JSON.stringify({annotation: gold})});
      const result = await response.json();
      if (!response.ok) throw new Error(typeof result.detail === "string" ? result.detail : "Проверьте поля разметки.");
      location.href = "/?job=" + encodeURIComponent(result.id);
    } catch (error) {
      $("notice").textContent = error.message;
      $("build").disabled = false;
    }
  };
  $("export").onclick = () => {
    const text = JSON.stringify(gold, null, 2);
    $("json").value = text;
    $("json").hidden = false;
    const url = URL.createObjectURL(new Blob([text], {type: "application/json"}));
    const link = document.createElement("a");
    link.href = url;
    link.download = "human-highlights.json";
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  };
  $("import").onchange = async event => {
    const file = event.target.files[0];
    if (!file) return;
    try {
      const data = JSON.parse(await file.text());
      if (data.source_id !== gold.source_id || data.duration !== gold.duration || !Array.isArray(data.events)
          || data.events.some(row => !row || typeof row.id !== "string" ||
            !["great", "good", "weak"].includes(row.strength) ||
            !(Number.isFinite(row.start) && Number.isFinite(row.end) && 0 <= row.start && row.start < row.end && row.end <= gold.duration))
          || new Set(data.events.map(row => row.id)).size !== data.events.length) throw new Error();
      const existing = new Set(gold.events.map(row => row.id));
      const additions = data.events.filter(row => !existing.has(row.id));
      if (gold.events.length) {
        gold.events.push(...additions);
        if (additions.length) gold.reviewed = false;
      } else gold = data;
      store();
      reset();
      render();
      $("notice").textContent = "Разметка загружена.";
    } catch {
      $("notice").textContent = "Файл повреждён или относится к другому исходнику.";
    }
    event.target.value = "";
  };
  render();
}
start().catch(error => { $("notice").textContent = error.message; });
