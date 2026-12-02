// Run against a disposable copy of the BWUjs-FxGIU job and its two verified exports.
import assert from "node:assert/strict";
import {pathToFileURL} from "node:url";

const url = process.env.STUDIO_UI_URL;
const job = process.env.STUDIO_UI_JOB;
assert(url && job, "Use STUDIO_UI_URL and STUDIO_UI_JOB for a disposable Studio instance");
const {chromium} = await import(process.env.STUDIO_PLAYWRIGHT_MODULE
  ? pathToFileURL(process.env.STUDIO_PLAYWRIGHT_MODULE).href : "playwright");
const browser = await chromium.launch({executablePath:process.env.STUDIO_CHROME_PATH || undefined});

try {
  const page = await browser.newPage({viewport:{width:1440,height:1050}});
  page.setDefaultTimeout(20000);
  const errors = [];
  page.on("pageerror", error => errors.push(error.message));
  const button = name => page.getByRole("button", {name, exact:true});
  const card = name => page.locator(".workspace-card").filter({has:page.getByRole("heading", {name,exact:true})});
  const state = async () => (await page.request.get(url+"/api/jobs/"+job)).json();
  const reply = (suffix, method) => page.waitForResponse(r =>
    new URL(r.url()).pathname.endsWith(suffix) && r.request().method() === method);
  const check = async (path, method, click) => {
    const result = reply(path, method);
    await click();
    const response = await result;
    assert.equal(response.status(), 200, path);
    return response;
  };

  const initial = await state();
  const approved = initial.story_map.parts.filter(r => r.decision === "approved");
  const ready = initial.exports.find(r => r.current);
  const clip = initial.clips.find(c => c.id === ready.clip_id);
  const baseTitle = clip.overlay_title.text;
  const approvedClip = initial.clips.find(c => c.story_id === approved[0].story_id);
  await page.goto(url+"/?job="+job);
  await page.locator(".workspace-card").first().waitFor();
  assert.equal(await page.locator(".workspace-card").count(), 9);
  assert.equal(await page.getByText("Выбран вами", {exact:true}).count(), 4);
  assert.match(await page.locator("#workspace-counts").innerText(), /Выбрано: 9/);
  const oldTitle = approvedClip.overlay_title?.text || approvedClip.title;
  await check("/story-map","POST",() => card(oldTitle).getByRole("button",{name:"Убрать из подборки"}).click());
  await page.waitForFunction(() => document.querySelector("#workspace-counts").textContent.includes("Выбрано: 8"));
  await check("/story-map","POST",() => card(oldTitle).getByRole("button",{name:"Выбрать",exact:true}).click());
  await page.waitForFunction(() => document.querySelector("#workspace-counts").textContent.includes("Выбрано: 9"));
  const selection = (await state()).clips.find(c => c.id === approvedClip.id);
  assert.deepEqual([selection.start,selection.end,selection.selected],[approvedClip.start,approvedClip.end,true]);

  await card(baseTitle).getByRole("button",{name:"Редактировать",exact:true}).click();
  const field = page.getByRole("textbox",{name:"Текст заголовка"});
  await field.waitFor();
  const style = page.locator("#workspace-style");
  const movie = page.getByLabel("Вертикальный предпросмотр");
  await movie.evaluate(v => v.readyState >= 1 ? true : new Promise((resolve,reject) => {
    v.addEventListener("loadedmetadata", resolve, {once:true});
    v.addEventListener("error", reject, {once:true});
  }));
  await page.getByRole("slider",{name:"Перемотка"}).fill("50");
  assert(await movie.evaluate(v => v.currentTime > 10));
  const oldUrl = await movie.getAttribute("src");
  const draftTitle = "Проверка оформления Studio";
  await style.getByLabel("Пресет оформления",{exact:true}).selectOption("TikTok Yellow Bold");
  await page.getByLabel("Шрифт",{exact:true}).selectOption("DejaVu Sans");
  await page.getByRole("slider",{name:"Размер заголовка",exact:true}).fill("73");
  await page.getByLabel("Цвет текста",{exact:true}).fill("#f9d44b");
  await page.getByLabel("Цвет обводки",{exact:true}).fill("#161219");
  await page.getByLabel("Обводка",{exact:true}).fill("6");
  await page.locator("#workspace-style summary").getByText("Видео",{exact:true}).click();
  await page.getByRole("slider",{name:"Сдвиг видео",exact:true}).fill("884");
  await page.getByLabel("Положение заголовка",{exact:true}).selectOption("top");
  await field.focus();
  const before = await page.evaluate(() => window.scrollY);
  await field.fill(draftTitle);
  await page.waitForFunction(() => document.querySelector(".workspace-player img")?.src.startsWith("blob:"));
  assert.equal(await field.evaluate(node => document.activeElement === node), true);
  assert.equal(await movie.getAttribute("src"), oldUrl);
  assert.equal(await page.evaluate(() => window.scrollY), before);
  for (const point of [0,25,50,75,100]) {
    await check("/frame","POST",() => button(point+"%").click());
    await page.getByText("Контрольный кадр · "+point+"%",{exact:true}).waitFor();
  }
  await check("/sample","POST",() => button("Посмотреть 10 секунд").click());
  await page.waitForFunction(() => {
    const v = document.querySelector(".workspace-player video");
    return v?.src.startsWith("blob:") && v.duration > 9 && v.duration <= 10.1;
  });
  await button("Исходное видео").click();
  await page.getByText("Точные параметры",{exact:true}).click();
  await page.getByRole("textbox",{name:"Текст заголовка"}).fill("Черновик после смены клипа");
  const nav = page.locator("#workspace-clip-nav");
  const alternative = initial.clips.find(c => c.id !== clip.id);
  await nav.locator('[data-editor-clip="'+alternative.id+'"]').click();
  await nav.locator('[data-editor-clip="'+clip.id+'"]').click();
  await page.waitForFunction(() => document.querySelector('#workspace-style [aria-label="Текст заголовка"]')?.value === "Черновик после смены клипа");
  assert.equal(await page.getByText("Точные параметры",{exact:true}).evaluate(s => s.parentElement.open),true);
  await button("Отменить изменения").click();
  assert.equal(await field.inputValue(),baseTitle);

  await field.fill(draftTitle);
  await page.getByRole("slider",{name:"Размер заголовка",exact:true}).fill("73");
  await check("/appearance","PUT",() => button("Сохранить оформление").click());
  await page.getByText("Дизайн сохранён. Видео можно собрать.",{exact:true}).waitFor();
  let data = await state();
  assert.equal(data.clips.find(c => c.id === clip.id).overlay_title.text,draftTitle);
  assert.deepEqual(data.clips.find(c => c.id === alternative.id).appearance ?? null, alternative.appearance ?? null);
  await page.reload();
  await field.waitFor();
  assert.equal(await field.inputValue(),draftTitle);
  assert.equal(await page.getByRole("slider",{name:"Размер заголовка",exact:true}).inputValue(),"73");

  const titles = Object.fromEntries(data.clips.map(c => [c.id,c.overlay_title?.text]));
  await style.getByLabel("Пресет оформления",{exact:true}).selectOption("Clean White");
  await page.getByRole("button",{name:/^Применить ко всем выбранным/}).click();
  await button("Отмена").click();
  assert.equal((await state()).clips.find(c => c.id === clip.id).appearance.title.size,73);
  await page.getByRole("button",{name:/^Применить ко всем выбранным/}).click();
  await check("/appearance","PUT",() => button("Подтвердить").click());
  await page.getByText("Дизайн сохранён. Видео можно собрать.",{exact:true}).waitFor();
  data = await state();
  assert(data.clips.filter(c => c.selected).every(c => c.appearance.title.size === 72));
  assert.deepEqual(Object.fromEntries(data.clips.map(c => [c.id,c.overlay_title?.text])),titles);

  await page.getByText("Сброс и свои пресеты",{exact:true}).click();
  await check("/appearance","PUT",() => button("Вернуть предыдущий стиль").click());
  await page.waitForFunction(() => document.querySelector('#workspace-style [aria-label="Размер"]')?.value === "73");
  assert.equal(await page.getByRole("slider",{name:"Размер заголовка",exact:true}).inputValue(),"73");
  await check("/appearance","PUT",() => button("Сбросить к общему стилю").click());
  await page.getByText("Дизайн сохранён. Видео можно собрать.",{exact:true}).waitFor();
  assert.equal((await state()).clips.find(c => c.id === clip.id).appearance,null);
  await page.getByRole("textbox",{name:"Свой пресет"}).fill("UI recovery test");
  await check("/appearance/presets","PUT",() => button("Сохранить пресет").click());
  await page.getByText("Пресет сохранён.",{exact:true}).waitFor();

  await field.fill("Новая локальная версия");
  await check("/appearance","PUT",() => button("Сохранить оформление").click());
  if (!await button("Пересобрать клип").isVisible())
    await page.getByText("Сброс и свои пресеты",{exact:true}).click();
  await button("Пересобрать клип").waitFor();
  await check("/action","POST",() => button("Пересобрать клип").click());
  const deadline = Date.now() + 180000;
  let completed;
  do {
    completed = await state();
    if (completed.status !== "rebuilding" && completed.exports.some(row => row.current && row.file !== ready.file)) break;
    await new Promise(resolve => setTimeout(resolve, 1100));
  } while (Date.now() < deadline);
  assert.notEqual(completed.status, "rebuilding", completed.error);
  assert(completed.exports.some(row => row.current && row.file !== ready.file), completed.error);
  await button("Готовые").click();
  await page.waitForFunction(() => document.querySelectorAll("#files .studio-export-group").length === 1);
  assert.equal(await page.locator("#files .studio-version-row").count(),initial.exports.length);
  await page.locator("#files summary").first().click();
  await page.locator("#files video").first().waitFor();
  for (const row of initial.exports) {
    const response = await page.request.get(url+"/api/jobs/"+job+"/exports/"+encodeURIComponent(row.file),
      {headers:{Range:"bytes=0-255"}});
    assert.equal(response.status(),206);
  }
  if (process.env.STUDIO_TEST_OPEN === "1") {
    await check("/open","POST",() => button("Открыть папку").click());
    const response = await check("/open","POST",() => page.locator("#files li").first()
      .getByRole("button",{name:"Открыть файл",exact:true}).click());
    assert.match((await response.json()).path, /\.mp4$/);
  }
  await button("Клипы").click();
  await button("Подробнее").click();
  await page.getByRole("dialog",{name:"Диагностика клипов"}).waitFor();
  await page.keyboard.press("Escape");
  const history = page.getByRole("searchbox",{name:"Найти задачу"});
  await history.fill("нет такой задачи 574");
  assert.equal(await page.locator("#jobs button").count(),0);
  await history.fill("BWUjs-FxGIU");
  assert.equal(await page.locator("#jobs button").count(),1);
  await button("Мои предпочтения").click();
  await page.locator("#preferences").waitFor();
  await button("Мои предпочтения").click();
  await page.locator("#preferences").waitFor({state:"hidden"});
  await page.locator("#new").click();
  await page.locator("#start").waitFor();
  await page.locator("#jobs button").click();
  await page.locator("#workspace-clips").waitFor();
  if (process.env.STUDIO_TEST_PREPARATION === "1") {
    const pending = page.locator(".workspace-card").filter(
      {has:page.getByRole("button",{name:"Повторить исправление",exact:true})}).first();
    const response = await check("/action","POST",() => pending.getByRole("button",{name:"Повторить исправление",exact:true}).click());
    const result = await response.json();
    assert.equal(result.status,"automating");
    assert.equal(result.prepare_focus_ids.length,1);
    assert.equal(result.operation,"assemble");
    assert(!result.prepare_focus_ids.includes(clip.id));
    const preparationDeadline = Date.now()+20000;
    while ((await state()).status === "automating" && Date.now() < preparationDeadline)
      await new Promise(resolve => setTimeout(resolve,300));
    const prepareBatch = page.getByRole("button",{name:/^Подготовить и собрать [0-9]/});
    const batch = await check("/action","POST",() => prepareBatch.click());
    const batchState = await batch.json();
    assert(batchState.prepare_focus_ids.length > 1);
    assert(batchState.prepare_focus_ids.includes(clip.id));
    assert.equal(batchState.auto_retry_clip,null);
  }
  assert.deepEqual(errors,[]);
  console.log("PASS: nine clips, approval round-trip, exact bounds, navigation and draft persistence, focus/scroll, presets, style scopes, real FFmpeg frames/audio, versioned export and history.");
} finally {
  await browser.close();
}
