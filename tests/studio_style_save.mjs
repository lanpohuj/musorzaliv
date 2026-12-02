// Run against a disposable copy. This check saves drafts but never starts paid work.
import assert from "node:assert/strict";
import {pathToFileURL} from "node:url";
const {STUDIO_UI_URL:url, STUDIO_UI_JOB:job, STUDIO_PLAYWRIGHT_MODULE:playwright, STUDIO_CHROME_PATH:chrome} = process.env;
assert(url && job);
const {chromium} = await import(playwright ? pathToFileURL(playwright).href : "playwright");
const browser = await chromium.launch({executablePath:chrome});
try {
  const page = await browser.newPage({viewport:{width:1280,height:820}});
  const get = async () => (await page.request.get(url+"/api/jobs/"+job)).json();
  const before = await get();
  const untouched = before.clips.find(c => !c.restyle_ready && c.selected);
  const chosen = before.clips.find(c => c.restyle_ready && c.selected);
  const button = name => page.getByRole("button",{name,exact:true});
  const changed = suffix => page.waitForResponse(r => r.url().endsWith(suffix) && r.request().method() !== "GET");
  const field = page.getByRole("textbox",{name:"Текст заголовка"});
  await page.goto(url+"/?job="+job);
  const card = page.locator(".workspace-card").filter({hasText:untouched.overlay_title?.text || untouched.title});
  const selection = changed("/story-map");
  await card.getByRole("button",{name:"Убрать из подборки"}).click();
  assert.equal((await selection).status(),200);
  await page.waitForFunction(() => document.querySelector("#workspace-counts").textContent.includes("Выбрано: 8"));
  await button("Редактор").click();
  await page.locator('[data-editor-clip="'+chosen.id+'"]').click();
  await field.waitFor();
  const initialTitle = await field.inputValue();
  await field.fill("Локальный черновик");
  await field.press("Meta+z");
  assert.equal(await field.inputValue(),initialTitle);
  await button("Повторить правку").click();
  assert.equal(await field.inputValue(),"Локальный черновик");
  await page.locator('[data-editor-clip="'+untouched.id+'"]').click();
  await field.waitFor();
  await page.locator('[data-editor-clip="'+chosen.id+'"]').click();
  await field.waitFor();
  assert.equal(await field.inputValue(),"Локальный черновик");
  await button("Отменить изменения").click();
  assert.equal(await field.inputValue(),initialTitle);
  await field.fill("Локальный тест заголовка");
  const save = changed("/appearance");
  await button("Сохранить оформление").click();
  assert.equal((await save).status(),200);
  await page.waitForFunction(() => document.querySelector(".studio-save-state").textContent.includes("Дизайн сохранён"));
  await page.reload();
  await field.waitFor();
  assert.equal(await field.inputValue(),"Локальный тест заголовка");
  if (!await page.getByRole("button",{name:"Чистый заголовок",exact:true}).isVisible())
    await page.getByText("Макеты",{exact:true}).click();
  await button("Чистый заголовок").click();
  const bulk = changed("/appearance");
  await page.getByRole("button",{name:/^Применить ко всем выбранным/}).click();
  await button("Подтвердить").click();
  const bulkResponse = await bulk;
  assert.equal(bulkResponse.status(),200);
  assert.equal(bulkResponse.request().postDataJSON().clip_ids.length,8);
  const after = await get();
  assert.equal(after.clips.find(c => c.id === chosen.id).overlay_title.text,"Локальный тест заголовка");
  assert.deepEqual(after.clips.find(c => c.id === untouched.id).appearance,untouched.appearance);
  assert(after.clips.filter(c => c.selected).every(c => c.appearance_preset === "Чистый заголовок"));
  assert.deepEqual(after.clips.filter(c => c.id !== chosen.id).map(c => c.overlay_title?.text),
    before.clips.filter(c => c.id !== chosen.id).map(c => c.overlay_title?.text));
  console.log("Undo/redo, per-clip drafts, reload, persisted single edit and explicit bulk scope verified.");
} finally {
  await browser.close();
}
