// Playwright against a disposable local copy of the real Studio project.
import assert from "node:assert/strict";
import {pathToFileURL} from "node:url";

const {STUDIO_UI_URL:url, STUDIO_UI_JOB:job, STUDIO_PLAYWRIGHT_MODULE:playwright, STUDIO_CHROME_PATH:chrome} = process.env;
assert(url && job);
const {chromium} = await import(playwright ? pathToFileURL(playwright).href : "playwright");
const browser = await chromium.launch({executablePath:chrome});
try {
  const page = await browser.newPage({viewport:{width:1280,height:820}});
  page.setDefaultTimeout(15000);
  const data = await (await page.request.get(url+"/api/jobs/"+job)).json();
  const clip = data.clips.find(c => c.id === process.env.STUDIO_UI_CLIP)
    || data.clips.find(c => !c.restyle_ready && c.selected) || data.clips.find(c => c.selected);
  await page.goto(url+"/?job="+job);
  await page.getByRole("button",{name:"Редактор",exact:true}).click();
  await page.locator('[data-editor-clip="'+clip.id+'"]').click();
  const canvas = page.locator(".studio-live-canvas");
  await canvas.waitFor({timeout:4000});
  await page.waitForFunction(() => document.querySelector(".studio-live-canvas")?.dataset.drawn === "true");
  const field = page.getByRole("textbox",{name:"Текст заголовка"});
  const pixels = () => canvas.evaluate(c => c.toDataURL());
  const before = await pixels();
  // Paused WebKit may expose dimensions while its decoded video surface is blank.
  // The loaded poster should supply live pixels for both canvas and layout gallery.
  await page.waitForFunction(() => Array.from(document.querySelectorAll("#workspace-style canvas")).some(canvas => {
    const ctx = canvas.getContext("2d");
    const row = ctx.getImageData(0, Math.floor(canvas.height / 2), canvas.width, 1).data;
    const pixels = new Set();
    for (let i = 0; i < row.length; i += 4) pixels.add(row[i] + 256 * row[i+1] + 65536 * row[i+2]);
    return pixels.size >= 12;
  }));
  // Reproduce a transient canvas draw error after the renderer clears its surface.
  await page.evaluate(() => {
    const draw = CanvasRenderingContext2D.prototype.drawImage;
    CanvasRenderingContext2D.prototype.drawImage = function(source, ...args) {
      if (source instanceof HTMLVideoElement || source instanceof HTMLImageElement) throw new DOMException("Frame temporarily unavailable","InvalidStateError");
      return draw.call(this,source,...args);
    };
    window.restoreDraw = () => { CanvasRenderingContext2D.prototype.drawImage = draw; };
  });
  await field.fill("ПРОВЕРКА СОХРАНЁННОГО КАДРА");
  assert.ok((await pixels()) === before,"A failed video draw must leave the previously composed pixels intact");
  await page.evaluate(() => window.restoreDraw());

  let releaseFrame;
  const hold = new Promise(resolve => { releaseFrame = resolve; });
  const startFrame = page.waitForRequest(r => r.url().endsWith("/frame"));
  await page.route("**/appearance/*/frame", async route => { await hold; await route.continue(); });
  const started = Date.now();
  await field.fill("ИНТЕРАКТИВНЫЙ ТИТР");
  assert.notEqual(await pixels(), before, "Typing must change the canvas before the server frame");
  console.log("Live text response including Playwright round trips:", Date.now()-started, "ms");
  await page.waitForFunction(() => document.querySelector("#workspace-stage [role=status]").textContent.includes("кадр"));
  await startFrame;
  const exact = page.waitForResponse(r => r.url().endsWith("/frame"));
  const frameStarted = Date.now();
  releaseFrame();
  const exactResponse = await exact;
  assert.equal(exactResponse.status(), 200, exactResponse.ok() ? undefined : await exactResponse.text());
  await page.locator(".studio-exact-frame").waitFor();
  console.log("Authoritative frame including local render and decode:", Date.now()-frameStarted, "ms");
  await page.unroute("**/appearance/*/frame");
  await page.getByRole("slider",{name:"Перемотка"}).fill("65");
  const response = page.waitForResponse(r => r.url().endsWith("/sample"));
  await page.getByRole("button",{name:"Посмотреть 10 секунд",exact:true}).click();
  const sample = await response;
  assert.equal(sample.status(),200);
  assert.equal(sample.headers()["x-studio-audio"],clip.restyle_ready ? "dub" : "source");
  assert(Number(sample.headers()["x-studio-start"]) > 0);
  await page.waitForFunction(() => {
    const video = document.querySelector("#workspace-stage video");
    return video?.src.startsWith("blob:") && !video.paused && video.currentTime > .2;
  });
  console.log("Preview plays the available audio around the cursor.");
  await page.getByRole("button",{name:"Исходное видео",exact:true}).click();
  await page.getByRole("button",{name:"0%",exact:true}).click();
  await page.getByRole("button",{name:"Режим перемещения заголовка",exact:true}).click();
  const handle = page.locator(".studio-drag-handle");
  await handle.waitFor();
  const bounds = await handle.boundingBox();
  assert(bounds && bounds.height > 0);
  const mark = Date.now();
  await page.mouse.move(bounds.x+bounds.width/2,bounds.y+bounds.height/2);
  await page.mouse.down();
  await page.mouse.move(bounds.x+bounds.width/2+8,bounds.y+bounds.height/2+30,{steps:6});
  await page.mouse.up();
  console.log("Drag in Playwright:",Date.now()-mark,"ms");
  await page.getByText("Точные параметры",{exact:true}).click();
  const y = await page.getByRole("spinbutton",{name:"Отступ сверху",exact:true}).inputValue();
  assert(Number(y) > 340, "Drag must set normalized title position");
  assert.equal(await page.getByLabel("Положение заголовка").inputValue(),"manual");
  assert(await canvas.isVisible());
  if (process.env.STUDIO_SCREENSHOTS) await page.screenshot({path:process.env.STUDIO_SCREENSHOTS+"/editor-1280.png"});
  await page.getByText("Точные параметры",{exact:true}).click();
  if (!await page.getByRole("button",{name:"Вертикальное кадрирование",exact:true}).isVisible())
    await page.getByText("Макеты",{exact:true}).click();
  const tiles = page.locator(".studio-layout-tile");
  assert.equal(await tiles.count(),6);
  assert(await page.getByRole("button",{name:"Игра и вебка сверху",exact:true}).isDisabled());
  await page.getByRole("button",{name:"Классическое игровое",exact:true}).click();
  const color = page.locator("#workspace-style summary").getByText("Фон",{exact:true});
  if (!await color.evaluate(el => el.parentElement.open)) await color.click();
  const brightness = page.getByRole("slider",{name:"Яркость фона"});
  const beforeBrightness = await pixels();
  await brightness.fill("0.12");
  assert.ok(await pixels() !== beforeBrightness,"Background brightness must update directly");
  const composition = page.locator("#workspace-style summary").getByText("Видео",{exact:true});
  if (!await composition.evaluate(el => el.parentElement.open)) await composition.click();
  const scale = page.getByRole("slider",{name:"Масштаб игрового видео",exact:true});
  const beforeScale = await pixels();
  await scale.fill("65");
  assert.ok(await pixels() !== beforeScale,"Video scaling must update directly");
  const beforeLayout = await pixels();
  const layoutStarted = Date.now();
  await page.getByRole("button",{name:"Вертикальное кадрирование",exact:true}).click();
  assert.notEqual(await pixels(),beforeLayout);
  console.log("Live layout change:",Date.now()-layoutStarted,"ms");
  assert.equal(await page.locator("#workspace-style").getByLabel("Пресет оформления").inputValue(),"Вертикальное кадрирование");
  assert.deepEqual((await (await page.request.get(url+"/api/jobs/"+job)).json()).clips.map(c => c.appearance),
    data.clips.map(c => c.appearance));
  await page.locator(".studio-exact-frame").waitFor();
  const exactFrame = page.locator(".studio-exact-frame");
  const previous = await exactFrame.getAttribute("src");
  let unhold;
  const held = new Promise(resolve => { unhold = resolve; });
  const arrived = page.waitForRequest(r => r.url().endsWith("/frame") && r.postDataJSON()?.title === "Первый ответ");
  await page.route("**/appearance/*/frame", async route => {
    if (route.request().postDataJSON().title === "Первый ответ") await held;
    else {
      assert.equal(await exactFrame.getAttribute("src"),previous);
      assert(!await exactFrame.isVisible(),"A stale frame must never become current");
    }
    await route.continue();
  });
  await field.fill("Первый ответ");
  await arrived;
  await field.fill("Последний ответ");
  unhold();
  await page.waitForFunction(previous => {
    const frame = document.querySelector(".studio-exact-frame");
    return !frame.hidden && frame.getAttribute("src") !== previous;
  }, previous);
  await page.unroute("**/appearance/*/frame");
  for (const code of [429,500]) {
    await page.route("**/appearance/*/frame",route => route.fulfill({status:code}),{times:1});
    await field.fill("Проверка "+code);
    await page.getByText("Точный кадр недоступен. Черновик остаётся видимым.").waitFor();
    assert(await canvas.isVisible());
    await page.getByRole("button",{name:"Последний точный кадр"}).click();
    assert(await exactFrame.isVisible());
  }
  await page.route("**/appearance/*/sample",route => route.fulfill({status:404}),{times:1});
  await page.getByRole("button",{name:"Посмотреть 10 секунд",exact:true}).click();
  await page.getByText(/HTTP 404/).waitFor();
  const full = page.waitForResponse(r => r.url().endsWith("/sample") && r.request().postDataJSON()?.full);
  await page.getByRole("button",{name:"Просмотреть весь клип",exact:true}).click();
  assert.equal((await full).status(),200);
  await page.waitForFunction(() => document.querySelector("#workspace-stage video")?.duration > 20);
  console.log("Latest response wins; 429, 500 and missing MP4 recover; full preview is playable.");
  if (process.env.STUDIO_SCREENSHOTS) {
    await page.locator("#workspace-style").evaluate(node => { node.scrollTop = 0; });
    await page.screenshot({path:process.env.STUDIO_SCREENSHOTS+"/editor-layouts-1280.png"});
  }
} finally {
  await browser.close();
}
