// Read-only on the live project. Set STUDIO_EDIT_COPY=1 only for a disposable clone.
import assert from "node:assert/strict";
import {mkdir, readFile, writeFile} from "node:fs/promises";
import {setTimeout as delay} from "node:timers/promises";
import {pathToFileURL} from "node:url";

const {STUDIO_UI_URL:url, STUDIO_UI_JOB:job, STUDIO_PLAYWRIGHT_MODULE:modulePath,
  STUDIO_CHROME_PATH:chrome, STUDIO_SCREENSHOTS:screens, STUDIO_EDIT_COPY:editable} = process.env;
const buildCopy = process.env.STUDIO_BUILD_COPY === "1";
assert(url && job);
const {chromium} = await import(modulePath ? pathToFileURL(modulePath).href : "playwright");
const browser = await chromium.launch({executablePath:chrome});
const geometry = JSON.parse(await readFile(new URL("./fixtures/studio_gameplay_geometry.json", import.meta.url)));
const project = url + "/api/jobs/" + job;
try {
  if (screens) await mkdir(screens,{recursive:true});
  const page = await browser.newPage({viewport:{width:1280,height:820}});
  page.setDefaultTimeout(18000);
  const errors = [];
  page.on("pageerror",error => errors.push(error.message));
  const get = async () => (await page.request.get(project)).json();
  const initial = await get();
  assert.equal(initial.clips.filter(clip => clip.export_ready).length,9);
  const button = name => page.getByRole("button",{name,exact:true});
  await page.goto(url+"/?job="+job);
  await button("Готовые").click();
  assert.equal(await page.locator(".studio-export-group").count(),9);
  const group = page.locator(".studio-export-group").filter({has:button("Сравнить версии")}).first();
  await group.getByText("Предпросмотр",{exact:true}).click();
  const inline = page.locator("#files video");
  await inline.waitFor();
  for (const [width,height] of [[1280,820],[1024,650],[480,780]]) {
    await page.setViewportSize({width,height});
    const size = await inline.boundingBox();
    assert(size.width <= 270 && size.width >= 130 && size.height < height*.62);
    assert(Math.abs(size.width/size.height - 9/16) < .01);
    assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
  }
  if (screens) {
    await page.setViewportSize({width:1024,height:650});
    await inline.scrollIntoViewIfNeeded();
    await page.screenshot({path:screens+"/ready-inline.png"});
    await page.setViewportSize({width:480,height:780});
  }
  const source = await inline.getAttribute("src");
  await group.getByRole("button",{name:"Развернуть"}).click();
  const modal = page.locator("#studio-export-screen video");
  await modal.waitFor();
  assert.equal(await modal.getAttribute("src"),source);
  const player = await modal.elementHandle();
  await player.evaluate(async v => { v.muted = true; await v.play(); });
  await page.keyboard.press("Escape");
  await modal.waitFor({state:"detached"});
  assert(await player.evaluate(v => v.paused));
  await group.locator(".studio-version-history > summary").click();
  await group.getByText("Посмотреть",{exact:true}).first().click();
  await page.waitForFunction(src => {
    const list = document.querySelectorAll("#files video");
    return list.length === 1 && list[0].getAttribute("src") !== src;
  },source);
  await group.getByRole("button",{name:"Сравнить версии"}).click();
  const comparison = page.locator("#studio-compare-players video");
  assert.equal(await comparison.count(),2);
  assert((await comparison.first().boundingBox()).y < (await comparison.last().boundingBox()).y);
  await page.setViewportSize({width:1280,height:820});
  assert((await comparison.first().boundingBox()).x < (await comparison.last().boundingBox()).x);
  if (screens) await page.screenshot({path:screens+"/compare.png"});
  await page.keyboard.press("Escape");
  await button("Редактор").click();
  const clip = initial.clips.find(c => c.selected && c.restyle_ready);
  await page.locator('[data-editor-clip="'+clip.id+'"]').click();
  const canvas = page.locator(".studio-live-canvas");
  await page.waitForFunction(() => document.querySelector(".studio-live-canvas")?.dataset.drawn === "true");
  assert.deepEqual(await page.evaluate(cases => cases.map(({source,video}) =>
    studioGameplayGeometry({height:1920,center_y:960,...video},...source,540,960)),geometry),
    geometry.map(row => row.geometry));
  const open = async name => {
    const summary = page.getByText(name,{exact:true});
    if (!await summary.evaluate(el => el.parentElement.open)) await summary.click();
  };
  await open("Видео и вебка");
  await open("Фон");
  const framing = page.locator("#workspace-style").getByLabel("Кадрирование",{exact:true});
  const gameplay = page.getByRole("spinbutton",{name:"Масштаб игрового видео (%)",exact:true});
  const background = page.getByRole("spinbutton",{name:"Масштаб фона (%)",exact:true});
  assert(await background.isDisabled());
  assert.equal(await gameplay.getAttribute("max"),"100");
  await open("Макеты");
  await button("Классическое игровое").click();
  await open("Видео и вебка");
  await open("Фон");
  await framing.selectOption("crop");
  assert.equal(await gameplay.getAttribute("max"),"180");
  assert.equal(await background.isEnabled(),true);
  await background.fill("150");
  const pixels = () => canvas.evaluate(c => c.toDataURL());
  let previous = await pixels();
  for (const value of ["100","125","150"]) {
    const frame = page.waitForResponse(r => {
      if (!r.url().endsWith("/frame")) return false;
      const style = r.request().postDataJSON().appearance.video;
      return style.zoom === Number(value)/100 && style.background_zoom === 1.5;
    });
    await gameplay.fill(value);
    assert.equal(await background.inputValue(),"150");
    const current = await pixels();
    if (value !== "100") assert.notEqual(current,previous);
    previous = current;
    assert.equal((await frame).status(),200);
    await page.waitForFunction(() => !document.querySelector(".studio-exact-frame")?.hidden);
    const match = await page.locator(".studio-exact-frame").evaluate((img) => {
      const live = document.querySelector(".studio-live-canvas");
      const exact = document.createElement("canvas");
      exact.width = live.width;
      exact.height = live.height;
      const context = exact.getContext("2d");
      context.drawImage(img,0,0);
      const difference = (y,height) => {
        const a = live.getContext("2d").getImageData(0,y,live.width,height).data;
        const b = context.getImageData(0,y,live.width,height).data;
        let total = 0;
        for (let i = 0; i < a.length; i += 4)
          for (let channel = 0; channel < 3; channel++) total += Math.abs(a[i+channel]-b[i+channel]);
        return total/(a.length/4*3);
      };
      return [difference(0,180),difference(400,160),difference(800,160)];
    });
    assert(match.every(delta => delta < 24), `Canvas/FFmpeg pixel discrepancy at ${value}%: ${match}`);
    console.log("Canvas/FFmpeg RGB error",value+"%",match.map(delta => delta.toFixed(2)).join("/"));
    if (screens) {
      await page.screenshot({path:screens+"/zoom-"+value+".png"});
      await writeFile(screens+"/canvas-"+value+".png",Buffer.from(current.split(",")[1],"base64"));
      await writeFile(screens+"/exact-"+value+".png",await page.locator(".studio-exact-frame").evaluate(async img =>
        [...new Uint8Array(await (await fetch(img.src)).arrayBuffer())]).then(bytes => Buffer.from(bytes)));
    }
  }
  await button("Режим перемещения видео").click();
  const box = await page.locator(".studio-drag-handle").boundingBox();
  assert(box);
  const beforePan = await pixels();
  await page.mouse.move(box.x+box.width/2,box.y+box.height/2);
  await page.mouse.down();
  await page.mouse.move(box.x+box.width/2+24,box.y+box.height/2,{steps:4});
  await page.mouse.up();
  assert.notEqual(await pixels(),beforePan);
  await button("По центру").click();
  assert.equal(await pixels(),beforePan);
  const position = await page.getByRole("slider",{name:"Перемотка"}).inputValue();
  await page.getByLabel("Масштаб предпросмотра",{exact:true}).selectOption(".85");
  assert.equal(await page.getByRole("slider",{name:"Перемотка"}).inputValue(),position);
  assert.equal(await gameplay.inputValue(),"150");
  await button("Сбросить масштаб").click();
  assert.equal(await gameplay.inputValue(),"100");
  await button("Вписать").click();
  assert.equal(await framing.inputValue(),"contain");
  await button("Заполнить область").click();
  assert.equal(await gameplay.getAttribute("min"),"100");
  assert(await background.isDisabled());
  await button("Заполнить ширину").click();
  await gameplay.fill("125");
  const second = initial.clips.find(c => c.id !== clip.id);
  await page.locator('[data-editor-clip="'+second.id+'"]').click();
  await open("Видео и вебка");
  await gameplay.waitFor();
  assert.equal(await gameplay.inputValue(),String(Math.round(second.appearance.video.zoom*100)));
  await page.locator('[data-editor-clip="'+clip.id+'"]').click();
  await open("Видео и вебка");
  await gameplay.waitFor();
  assert.equal(await gameplay.inputValue(),"125");
  const sample = page.waitForResponse(r => r.url().endsWith("/sample"));
  await button("Посмотреть 10 секунд").click();
  const response = await sample;
  assert.equal(response.status(),200);
  assert.equal(response.headers()["x-studio-audio"],"dub");
  if (screens) await writeFile(screens+"/sample.mp4",await response.body());
  await button("Исходное видео").click();
  assert.deepEqual((await get()).exports,initial.exports);
  if (editable === "1") {
    const save = page.waitForResponse(r => r.url().endsWith("/appearance") && r.request().method() === "PUT");
    await button("Сохранить оформление").click();
    assert.equal((await save).status(),200);
    let saved = await get();
    assert.equal(saved.clips.find(c => c.id === clip.id).appearance.video.background_zoom,1.5);
    assert.deepEqual(saved.clips.find(c => c.id === second.id).appearance,second.appearance);
    await page.reload();
    await open("Видео и вебка");
    await gameplay.waitFor();
    assert.equal(await gameplay.inputValue(),"125");
    await open("Сброс и свои пресеты");
    await page.getByRole("textbox",{name:"Свой пресет",exact:true}).fill("Проверка масштаба Studio");
    const presetSave = page.waitForResponse(r => r.url().endsWith("/appearance/presets") && r.request().method() === "PUT");
    await button("Сохранить пресет").click();
    const storedPreset = (await (await presetSave).json())["Проверка масштаба Studio"];
    assert.equal(storedPreset.video.zoom,1.25);
    assert.equal(storedPreset.video.background_zoom,1.5);
    await gameplay.fill("150");
    const bulk = page.waitForResponse(r => r.url().endsWith("/appearance") && r.request().method() === "PUT");
    await page.getByRole("button",{name:/^Применить ко всем выбранным/}).click();
    await button("Подтвердить").click();
    const done = await bulk;
    assert.equal(done.status(),200);
    assert.equal(done.request().postDataJSON().clip_ids.length,9);
    saved = await get();
    assert.deepEqual(saved.exports,initial.exports);
    for (const original of initial.clips) {
      const after = saved.clips.find(c => c.id === original.id);
      assert.equal(after.appearance.video.zoom,1.5);
      assert.equal(after.appearance.video.framing,"crop");
      assert.deepEqual([after.start,after.end,after.overlay_title],[original.start,original.end,original.overlay_title]);
      if (original.id !== clip.id) assert.deepEqual(after.appearance.title,original.appearance.title);
    }
    await open("Сброс и свои пресеты");
    const restored = page.waitForResponse(r => r.url().endsWith("/appearance") && r.request().method() === "PUT");
    await button("Вернуть предыдущий стиль").click();
    assert.equal((await restored).status(),200);
    assert.equal((await get()).clips.find(c => c.id === clip.id).appearance.video.zoom,1.25);
    if (buildCopy) {
      const build = page.waitForResponse(r => r.url().endsWith("/action") && r.request().method() === "POST");
      await button("Пересобрать клип").click();
      const run = await build;
      assert.equal(run.status(),200);
      assert.equal(run.request().postDataJSON().restyle_clip,clip.id);
      const previous = initial.exports.find(row => row.clip_id === clip.id && row.current);
      const deadline = Date.now()+120000;
      let output = await get();
      while (output.status === "rebuilding" && Date.now() < deadline) {
        await delay(750);
        output = await get();
      }
      const added = output.exports.find(row => row.clip_id === clip.id && row.current);
      assert.equal(output.exports.length,initial.exports.length+1);
      assert(output.exports.some(row => row.file === previous.file));
      assert.equal(added.qa_status,"passed");
      assert.notEqual(added.file,previous.file);
      assert.equal(added.voice_identity,previous.voice_identity);
      assert.notEqual(added.render_identity,previous.render_identity);
      assert.equal(added.appearance.video.background_zoom,1.5);
      console.log("New isolated export:",added.file);
    }
  }
  assert.deepEqual(errors,[]);
  console.log("Geometry, interactive scales, draft switching, dubbed sample, MP4 sizing and version playback verified.");
} finally {
  await browser.close();
}
