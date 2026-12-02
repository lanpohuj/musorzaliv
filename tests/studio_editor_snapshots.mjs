// Read-only visual acceptance. May be run directly on the actual project.
import assert from "node:assert/strict";
import {mkdir,writeFile} from "node:fs/promises";
import {pathToFileURL} from "node:url";
const {STUDIO_UI_URL:url,STUDIO_UI_JOB:job,STUDIO_PLAYWRIGHT_MODULE:playwright,STUDIO_CHROME_PATH:chrome,
  STUDIO_SCREENSHOTS:output} = process.env;
assert(url && job && output);
await mkdir(output,{recursive:true});
const {chromium} = await import(playwright ? pathToFileURL(playwright).href : "playwright");
const browser = await chromium.launch({executablePath:chrome});
try {
  const page = await browser.newPage({viewport:{width:1440,height:900}});
  page.setDefaultTimeout(20000);
  const errors = [];
  page.on("pageerror",error => errors.push(error.message));
  const read = async () => (await page.request.get(url+"/api/jobs/"+job)).json();
  const project = await read();
  const button = name => page.getByRole("button",{name,exact:true});
  const primary = project.exports.find(row => row.current);
  const film = project.clips.find(c => c.id === primary.clip_id);
  const unprepared = project.clips.find(c => c.selected && c.can_prepare);
  assert.equal(project.clips.length,9);
  assert.equal(project.clips.filter(c=>c.selected).length,9);
  await page.goto(url+"/?job="+job);
  await page.locator(".workspace-card").first().waitFor();
  await page.waitForFunction(() => [...document.querySelectorAll(".workspace-cover img")].slice(0,3).every(i=>i.complete&&i.naturalWidth));
  await page.screenshot({path:output+"/clips.png"});
  await button("Редактор").click();
  await page.locator('[data-editor-clip="'+film.id+'"]').click();
  await page.waitForFunction(() => document.querySelector(".studio-layout-tile canvas")?.dataset.drawn === "true");
  await button("50%").click();
  const frame = page.locator(".studio-exact-frame");
  await frame.waitFor();
  for (const size of [{width:1440,height:900},{width:1280,height:820},{width:1024,height:720}]) {
    await page.setViewportSize(size);
    const columns = await Promise.all(["#workspace-clip-nav","#workspace-stage","#workspace-style"].map(query=>page.locator(query).boundingBox()));
    const player = await page.locator(".workspace-player").boundingBox();
    assert(columns[0].x<columns[1].x && columns[1].x<columns[2].x);
    assert(player.height>300 && Math.abs(player.height/player.width-16/9)<.03);
    assert(await page.evaluate(()=>document.documentElement.scrollWidth===innerWidth));
    await page.screenshot({path:output+"/editor-"+size.width+".png"});
  }
  await page.setViewportSize({width:1440,height:900});
  const cue = page.waitForResponse(r=>r.url().endsWith("/sample"));
  await button("Посмотреть 10 секунд").click();
  const dub = await cue;
  assert.equal(dub.status(),200);
  assert.equal(dub.headers()["x-studio-audio"],"dub");
  await dub.body();
  for (const clip of project.clips) {
    const selector = page.locator('[data-editor-clip="'+clip.id+'"]');
    await selector.click();
    assert.equal(await selector.getAttribute("aria-current"),"true");
    const title = page.getByRole("textbox",{name:"Текст заголовка"});
    const canvas = page.locator(".studio-live-canvas");
    await title.waitFor();
    await page.waitForFunction(() => document.querySelector(".studio-live-canvas")?.dataset.drawn === "true");
    const before = await canvas.evaluate(node=>node.toDataURL());
    await title.fill("ПРОВЕРКА ВИЗУАЛЬНОГО ЧЕРНОВИКА");
    assert.notEqual(await canvas.evaluate(node=>node.toDataURL()),before);
    await button("Отменить изменения").click();
  }
  await page.locator('[data-editor-clip="'+unprepared.id+'"]').click();
  await page.waitForFunction(() => document.querySelector(".studio-live-canvas")?.dataset.drawn === "true");
  const preparedSample = page.waitForResponse(r=>r.url().endsWith("/sample"));
  await button("Посмотреть 10 секунд").click();
  const sample = await preparedSample;
  assert.equal(sample.headers()["x-studio-audio"],"source");
  assert.equal(sample.status(),200);
  await writeFile(output+"/source-preview.mp4",await sample.body());
  await page.waitForFunction(() => document.querySelector("#workspace-stage video")?.currentTime>.2);
  await button("Готовые").click();
  assert.equal(await page.locator(".studio-export-group").count(),1);
  await button("Сравнить версии").click();
  await page.waitForFunction(() => [...document.querySelectorAll("#studio-compare video")].every(v=>v.readyState>=1));
  await page.screenshot({path:output+"/compare.png"});
  await page.keyboard.press("Escape");
  await page.screenshot({path:output+"/ready.png"});
  const after = await read();
  assert.deepEqual(after.exports,project.exports);
  assert.deepEqual(after.clips.map(c=>[c.id,c.start,c.end,c.selected]),project.clips.map(c=>[c.id,c.start,c.end,c.selected]));
  assert.deepEqual(errors,[]);
  console.log("Three real viewport snapshots, nine editable clips, cached dub and source audio, grouped export history.");
} finally {
  await browser.close();
}
