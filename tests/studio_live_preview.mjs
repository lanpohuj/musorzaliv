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
  const clip = data.clips.find(c => !c.restyle_ready && c.selected);
  await page.goto(url+"/?job="+job);
  await page.getByRole("button",{name:"Редактор",exact:true}).click();
  await page.locator('[data-editor-clip="'+clip.id+'"]').click();
  const canvas = page.locator(".studio-live-canvas");
  await canvas.waitFor({timeout:4000});
  await page.waitForFunction(() => document.querySelector(".studio-live-canvas")?.dataset.drawn === "true");
  const field = page.getByRole("textbox",{name:"Текст заголовка"});
  const pixels = () => canvas.evaluate(c => c.toDataURL());
  const before = await pixels();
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
  assert.equal((await exact).status(), 200);
  await page.locator(".studio-exact-frame").waitFor();
  console.log("Authoritative frame including local render and decode:", Date.now()-frameStarted, "ms");
  await page.unroute("**/appearance/*/frame");
  await page.getByRole("slider",{name:"Перемотка"}).fill("65");
  const response = page.waitForResponse(r => r.url().endsWith("/sample"));
  await page.getByRole("button",{name:"Посмотреть 10 секунд",exact:true}).click();
  const sample = await response;
  assert.equal(sample.status(),200);
  assert.equal(sample.headers()["x-studio-audio"],"source");
  assert(Number(sample.headers()["x-studio-start"]) > 0);
  await page.waitForFunction(() => {
    const video = document.querySelector("#workspace-stage video");
    return video?.src.startsWith("blob:") && !video.paused && video.currentTime > .2;
  });
  console.log("Unprepared clip plays its actual source audio around the cursor.");
} finally {
  await browser.close();
}
