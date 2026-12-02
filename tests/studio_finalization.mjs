// Read-only acceptance against the saved BWUjs-FxGIU project.
import assert from "node:assert/strict";
import {mkdir} from "node:fs/promises";
import {pathToFileURL} from "node:url";

const {STUDIO_UI_URL:url, STUDIO_UI_JOB:job, STUDIO_PLAYWRIGHT_MODULE:playwright,
  STUDIO_CHROME_PATH:chrome, STUDIO_SCREENSHOTS:output} = process.env;
assert(url && job);
const {chromium} = await import(playwright ? pathToFileURL(playwright).href : "playwright");
const browser = await chromium.launch({executablePath:chrome});
try {
  const page = await browser.newPage({viewport:{width:1440,height:900}});
  const get = async () => (await page.request.get(url+"/api/jobs/"+job)).json();
  const button = name => page.getByRole("button",{name,exact:true});
  const initial = await get();
  const selected = initial.clips.filter(clip => clip.selected);
  const ready = selected.filter(clip => clip.export_ready);
  assert.equal(selected.length,9);
  assert.equal(initial.story_map.parts.filter(row => row.decision === "approved").length,4);
  if (process.env.STUDIO_EXPECT_TITLE_COLOR)
    assert(selected.every(clip => clip.appearance?.title.color === process.env.STUDIO_EXPECT_TITLE_COLOR));
  await page.goto(url+"/?job="+job);
  await page.locator(".workspace-card").first().waitFor();
  assert.equal(await page.locator(".workspace-card").count(),9);
  assert.match(await page.locator("#workspace-counts").innerText(),new RegExp("Выбрано: 9 · Готово: "+ready.length));
  if (ready.length < selected.length)
    assert(await button("Подготовить и собрать 9 клипов").isVisible());
  if (output) {
    await mkdir(output,{recursive:true});
    await page.screenshot({path:output+"/clips.png"});
  }
  await button("Готовые").click();
  assert.equal(await page.locator(".studio-export-group").count(),ready.length);
  for (const group of await page.locator(".studio-export-group").all()) {
    const latest = group.getByText("Предпросмотр",{exact:true}).first();
    await latest.click();
    const video = group.locator("video").first();
    await video.evaluate(async player => {
      if (player.readyState >= 1) return;
      await new Promise((resolve,reject) => {
        player.addEventListener("loadedmetadata",resolve,{once:true});
        player.addEventListener("error",() => reject(player.error),{once:true});
      });
    });
    assert(await video.evaluate(player => player.videoWidth === 1080 && player.videoHeight === 1920));
    await video.evaluate(async player => {
      player.muted = true;
      await player.play();
    });
    await video.evaluate(player => new Promise((resolve,reject) => {
      let timeout;
      function onTime() {
        if (player.currentTime < .15) return;
        player.removeEventListener("timeupdate",onTime);
        clearTimeout(timeout);
        resolve();
      }
      timeout = setTimeout(() => reject(new Error("MP4 playback did not advance")),5000);
      player.addEventListener("timeupdate",onTime);
      onTime();
    }));
    await latest.click();
  }
  if (output) await page.screenshot({path:output+"/ready.png"});
  await page.reload();
  await page.locator(".studio-export-group").first().waitFor();
  assert.equal(await page.locator(".studio-export-group").count(),ready.length);
  assert.deepEqual((await get()).exports,initial.exports);
  console.log(`Verified all ${ready.length} current exports in Chromium and after reload; 9 selected clips.`);
} finally {
  await browser.close();
}
