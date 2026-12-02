// Run against a disposable Studio job with prepared Russian voice and timings.
import assert from "node:assert/strict";
import {pathToFileURL} from "node:url";

const {STUDIO_UI_URL:url, STUDIO_UI_JOB:job, STUDIO_PLAYWRIGHT_MODULE:provider,
  STUDIO_CHROME_PATH:chrome, STUDIO_EDIT_COPY:editable} = process.env;
assert(url && job);
const {chromium} = await import(provider ? pathToFileURL(provider).href : "playwright");
const browser = await chromium.launch({executablePath:chrome});

try {
  const page = await browser.newPage({viewport:{width:1440,height:950}});
  page.setDefaultTimeout(14000);
  const errors = [];
  page.on("pageerror",error => errors.push(error.message));
  const base = url+"/api/jobs/"+job;
  const get = async () => (await page.request.get(base)).json();
  const before = await get();
  const clip = before.clips.find(row => row.selected && row.restyle_ready);
  const draft = await (await page.request.get(base+"/appearance/"+clip.id+"/draft")).json();
  assert(draft.voice && draft.captions.length > 10);
  const stage = page.locator("#workspace-stage");
  const button = name => page.getByRole("button",{name,exact:true});
  const panel = name => page.locator("#workspace-style summary").getByText(name,{exact:true});
  const open = async name => {
    const summary = panel(name);
    if (!await summary.evaluate(node => node.parentElement.open)) await summary.click();
  };
  const reply = (suffix, method) => page.waitForResponse(r =>
    new URL(r.url()).pathname.endsWith(suffix) && r.request().method() === method);
  const canvas = stage.locator("canvas");
  const pixels = () => canvas.evaluate(c => c.toDataURL());
  const drag = async (dx,dy) => {
    const handle = stage.locator(".studio-drag-handle");
    await handle.scrollIntoViewIfNeeded();
    const box = await handle.boundingBox();
    assert(box);
    await page.mouse.move(box.x+box.width/2,box.y+box.height/2);
    await page.mouse.down();
    await page.mouse.move(box.x+box.width/2+dx,box.y+box.height/2+dy,{steps:5});
    await page.mouse.up();
  };
  await page.goto(url+"/?job="+job);
  await button("Редактор").click();
  await page.locator('[data-editor-clip="'+clip.id+'"]').click();
  await page.waitForFunction(() => document.querySelector(".studio-live-canvas")?.dataset.drawn === "true");
  await button("Классическое игровое").click();
  await open("Видео");
  await button("Вписать").click();
  await page.getByRole("spinbutton",{name:"Масштаб игрового видео (%)"}).fill("75");
  await button("Режим перемещения видео").click();
  await drag(23,-26);
  const videoX = page.getByRole("spinbutton",{name:"Положение видео X"});
  const videoY = page.getByRole("spinbutton",{name:"Положение видео Y"});
  assert(Number(await videoX.inputValue()) > 540);
  assert(Number(await videoY.inputValue()) < 960);
  const videoPosition = await Promise.all([videoX.inputValue(),videoY.inputValue()]);
  await stage.getByRole("button",{name:"Фон",exact:true}).click();
  const scale = page.getByRole("spinbutton",{name:"Масштаб фона (%)"});
  await scale.fill("160");
  await drag(-24,29);
  const bgX = page.getByRole("spinbutton",{name:"Сдвиг фона X"});
  const bgY = page.getByRole("spinbutton",{name:"Сдвиг фона Y"});
  assert(Number(await bgX.inputValue()) < 0);
  assert(Number(await bgY.inputValue()) > 0);
  assert.deepEqual(await Promise.all([videoX.inputValue(),videoY.inputValue()]),videoPosition);
  let image = await pixels();
  await page.getByRole("slider",{name:"Яркость фона"}).fill("-.20");
  await page.getByRole("slider",{name:"Размытие фона"}).fill("12");
  assert.notEqual(await pixels(),image);
  await scale.fill("130");
  assert.equal(await scale.inputValue(),"130");
  await open("Макеты");
  await button("Сохранение исходного кадра").click();
  await open("Субтитры");
  const mode = page.getByLabel("Слои на видео");
  const captionToggle = page.getByRole("checkbox",{name:"Показывать субтитры"});
  assert(!await captionToggle.isChecked());
  await captionToggle.check();
  assert.equal(await mode.inputValue(),"subtitles_and_title");
  await mode.selectOption("subtitles_only");
  await page.getByLabel("Стиль субтитров",{exact:true}).selectOption("TikTok Bold");
  assert.equal(await mode.inputValue(),"subtitles_only");
  await page.getByLabel("Активное слово · субтитры",{exact:true}).fill("#00ff00");
  await page.getByRole("spinbutton",{name:"Размер · субтитры",exact:true}).fill("83");
  await stage.getByRole("button",{name:"Субтитры",exact:true}).click();
  const captionX = page.getByRole("spinbutton",{name:"Положение X · субтитры",exact:true});
  const captionY = page.getByRole("spinbutton",{name:"Положение Y · субтитры",exact:true});
  const captionPosition = await Promise.all([captionX.inputValue(),captionY.inputValue()]);
  await drag(18,-22);
  assert.notDeepEqual(await Promise.all([captionX.inputValue(),captionY.inputValue()]),captionPosition);
  const seek = stage.getByRole("slider",{name:"Перемотка"});
  const word = draft.captions.find(row => row.start < 2 && row.end-row.start > .20);
  await seek.fill(String((word.start+word.end)/2/draft.duration*100));
  await page.waitForFunction(() => {
    const canvas = document.querySelector(".studio-live-canvas");
    const data = canvas.getContext("2d").getImageData(0,450,540,340).data;
    let green = 0;
    for (let i=0;i<data.length;i+=4) if (data[i+1]>210 && data[i]<60 && data[i+2]<60) green++;
    return green > 100;
  });
  await button("Воспроизвести").click();
  await page.waitForFunction(() => {
    const player = document.querySelector("#workspace-stage video");
    const dub = document.querySelector("#workspace-stage audio");
    return !player.paused && !dub.paused && dub.currentTime > .25;
  });
  const synced = await stage.evaluate((node,start) => {
    const video = node.querySelector("video"), dub = node.querySelector("audio");
    return Math.abs(video.currentTime-start-dub.currentTime);
  },clip.start);
  assert(synced < .35);
  await button("Пауза").click();
  await mode.selectOption("title_only");
  assert(!await captionToggle.isChecked());
  await mode.selectOption("subtitles_and_title");
  assert(await captionToggle.isChecked());
  for (const at of [0,25,50,75,100]) {
    const frame = page.waitForResponse(r => r.url().endsWith("/frame")
      && r.request().postDataJSON().position === at);
    await stage.getByRole("button",{name:at+"%",exact:true}).click();
    assert.equal((await frame).status(),200);
  }
  const sample = reply("/sample","POST");
  await button("Посмотреть 10 секунд").click();
  const fragment = await sample;
  assert.equal(fragment.status(),200);
  assert.equal(fragment.headers()["x-studio-audio"],"dub");
  assert.deepEqual((await get()).exports,before.exports);
  if (editable === "1") {
    const save = reply("/appearance","PUT");
    await button("Сохранить оформление").click();
    assert.equal((await save).status(),200);
    const saved = await get();
    const target = saved.clips.find(row => row.id === clip.id);
    assert.equal(target.appearance.captions.enabled,true);
    assert.equal(target.appearance.captions.active,"#00ff00");
    assert.deepEqual(saved.exports,before.exports);
  }
  assert.deepEqual(errors,[]);
  console.log("Layer drag, Canvas playback, Russian word timing, saved voice and five real FFmpeg checkpoints verified.");
} finally {
  await browser.close();
}
