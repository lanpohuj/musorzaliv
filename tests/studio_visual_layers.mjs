// Run against a disposable Studio job with prepared Russian voice and timings.
import assert from "node:assert/strict";
import {writeFile} from "node:fs/promises";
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
  const resize = stage.locator(".studio-resize-handle");
  const corner = await resize.boundingBox();
  await page.mouse.move(corner.x+4,corner.y+4);
  await page.mouse.down();
  await page.mouse.move(corner.x+13,corner.y+11,{steps:4});
  await page.mouse.up();
  assert(Number(await page.getByRole("spinbutton",{name:"Масштаб игрового видео (%)"}).inputValue()) > 75);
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
  const atWord = Math.round((word.start+word.end)/2/draft.duration*10000)/100;
  const exactImage = stage.locator(".studio-exact-frame");
  const previousExact = await exactImage.getAttribute("src");
  const exact = page.waitForResponse(r => r.url().endsWith("/frame") && r.request().postDataJSON().position === atWord);
  await seek.fill(String(atWord));
  const exactResponse = await exact;
  assert.equal(exactResponse.status(),200);
  await page.waitForFunction(old => {
    const image = document.querySelector(".studio-exact-frame");
    return !image.hidden && image.src !== old && image.complete;
  },previousExact);
  const captionPixels = await stage.evaluate(node => {
    const live = node.querySelector("canvas");
    const reference = document.createElement("canvas");
    reference.width = live.width;
    reference.height = live.height;
    reference.getContext("2d").drawImage(node.querySelector(".studio-exact-frame"),0,0);
    return [live,reference].map(canvas => {
      const data = canvas.getContext("2d").getImageData(0,450,540,340).data;
      let count = 0, x = 0, y = 0;
      for (let p=0;p<data.length;p+=4) if (data[p+1]>190 && data[p]<75 && data[p+2]<75) {
        count++;
        x += (p/4)%540;
        y += Math.floor(p/4/540)+450;
      }
      return {count,x:x/count,y:y/count};
    });
  });
  for (const view of captionPixels) assert(view.count > 100);
  const [live,render] = captionPixels;
  if (process.env.STUDIO_SCREENSHOTS) {
    const out = process.env.STUDIO_SCREENSHOTS;
    await writeFile(out+"/word-canvas.png",Buffer.from((await pixels()).split(",")[1],"base64"));
    await writeFile(out+"/word-ffmpeg.png",await exactResponse.body());
    await writeFile(out+"/word-payload.json",JSON.stringify(exactResponse.request().postDataJSON(),null,2));
  }
  assert(Math.abs(live.x-render.x) < 24 && Math.abs(live.y-render.y) < 24,JSON.stringify(captionPixels));
  console.log("Active-word centroid Canvas/FFmpeg",JSON.stringify(captionPixels));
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
    const previous = await exactImage.getAttribute("src");
    const frame = page.waitForResponse(r => r.url().endsWith("/frame")
      && r.request().postDataJSON().position === at);
    await stage.getByRole("button",{name:at+"%",exact:true}).click();
    const response = await frame;
    assert.equal(response.status(),200);
    await page.waitForFunction(old => {
      const image = document.querySelector(".studio-exact-frame");
      const video = document.querySelector("#workspace-stage video");
      return !image.hidden && image.src !== old && image.complete && !video.seeking;
    },previous);
    if (process.env.STUDIO_SCREENSHOTS) {
      const directory = process.env.STUDIO_SCREENSHOTS;
      await writeFile(directory+"/canvas-"+at+".png",Buffer.from((await pixels()).split(",")[1],"base64"));
      await writeFile(directory+"/ffmpeg-"+at+".png",await response.body());
    }
  }
  const sample = reply("/sample","POST");
  await button("Посмотреть 10 секунд").click();
  const fragment = await sample;
  assert.equal(fragment.status(),200);
  assert.equal(fragment.headers()["x-studio-audio"],"dub");
  assert.deepEqual((await get()).exports,before.exports);
  if (editable === "1") {
    await button("Исходное видео").click();
    const corrections = page.getByText("Исправить слово и интервал",{exact:true});
    if (!await corrections.evaluate(node => node.parentElement.open)) await corrections.click();
    await page.getByLabel("Метка слова",{exact:true}).selectOption("0");
    const editText = page.getByLabel("Текст слова",{exact:true});
    await editText.fill("Первое");
    const realEnd = draft.captions[0].end;
    await page.getByLabel("Конец слова, с",{exact:true}).fill(String(realEnd-.02));
    await button("Применить правку к черновику").click();
    await button("Отменить правку").click();
    await button("Повторить правку").click();
    const save = reply("/appearance","PUT");
    await button("Сохранить оформление").click();
    assert.equal((await save).status(),200);
    const saved = await get();
    const target = saved.clips.find(row => row.id === clip.id);
    assert.equal(target.appearance.captions.enabled,true);
    assert.equal(target.appearance.captions.active,"#00ff00");
    assert.deepEqual(target.caption_edits.map(row => [row.index,row.text,row.end]),[[0,"Первое",realEnd-.02]]);
    assert.deepEqual(saved.exports,before.exports);
    assert.deepEqual(saved.clips.filter(row => row.id !== clip.id).map(row => row.appearance),
      before.clips.filter(row => row.id !== clip.id).map(row => row.appearance));
    await page.reload();
    await open("Субтитры");
    assert.equal(await page.getByLabel("Активное слово · субтитры",{exact:true}).inputValue(),"#00ff00");
    await page.getByLabel("Активное слово · субтитры",{exact:true}).fill("#ff00ff");
    const bulk = reply("/appearance","PUT");
    await page.getByRole("button",{name:/^Применить ко всем выбранным/}).click();
    await button("Подтвердить").click();
    assert.equal((await bulk).status(),200);
    const batch = await get();
    assert.deepEqual(batch.clips.map(row => [row.start,row.end,row.overlay_title]),before.clips.map(row =>
      [row.start,row.end,row.overlay_title]));
    assert.deepEqual(batch.clips.find(row => row.id === clip.id).caption_edits,target.caption_edits);
    assert(batch.clips.filter(row => row.selected).every(row => row.appearance.captions.active === "#ff00ff"));
    assert.deepEqual(batch.exports,before.exports);
    await open("Сброс и свои пресеты");
    await page.getByRole("textbox",{name:"Свой пресет",exact:true}).fill("QA · Визуальные слои");
    const preset = reply("/appearance/presets","PUT");
    await button("Сохранить пресет").click();
    const stored = (await (await preset).json())["QA · Визуальные слои"];
    assert.equal(stored.captions.active,"#ff00ff");
    assert(!("caption_edits" in stored));
  }
  if (process.env.STUDIO_NO_VOICE_JOB) {
    const alternate = process.env.STUDIO_NO_VOICE_JOB;
    const raw = await (await page.request.get(url+"/api/jobs/"+alternate)).json();
    await page.goto(url+"/?job="+alternate);
    await button("Редактор").click();
    for (const [index,entry] of raw.clips.entries()) {
      await page.locator('[data-editor-clip="'+entry.id+'"]').click();
      await open("Субтитры");
      await captionToggle.check();
      const expected = index === 0 ? "Черновик из сохранённых меток" : "Пример стиля на холсте";
      await page.getByText(new RegExp(expected)).waitFor();
      assert.equal(await stage.locator("audio").getAttribute("src"),null);
    }
  }
  assert.deepEqual(errors,[]);
  console.log("Layer drag, Canvas playback, Russian word timing, saved voice and five real FFmpeg checkpoints verified.");
} finally {
  await browser.close();
}
