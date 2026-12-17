"use strict";

// The browser draws a responsive draft on the same 1080×1920 coordinate system
// as Appearance. FFmpeg still owns the authoritative composition and text layout.
const studioCanvasWidth = 1080;
const studioCanvasHeight = 1920;
const studioClamp = (value, min, max) => Math.max(min, Math.min(max, value));

// Same even-pixel geometry as gameplay_geometry in studio_appearance.py.
function studioGameplayGeometry(video, sw, sh, width, height) {
  const even = value => Math.round(value / 2) * 2;
  const limit = even(height * video.height / studioCanvasHeight);
  let scale = width / sw * video.zoom;
  if (video.framing === "contain")
    scale = Math.min(width / sw, limit / sh) * Math.min(1, video.zoom);
  else if (video.crop_target === "area")
    scale = Math.max(width / sw, limit / sh) * Math.max(1, video.zoom);
  const scaledW = Math.max(2, even(sw * scale)), scaledH = Math.max(2, even(sh * scale));
  const cropW = Math.min(width, scaledW), cropH = Math.min(limit, scaledH);
  const cropX = even((scaledW - cropW) * (1 - (video.center_x ?? 540) / studioCanvasWidth));
  const cropY = even((scaledH - cropH) * ((1680 - video.center_y) / 1440));
  const x = even(studioClamp((video.position_x ?? 540) * width / studioCanvasWidth - cropW/2,0,width-cropW));
  const y = even(studioClamp((video.position_y ?? video.center_y) * height / studioCanvasHeight - cropH / 2, 0, height - cropH));
  return [scaledW, scaledH, cropW, cropH, cropX, cropY, x, y];
}

function studioDrawVideo(ctx, source, crop, width, height, x, y, cover) {
  const [sx, sy, sw, sh] = crop;
  const scale = (cover ? Math.max : Math.min)(width / sw, height / sh);
  const w = sw * scale, h = sh * scale;
  ctx.save();
  try {
    ctx.beginPath();
    ctx.rect(x, y, width, height);
    ctx.clip();
    ctx.drawImage(source, sx, sy, sw, sh, x + (width - w)/2, y + (height - h)/2, w, h);
  } finally {
    ctx.restore();
  }
}

const studioBackgroundCanvas = new WeakMap();

function studioBoxBlur(input, output, lineSize, lines, along, across, radius) {
  const count = radius * 2 + 1;
  const reflect = i => i < 0 ? -i-1 : i >= lineSize ? 2*lineSize-i-1 : i;
  for (let line = 0; line < lines; line++) {
    const start = line * across;
    for (let channel = 0; channel < 3; channel++) {
      const base = start + channel;
      let sum = 0;
      for (let i = -radius; i <= radius; i++) sum += input[base + along * reflect(i)];
      for (let i = 0; i < lineSize; i++) {
        output[base + along * i] = sum / count;
        sum += input[base + along * reflect(i+radius+1)] - input[base + along * reflect(i-radius)];
      }
    }
  }
}

function studioDrawBackground(ctx, media, source, video, w, h) {
  let layer = studioBackgroundCanvas.get(ctx);
  if (!layer) {
    const canvas = document.createElement("canvas");
    const width = canvas.width = Math.max(2, Math.floor(ctx.canvas.width/8)*2);
    const height = canvas.height = Math.max(2, Math.floor(ctx.canvas.height/8)*2);
    layer = {canvas,width,height,context:canvas.getContext("2d",{willReadFrequently:true}),
      buffer:new Uint8ClampedArray(width*height*4)};
    studioBackgroundCanvas.set(ctx,layer);
  }
  const {canvas,width,height,context,buffer} = layer;
  const zoom = video.background_zoom ?? 1;
  // Match _fit_stream's horizontal field of view and vertical stretch.
  const aspect = source[2]/source[3];
  const span = Math.max(1, Math.min(video.zoom, aspect*video.height/1080));
  const sw = Math.ceil(width*zoom*span/2)*2;
  const sh = Math.ceil(Math.max(height*zoom,sw/aspect)/2)*2;
  const marginX = (sw-width)/2, marginY = (sh-height)/2;
  const x = studioClamp((video.background_offset_x ?? 0)*width/w,-marginX,marginX);
  const y = studioClamp((video.background_offset_y ?? 0)*height/h,-marginY,marginY);
  context.imageSmoothingQuality = "high";
  context.drawImage(media,x-marginX,y-marginY,sw,sh);
  const image = context.getImageData(0,0,width,height);
  const {data} = image;
  const radius = Math.min(Math.ceil(video.blur*ctx.canvas.width/1080), width-1, height-1);
  if (radius) {
    // FFmpeg's two box passes at the background working resolution.
    for (let pass = 0; pass < 2; pass++) {
      studioBoxBlur(data,buffer,width,height,4,width*4,radius);
      studioBoxBlur(buffer,data,height,width,width*4,4,radius);
    }
  }
  const shift = (video.background ?? 0) * 255 * 255 / 219;
  if (shift) {
    for (let i = 0; i < data.length; i += 4) {
      for (let channel = 0; channel < 3; channel++) data[i+channel] += shift;
    }
  }
  context.putImageData(image,0,0);
  ctx.drawImage(canvas,0,0,w,h);
  return {x:w/2,y:0,width:w,height:h,panX:marginX*w/width,panY:marginY*h/height,
    offsetX:x*w/width,offsetY:y*h/height};
}

function studioWrapTitle(ctx, text, style, width, groupNumbers = true) {
  const formatted = style.uppercase ? text.toUpperCase() : text;
  const words = (groupNumbers ? formatted.replace(/(\d) (?=\d{3}(?:\D|$))/g,"$1\u00a0") : formatted).split(" ");
  const usable = width - 2 * style.border - 12;
  for (let size = style.size; size >= 20; size -= 2) {
    ctx.font = size + 'px "' + style.font + '"';
    const rows = [""];
    for (const word of words) {
      const last = rows.length - 1;
      const row = rows[last] ? rows[last] + " " + word : word;
      if (rows[last] && ctx.measureText(row).width > usable) rows.push(word);
      else rows[last] = row;
    }
    if (rows.length <= style.rows && rows.every(row => ctx.measureText(row).width <= usable)) return {size, rows};
  }
  const row = words.join(" ");
  if (groupNumbers) return {size:18,rows:[row]};
  ctx.font = '18px "' + style.font + '"';
  return {size:Math.max(1,Math.floor(18*usable/Math.max(1,ctx.measureText(row).width))),rows:[row]};
}

function studioWriteText(ctx, text, style, x, y, size, width) {
  ctx.font = size + 'px "' + style.font + '"';
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  ctx.lineJoin = "round";
  ctx.fillStyle = style.color;
  if (style.border) {
    ctx.strokeStyle = style.border_color;
    ctx.lineWidth = 2 * style.border;
    ctx.strokeText(text, x, y, width);
  }
  ctx.fillText(text, x, y, width);
}

// Match pipeline/caption_display.py. Keep these strings separate from timed evidence.
function normalizeCaptionDisplayText(text) {
  const symbols = {"%":"процентов","‰":"промилле","$":"долларов","€":"евро",
    "₽":"рублей","£":"фунтов","+":"плюс","№":"номер"};
  return text.normalize("NFC")
    .replace(/(^|[\s([{])[-−](?=[0-9])/gu,"$1минус ")
    .replace(/\$\s*([0-9]+(?:,[0-9]{3})*(?:[.,][0-9]{1,2})?)(?![0-9]|[.,][0-9])/g,
      (_, amount) => amount.replace(/,(?=[0-9]{3}(?![0-9]))/g, " ") + " долларов")
    .replace(/[0-9]+(?:[.,][0-9]+)+/g, value =>
      (value.match(/[.,]/g) || []).length === 1 ? value.replace(/[.,]/g," запятая ") : value)
    .replace(/[^\p{L}\p{M}\p{N}]/gu, char => symbols[char] ? " " + symbols[char] + " " : " ")
    .trim().replace(/ +/g," ");
}

const studioCaptionCache = new WeakMap();

function studioTimedCaption(words, limit, split, position, exactEnds) {
  if (!words.length) return null;
  let byStyle = studioCaptionCache.get(words);
  if (!byStyle) {
    byStyle = new Map();
    studioCaptionCache.set(words,byStyle);
  }
  const key = limit + "/" + split + "/" + exactEnds;
  if (!byStyle.has(key)) {
    const groups = [];
    let count = 0;
    for (const word of words) {
      const last = groups.at(-1);
      const weight = word.text.trim().split(/\s+/).filter(Boolean).length;
      if (!last || count + weight > limit || word.start-last.at(-1).end > .5 ||
          split != null && last[0].start < split && split <= word.start) {
        groups.push([]);
        count = 0;
      }
      groups.at(-1).push(word);
      count += weight;
    }
    const events = groups.flatMap(group => {
      const visible = group.map((word, anchor) =>
        ({...word, anchor, text:normalizeCaptionDisplayText(word.text)})).filter(word => word.text);
      return visible.map((word,index) => {
        const next = group[word.anchor+1]?.start ?? word.end;
        return {start:word.start,end:exactEnds ? Math.min(next,word.end) : next,group:visible,index};
      });
    });
    byStyle.set(key,events);
  }
  const events = byStyle.get(key);
  let lo = 0, hi = events.length;
  while (lo < hi) {
    const mid = (lo+hi) >>> 1;
    if (events[mid].start <= position) lo = mid+1;
    else hi = mid;
  }
  const event = events[lo-1];
  return event && position < event.end ? event : null;
}

function studioStyledCaption(ctx, style, tokens, active, safe, opacity) {
  const [left,right,top,bottom] = safe;
  const width = right-left;
  const layout = studioWrapTitle(ctx,tokens.join(" "),{...style,uppercase:true,rows:style.lines ?? 2},width,false);
  const {size,rows} = layout;
  ctx.font = size + 'px "' + style.font + '"';
  const measure = text => ctx.measureText(text).width;
  const span = Math.min(width,Math.max(...rows.map(measure))+2*style.border+12);
  const x = Math.round(studioClamp(style.x ?? 490,left+span/2,right-span/2));
  const step = size*1.16;
  const y = studioClamp(style.y-Math.round(rows.length*step/2),top,bottom-Math.round(rows.length*step));
  ctx.save();
  ctx.globalAlpha = opacity;
  let index = 0;
  rows.forEach((row,n) => {
    let cursor = x-measure(row)/2;
    for (const text of row.split(" ")) {
      const measured = measure(text);
      studioWriteText(ctx,text,{...style,color:index++ === active ? style.active : style.color},
        cursor+measured/2,Math.round(y+n*step),size,width);
      cursor += measured+measure(" ");
    }
  });
  ctx.restore();
  return {x,y,width:span,height:rows.length*step};
}

function studioLiveCanvas(canvas, media, config, values, title, position) {
  const frameWidth = media.videoWidth || media.naturalWidth;
  const frameHeight = media.videoHeight || media.naturalHeight;
  if (!frameWidth || !frameHeight || (media.readyState != null && media.readyState < 2)) return;
  const ctx = canvas.getContext("2d");
  const w = studioCanvasWidth, h = studioCanvasHeight;
  ctx.setTransform(canvas.width / w, 0, 0, canvas.height / h, 0, 0);
  const source = [0, 0, frameWidth, frameHeight];
  const video = values.video;
  const explicit = Boolean(video.framing && video.framing !== "layout");
  const style = values.title;
  const mode = values.overlay_mode || config?.project_overlay_mode || config?.overlay_mode || "subtitles_and_title";
  const preserving = video.fit === "preserve" || (mode === "title_only" && !["camera","cover"].includes(video.fit));
  const safe = config?.safe_areas[video.safe_area] || [48,1010,200,1510];
  const width = Math.min(safe[1]-safe[0], style.width);
  const text = mode === "subtitles_only" ? "" : normalizeCaptionDisplayText(title);
  const layout = studioWrapTitle(ctx, text, style, width);
  const cameraSpan = !explicit && !preserving && !["cover","classic","clean"].includes(video.fit)
    && config?.cameras.find(([lo, hi]) => position >= lo && position < hi);
  ctx.fillStyle = "#090a0e";
  ctx.fillRect(0, 0, w, h);
  let seam = null;
  let gameBounds = null;
  let backgroundBounds = null;
  let webcamBounds = null;
  if (cameraSpan) {
    const box = cameraSpan[2];
    const camera = [box[0]*source[2], box[1]*source[3], box[2]*source[2], box[3]*source[3]];
    const band = text && style.placement === "seam" && style.timing !== "hidden"
      ? Math.round(layout.rows.length * layout.size * style.line_spacing + 24) : 24;
    const webcam = Math.round((h - band) * video.webcam / 100);
    const gameplay = h - webcam - band;
    const top = video.webcam_position === "top";
    const cx = camera[0], cy = camera[1], cw = camera[2], ch = camera[3], sw = source[2], sh = source[3];
    const side = Math.min(cx+cw, sw-cx);
    const candidates = [[side,0,sw-2*side,sh], [0,0,cx,sh], [cx+cw,0,sw-cx-cw,sh],
      [0,0,sw,cy], [0,cy+ch,sw,sh-cy-ch]];
    const coverage = region => Math.min(region[2], region[3] * w / gameplay);
    const game = candidates.reduce((best, row) => coverage(row) > coverage(best) ? row : best);
    if (game[2] > 0 && game[3] > 0) {
      studioDrawVideo(ctx, media, game, w, gameplay, 0, top ? webcam+band : 0, true);
      studioDrawVideo(ctx, media, camera, w, webcam, 0, top ? 0 : gameplay+band, true);
      webcamBounds = {x:w/2,y:top ? 0 : gameplay+band,width:w,height:webcam};
      seam = (top ? webcam : gameplay) + band/2;
    }
  }
  if (seam === null) {
    if (!explicit && video.fit === "cover" && !preserving) {
      const zoom = Math.max(1,video.zoom);
      const scale = Math.max(w/source[2],h/source[3])*zoom;
      const width = source[2]*scale, height = source[3]*scale;
      const cropY = studioClamp((height-h)/2+h/2-video.center_y,0,height-h);
      ctx.drawImage(media,(w-width)/2,-cropY,width,height);
      gameBounds = {x:w/2,y:video.center_y-h/2,width:w,height:h};
    } else {
      const solid = ["clean","preserve","cover"].includes(video.fit);
      if (!solid && !(explicit && video.framing === "crop" && video.crop_target === "area" && video.height === h))
        backgroundBounds = studioDrawBackground(ctx, media, source, video, w, h);
      if (explicit) {
        const [sw,sh,cw,ch,cx,cy,x,y] = studioGameplayGeometry(video,source[2],source[3],w,h);
        ctx.drawImage(media,cx*source[2]/sw,cy*source[3]/sh,cw*source[2]/sw,ch*source[3]/sh,x,y,cw,ch);
        gameBounds = {x:x+cw/2,y,width:cw,height:ch,panX:sw-cw,panY:sh-ch};
      } else {
        const zoom = preserving || solid ? Math.min(video.zoom,1) : video.zoom;
        const scale = Math.min(w * zoom / source[2], video.height / source[3]);
        const width = source[2]*scale, height = source[3]*scale;
        const y = studioClamp(video.center_y-height/2,0,h-height);
        ctx.drawImage(media, (w-width)/2, y, width, height);
        gameBounds = {x:w/2,y,width,height};
      }
    }
  }
  const step = layout.size * style.line_spacing;
  const measured = Math.min(width, Math.max(...layout.rows.map(row => {
    ctx.font = layout.size + 'px "' + style.font + '"';
    return ctx.measureText(row).width + 2*style.border + 20;
  })));
  const alignWidth = style.placement === "manual" && style.free_x ? measured : width;
  const x = studioClamp(style.x,safe[0]+alignWidth/2,safe[1]-alignWidth/2);
  const rawY = style.placement === "seam" && seam !== null ? seam - layout.rows.length * step / 2 : style.y;
  const y = studioClamp(rawY, safe[2], safe[3] - layout.rows.length*step);
  const titleTime = config?.outputTime ?? position;
  const visible = text && style.timing !== "hidden" && (style.timing === "full"
    || (titleTime < style.end && (style.timing !== "range" || titleTime >= style.start)));
  let captionBounds = null;
  if (mode !== "title_only" && (video.fit !== "preserve" || values.captions.enabled)) {
    const words = config?.captions || [];
    const captions = values.captions;
    const inAd = Boolean(config?.showingAd);
    const event = inAd ? null : studioTimedCaption(words,captions.words,config?.ad_at,position,captions.enabled);
    const cue = inAd || words.length ? null : config?.cues?.find(row => position >= row.start && position < row.end);
    const line = event?.group || [];
    const cueText = cue ? normalizeCaptionDisplayText(cue.text) : "";
    const captionY = studioClamp(captions.y, safe[2], safe[3]);
    if (captions.enabled) {
      const example = config && !words.length && !config.cues?.length && !inAd;
      const tokens = event ? line.map(row => row.text.trim().replace(/\s+/g,"\u00a0"))
        : cueText ? cueText.split(" ") : example ? ["ПРИМЕР","СТИЛЯ"] : [];
      const active = event?.index ?? (example ? 0 : -1);
      const interval = event || cue;
      const opacity = captions.animated && interval ? studioClamp(Math.min(position-interval.start,interval.end-position)/.045,0,1) : 1;
      captionBounds = tokens.length ? studioStyledCaption(ctx,captions,tokens,active,safe,opacity)
        : {x:studioClamp(captions.x ?? 490,safe[0]+90,safe[1]-90),y:captionY-32,width:180,height:64};
    } else if (line.length) {
      ctx.font = captions.size + 'px "' + captions.font + '"';
      const widths = line.map(row => ctx.measureText(row.text.toUpperCase()+" ").width);
      const maxWidth = safe[1]-safe[0];
      const scale = Math.min(1,maxWidth/widths.reduce((sum,n) => sum+n,0));
      let x = 490 - widths.reduce((sum,n) => sum+n,0)*scale/2;
      line.forEach((row,index) => {
        const width = widths[index]*scale;
        const color = index === event.index ? captions.active : captions.color;
        studioWriteText(ctx,row.text.toUpperCase(),{...captions,color},x+width/2,captionY,captions.size*scale,width);
        x += width;
      });
    } else if (cueText) {
      studioWriteText(ctx, cueText.toUpperCase(), captions, 490, captionY, captions.size, safe[1]-safe[0]);
    }
  }
  if (visible) {
    // The legacy ASS title size stays intact. Convert to the corresponding Canvas em.
    const actualSize = layout.size/(config?.font_ratios?.[style.font] ?? 1);
    const start = style.timing === "range" ? style.start : 0;
    const end = style.timing === "full" ? config?.duration ?? Infinity : style.end;
    ctx.save();
    if (style.animated && end-start >= .35)
      ctx.globalAlpha = studioClamp(Math.min(titleTime-start,end-titleTime)/.12,0,1);
    layout.rows.forEach((row,index) => studioWriteText(ctx,row,style,x,y+index*step,actualSize,width));
    ctx.restore();
  }
  canvas.dataset.drawn = "true";
  return {title:visible ? {x,y,width:measured,height:layout.rows.length*step} : null,
    game:gameBounds, background:backgroundBounds, webcam:webcamBounds, captions:captionBounds, safe};
}
