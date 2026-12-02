"use strict";

// The browser draws a responsive draft on the same 1080×1920 coordinate system
// as Appearance. FFmpeg still owns the authoritative composition and text layout.
const studioCanvasWidth = 1080;
const studioCanvasHeight = 1920;
const studioClamp = (value, min, max) => Math.max(min, Math.min(max, value));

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

function studioWrapTitle(ctx, text, style, width) {
  const words = (style.uppercase ? text.toUpperCase() : text)
    .replace(/(\d) (?=\d{3}(?:\D|$))/g, "$1\u00a0").split(" ");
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
  return {size:18, rows:[words.join(" ")]};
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

function studioLiveCanvas(canvas, media, config, values, title, position) {
  if (media.readyState < 2 || !media.videoWidth) return;
  const ctx = canvas.getContext("2d");
  const w = studioCanvasWidth, h = studioCanvasHeight;
  ctx.setTransform(canvas.width / w, 0, 0, canvas.height / h, 0, 0);
  const source = [0, 0, media.videoWidth, media.videoHeight];
  const video = values.video;
  const style = values.title;
  const mode = values.overlay_mode || config?.project_overlay_mode || config?.overlay_mode || "subtitles_and_title";
  const preserving = video.fit === "preserve" || (mode === "title_only" && !["camera","cover"].includes(video.fit));
  const safe = config?.safe_areas[video.safe_area] || [48,1010,200,1510];
  const width = Math.min(safe[1]-safe[0], style.width);
  const text = mode === "subtitles_only" ? "" : title.trim().replace(/\s+/g, " ");
  const layout = studioWrapTitle(ctx, text, style, width);
  const cameraSpan = !preserving && !["cover","classic","clean"].includes(video.fit)
    && config?.cameras.find(([lo, hi]) => position >= lo && position < hi);
  ctx.fillStyle = "#090a0e";
  ctx.fillRect(0, 0, w, h);
  let seam = null;
  let gameBounds = null;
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
      seam = (top ? webcam : gameplay) + band/2;
    }
  }
  if (seam === null) {
    if (video.fit === "cover" && !preserving) {
      const zoom = Math.max(1,video.zoom);
      const scale = Math.max(w/source[2],h/source[3])*zoom;
      const width = source[2]*scale, height = source[3]*scale;
      const cropY = studioClamp((height-h)/2+h/2-video.center_y,0,height-h);
      ctx.drawImage(media,(w-width)/2,-cropY,width,height);
      gameBounds = {x:w/2,y:video.center_y-h/2,width:w,height:h};
    } else {
      const solid = ["clean","preserve"].includes(video.fit);
      if (!solid) {
        ctx.filter = "blur(" + video.blur + "px) saturate(.8)";
        studioDrawVideo(ctx, media, source, w, h, 0, 0, true);
        ctx.filter = "none";
        ctx.fillStyle = (video.background < 0 ? "rgba(0,0,0," : "rgba(255,255,255,") + Math.abs(video.background) + ")";
        ctx.fillRect(0, 0, w, h);
      }
      const zoom = preserving || solid ? Math.min(video.zoom,1) : video.zoom;
      const scale = Math.min(w * zoom / source[2], video.height / source[3]);
      const width = source[2]*scale, height = source[3]*scale;
      const y = studioClamp(video.center_y-height/2,0,h-height);
      ctx.drawImage(media, (w-width)/2, y, width, height);
      gameBounds = {x:w/2,y,width,height};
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
  const visible = text && style.timing !== "hidden" && (style.timing === "full"
    || (position < style.end && (style.timing !== "range" || position >= style.start)));
  if (visible) layout.rows.forEach((row,index) => studioWriteText(ctx, row, style, x, y+index*step, layout.size, width));
  if (mode !== "title_only" && video.fit !== "preserve") {
    const words = config?.captions || [];
    const active = words.findIndex(word => position >= word.start && position < word.end);
    const captions = values.captions;
    const cue = config?.cues?.find(row => position >= row.start && position < row.end);
    const start = Math.floor(active / captions.words) * captions.words;
    const line = active >= 0 ? words.slice(start, start + captions.words) : [];
    const captionY = studioClamp(captions.y, safe[2], safe[3]);
    if (line.length) {
      ctx.font = captions.size + 'px "' + captions.font + '"';
      const widths = line.map(row => ctx.measureText(row.text.toUpperCase()+" ").width);
      const maxWidth = safe[1]-safe[0];
      const scale = Math.min(1,maxWidth/widths.reduce((sum,n) => sum+n,0));
      let x = 490 - widths.reduce((sum,n) => sum+n,0)*scale/2;
      line.forEach((row,index) => {
        const width = widths[index]*scale;
        const color = start+index === active ? captions.active : captions.color;
        studioWriteText(ctx,row.text.toUpperCase(),{...captions,color},x+width/2,captionY,captions.size*scale,width);
        x += width;
      });
    } else if (cue) {
      studioWriteText(ctx, cue.text.toUpperCase(), captions, 490, captionY, captions.size, safe[1]-safe[0]);
    }
  }
  canvas.dataset.drawn = "true";
  return {title:visible ? {x,y,width:measured,height:layout.rows.length*step} : null, game:gameBounds, safe};
}
