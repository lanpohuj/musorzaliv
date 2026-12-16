"""Join verified, independently editable guide segments on the final 30 fps clock."""
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from . import twitch_media as media
from .speech_integrity import source_hash, write_json
from .twitch_editor import read_json, stable_id

GUIDE = re.compile(r"\b(tips?|tricks?|how to|fastest way|things I learned|guide|совет\w*|при[её]м\w*|лайфхак\w*|гайд)\b", re.I)


def eligible(state, chapters=()):
    if (not state.get("youtube_url") or state.get("automatic_mode") != "highlights"
            or state.get("manual_mode") or state.get("ad") or not state.get("dubbing")):
        return False
    return bool(GUIDE.search(state.get("label", "")) or
                sum(bool(GUIDE.search(row["text"])) for row in chapters) >= 2)


def title(row):
    value = row.get("title") or ""
    return value.get("text", "") if isinstance(value, dict) else value


def groups(parts):
    """Partition in source order. Maximise short tips covered before optimising length."""
    rows = sorted(parts, key=lambda r: r["source_start"])
    adjacent = _partition(rows)
    # Long standalone stories should not strand short tips in different chapters.
    shorts = [r for r in rows if r["duration"] < 35]
    compact = _partition(shorts)
    used = {r["clip_id"] for group in compact for r in group}
    compact.extend(_partition([r for r in rows if r["clip_id"] not in used]))

    def coverage(plan):
        durations = [r["duration"] for group in plan for r in group]
        return sum(d < 35 for d in durations), -sum(d >= 35 for d in durations)

    return max((adjacent, compact), key=coverage)


def _partition(rows):
    n = len(rows)
    scores = [(0, 0, 0, 0)] * (n+1)
    stops = list(range(1, n+1))
    for i in reversed(range(n)):
        scores[i] = scores[i+1]
        length = short = shared = 0
        words = set()
        for j in range(i, n):
            row = rows[j]
            if j > i and rows[j-1]["source_end"] > row["source_start"]:
                break
            tokens = set(re.findall(r"\w{5,}", title(row).casefold()))
            shared += len(tokens & words)
            words |= tokens
            length += row["duration"]
            short += row["duration"] < 35
            if length > 90:
                break
            if i == j or not short or length < 35:
                continue
            gain = (short, short-(j-i+1), int(length >= 40)*short, shared*5-abs(length-57))
            score = tuple(a+b for a,b in zip(scores[j+1], gain))
            if score > scores[i]:
                scores[i], stops[i] = score, j+1
    result = []
    i = 0
    while i < n:
        if stops[i] > i+1:
            result.append(rows[i:stops[i]])
        i = stops[i]
    return result


def frame_count(path, size):
    raw = media.run_media([media.executable("ffprobe"), "-v", "error", "-select_streams", "v:0",
                           "-show_entries", "stream=codec_name,width,height,avg_frame_rate,nb_frames",
                           "-of", "json", str(path)])
    stream = json.loads(raw)["streams"][0]
    if (stream["codec_name"] != "h264" or stream["avg_frame_rate"] != "30/1"
            or (stream["width"], stream["height"]) != size or not stream.get("nb_frames")):
        raise media.EditError("Формат видео не подходит для склейки без перекодирования.")
    return int(stream["nb_frames"])


def render(sources, target, size=(1080, 1920)):
    """Copy H.264. Decode each AAC independently to remove encoder priming at cuts."""
    import numpy as np
    with TemporaryDirectory(dir=target.parent) as directory:
        work = Path(directory)
        frames = 0
        lines, metrics = [], []
        pcm = work/"mix.s16"
        with pcm.open("wb") as output:
            for i, path in enumerate(sources):
                count = frame_count(path, size)
                video = work/f"{i}.mp4"
                sound = work/f"{i}.s16"
                media.ffmpeg("-i", str(path), "-map", "0:v:0", "-c:v", "copy", "-video_track_timescale",
                             "90000", str(video), "-map", "0:a:0", "-af",
                             f"aresample=48000,apad,atrim=end_sample={count*1600}",
                             "-ac", "2", "-f", "s16le", str(sound))
                lines.append(f"file '{video.name}'\nduration {count/30:.9f}\n")
                metrics.append(dict(first_frame=frames, frames=count, output_s=frames/30))
                output.write(sound.read_bytes())
                frames += count
        listing = work/"join.txt"
        listing.write_text("".join(lines))
        media.ffmpeg("-f", "concat", "-i", str(listing), "-f", "s16le", "-ac", "2", "-ar", "48000",
                     "-i", str(pcm), "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy",
                     "-c:a", "aac", "-b:a", "256k", "-movflags", "+faststart", str(target))
        media.verify_export(target, size, frames/30)
        if frame_count(target, size) != frames:
            raise media.EditError("После склейки изменилось количество кадров.")
        check = work/"decoded.s16"
        media.ffmpeg("-i", str(target), "-map", "0:a:0", "-f", "s16le", str(check))
        original, decoded = [np.fromfile(p, dtype="<i2").astype(float) for p in (pcm, check)]
        for segment in metrics:
            lo = segment["first_frame"]*3200
            hi = lo+segment["frames"]*3200
            a, b = original[lo:hi], decoded[lo:hi]
            if len(a) != len(b) or not a.any() or not b.any():
                raise media.EditError("Потеря звука на стыке советов.")
            segment["mix_correlation"] = float(np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)))
            if segment["mix_correlation"] < .93:
                raise media.EditError("После склейки звук расходится с исходным миксом.")
        return metrics


def build(output, members, source):
    hashes = [source_hash(output/r["file"]) for r in members]
    key = stable_id(["guide-v1", source, hashes])
    target = output/f"tips-{key}.mp4"
    report = target.with_suffix(".sync.json")
    proof = read_json(report) or {}
    if target.exists():
        if proof.get("key") != key or proof.get("mp4_sha256") != source_hash(target):
            raise media.EditError("Сохранённая подборка изменилась. Файл оставлен без изменений.")
    else:
        with TemporaryDirectory(dir=output) as directory:
            partial = Path(directory)/target.name
            metrics = render([output/r["file"] for r in members], partial)
            segments = [dict(m, file=r["file"], clip_id=r["clip_id"], sha256=h,
                             source_video_s=[r["source_start"], r["source_end"]], sync_report=r["sync_report"])
                        for m,r,h in zip(metrics, members, hashes, strict=True)]
            duration = sum(m["frames"] for m in metrics)/30
            if duration < 35:
                raise media.EditError("Подборка короче 35 секунд.")
            proof = dict(key=key, mp4_sha256=source_hash(partial), source_sha256=source,
                         segments=segments, duration=duration, fps=30)
            write_json(report, proof)
            partial.replace(target)
    return dict(file=target.name, render_identity=key, duration=proof["duration"],
                parts=[r["file"] for r in members], thumbnail_id=members[0]["clip_id"],
                title=" · ".join(title(r) or "Совет" for r in members), qa_status="passed")


def alternate_cuts(rows):
    """Offer shorter versions separately when the longer export contains the same tip."""
    included = {}
    longer = []
    for row in sorted(rows, key=lambda r: -r["duration"]):
        for parent in longer:
            if row["source_start"] < parent["source_start"]:
                continue
            tail = row["source_end"] - parent["source_end"]
            if tail <= 0 or (tail <= .3 and row.get("ending") and row["ending"] == parent.get("ending")):
                included[row["clip_id"]] = parent["clip_id"]
                break
        else:
            longer.append(row)
    return included


def collect(worker):
    from .automation import current_batch_export
    from .story_analysis import chapters

    state = worker.read()
    if not state.get("youtube_url") or state.get("automatic_mode") != "highlights":
        return {}
    manifest = read_json(worker.output/"manifest.json") or {}
    if len(manifest.get("clips", {})) < 2 or not eligible(state, chapters(worker.source)):
        return {}
    candidates = []
    selected = {c["id"] for c in state["clips"] if c.get("selected")}
    for clip in state["clips"]:
        if clip.get("scene_parent") in selected:
            selected.add(clip["id"])
        row = manifest["clips"].get(clip["id"])
        if (clip["id"] not in selected or clip.get("manual_error") or clip.get("dub_gaps")
                or not row or not row.get("dubbing") or not row.get("sync_report")
                or not current_batch_export(worker, state, clip, row)):
            continue
        turns = clip.get("turns") or []
        ending = re.findall(r"\w+", turns[-1].get("english", "").lower()) if turns else []
        candidates.append(dict(row, title=title(row) or clip.get("title"), ending=ending))
    parents = {c["id"]: c["scene_parent"] for c in state["clips"] if c.get("scene_parent")}
    replaced = {parents[r["clip_id"]] for r in candidates if r["clip_id"] in parents}
    candidates = [r for r in candidates if r["clip_id"] not in replaced]
    reels, errors = [], []
    # For re-edits of the same opening prefer the newest verified ending.
    latest = {(parents[r["clip_id"]],r["source_start"]): r["clip_id"] for r in candidates
              if r["clip_id"] in parents}
    earlier = {r["clip_id"]: latest[parents[r["clip_id"]],r["source_start"]] for r in candidates
               if r["clip_id"] in parents and r["clip_id"] not in latest.values()}
    candidates = [r for r in candidates if r["clip_id"] not in earlier]
    included = {**earlier, **alternate_cuts(candidates)}
    for members in groups([r for r in candidates if r["clip_id"] not in included]):
        try:
            reels.append(build(worker.output, members, manifest["source_sha256"]))
        except (media.EditError, OSError) as error:
            errors.append(str(error))
    return dict(tip_reels=reels, tip_reel_errors=errors, tip_alternatives=included)


def finalize(worker):
    try:
        return collect(worker)
    except (media.EditError, OSError, ValueError, KeyError, TypeError, IndexError) as error:
        return dict(tip_reel_errors=[str(error)])


def chapter_order(seeds, markers):
    """Review one proposal per chapter before alternatives, retaining rank within rounds."""
    chapters = [m for m in markers if "end" in m]
    counts = {}
    ranked = []
    for seed in seeds:
        at = next((m["at"] for m in chapters if m["at"] <= seed["peak"] < m["end"]), None)
        rank = counts.get(at, 0)
        counts[at] = rank+1
        ranked.append((rank, seed))
    return [seed for _, seed in sorted(ranked, key=lambda pair: pair[0])]


def unique_tips(ranked, on_duplicate=None):
    """Compare confirmed payoffs on source time, keeping distinct events in a shared scene."""
    kept = []
    for item in ranked:
        for prev in kept:
            overlap = min(item["end"],prev["end"])-max(item["start"],prev["start"])
            if overlap < .85*max(r["end"]-r["start"] for r in (item, prev)):
                continue
            reviews = [(r.get("story") or {}).get("exact_review") or {} for r in (item,prev)]
            if not all(r.get("publish") and isinstance(r.get("payoff_at"),(int,float)) for r in reviews):
                continue
            difference = abs((item["start"]+reviews[0]["payoff_at"])-(prev["start"]+reviews[1]["payoff_at"]))
            same_footage = all(abs(item[k]-prev[k]) <= 1/15 for k in ("start", "end"))
            if same_footage or difference <= 1 or abs(item["peak"]-prev["peak"]) <= 1:
                if on_duplicate:
                    on_duplicate(item, prev)
                break
        else:
            kept.append(item)
    return kept


def teaser(item, markers, speech):
    """Require both an explicit bookend chapter and matching narration."""
    for mark in markers:
        if "end" not in mark or not mark["at"] <= item["start"] < item["end"] <= mark["end"]:
            continue
        label = mark["text"].casefold().strip()
        text = " ".join(r["text"] for r in speech if item["start"] <= r["start"] < item["end"]).casefold()
        if label in {"intro", "introduction", "вступление"}:
            return bool(re.search(r"\b(?:things|tips|tricks|secrets)\b.{0,55}\b(?:not|don't|didn't|never) (?:yet )?(?:know|knew|seen)\b", text))
        if label in {"outro", "заключение"}:
            return bool(re.search(r"\b(?:thanks? (?:you )?.{0,12}for watching|wraps up the video|спасибо за просмотр)\b", text))
    return False


def included_tips(ranked):
    """Keep every source frame. Record the enclosing cut for the candidate library."""
    longer = []
    included = {}
    for item in sorted(ranked, key=lambda r: r["start"]-r["end"]):
        for parent in longer:
            if parent["start"] <= item["start"] and item["end"] <= parent["end"]:
                included[item["candidate_id"]] = parent["candidate_id"]
                break
        else:
            longer.append(item)
    return included


def uncovered_chapters(state, lines, markers, duration):
    """Recheck only changed cuts after upgrading an already analysed guide."""
    from .story_analysis import guide_bounds
    existing = {c.get("candidate_id") for c in state["clips"]}
    existing.update(state.get("curated_replacements", []))
    result = []
    for row in state["candidate_library"]:
        story = row.get("story") or {}
        if (row.get("status") != "rejected" or row["candidate_id"] in existing
                or not story.get("publish") or not story.get("exact_review")
                or not {"event_start", "hook_at", "action_end"} <= story.keys()):
            continue
        cut = guide_bounds(row, lines, markers, duration)
        lo, hi = cut["start"], cut["end"]
        if lo == row["start"] or not lo <= cut["peak"] < hi:
            continue
        if any(min(c["end"], hi)-max(c["start"], lo) >= .85*(hi-lo) for c in state["clips"]):
            continue
        result.append(cut)
    return sorted(result, key=lambda c: c["start"]-c["end"])


def recover_chapters(worker, state):
    """Resume saved chapter plans under the same exact review and spending scope."""
    from . import analysis_plan, story_analysis, twitch_editor as editor
    from .highlight_trace import SelectionTrace
    from .twitch_web import curated_clip

    duration = state["source_info"]["duration"]
    markers = story_analysis.chapters(worker.source)
    fingerprint = source_hash(worker.source)
    if not eligible(state, markers) or fingerprint != state.get("editorial_source"):
        raise media.EditError("Для повторной проверки нужен исходный видеообзор.")
    signature = [fingerprint, editor.LocalSpeech().provenance("en" if state.get("vod") else None, True)]
    windows = editor.window_ranges(duration)

    def rows(lo, hi):
        key = stable_id([editor.EDITOR_VERSION, signature, lo, hi])
        return read_json(worker.folder/f"asr-{key}.json")

    lines = story_analysis.sentence_edges(windows, rows)
    cuts = uncovered_chapters(state, lines, markers, duration)
    trace = SelectionTrace(worker.folder, fingerprint, duration, "chapter-review")
    model = worker.create_editor()
    additions, reviews = [], []
    styles = [c for c in state["clips"] if c.get("selected")]
    try:
        for cut in cuts:
            lo, hi, peak = cut["start"], cut["end"], cut["peak"]
            if any(c["start"] <= lo and hi <= c["end"] for c in additions):
                continue
            dialogue = analysis_plan.cached_dialogue(windows, rows, lo, hi)
            if not dialogue:
                continue

            def verify():
                with TemporaryDirectory(dir=worker.folder) as folder:
                    proxy = Path(folder)/"proxy.mp4"
                    media.cloud_window(worker.source, lo, hi, proxy)
                    hints = [{k:r[k] for k in ("start","end","text")} for r in dialogue]
                    options = (dict(focus=round(peak-lo, 3), focus_fps=media.VISUAL_FPS)
                               if getattr(model, "supports_dense_focus", False) else {})
                    return model.verify_story(proxy, hints, hi-lo, **options)

            review, _ = worker._cloud_cache(["discovery-v2", signature, ["story-verify-v1", lo, hi, peak]],
                                             editor.OpeningReview, verify, trace=trace)
            reviews.append(dict(candidate_id=cut["candidate_id"], source_video_s=[lo, hi], review=review.model_dump()))
            if (not review.publish or not review.opening.strip() or not review.payoff.strip()
                    or not 0 <= review.hook_at <= 8 or not review.hook_at < review.payoff_at < hi-lo
                    or story_analysis.promotional_payoff(cut["story"].get("payoff",""), review.payoff)):
                continue
            proposal = dict(cut, story=dict(cut["story"], exact_review=review.model_dump()),
                            status="recommended", review_reason=review.payoff)
            clip = curated_clip(state, lo, hi, cut["title"], proposal)
            if styles and all(c.get("appearance") == styles[0].get("appearance") for c in styles):
                clip.update(appearance=styles[0].get("appearance"), appearance_preset=styles[0].get("appearance_preset"))
            additions.append(clip)
    finally:
        model.close()
    return additions, reviews
