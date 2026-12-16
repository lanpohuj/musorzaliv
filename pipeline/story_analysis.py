"""Source-clock evidence and boundaries for non-live Studio stories."""

import json
import re
import shutil
import subprocess

from pydantic import BaseModel, Field, FiniteFloat

from . import twitch_media as media

MAX_STORY_SECONDS = 180
NORMAL_MAX_SECONDS = 120
HEADING = re.compile(r"\b(?:mistake|ошибка|tip|совет)\s*(?:number|номер|no\.?|#|№)?\s*(\d{1,2})\b", re.I)

CTA = re.compile(
    r"\b(?:watch (?:this|the|my|our|another|next|recommended) (?:next )?video|"
    r"subscribe to (?:my|our|the|this) channel|посмотр(?:и|ите|еть) (?:это|следующее|рекомендуемое) видео|"
    r"подписаться на канал)\b", re.I)


class StoryEdit(BaseModel):
    publish: bool
    context_start: FiniteFloat
    hook_at: FiniteFloat
    event_start: FiniteFloat
    development_at: FiniteFloat
    climax_at: FiniteFloat
    action_end: FiniteFloat
    reaction_at: FiniteFloat | None
    end_at: FiniteFloat
    title: str
    hook: str
    setup: str
    development: str
    payoff: str
    ending: str
    audio_evidence: str
    video_evidence: str
    confidence: int = Field(ge=0, le=100)
    score: int = Field(ge=0, le=100)
    reason: str
    duration_explanation: str
    needs_context: str = Field(pattern="^(none|before|after|both)$")


def context_window(seed, duration, markers, *, expand="none", extra=(0, 0)):
    before = 65 if expand in {"before", "both"} else 23
    after = 95 if expand in {"after", "both"} else 38
    lo, hi = max(0., seed["start"]-before), min(duration, seed["end"]+after)
    if expand == "none":
        previous = [at for at in markers if lo <= at <= seed["start"]]
        following = [at for at in markers if seed["end"] <= at <= hi]
        if previous:
            lo = max(0., previous[-1]-5)
        if following:
            hi = min(duration, following[0]+8)
    lo, hi = max(0., lo-extra[0]), min(duration, hi+extra[1])
    if hi-lo > 235:
        midpoint = (seed["start"]+seed["end"])/2
        target = midpoint - (145 if expand == "before" else 90 if expand == "after" else 117.5)
        lo = max(lo, min(hi-235, target))
        hi = lo+235
    return round(lo, 3), round(hi, 3)


def checked_story(plan, start, end, seed, speech):
    """Validate order/evidence and expand to whole spoken lines on the source clock."""
    hook, peak = start+plan.hook_at, start+plan.climax_at
    lo, hi = start+plan.context_start, start+plan.end_at
    if (plan.needs_context != "none" or not 0 <= plan.context_start <= min(plan.hook_at, plan.event_start)
            <= max(plan.hook_at, plan.event_start) <= plan.development_at
            <= plan.climax_at <= plan.action_end <= plan.end_at <= end-start+.03
            or not plan.hook_at < plan.climax_at < plan.end_at
            or not seed["start"]-25 <= start+plan.event_start <= seed["end"]+25
            or not all(value.strip() for value in (plan.title, plan.hook, plan.setup, plan.development,
                                                    plan.payoff, plan.ending, plan.reason))
            or not (plan.audio_evidence.strip() or plan.video_evidence.strip())):
        return None
    if plan.reaction_at is not None and not plan.climax_at <= plan.reaction_at < plan.end_at:
        return None
    for row in speech:
        left, right = start+row["start"], start+row["end"]
        if left+.025 < lo < right-.025:
            lo = left
        if left+.025 < hi < right-.025:
            hi = right
    hi = min(hi, end)
    length = hi-lo
    if (not 3 <= length <= MAX_STORY_SECONDS or hook-lo > 8
            or (length < 20 or length > NORMAL_MAX_SECONDS) and not plan.duration_explanation.strip()):
        return None
    story = plan.model_dump()
    for field in ("context_start", "hook_at", "event_start", "development_at",
                  "climax_at", "action_end", "reaction_at", "end_at"):
        if story[field] is not None:
            story[field] = round(start+story[field], 3)
    story.update(context_start=round(lo, 3), end_at=round(hi, 3))
    return dict(start=round(lo, 3), end=round(hi, 3), peak=round(peak, 3),
                hook_time=round(hook, 3), score=plan.score, title=plan.title[:110],
                reason=plan.hook, evidence=plan.payoff, kind=seed["kind"], cameras=[], story=story)


def full_lines(item, speech, duration):
    """Window ASR can truncate a turn. Expand on the full recording before verification."""
    start, end = item["start"], item["end"]
    flags = crossing_speech_edges(start, end, speech)
    if not flags:
        return item
    lo = min([start] + [f["start"] for f in flags if f["edge"] == "start"])
    hi = max([end] + [f["end"] for f in flags if f["edge"] == "end"])
    story = item["story"]
    if (not 0 <= lo < hi <= duration or story["hook_at"] - lo > 8 or hi-lo > MAX_STORY_SECONDS
            or (hi-lo > NORMAL_MAX_SECONDS and not story.get("duration_explanation", "").strip())
            or crossing_speech_edges(lo, hi, speech)):
        return item
    return dict(item, start=lo, end=hi, story=dict(story, context_start=lo, end_at=hi,
                window_bounds=[start, end], source_line_expansion=flags))


def clean_opening(item, speech):
    """Remove a prior sentence tail on the source clock, before exact verification."""
    lo, story = item["start"], item["story"]
    for prev, row, following in zip(speech, speech[1:], speech[2:]):
        if abs(row["start"] - lo) > .001:
            continue
        start = following["start"]
        tail = row.get("text", "").strip()
        if (0 <= lo - prev["end"] <= .25 and 0 <= start - row["end"] <= .5
                and re.search(r"[a-zA-Z0-9,]$", prev.get("text", "").strip())
                and re.fullmatch(r"[a-z][^.!?]*[.!?]", tail)
                and re.match(r"(?:[A-Z]|[0-9]+[.])", following.get("text", "").strip())
                and start <= min(story["hook_at"], story["event_start"])
                and story["hook_at"] - start <= 3 and item["end"] - start >= 3
                and (item["end"] - start >= 20 or story.get("duration_explanation", "").strip())):
            return dict(item, start=start, story=dict(story, context_start=start,
                        previous_context_start=lo, opening_edit="prior_sentence_tail"))
        break
    return item


def crossing_speech_edges(start, end, source_speech, tolerance=.12):
    """Flag source-clock speech that a transcript clipped to the edit window cannot show."""
    return [dict(edge=edge, start=row["start"], end=row["end"])
            for edge, at in (("start", start), ("end", end))
            for row in source_speech if row["start"]+tolerance < at < row["end"]-tolerance]


def promotional_payoff(plan_payoff, exact_payoff):
    # Both descriptions must identify promotion as the payoff. A trailing CTA alone is insufficient.
    return bool(CTA.search(plan_payoff) and CTA.search(exact_payoff))


def candidate_library(pool, completed, recommended, signals, verdicts):
    accepted = {item["candidate_id"]: item for item in recommended}
    rows = []
    reasons = {
        "refine": "Повторный просмотр не подтвердил событие.",
        "opening": "Точная вырезка не прошла проверку начала и развязки.",
        "context": "AI не подтвердил самостоятельную историю.",
        "duplicate": "В рекомендациях оставлена другая версия этой развязки.",
    }
    for seed in sorted(pool, key=lambda item: (item["start"], item["end"])):
        key = seed["candidate_id"]
        review = completed.get(key)
        item = accepted.get(key) or (review or {}).get("item") or seed
        status = "recommended" if key in accepted else "rejected" if review else "reserve"
        reason = (reasons.get(review.get("rejection") or "duplicate") if status == "rejected"
                  else "Самостоятельная история подтверждена." if status == "recommended"
                  else "Ожидает подробной проверки.")
        story = {**(item.get("story") or {}), **(verdicts.get(key) or {})}
        if status == "rejected" and review.get("rejection") in {None, "context"}:
            story.pop("reason", None)
        if review and review.get("rejection") == "provider_error":
            status = "reserve"
            reason = "Проверка не завершена, сервис вернул неполный ответ."
            story.pop("reason", None)
        rows.append({**item, "source_start": seed["start"], "source_end": seed["end"], "status": status,
                     "review_reason": story.get("reason") or reason, "story": story,
                     "signals": signals.get(key, {})})
    return rows


def chapters(source):
    result = media.run_media([media.executable("ffprobe"), "-v", "error", "-show_chapters",
                              "-of", "json", str(source)], timeout=30)
    return [dict(at=float(row["start_time"]), end=float(row["end_time"]),
                 text=row.get("tags", {}).get("title", ""))
            for row in json.loads(result).get("chapters", [])]


def headings_from_speech(dialogue):
    result = []
    for row in dialogue:
        match = HEADING.search(row["text"])
        if match:
            result.append(dict(at=row["start"], index=int(match.group(1)), text=match.group(0), origin="speech"))
    return result


def screen_headings(source, duration, hints, check_pause):
    """Bound OCR to representative frames and cues. Ordinary on-screen text is not a candidate."""
    executable = shutil.which("tesseract")
    if executable is None:
        return [], "unavailable"
    targets = list(dict.fromkeys([round(cue["at"]+1., 2) for cue in hints[:12]]
                                 + [round(duration*i/13, 2) for i in range(1, 13)]))
    result = []
    completed = 0
    for at in targets:
        if at >= duration:
            continue
        check_pause()
        try:
            frame = subprocess.run([media.executable("ffmpeg"), "-nostdin", "-v", "error", "-ss", str(at),
                                    "-i", str(source), "-frames:v", "1", "-vf", "scale=960:-2",
                                    "-threads", "1", "-f", "image2pipe", "-vcodec", "png", "-"],
                                   capture_output=True, timeout=8, check=True).stdout
            text = subprocess.run([executable, "stdin", "stdout", "--psm", "11", "-l", "eng"], input=frame,
                                  capture_output=True, timeout=5, check=True).stdout.decode(errors="replace")
        except (OSError, subprocess.SubprocessError):
            continue
        completed += 1
        if match := HEADING.search(text):
            result.append(dict(at=at, index=int(match.group(1)), text=match.group(0), origin="screen"))
    return result, "sampled" if completed else "unavailable"


def scene_changes(source, duration, check_pause):
    points = []
    lo = 0
    while lo < duration:
        check_pause()
        output = media.ffmpeg("-ss", str(lo), "-i", str(source), "-t", str(min(150, duration-lo)), "-an",
                              "-vf", "fps=3,scale=192:-2,select='gt(scene,0.38)',metadata=print:file=-",
                              "-f", "null", "-")
        points.extend(round(lo+float(value), 3) for value in re.findall(r"pts_time:([\d.]+)", output))
        lo += 150
    return points


def owned_dialogue(windows, get_rows, *, with_words=False):
    rows = []
    lower = 0.
    for i, (lo, hi) in enumerate(windows):
        upper = (hi+windows[i+1][0])/2 if i+1 < len(windows) else hi
        for line in get_rows(lo, hi) or []:
            start, end = lo+line["start"], lo+line["end"]
            if lower <= (start+end)/2 < upper:
                result = dict(start=round(start, 3), end=round(end, 3), text=line["text"])
                if with_words:
                    result["words"] = [dict(start=round(lo+word["start"], 3), end=round(lo+word["end"], 3))
                                       for word in line.get("words", []) if word["end"] > word["start"]]
                rows.append(result)
        lower = upper
    return rows


def marker_proposals(timeline, existing, duration, id_for):
    """Surface editorial divisions with real context. A title card alone is never a recommendation."""
    markers = timeline["markers"]
    for i, mark in enumerate(markers):
        at = mark["at"]
        end = min(duration, at+MAX_STORY_SECONDS, markers[i+1]["at"] if i+1 < len(markers) else duration)
        if end-at < 12 or any(abs(seed["start"]-at) < 8 and seed["end"] >= end-12 for seed in existing):
            continue
        dialogue = [row for row in timeline["speech"] if row["start"] < end and row["end"] > at]
        cuts = [point for point in timeline["scenes"] if at+2 < point < end-2]
        if len(dialogue) < 2 and len(cuts) < 2:
            continue
        peak = (dialogue[-1]["start"] if dialogue else cuts[-1])
        yield dict(candidate_id=id_for(["story-marker-v1", at, end]), start=at, end=end,
                   peak=min(end, max(at, peak)), title=mark["text"] or "Граница главы", kind="story",
                   evidence="Кандидат по границе главы и окружающему материалу.",
                   reason="Проверьте развитие и развязку.", score=60, origin=mark.get("origin", "chapter"))


def library_from_trace(path, clips):
    """Restore the library for already-reviewed jobs without contacting a provider."""
    rows, completed, verdicts = [], {}, {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            try:
                row = json.loads(line)
            except ValueError:
                continue
            key = row.get("candidate_id")
            raw = row.get("raw") or {}
            stage, decision = row.get("stage"), row.get("decision")
            if stage == "discovery" and decision == "proposed" and key:
                rows.append({**raw, **{k: row[k] for k in ("candidate_id", "start", "peak", "end", "score")},
                             "title": raw.get("title") or "Сигнал из исходника",
                             "reason": raw.get("reason") or row.get("reason", "")})
            elif key and stage in {"refine", "opening", "context", "editorial"}:
                verdict = row.get("verdict") or {}
                if decision == "rejected":
                    completed[key] = {"item": None, "rejection": stage}
                if row.get("reason"):
                    previous = verdicts.get(key, {})
                    verdicts[key] = {**previous, "reason": row["reason"],
                                     "hook": verdict.get("opening") or previous.get("hook"),
                                     "payoff": verdict.get("payoff") or previous.get("payoff")}
    from .analysis_plan import unique_candidates

    rows, _ = unique_candidates(rows)
    recommended = [clip for clip in clips if clip.get("candidate_id")]
    return candidate_library(rows, completed, recommended, {}, verdicts)


class StoryRating(BaseModel):
    complete: bool
    opening: str
    payoff: str
    interest: int = Field(ge=0, le=100)
    reason: str


def rating_score(rating, transcript):
    """A second opinion may only rank an already verified, continuous story."""
    from .speech_integrity import tokens

    text = " " + " ".join(tokens(transcript)) + " "
    first, last = tokens(rating.opening), tokens(rating.payoff)
    if not rating.complete or not rating.reason.strip() or min(len(first), len(last)) < 3:
        return None
    prefix = " " + " ".join(first) + " "
    start = text.find(prefix)
    if start < 0 or text.find(" " + " ".join(last) + " ", start+len(prefix)-1) < 0:
        return None
    return rating.interest


def substantive_proposals(seeds):
    return [seed for seed in seeds if seed["kind"] != "filler" or seed.get("score", 0) >= 55]


def sentence_edges(windows, get_rows):
    """Keep window ownership. Split a row only at a timed, punctuated sentence break."""
    result = []
    for i, (lo, hi) in enumerate(windows):
        left = (lo+windows[i-1][1])/2 if i else 0
        right = (hi+windows[i+1][0])/2 if i+1 < len(windows) else hi
        for row in get_rows(lo, hi) or []:
            if not left <= lo+(row["start"]+row["end"])/2 < right:
                continue
            words = row.get("words") or []
            cuts = []
            if "".join(w["word"].strip() for w in words) == "".join(row["text"].split()):
                for n, (a,b) in enumerate(zip(words,words[1:]),1):
                    if (re.search(r"[.!?]$", a["word"].strip()) and b["word"].strip()[:1].isupper()
                            and not re.fullmatch(r"(?i)(?:[a-z]|mr|mrs|dr|ms|st|vs)\.", a["word"].strip())
                            and row["start"] < a["end"] <= b["start"] < row["end"]):
                        cuts.append(n)
            for a,b in zip([0,*cuts],[*cuts,len(words)]):
                result.append(dict(start=round(lo+(words[a]["start"] if a else row["start"]),3),
                                   end=round(lo+(words[b-1]["end"] if b < len(words) else row["end"]),3),
                                   text=" ".join(w["word"].strip() for w in words[a:b]) if cuts else row["text"]))
    return result


def guide_bounds(item, lines, chapters, duration):
    """Trim neighbouring advice or complete a hanging ending before exact video review."""
    if not lines:
        return item
    story = item["story"]
    start, end = item["start"], item["end"]
    hook = min(story["hook_at"], story["event_start"])
    action = max(story["action_end"],story.get("reaction_at") or 0)
    breaks = [(a["end"],b["start"],b["text"].strip()) for a,b in zip(lines,lines[1:])
              if 0 <= b["start"]-a["end"] <= 1 and re.search(r"[.!?]$",a["text"].strip())
              and b["text"].strip()[:1].isupper()]
    visible = [r for r in lines if r["start"] < end-.02 and r["end"] > start+.02]
    if not visible:
        return item
    for previous, following in zip(visible, visible[1:]):
        at = following["start"]
        if (0 <= at-previous["end"] <= 1 and chapter_opening(start, at, following["text"],
                                                           previous["text"], story, chapters)):
            start = at
            break
    # A coarse hook can fall just before the first word. Require independent
    # chapter evidence and a complete preceding sentence before snapping forward.
    nearby = [begin for stop, begin, _ in breaks
              if start < stop <= begin < end and begin-start <= 8
              and abs(begin-hook) <= 1.25 and begin < story.get("climax_at", action)
              and any("end" in m and abs(m["at"]-begin) <= 1.25 for m in chapters)]
    if nearby:
        start = min(nearby, key=lambda at: abs(at-hook))
    for stop, begin, text in breaks:
        if not nearby and start < stop <= begin <= hook and begin-start <= 8:
            if (visible[0]["text"].strip()[:1].islower()
                    or re.match(r"(?:Next|Another|Finally|Now)\b", text)
                    or any(abs(m["at"]-begin) <= 1.25 for m in chapters if "end" in m)):
                start = begin
            break
    if visible[-1]["end"] > end+.02 or not re.search(r"[.!?]$",visible[-1]["text"].strip()):
        previous = [a for a,b,_ in breaks if action <= a < end and end-a <= 4]
        following = [a for a,b,_ in breaks if end < a <= end+6]
        contrast = re.match(r"(?:However|But|Instead|Otherwise)\b", visible[-1]["text"].strip())
        if contrast and following:
            end = min(following)
        elif previous and not contrast:
            end = max(previous)
        elif following:
            end = min(following)
        elif end < duration <= end+6 and lines[-1]["end"] == duration and re.search(r"[.!?]$",lines[-1]["text"].strip()):
            end = duration
    if ((start,end) == (item["start"], item["end"]) or not 3 <= end-start <= MAX_STORY_SECONDS
            or (not 20 <= end-start <= NORMAL_MAX_SECONDS and not story.get("duration_explanation"))
            or end > duration or crossing_speech_edges(start,end,lines)):
        return item
    return dict(item, start=start, end=end, story=dict(story, context_start=start, end_at=end,
                before_sentence_edit=[item["start"],item["end"]]))


def chapter_opening(start, at, text, prior, story, markers):
    """A rounded chapter label alone cannot justify dropping an introduction."""
    # Both the chapter and the spoken transition can precede the visual hook.
    transition = text.strip().startswith("Next,") and 0 <= story["hook_at"]-at <= 2
    return (0 < at-start <= 9 and (abs(at-story["hook_at"]) <= 1.3 or transition)
            and at <= story["event_start"]+1.3 and at < story.get("climax_at", float("inf"))
            and prior.rstrip().endswith((".", "!", "?"))
            and re.match(r"^(?:Next|Now|Whenever|As you|One of|A very|If you|Here|First)\b", text.strip())
            and any("end" in m and abs(m["at"]-at) <= 1.25 for m in markers))
