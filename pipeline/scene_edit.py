"""Extract standalone demonstrations from incomplete translations, without changing the source edit."""
import re

from . import dub_timing, speech_obligation, twitch_editor as editor, twitch_media as media
from . import translation_coverage as coverage
from .caption_display import normalize_caption_display_text
from .speech_integrity import source_hash, tokens
from .studio_appearance import render_mode
from .overlay import layers


def scenes(blocks):
    """Yield half-open block ranges with a topic reset, explicit setup and resolution."""
    # A model boundary is only a proposal. Require agreement from both passes.
    # Older caches lack these fields, so use explicit discourse structure there.
    if any(b.get(k) in {"setup", "resolution"} for b in blocks for k in ("translation_boundary", "audit_boundary")):
        opening = None
        for i, block in enumerate(blocks):
            if block.get("coverage_status") != "equivalent" or block.get("manual_text"):
                opening = None
                continue
            role = block.get("translation_boundary")
            if role != block.get("audit_boundary"):
                opening = None
            elif role == "setup":
                opening = i
            elif opening is not None and role == "resolution":
                yield opening, i+1
                opening = None
        return
    for i, first in enumerate(blocks):
        text = first["source_text"].lower()
        if not re.match(r"(?:now |next (?:up )?|so )?(?:we|let['’]s|here|there|today|i )\b", text):
            continue
        pair = bool(re.search(r"\b(two|2|both)\b", text) and re.search(r"\bfirst\b", text))
        examples = re.search(r"\b(?:talk about|look at|show you|explain)\b", text)
        for j in range(i+1, len(blocks)):
            end = blocks[j]["source_text"].lower()
            if re.match(r"(?:now |next up |let's talk about)", end):
                break
            resolved = (pair and re.search(r"\bsecond\b", end) or
                        examples and re.search(r"\b(?:in short|all of (?:them|those)|that's why|in the end|as a result)\b", end))
            if resolved and len(tokens(end)) >= 6 and tokens(end)[-1] not in {
                    "the", "a", "in", "to", "and", "but", "not", "of", "is", "was", "or", "for"}:
                yield i, j+1
                break


def incidental(events, pauses, demonstration):
    """Only accept clusters explained by vocal reactions between completed steps."""
    if not events:
        return True
    if not demonstration:
        return False
    evidence = []
    for event in events:
        if not speech_obligation.hypotheses(event):
            continue
        lo, hi = speech_obligation.bounds(event)
        evidence.append((lo, hi))
        if event.get("origin") == "gap_second_read" and event.get("context_alternative"):
            a, b = event.get("context_bounds") or (lo, hi)
            if a <= lo < hi <= b and any(start <= a and b <= stop for start, stop in pauses):
                evidence.append((a, b))
    for event in events:
        lo, hi = speech_obligation.bounds(event)
        if (event.get("reason", "unconfirmed_retry") not in {"unconfirmed_retry", "vad_without_asr"}
                or not any(a <= lo < hi <= b for a, b in pauses)):
            return False
        if not any(a <= lo+.001 and b >= hi-.001 for a,b in evidence):
            return False
        if any(not re.fullmatch(r"(?:oh|ow|ah|ooh|ugh|ouch)[.!? ]*", text.strip(), re.I)
               for text in speech_obligation.hypotheses(event)):
            return False
    return True


def review_background(transcript, offset):
    """Keep the source bed. Only downgrade reactions wholly inside a demonstrated pause."""
    from .asr_review import SpeechRows
    review = transcript.review
    if not review.get("intervals") or review.get("language") != "en":
        return transcript
    blocks = coverage.source_blocks([], transcript)
    pending = list(review["intervals"])
    background = []
    for i, j in scenes(blocks):
        first, last = blocks[i], blocks[j-1]
        if not paired_steps(first, last):
            continue
        lo = round(offset+first["source_start"], 3)
        hi = round(offset+last["source_end"], 3)
        pauses = [(round(offset+a["source_end"], 3), round(offset+b["source_start"], 3))
                  for a, b in zip(blocks[i:j-1], blocks[i+1:j])]
        events = [e for e in pending if e["source_start"] < hi and e["source_end"] > lo]
        if incidental(events, pauses, True):
            background.extend(events)
            pending = [e for e in pending if e not in events]
    if not background:
        return transcript
    changed = SpeechRows(transcript, dict(review, intervals=pending,
                         background_events=[*review.get("background_events", []), *background]))
    changed.cache_name = transcript.cache_name
    return changed


def paired_steps(first, last):
    return bool(re.search(r"\b(?:two|2|both)\b", first["source_text"], re.I)
                and re.search(r"\bfirst\b", first["source_text"], re.I)
                and re.search(r"\bsecond\b", last["source_text"], re.I))


def verified_take(root, block, receipt, voices):
    name = receipt.get("wav", "")
    if (receipt.get("status") != "verified" or receipt.get("block_id") != block["id"]
            or not re.fullmatch("[a-f0-9]{20}[.]wav", name) or block.get("manual_text")):
        raise media.EditError("Для сцены нет проверенной озвучки.")
    path = root / name
    record = editor.read_json(path.with_suffix(".json")) or {}
    turn = record.get("turn", {})
    if (path.is_symlink() or not path.is_file() or source_hash(path) != receipt.get("sha256")
            or record.get("wav_sha256") != receipt["sha256"] or turn.get("translation_id") != block["id"]
            or turn.get("english") != block["source_text"] or not turn.get("heard_words")
            or turn.get("tts_voice_id") != voices.get(turn.get("role"))
            or turn.get("russian") != receipt.get("delivered_text") or not receipt.get("captions")
            or tokens(turn["russian"]) != tokens(" ".join(c["text"] for c in receipt["captions"]))):
        raise media.EditError("Текст, голос или файл дубля изменился.")
    return path, turn


def scene_title(line):
    lead = re.sub(r"^(?:дальше|теперь|затем|сейчас)\s+(?:у нас\s+)?", "", line, flags=re.I)
    title = normalize_caption_display_text(re.split(r"[,.:;!?—]", lead)[0])
    if not 3 <= len(title.split()) <= 10:
        raise media.EditError("Нет самостоятельного заголовка сцены.")
    return title[0].upper()+title[1:]


def matches_transcript(blocks, rows):
    return (all(b.get("coverage_status") == "equivalent" for b in blocks)
            and tokens(" ".join(b["source_text"] for b in blocks)) ==
            tokens(" ".join(row["text"] for row in rows)))


def scene_row(row, start, end):
    """Use complete phrases in a shared ASR row, on the parent's clip clock."""
    if row["start"] >= start-.001 and row["end"] <= end+.001:
        return row
    parts = list(coverage.split_row(row))
    chosen = []
    for lo, hi, text in parts:
        if hi <= start+.001 or lo >= end-.001:
            continue
        if lo < start-.001 or hi > end+.001:
            raise media.EditError("Граница пересекает реплику.")
        chosen.append((lo, hi, text))
    if not chosen:
        raise media.EditError("Не подтверждена граница фразы.")
    lo, hi = chosen[0][0], chosen[-1][1]
    words = [w for w in row["words"] if lo <= w["start"] and w["end"] <= hi]
    text = " ".join(t for _, _, t in chosen)
    if tokens(" ".join(w["word"] for w in words)) != tokens(text):
        raise media.EditError("Не совпадают слова на границе фразы.")
    return dict(row, start=lo, end=hi, text=text, words=words)


def already_edited(data, parent, start, end):
    # A take can extend into silence beyond the last source word.
    return any(c.get("scene_parent") == parent and c["start"] == start and
               (c["end"] == end or any(r["parent"] == parent and r["source_video_s"] == [start, end]
                                       and r.get("clip_id") == c.get("id") for r in data.get("scene_edits", [])))
               for c in data["clips"])


def shifted_audio(start, end, delta):
    """Translate a verified take by integer samples without changing its length."""
    first = round((start + delta) * media.RATE)
    return first / media.RATE, (first + round((end - start) * media.RATE)) / media.RATE


def prepare(worker, data, parent, chosen, events):
    root = worker.folder / parent["id"]
    takes = [verified_take(root, b, parent["block_audio"].get(b["id"], {}), data["voices"]) for b in chosen]
    offset = chosen[0]["source_start"]
    start = round(parent["start"]+offset, 3)
    end = round(parent["start"]+chosen[-1]["source_end"], 3)
    if parent.get("trim_opening"):
        # A verified take can extend into the following silence. Preserve all samples.
        end = max(end, round(parent["start"] + takes[-1][1]["end"] + .001, 3))
        if end > parent["end"] or any(b["source_start"] < end-parent["start"]-.001
                                    for b in parent["following_blocks"]):
            raise media.EditError("Дубль пересекает следующую тему.")
    length = end-start
    rows = editor.read_json(root / parent["transcript_file"])
    if not rows or not 0 <= start < end <= data["source_info"]["duration"]+.001:
        raise media.EditError("Не найдена исходная расшифровка или изменились границы.")
    indices = sorted({i for b in chosen for i in b["source_rows"]})
    if not indices or indices != [i for i,r in enumerate(rows) if r["end"] > offset+.001 and r["start"] < offset+length-.001]:
        raise media.EditError("В сцене остались реплики вне перевода.")

    def shifted(row):
        return dict(row, start=round(row["start"]-offset, 6), end=round(row["end"]-offset, 6))

    selected_rows = [scene_row(rows[i], offset, offset+length) for i in indices]
    transcript = [dict(shifted(row), words=[shifted(w) for w in row.get("words", [])]) for row in selected_rows]
    if not matches_transcript(chosen, transcript):
        raise media.EditError("Перевод не соответствует текущей расшифровке.")
    if transcript[0]["start"] < -.001 or transcript[-1]["end"] > length+.001:
        raise media.EditError("Граница пересекает реплику.")
    source = dub_timing.speech_intervals(transcript, length)
    title = (normalize_caption_display_text(parent["overlay_title"]["text"])
             if parent.get("trim_opening") else scene_title(takes[0][1]["russian"]))
    if any(coverage.dependent_fragment(block) for block in chosen):
        raise media.EditError("Фрагмент требует перевода вместе с соседней репликой.")
    key = editor.stable_id(["scene-v2", parent["id"], parent["source_sha256"], start, end,
                            [source_hash(p) for p,t in takes]])
    clip = dict(id=key, start=start, end=end, reference_start=start, reference_end=end, peak=(start+end)/2,
                reason="Отдельная тема с завершённым объяснением", evidence=chosen[0]["source_text"],
                kind="story", selected=True, curated=True, score=None, title=title, ad_at=None,
                camera_mode=parent["camera_mode"], camera_box=parent.get("camera_box"), cameras=[],
                appearance=parent.get("appearance"), appearance_preset=parent.get("appearance_preset"),
                overlay_title=dict(text=title, origin="extract", bounds=[start,end], variants=[title]),
                source_sha256=parent["source_sha256"], asr=parent["asr"], transcript_file="scene.json",
                scene_parent=parent["id"], background_events=events, script_key=key, dub_original=False)
    blocks, timeline, parts, cues = [], [], [], []
    for b,(path,turn) in zip(chosen,takes):
        span = turn["source_span"]
        if any(abs(span[k] - parent["start"] - b["source_"+k]) > .001 for k in ("start","end")):
            raise media.EditError("Дубль относится к другим границам.")
        ids = [indices.index(i) for i in b["source_rows"]]
        blocks.append(dict(shifted(b), source_rows=ids, source_start=b["source_start"]-offset,
                           source_end=b["source_end"]-offset, adapted_text=turn["russian"]))
        t = dict(shifted(turn), source_span=dict(span, rows=ids))
        # Share silence between the two edges of the slot. Keep each WAV intact.
        slack = b["source_end"]-offset-t["end"]
        if parent["block_audio"][b["id"]].get("original_placement"):
            delay = 0.
        else:
            delay = min(.75, max(0., (slack-.5)/2))
            if timeline:
                delay -= dub_timing.repair_advance(timeline[-1], t, source)
        t["start"], t["end"] = shifted_audio(turn["start"], turn["end"], delay-offset)
        line = [dict(c, start=c["start"]-offset+delay, end=c["end"]-offset+delay)
                for c in parent["block_audio"][b["id"]]["captions"]]
        t.update(output_captions=line, output_slot_start=t["start"], output_audio_end=t["end"],
                 output_speech_start=t["start"]+t["heard_words"][0]["start"],
                 output_speech_end=t["start"]+t["heard_words"][-1]["end"],
                 coverage_status=b["coverage_status"], timing_status=b["timing_status"])
        parts.append(dict(start=t["start"], end=t["end"], path=path))
        timeline.append(t)
        cues.extend(line)
    coverage.publish(clip, blocks)
    gaps = dub_timing.uncovered_speech(source, timeline)
    if not clip["scripted"] or gaps or not dub_timing.covers_delivery(timeline,clip["turns"]):
        raise media.EditError(f"Не подтверждена полнота сцены {gaps}")
    work = worker.folder / key
    work.mkdir(exist_ok=True)
    editor.write_json(work / "scene.json", transcript)
    voice = work / "voice.wav"
    temporary = work / "voice.partial.wav"
    media.voice_track(parts, length, temporary)
    temporary.replace(voice)
    mode = render_mode(data,clip)
    captions, show_title = layers(mode)
    dialogue = dict(source_speech=source, clip_source_start=start, audition_gaps=[])
    worker.finish_preview(data, clip, work, work/"preview.mp4", voice, cues if captions else [],
                          worker.caption_words(timeline) if captions else [], timeline, dialogue,
                          title if show_title else "", mode, None, None, parent["asr"], parent["source_sha256"])
    return clip


def opening_blocks(parent, speech, chapters=(), successors=()):
    """Re-evaluate completed edits made before full-recording opening checks."""
    from .story_analysis import clean_opening, chapter_opening
    story = parent.get("story") or {}
    if (not (story.get("exact_review") or {}).get("publish")
            or not {"hook_at", "event_start", "context_start"} <= story.keys()
            or parent["start"] != story["context_start"] or parent["end"] != story.get("end_at", parent["end"])):
        return []
    start = clean_opening(parent, speech)["start"]
    blocks = parent["translation_blocks"]
    exact = story["exact_review"]
    lo, hi = 0, len(blocks)
    for i, block in enumerate(blocks[1:], 1):
        at = parent["start"] + block["source_start"]
        text = block.get("source_text", "")
        # Two independent estimates of the hook must point at the same chapter.
        numbered = (re.match(r"Number (?:[0-9]+|one|two|three|four|five|six|seven|eight|nine|ten)[,.] ", text, re.I)
                    and abs(story["hook_at"] - at) <= 1 and at <= story["event_start"]
                    and abs(exact.get("hook_at", -10) - block["source_start"]) <= 1
                    and blocks[i-1]["source_text"].endswith((".", "!", "?")))
        chapter = (chapters and block["source_start"] < exact.get("payoff_at", 0)
                   and chapter_opening(parent["start"], at, text, blocks[i-1].get("source_text", ""), story, chapters))
        if (start > parent["start"] and abs(at-start) <= .35) or numbered or chapter:
            lo = i
            break
    if len(blocks) - lo >= 3 and re.match(
            r"(?:the )?next (?:[0-9]+|two|three|four|five) are (?:all )?about ", blocks[-1].get("source_text", ""), re.I):
        stop = parent["start"] + blocks[-2]["source_end"]
        if (stop > max(story.get("action_end", parent["end"]), story.get("reaction_at") or 0,
                       parent["start"] + exact.get("payoff_at", parent["end"] - parent["start"]))
                and blocks[-2]["source_text"].endswith((".", "!", "?"))):
            hi -= 1
    # End before a neighbouring tip only if another verified export contains it.
    for i in range(lo+2, hi):
        stop = parent["start"] + blocks[i-1]["source_end"]
        at = parent["start"] + blocks[i]["source_start"]
        if (stop >= max(story.get("action_end", parent["end"]), story.get("reaction_at") or 0,
                        parent["start"] + exact.get("payoff_at", parent["end"]-parent["start"]))
                and stop <= at and blocks[i-1]["source_text"].rstrip().endswith((".", "!", "?"))
                and any("end" in m and abs(m["at"]-at) <= 1.25 for m in chapters)
                and any(abs(start-at) <= .05 and end >= parent["end"] for start,end in successors)):
            hi = i
            break
    return blocks[lo:hi] if lo or hi < len(blocks) else []


def after_intro(parent, chapters=()):
    """Keep a complete verified story when only its introductory transition failed."""
    blocks = parent.get("translation_blocks", [])
    story = parent.get("story") or {}
    exact = story.get("exact_review") or {}
    issues = parent.get("tts_issues") or []
    if (not story.get("publish") or not exact.get("publish") or len(blocks) < 3
            or not {"event_start", "action_end", "hook_at"} <= story.keys() or "payoff_at" not in exact
            or len(issues) != 1 or issues[0].get("semantic_ids") != [blocks[0]["id"]]
            or blocks[0].get("timing_status") != "NEEDS_TIMING_REVIEW"
            or any(b.get("manual_text") or b.get("coverage_status") != "equivalent" for b in blocks)):
        return []
    for i, block in enumerate(blocks[1:-1], 1):
        at = parent["start"] + block["source_start"]
        from .story_analysis import chapter_opening
        transition = (i == 1 and block["source_text"].startswith("Next,")
                      and blocks[0]["source_text"][:1].islower()
                      and chapter_opening(parent["start"], at, block["source_text"],
                                          blocks[0]["source_text"], story, chapters))
        if ((not transition and abs(story["hook_at"] - at) > .35) or at > story["event_start"]
                or not block["source_start"] < exact["payoff_at"] < blocks[-1]["source_end"]
                or max(story["action_end"], story.get("reaction_at") or 0) > parent["start"] + blocks[-1]["source_end"]
                or any(b.get("timing_status") != "ready" for b in blocks[i:])):
            continue
        lead = " ".join(b["source_text"] for b in blocks[:i])
        if re.search(r"\b(?:not|never|no|don't|must|without|unless|only|except)\b|[0-9$%]", lead, re.I):
            continue
        if transition:
            return blocks[i:]
        # An explicit new list item after a transition, or an independent
        # conditional setup after a generic lead-in. Never drop a claim mid-story.
        if (re.match(r"Number \w+[,.:] ", block["source_text"], re.I)
                and re.fullmatch(r"(?:[a-z]+(?: [a-z]+){0,2}\. )?Next (?:two|three|four|five) are (?:all )?about [a-z ]+\.", lead)
                or re.fullmatch(r"(?:And )?one more (?:for|about) [a-z ]+\.", lead, re.I)
                and re.match(r"(?:When|If) you\b", block["source_text"])):
            return blocks[i:]
    return []


def completed_edit(worker, data, parent, entry, manifest=None):
    from .automation import current_batch_export
    if not current_batch_export(worker, data, parent, entry):
        return None
    signature = [parent["source_sha256"], editor.LocalSpeech().provenance("en" if data.get("vod") else None, True)]
    key = editor.stable_id([signature, "story-map-v1"])
    timeline = editor.read_json(worker.folder / f"timeline-{key}.json") or {}
    from .tip_reels import eligible
    markers = timeline.get("markers", [])
    successors = []
    if eligible(data, markers):
        for other in data["clips"]:
            if (parent["start"] < other["start"] < parent["end"] <= other["end"]
                    and (other.get("selected") or other.get("scene_parent"))
                    and current_batch_export(worker, data, other, (manifest or {}).get(other["id"]))):
                successors.append((other["start"], other["end"]))
    else:
        markers = []
    chosen = opening_blocks(parent, timeline.get("speech", []), markers, successors)
    if not chosen:
        return None
    return cached_edit(worker, parent, chosen)


def cached_edit(worker, parent, chosen):
    # Resolve exact takes from the verified render or successful individual
    # synthesis receipts. Never choose by mtime.
    spoken = {t["translation_id"]: t for t in parent.get("spoken", [])}
    wanted = {b["id"]: b for b in chosen}
    receipts = {}
    for path in (worker.folder / parent["id"]).glob("*.wav"):
        if not re.fullmatch("[a-f0-9]{20}", path.stem):
            continue
        record = editor.read_json(path.with_suffix(".json")) or {}
        turn = record.get("turn", {})
        uid = turn.get("translation_id")
        if uid not in wanted or not turn.get("heard_words"):
            continue
        original_placement = False
        if spoken:
            if uid not in spoken or any(turn.get(k) != spoken[uid].get(k) for k in
                                        ("english", "russian", "tts_voice_id", "role")):
                continue
            if all(turn.get(k) == spoken[uid].get(k) for k in ("start", "end", "heard_words")):
                original_placement = True
                captions = spoken[uid]["output_captions"]
            else:
                # The parent mix may have stretched this take. Verify the original
                # WAV on its own word clock before placing it in the new scene.
                captions = editor.captions_for_turn(turn, [{"words": turn["heard_words"]}], turn["tts_seconds"])
        else:
            if (turn.get("russian") != wanted[uid]["adapted_text"]
                    or turn.get("english") != wanted[uid]["source_text"]):
                continue
            captions = editor.captions_for_turn(turn, [{"words": turn["heard_words"]}], turn["tts_seconds"])
        if uid in receipts and receipts[uid]["sha256"] != record.get("wav_sha256"):
            return None
        receipts[uid] = dict(status="verified", block_id=uid, wav=path.name, sha256=record.get("wav_sha256"),
                             delivered_text=turn["russian"], captions=captions, original_placement=original_placement)
    following = parent["translation_blocks"][parent["translation_blocks"].index(chosen[-1])+1:]
    return dict(parent, block_audio=receipts, translation_blocks=chosen, trim_opening=True,
                following_blocks=following)


def publish(worker, focus):
    """Use normal preview/manifest/export gates. Originals remain selected and editable."""
    data = worker.read()
    if not data.get("dubbing") or not data.get("voices") or data.get("ad"):
        return []
    if not (data.get("youtube_url") or media.youtube_url(data.get("source_url") or "")):
        return []
    manifest = (editor.read_json(worker.output/"manifest.json") or {}).get("clips", {})
    results = []
    fingerprint = None
    markers = None
    for parent in data["clips"]:
        if (parent["id"] not in focus or not parent["selected"]
                or parent.get("scene_parent") or parent.get("caption_edits") or parent.get("cameras")
                or not (parent.get("block_audio") or parent.get("spoken") or parent.get("tts_issues"))):
            continue
        fingerprint = fingerprint or source_hash(worker.source)
        if parent.get("source_sha256") != fingerprint:
            continue
        issues = (parent.get("asr_review") or {}).get("intervals")
        try:
            if parent["id"] in manifest:
                if issues or not parent.get("spoken") or not parent.get("overlay_title") or not parent.get("story"):
                    continue
                parent = completed_edit(worker, data, parent, manifest[parent["id"]], manifest)
                if not parent:
                    continue
            elif not issues and parent.get("tts_issues") and parent.get("overlay_title"):
                if markers is None:
                    from .story_analysis import chapters
                    from .tip_reels import eligible
                    markers = chapters(worker.source) if data.get("automatic_mode") == "highlights" else []
                    if not eligible(data, markers):
                        markers = []
                chosen = after_intro(parent, markers)
                if not chosen or (parent.get("asr_review") or {}).get("status") != "success":
                    continue
                parent = cached_edit(worker, parent, chosen)
                if not parent:
                    continue
            elif not issues or not parent.get("block_audio"):
                continue
        except (media.EditError, OSError, ValueError, KeyError, IndexError, TypeError) as error:
            results.append(dict(parent=parent["id"], source_video_s=[parent["start"], parent["end"]],
                                status="failed", reason=str(error) if isinstance(error, media.EditError)
                                else type(error).__name__))
            continue
        blocks = parent.get("translation_blocks", [])
        ranges = [(0, len(blocks))] if parent.get("trim_opening") else scenes(blocks)
        for i,j in ranges:
            chosen = blocks[i:j]
            bounds = [(round(parent["start"]+b["source_start"],3), round(parent["start"]+b["source_end"],3))
                      for b in chosen]
            lo, hi = bounds[0][0], bounds[-1][1]
            if already_edited(worker.read(), parent["id"], lo, hi):
                continue
            events = [e for e in (issues or []) if e["source_start"] < hi and e["source_end"] > lo]
            pauses = [(a[1],b[0]) for a,b in zip(bounds,bounds[1:])]
            result = dict(parent=parent["id"], source_video_s=[lo,hi])
            results.append(result)
            if not incidental(events, pauses, paired_steps(chosen[0], chosen[-1])):
                result.update(status="conflict", reason="Внутри истории осталась спорная речь.")
                continue
            try:
                current = worker.read()
                child = prepare(worker,current,parent,chosen,events)
                child["selected"] = False
                result["clip_id"] = child["id"]
                # The child is selectable in the editor, but isn't a new user selection.
                worker.update(clips=current["clips"]+[child])
                worker.export(focus=[child["id"]], scene_only=True)
                from .automation import current_batch_export
                state = worker.read()
                saved = next(c for c in state["clips"] if c["id"] == child["id"])
                if saved.get("manual_error"):
                    raise media.EditError(saved["manual_error"])
                entries = (editor.read_json(worker.output / "manifest.json") or {}).get("clips", {})
                if not current_batch_export(worker, state, saved, entries.get(saved["id"])):
                    raise media.EditError("Не удалось подтвердить файл монтажа.")
                result.update(status="exported")
            except (media.EditError, OSError, ValueError, KeyError, IndexError) as error:
                result.update(status="failed", reason=str(error) if isinstance(error,media.EditError)
                              else type(error).__name__)
    if results:
        history = {(r["parent"], *r["source_video_s"]): r for r in [*data.get("scene_edits", []), *results]}
        worker.update(scene_edits=list(history.values()))
    return results
