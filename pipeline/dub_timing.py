"""Build clip-relative speech evidence and preserve PCM across timing edits."""
from pathlib import Path
import re
import wave

import numpy as np

QA_VERSION = 27
MAX_TEMPO = 1.30
SPEECH_GAP_SECONDS = 1.55
TIMING_REVIEW = "NEEDS_TIMING_REVIEW"


def speech_intervals(transcript, duration):
    spans = sorted((max(0., word["start"]), min(duration, word["end"]))
                   for row in transcript for word in (row.get("words") or [row])
                   if word["end"] > 0 and word["start"] < duration)
    ranges = []
    for start, end in spans:
        if end <= start:
            continue
        if ranges and start <= ranges[-1][1] + .28:
            ranges[-1][1] = max(ranges[-1][1], end)
        else:
            ranges.append([start, end])
    return ranges


def trim_digital_silence(path: Path, keep_seconds=.035):
    """Remove only all-zero leading/trailing samples. Quiet speech remains intact."""
    with wave.open(str(path)) as src:
        params = src.getparams()
        samples = np.frombuffer(src.readframes(src.getnframes()), dtype="<i2")
    active = np.flatnonzero(samples)
    if active.size:
        margin = round(params.framerate * keep_seconds)
        lo, hi = max(0, int(active[0]) - margin), min(len(samples), int(active[-1]) + 1 + margin)
        if lo or hi != len(samples):
            with wave.open(str(path), "wb") as dst:
                dst.setparams(params)
                dst.writeframes(samples[lo:hi].tobytes())
        return (hi - lo) / params.framerate
    return 0.


def editorial_intro_start(rows, black_end):
    """Locate the hook after a numbered transition on a short black lead."""
    if len(rows) < 2 or not .5 <= black_end <= 2.5:
        return None
    lead, following = rows[:2]
    if not (lead["start"] <= .12 and lead["end"] <= black_end <= following["start"] <= black_end+.5):
        return None
    phrase = " ".join(re.findall(r"[a-z0-9]+", lead["text"].casefold()))
    if re.fullmatch(r"(?:all right |alright |okay |so )?(?:moving on to|on to) (?:point|number) "
                    r"(?:number )?(?:one|two|three|four|five|six|seven|eight|nine|[1-9])", phrase):
        return following["start"]
    return None


def can_hold_black_lead(rows, black_end):
    """A bounded black lead before all recognized speech can use the first visible frame."""
    return bool(rows and .5 <= black_end <= 2.5 and rows[0]["start"] >= black_end)


def unfinished_transition_end(clip, rows):
    """Trim a cut-off lead-in to the next topic only after a verified ending."""
    narrative = clip.get("narrative") or {}
    conclusion = (narrative.get("conclusion") or {}).get("end")
    if (clip.get("category") != "recommended" or narrative.get("status") != "VERIFIED"
            or conclusion is None or len(rows) < 2 or clip.get("manual_origin")):
        return None
    previous, tail = rows[-2:]
    lead = tail["text"].strip()
    if (not re.match(r"^(?:and |but )?(?:now that|moving on|up next|next up)\b", lead, re.I)
            or not lead.endswith(("-", "—", "…")) or not previous["text"].rstrip().endswith((".", "!", "?"))
            or previous["end"] > tail["start"]+.002):
        return None
    end = round(clip["start"]+tail["start"], 3)
    if conclusion <= end+.002 and 0 < clip["end"]-end <= 1.5:
        return end
    return None


def delivery_turns(turns, split=None):
    """Join a short same-speaker utterance to its neighbor without changing semantic blocks."""
    def can_join(left, right):
        return (left.get("translation_id") and right.get("translation_id")
                and left["role"] == right["role"] and left["emotion"] == right["emotion"]
                and left.get("voice_assignment") != "default" and right.get("voice_assignment") != "default"
                and min(left["end"]-left["start"], right["end"]-right["start"]) < .9
                and 0 <= right["start"]-left["end"] <= .45 and right["end"]-left["start"] <= 12
                and (split is None or not left["start"] < split < right["end"]))

    delivery = []
    for index, turn in enumerate(turns):
        previous = delivery[-1] if delivery else None
        following = turns[index+1] if index+1 < len(turns) else None
        bridge = (turn["english"].rstrip().endswith("?") or
                  turn["english"].strip().casefold() in {"now,", "so,", "well,"}) and turn["end"]-turn["start"] < .9
        if (previous and can_join(previous, turn)
                and not (bridge and following and can_join(turn, following))):
            joined = dict(previous, end=turn["end"], english=f'{previous["english"]} {turn["english"]}',
                          russian=f'{previous["russian"]} {turn["russian"]}',
                          semantic_ids=[previous["translation_id"], turn["translation_id"]])
            joined.pop("translation_id")
            left_evidence = previous.get("source_span")
            right_evidence = turn.get("source_span")
            if left_evidence and right_evidence:
                joined["source_span"] = {
                    "rows": sorted(set(left_evidence["rows"] + right_evidence["rows"])),
                    "start": left_evidence["start"], "end": right_evidence["end"],
                    "token_count": left_evidence["token_count"]+right_evidence["token_count"],
                }
            delivery[-1] = joined
        else:
            delivery.append(turn)
    return delivery


def covers_delivery(timeline, turns):
    expected = [turn.get("translation_id") for turn in turns]
    actual = [id_ for item in timeline for id_ in item.get("semantic_ids", [item.get("translation_id")])]
    return actual == expected


def bounded_advance(previous, current, source, minimum=SPEECH_GAP_SECONDS, *, manual_same_voice=False):
    if not previous.get("heard_words") or not current.get("heard_words"):
        return 0.
    left = previous["start"] + previous["heard_words"][-1]["end"]
    right = current["start"] + current["heard_words"][0]["start"]
    gap = right-left
    if gap < minimum:
        return 0.
    continuous = any(lo <= left < right <= hi for lo, hi in source)
    short_pause = manual_same_voice and any(
        lo <= left <= stop and 0 <= start-stop <= .40 and start <= right <= hi
        for (lo, stop), (start, hi) in zip(source, source[1:]))
    if not (continuous or short_pause):
        return 0.
    maximum = .95 if manual_same_voice else .25
    room = current["start"]-previous["end"]-.025
    return max(0., min(room, maximum, gap-minimum+.05))


def repair_advance(previous, current, source):
    """Close a gap following a shorter Russian reading, with verified adjacent anchors."""
    left = (previous.get("source_span") or {}).get("end")
    right = (current.get("source_span") or {}).get("start")
    adjacent = (left is not None and right is not None and 0 <= right-left <= .30
                and previous.get("role") == current.get("role"))
    return min(.85, bounded_advance(previous, current, source, manual_same_voice=adjacent))


def retime_voice(path, target, before, after):
    """Move complete verified PCM slots without stretching, clipping or resynthesis."""
    with wave.open(str(path), "rb") as source:
        params = source.getparams()
        audio = source.readframes(params.nframes)
    rate, stride = params.framerate, params.nchannels * params.sampwidth
    result = bytearray(audio)
    moves = []
    occupied = 0
    for old, new in zip(before, after, strict=True):
        start, end = (round(old[key]*rate) for key in ("start", "end"))
        dest = round(new["start"]*rate)
        if not 0 <= start < end <= params.nframes or dest < occupied or dest+end-start > params.nframes:
            raise ValueError("PCM dialogue slots overlap or exceed the source track")
        occupied = dest+end-start
        if start != dest:
            moves.append((start*stride, end*stride, dest*stride))
    for start, end, _ in moves:
        result[start:end] = bytes(end-start)
    for start, end, dest in moves:
        result[dest:dest+end-start] = audio[start:end]
    with wave.open(str(target), "wb") as output:
        output.setparams(params)
        output.writeframes(result)


def uncovered_speech(spans, timeline, minimum=SPEECH_GAP_SECONDS):
    """Report continuous English speech without Russian sound for manual QA."""
    occupied = sorted((turn["start"]+word["start"], turn["start"]+word["end"])
                      for turn in timeline for word in turn.get("heard_words", []))
    gaps = []
    for start, end in spans:
        cursor = start
        for lo, hi in occupied:
            if hi <= cursor or lo >= end:
                continue
            if lo-cursor >= minimum:
                gaps.append([round(cursor, 3), round(lo, 3)])
            cursor = max(cursor, hi)
        if end-cursor >= minimum:
            gaps.append([round(cursor, 3), round(end, 3)])
    return gaps


def plan_tail_stretch(source_speech, timeline, clip_start, clip_duration, ad_at=None):
    """Find verified lines that can cover a source tail by modest local slowdown."""
    gaps = uncovered_speech(source_speech, timeline)
    for index, turn in enumerate(timeline):
        words = turn.get("heard_words") or []
        span = turn.get("source_span") or {}
        if (not words or span.get("first_token") is None or not turn.get("tts_seconds")
                or turn.get("coverage_status") not in {"equivalent", "human_verified"}):
            continue
        onset = turn["start"]
        speech_end = onset + words[-1]["end"]
        source_end = span["end"] - clip_start
        following = timeline[index+1]["start"] if index+1 < len(timeline) else clip_duration
        if ad_at is not None and onset < ad_at:
            following = min(following, ad_at)
        gap = next(((lo, hi) for lo, hi in gaps if -.003 <= lo - speech_end <= .30
                    and hi <= source_end + .003), None)
        if not gap or source_end <= onset:
            continue
        required_speech_end = gap[1] - (SPEECH_GAP_SECONDS - .05)
        required_factor = (required_speech_end - onset) / words[-1]["end"]
        factor = min(required_factor, 1. / .85, turn.get("tempo", 1.) / .85)
        if factor <= 1:
            continue
        # Speech detection can begin shortly after a dubbed word ends. If the
        # verified sentence has enough room, move the intact turn a fraction
        # later rather than lowering the allowed playback rate.
        delay = max(0., required_speech_end - onset - words[-1]["end"] * factor)
        if delay <= .28 and onset + delay + turn["tts_seconds"] * factor + .055 <= min(source_end + .15, following):
            yield index, 1./factor, delay


def verified_source_tails(gaps, timeline, clip_start, blocks=()):
    """Allow short timing tails only for an exact, independently approved line."""
    from .dub_recovery import equivalent_reading
    from .speech_integrity import tokens

    verified = {b["id"]: b for b in blocks if b.get("coverage_status") == "human_verified"}
    confirmed = []
    for lo, hi in gaps:
        if not 0 < hi-lo <= 3.:
            continue
        for turn in timeline:
            source = turn.get("source_span") or {}
            words = turn.get("heard_words") or []
            block = verified.get(turn.get("translation_id"))
            if (not block or not words or source.get("first_token") is None
                    or source.get("rows") != block.get("source_rows")
                    or source.get("token_count") != len(tokens(turn["english"]))
                    or turn.get("russian") != block.get("verified_text")
                    or turn["english"] != block.get("source_text")
                    or turn.get("delivery_repair")):
                continue
            if (source["start"]-clip_start <= lo+.002 and hi <= source["end"]-clip_start+.002
                    and abs(turn["start"]+words[-1]["end"]-lo) <= .003
                    and abs(turn["start"] - (source["start"]-clip_start)) <= .45
                    and turn["tts_seconds"] >= .60*(source["end"]-source["start"])
                    and equivalent_reading(turn["russian"], " ".join(w["word"].strip() for w in words),
                                           turn.get("verified_english") or turn["english"])):
                confirmed.append(dict(start=lo, end=hi, source_rows=source["rows"],
                                      semantic_ids=[block["id"]], coverage="exact_human_verified"))
                break
    return confirmed


def acoustic_entity_take(turn):
    evidence = (turn.get("tts_recovery_evidence") or {}).get("acoustics") or {}
    return bool(evidence.get("verified") and evidence.get("entity_sound_variant"))


def receipt_fits(receipt, meta, earliest, latest):
    turn = meta.get("turn") or {}
    return (receipt.get("status") == "verified" and bool(receipt.get("sha256"))
            and receipt["sha256"] == meta.get("wav_sha256")
            and earliest-.0005 <= turn.get("start", -1.) < turn.get("end", -1.) <= latest+.0005)


def pending_spans(pending):
    for issue in pending:
        yield from issue.get("residual_spans") or [(issue["source_start"], issue["source_end"])]


def delivery_lead(turn, previous, planned_end, pending, clip_start, ad_at):
    """Transfer only verified same-speaker advance. Keep the original source anchors."""
    if previous.get("heard_words") and turn.get("role") and previous.get("role") == turn["role"]:
        planned_end -= max(0., previous.get("automatic_advance_s", 0.))
    return clear_lead(turn, max(previous["end"], planned_end), pending, clip_start, ad_at)


def clear_lead(turn, previous_end, pending, clip_start, ad_at):
    """Clip seconds available before the turn, after verified audio and protected source spans."""
    start = turn["start"]
    boundary = max([previous_end, *(hi-clip_start for lo, hi in pending_spans(pending)
                                    if lo < clip_start+start)])
    if ad_at is not None and ad_at <= start:
        boundary = max(boundary, ad_at)
    return max(0., min(.36, start-boundary-.025))


def partial_dub_end(turn, blocks, pending, clip_start, clip_end, *, ad_at=None):
    """Find the next boundary before which an independent take may end."""
    end = turn["end"]
    boundaries = [clip_end-clip_start]
    starts = [min(b["source_start"], b.get("start", b["source_start"])) for b in blocks]
    boundaries.extend(start for start in starts if start > turn["start"]+.001)
    boundaries.extend(lo-clip_start for lo, _ in pending_spans(pending) if lo >= clip_start+end-.001)
    if ad_at is not None and ad_at >= end-.001:
        boundaries.append(ad_at)
    return max(end, min(boundaries))


def final_speech_windows(timeline):
    """Check every approved Russian turn on the MP4 clock."""
    turns = [turn for turn in timeline if turn.get("heard_words")]
    return [dict(start=t["output_slot_start"], end=t["output_audio_end"],
                 expected=(t.get("phonetic_repair") or {}).get("tts_text") or t["russian"],
                 source=t.get("verified_english") or t.get("english", ""),
                 **({"display_text": t["russian"], "canonical_text": t["phonetic_repair"].get("canonical_text"),
                     "audible_forms": t["phonetic_repair"].get("audible_forms", []),
                     "entity_forms": t["phonetic_repair"].get("entity_forms", [])}
                    if t.get("phonetic_repair") else {}))
            for t in turns]


def _numeric_thousands(text):
    """Canonicalize integer thousands in an ASR reading, never in the delivered script."""
    from .speech_integrity import spoken_number_text
    normalized = spoken_number_text(text)
    if "десятичнаядоля" in normalized:
        return normalized
    return re.sub(r"(?<![\w.,])([1-9][0-9]{0,2})\s+тысяч(?:а|и|у)?\b",
                  lambda match: str(int(match[1])*1000), normalized, flags=re.I)


def final_mix_verdict(expected, primary, alternate, measurements, *, equivalent=False, source=""):
    from .translation_coverage import semantic_issue
    if source and semantic_issue(source, expected):
        return "source_conflict"
    from .dub_recovery import critical_tokens

    # Unstressed ни/не are homophones in a concessive clause. Require a
    # complete token match, including the particle at its original position.
    from .speech_integrity import tokens
    normalized = re.sub(r"\b(как бы(?: \w+){0,2}) ни\b", r"\1 не", expected, flags=re.I)
    if normalized != expected and all(tokens(text) == tokens(normalized) for text in (primary, alternate)):
        return "equivalent"
    if primary and alternate and any(re.search(r"\d\s+тысяч", t, re.I) for t in (expected, primary, alternate)):
        # Both decoders must agree on all critical tokens. At least one must
        # reproduce the entire normalized sentence with the quantity in place.
        target = _numeric_thousands(expected)
        variants = [_numeric_thousands(t) for t in (primary, alternate)]
        if (all(critical_tokens(v) == critical_tokens(target) for v in variants)
                and any(tokens(v) == tokens(target) for v in variants)):
            return "equivalent"
    facts = critical_tokens(expected)
    readings = [critical_tokens(text) for text in (primary, alternate) if text]
    if len(readings) == 2 and readings[0] == readings[1] and readings[0] != facts:
        return "critical_conflict"
    if equivalent:
        return "equivalent"
    if measurements and readings and facts in readings:
        scores = measurements.get("correlations") or []
        shifts = measurements.get("word_errors_s") or []
        gains = measurements.get("gain_db") or []
        ending = measurements.get("ending") or {}
        if (scores and shifts and gains and min(scores) >= .85 and max(map(abs, shifts)) <= .04
                and min(gains) >= -12. and ending.get("correlation", 0.) >= .85
                and abs(ending.get("error_s", 1.)) <= .04 and ending.get("gain_db", -30.) >= -12.):
            return "waveform_corroborated"
    return "inconclusive"


def inspect_final_speech(mp4, work, timeline, duration, recognizer, *, measurements=None):
    from tempfile import TemporaryDirectory
    from faster_whisper.audio import decode_audio
    from . import asr_review, twitch_editor as editor, twitch_media as media
    from .dub_recovery import equivalent_reading, verified_entity_reading

    evidence = []
    measured_turns = {turn["output_start"]: turn for turn in measurements or []}
    repaired = {(t["output_slot_start"], t["output_audio_end"]): t for t in timeline if acoustic_entity_take(t)}
    with TemporaryDirectory(dir=work, prefix="final-speech-") as folder:
        path = Path(folder) / "sample.wav"
        for sample in final_speech_windows(timeline):
            lo, hi = max(0., sample["start"]), min(duration, sample["end"])
            media.ffmpeg("-ss", f"{lo:.6f}", "-i", str(mp4), "-t", f"{hi-lo:.6f}", "-vn",
                         "-ar", str(media.ASR_SAMPLE_RATE), "-ac", "1", "-c:a", "pcm_s16le", str(path))
            samples = decode_audio(str(path))
            if not samples.size or np.max(np.abs(samples)) < .005:
                raise media.EditError(f"В финальном MP4 отсутствует ожидаемая речь около {lo:.2f} с.")
            activity = asr_review.detect(samples)
            rows = recognizer.read(path, "ru", vad_filter=False)
            heard = " ".join(row["text"] for row in rows)
            matches = (verified_entity_reading(sample["display_text"], sample["expected"], heard, sample["canonical_text"],
                                              sample["audible_forms"], sample["entity_forms"])
                       if "display_text" in sample else equivalent_reading(sample["expected"], heard, sample["source"]))
            checks = {}
            turn = repaired.get((sample["start"], sample["end"]))
            if turn:
                local = dict(turn, start=0.)
                local.pop("tts_recovery_evidence", None)
                mode = editor.assemble_dub_verification.set(True)
                try:
                    try:
                        editor.verified_dub_words(path, local, hi-lo, recognizer, False, verification_mode="alignment")
                    except editor.DubVerificationError:
                        filtered = path.with_name("isolated-speech.wav")
                        media.ffmpeg("-i", str(path), "-af", "highpass=f=85,lowpass=f=7600,acompressor=threshold=0.18:ratio=2",
                                     str(filtered))
                        editor.verified_dub_words(filtered, local, hi-lo, recognizer, False, verification_mode="alignment")
                        checks["audio_recheck"] = "band_limited_v1"
                except editor.DubVerificationError as error:
                    raise media.EditError(f"Произношение восстановленной реплики не подтвердилось в финальном миксе около {lo:.2f} с.") from error
                finally:
                    editor.assemble_dub_verification.reset(mode)
                matches = True
                checks["acoustic_evidence"] = local["tts_recovery_evidence"]["acoustics"]
            alternate_heard = ""
            if not matches:
                alternative_path = editor.dub_verifier_path() or editor.cached_dub_verifier()
                if alternative_path:
                    alternate = editor._dub_verifier(alternative_path)
                    if alternate.provenance("ru", False)["model"] != recognizer.provenance("ru", False)["model"]:
                        rows, _, _ = alternate.transcribe(str(path), vad_filter=False)
                        alternate_heard = " ".join(row["text"] for row in rows)
                        matches = (verified_entity_reading(
                            sample["display_text"], sample["expected"], alternate_heard, sample["canonical_text"],
                            sample["audible_forms"], sample["entity_forms"]) if "display_text" in sample
                            else equivalent_reading(sample["expected"], alternate_heard, sample["source"]))
            verdict = final_mix_verdict(sample["expected"], heard, alternate_heard,
                                        measured_turns.get(sample["start"]), equivalent=matches, source=sample["source"])
            if verdict == "source_conflict":
                raise media.EditError(f"Смысл перевода в финальном миксе требует сверки с оригиналом на {lo:.2f} с.")
            if verdict == "critical_conflict":
                raise media.EditError(f"Две проверки финального микса обнаружили расхождение числа или отрицания на {lo:.2f} с.")
            if verdict == "inconclusive" and measurements is not None:
                raise media.EditError(f"Разборчивость и содержание финального микса требуют проверки на {lo:.2f} с.")
            evidence.append(dict(**sample, heard=heard, vad_spans=[[round(lo+a, 3), round(lo+b, 3)] for a,b in activity],
                                 alternate_heard=alternate_heard, status=verdict, **checks))
    return {"version": 5, "time_reference": "output_s", "samples": evidence,
            "asr": recognizer.provenance("ru", False) if evidence else None}


def fit_take(render, line, lead, **options):
    """Try the same PCM in verified free space before asking for a shorter line."""
    from .twitch_editor import DubVerificationError
    from .dub_recovery import CachedTakeUnavailable

    try:
        return render(line, **options)
    except DubVerificationError as error:
        if not lead or error.timing_status != TIMING_REVIEW:
            raise
        shifted = dict(line, start=round(line["start"]-lead, 6))
        try:
            return render(shifted, **dict(options, cache_only=True))
        except CachedTakeUnavailable:
            raise error


def restore_wording(turn, block, receipt):
    """Prefer the full, previously approved translation when a timed take exists."""
    text = receipt.get("delivered_text")
    if not (text and receipt.get("status") == "verified" and receipt.get("block_id") == block["id"]
            and turn.get("translation_id") == block["id"] and block.get("compact_dub_repaired")
            and not block.get("manual_text") and block.get("coverage_status") == "equivalent"
            and block.get("translated_text") == text == block.get("previous_adaptation")
            and turn.get("russian") == block.get("adapted_text") and text != turn["russian"]):
        return False
    block.update(adapted_text=text, compact_dub_repaired=False, saved_compact_text=turn["russian"])
    turn.update(russian=text)
    return True


def clause_spacing(turn, gaps, clip_start, limit, valleys):
    """Fit a long verified reading by extending only measured clause breaks."""
    span = turn.get("source_span") or {}
    words = turn.get("heard_words") or []
    if (not valleys or not words or span.get("first_token") is None or not turn.get("tts_seconds")
            or turn.get("coverage_status") not in {"equivalent", "human_verified"}):
        return None
    start = turn["start"]
    last = words[-1]["end"]
    rate = max(.85, .85/turn.get("tempo", 1.))
    target = next((b for a,b in gaps if abs(a-start-last) < .004 and b <= span["end"]-clip_start+.003), None)
    if target is None or rate >= 1:
        return None
    needed = target-start-last/rate-(SPEECH_GAP_SECONDS-.15)
    delay = min(.28, needed)
    capacity = sum(seconds for _,seconds in valleys)
    if needed <= delay or needed > capacity+delay or start+turn["tts_seconds"]/rate+needed+.08 > limit:
        return None
    return rate, delay, [(s, (needed-delay)*seconds/capacity) for s,seconds in valleys]


def clause_valleys(path, turn):
    with wave.open(str(path),"rb") as wav:
        if wav.getsampwidth()!=2 or wav.getnchannels()!=1:
            return []
        rate = wav.getframerate()
        samples = np.frombuffer(wav.readframes(wav.getnframes()),dtype="<i2").astype(float)/32768
    valleys = []
    words = turn.get("heard_words", [])
    for left,right in zip(words,words[1:]):
        if not left["word"].rstrip().endswith((",",".","!","?","—",";")):
            continue
        span = right["start"]-left["end"]
        if not 0 <= span < .4:
            continue
        width = int(.025*rate)
        candidates = [(np.mean(samples[i:i+width]**2),i) for i in range(
            max(0,int((left["end"]-.075)*rate)),min(len(samples)-width,int((right["start"]+.05)*rate)),rate//200)]
        if not candidates:
            continue
        power,idx = min(candidates)
        if power < 10**(-3.8):
            middle = idx+width//2
            cut = middle+int(np.argmin(abs(samples[middle:middle+rate//200])))
            valleys.append((cut/rate, min(1.,1.32-span/.85) if power < 1e-5 else .35))
    return valleys


def spaced_plans(source, timeline, parts, start, duration, ad_at):
    gaps = uncovered_speech(source, timeline)
    existing = set()
    for i, rate, delay in plan_tail_stretch(source, timeline, start, duration, ad_at):
        existing.add(i)
        yield i, rate, delay, []
    for i, turn in enumerate(timeline):
        if not gaps or i in existing or not turn.get("heard_words") or not turn.get("tts_seconds"):
            continue
        if not any(abs(a-turn["start"]-turn["heard_words"][-1]["end"]) < .004 for a,_ in gaps):
            continue
        limit = timeline[i+1]["start"] if i+1 < len(timeline) else duration
        if ad_at is not None and turn["start"] < ad_at:
            limit = min(limit,ad_at)
        plan = clause_spacing(turn,gaps,start,limit,clause_valleys(parts[i]["path"],turn))
        if plan:
            yield i, *plan


def space_pcm(path, target, pauses, speed):
    with wave.open(str(path),"rb") as src:
        params = src.getparams()
        audio = src.readframes(params.nframes)
    stride = params.nchannels*params.sampwidth
    for cut, seconds in reversed(pauses):
        at = round(cut*params.framerate)*stride
        audio = audio[:at]+bytes(round(seconds*speed*params.framerate)*stride)+audio[at:]
    with wave.open(str(target),"wb") as dest:
        dest.setparams(params)
        dest.writeframes(audio)
