"""Build clip-relative speech evidence and preserve PCM across timing edits."""
from pathlib import Path
import re
import wave

import numpy as np

QA_VERSION = 26
MAX_TEMPO = 1.30
MIN_TEMPO = .84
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


def speech_seconds(spans, start, end):
    return sum(max(0., min(hi, end) - max(lo, start)) for lo, hi in spans)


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


def redistribute_pauses(path, heard, spare, *, include_clauses=False):
    """Extend at most three existing quiet breaks inside a dense source turn."""
    with wave.open(str(path)) as src:
        params = src.getparams()
        frames = np.frombuffer(src.readframes(src.getnframes()), dtype="<i2")
    rate = params.framerate
    words = [word for row in heard for word in row["words"]]
    spacers = []
    for left, right in zip(words, words[1:]):
        gap = right["start"]-left["end"]
        punctuation = left["word"].rstrip()
        sentence = gap >= .09 and punctuation.endswith((".", "!", "?", ";", "…"))
        clause = include_clauses and gap >= .16 and punctuation.endswith(",")
        if not (sentence or clause):
            continue
        lo, hi = round(left["end"]*rate), round(right["start"]*rate)
        guard = round(.012 * rate)
        points = range(max(guard, lo + guard), min(len(frames) - guard, hi - guard) + 1, guard)
        if not len(points):
            continue
        peak, at = min((int(np.max(np.abs(frames[at-guard:at+guard].astype(np.int32)))), at) for at in points)
        if peak <= 160:
            spacers.append((at, .42 if sentence else .32))
    spacers = spacers[:3]
    if not spacers:
        return heard, []
    # Keep natural sentence breaks below a perceptible extra half second.
    share = int(spare*rate)//len(spacers)
    if share < round(.06*rate):
        return heard, []
    pads = [(at, min(round(limit*rate), share)) for at, limit in spacers]
    with wave.open(str(path), "wb") as dst:
        dst.setparams(params)
        lo = 0
        for at, count in pads:
            dst.writeframesraw(frames[lo:at].tobytes())
            dst.writeframesraw(bytes(count*2))
            lo = at
        dst.writeframesraw(frames[lo:].tobytes())

    def shift(seconds):
        return seconds + sum(count for at, count in pads if at/rate <= seconds)/rate

    shifted = [{**row, "words": [{**word, "start": shift(word["start"]), "end": shift(word["end"])}
                                 for word in row["words"]]} for row in heard]
    return shifted, [[at/rate, count/rate] for at, count in pads]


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
                and min(left["end"]-left["start"], right["end"]-right["start"]) < .9
                and 0 <= right["start"]-left["end"] <= .45 and right["end"]-left["start"] <= 12
                and (split is None or not left["start"] < split < right["end"]))

    delivery = []
    for index, turn in enumerate(turns):
        previous = delivery[-1] if delivery else None
        following = turns[index+1] if index+1 < len(turns) else None
        bridge = turn["english"].rstrip().endswith("?") and turn["end"]-turn["start"] < .9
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


def source_tail_gap(spoken, source, close_at):
    words = spoken.get("heard_words", [])
    if not words:
        return 0.
    end = spoken["start"] + words[-1]["end"]
    return max((min(hi, close_at)-end for lo, hi in source if lo <= end < min(hi, close_at)), default=0.)


def pace_trailing_gap(raw_seconds, tempo, slot_seconds, active_seconds):
    """Use modest extra slowdown only when a long source speech tail would be left uncovered."""
    if tempo > 1 or active_seconds < .8*slot_seconds or slot_seconds-raw_seconds/tempo < 1.38:
        return tempo
    desired = slot_seconds-1.10
    return max(.80, min(tempo, raw_seconds/desired))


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


def final_speech_windows(timeline):
    """Three word-aligned samples on the MP4 clock, including any ad offset."""
    words = sorted((turn["output_slot_start"]+word["start"], turn["output_slot_start"]+word["end"], word["word"])
                   for turn in timeline for word in turn.get("heard_words", []))
    if not words:
        return []
    picks = []
    middle = (words[0][0] + words[-1][1])/2
    nearest = min(words, key=lambda word: abs((word[0] + word[1])/2-middle))
    for center in (words[0][0], (nearest[0] + nearest[1])/2, words[-1][1]):
        sample = [word for word in words if word[0] >= center-2.9 and word[1] <= center+2.9]
        if sample:
            window = dict(start=sample[0][0], end=sample[-1][1], expected=" ".join(word[2] for word in sample))
            if window not in picks:
                picks.append(window)
    return picks


def inspect_final_speech(mp4, work, timeline, duration, recognizer):
    from tempfile import TemporaryDirectory
    from faster_whisper.audio import decode_audio
    from . import asr_review, twitch_media as media
    from .speech_integrity import same_unsubtitled_speech

    evidence = []
    with TemporaryDirectory(dir=work, prefix="final-speech-") as folder:
        path = Path(folder) / "sample.wav"
        for sample in final_speech_windows(timeline):
            lo, hi = max(0., sample["start"]-.15), min(duration, sample["end"]+.15)
            media.ffmpeg("-ss", str(lo), "-i", str(mp4), "-t", str(hi-lo), "-vn",
                         "-ar", str(media.ASR_SAMPLE_RATE), "-ac", "1", "-c:a", "pcm_s16le", str(path))
            samples = decode_audio(str(path))
            if not samples.size or np.max(np.abs(samples)) < .005:
                raise media.EditError(f"В финальном MP4 отсутствует ожидаемая речь около {lo:.2f} с.")
            activity = asr_review.detect(samples)
            rows = recognizer.read(path, "ru", vad_filter=False)
            heard = " ".join(row["text"] for row in rows)
            evidence.append(dict(**sample, heard=heard, vad_spans=[[round(lo+a, 3), round(lo+b, 3)] for a,b in activity],
                                 status="equivalent" if same_unsubtitled_speech(sample["expected"], heard) else "inconclusive"))
    return {"version": 1, "time_reference": "output_s", "samples": evidence,
            "asr": recognizer.provenance("ru", False) if evidence else None}
