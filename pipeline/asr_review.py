"""Local ASR evidence. VAD proposes intervals, it cannot establish that words were spoken."""
import json
from math import isfinite
from pathlib import Path
import re
import wave

from .speech_integrity import tokens, write_json
from . import speech_obligation as obligations
from .speech_obligation import adjudicate
from .twitch_media import ASR_SAMPLE_RATE, EditError

VERSION = "asr-review-v3"
VAD = dict(threshold=.35, speech_pad_ms=0, min_silence_duration_ms=220, min_speech_duration_ms=150)
MAX_RETRIES = 3
MAX_RETRY_SECONDS = 24


class ReviewRequired(EditError):
    """A clip needs human verification before replacing its original speech."""


class SpeechRows(list):
    def __init__(self, rows, review):
        super().__init__(rows)
        self.review = review


def detect(samples):
    from faster_whisper.vad import VadOptions, get_speech_timestamps
    return [(row["start"]/ASR_SAMPLE_RATE, row["end"]/ASR_SAMPLE_RATE)
            for row in get_speech_timestamps(samples, VadOptions(**VAD))]


def _union(spans):
    result = []
    for lo, hi in sorted(spans):
        if hi <= lo:
            continue
        if result and lo <= result[-1][1]:
            result[-1] = (result[-1][0], max(hi, result[-1][1]))
        else:
            result.append((lo, hi))
    return result


def _duration(spans):
    return round(sum(hi-lo for lo, hi in _union(spans)), 3)


def _coverage(rows):
    result = []
    for row in rows:
        words = row.get("words", [])
        if not words:
            result.append((row["start"], row["end"]))
        else:
            result.extend((w["start"], w["end"]) for w in words)
    return _union(result)


def _gaps(regions, rows):
    covered = _coverage(rows)
    for lo, hi in regions:
        matching = [(a,b) for a,b in covered if a < hi and b > lo]
        if not matching:
            yield lo, hi
            continue
        cursor = lo
        # Allow small ASR/VAD alignment jitter at edges. Preserve internal
        # gaps where VAD still sees sustained activity.
        for a,b in matching:
            if a-cursor > (.4 if cursor == lo else .65):
                yield cursor, a
            cursor = max(cursor, b)
        if hi-cursor > .4:
            yield cursor, hi


def _valid_rows(rows, samples):
    length = len(samples)/ASR_SAMPLE_RATE
    def valid(lo, hi):
        return isfinite(lo) and isfinite(hi) and 0 <= lo < hi <= length + .04
    result = []
    invalid_timing = []
    for row in rows:
        if not tokens(row["text"]):
            continue
        lo, hi = row["start"], row["end"]
        if not valid(lo, hi):
            invalid_timing.append((0., length))
            continue
        hi = min(length, hi)
        if hi <= lo:
            invalid_timing.append((max(0., length-.04), length))
            continue
        if not samples[max(0, int(lo*ASR_SAMPLE_RATE)-320):round(hi*ASR_SAMPLE_RATE)+320].any():
            continue
        words = []
        for word in row.get("words", []):
            a, b = word["start"], word["end"]
            if (valid(a, b) or 0 <= a == b <= length) and b > lo-.04 and a < hi+.04 and a < length:
                words.append(dict(word, end=min(b, length)))
            else:
                invalid_timing.append((lo, hi))
        if words and tokens(" ".join(w["word"] for w in words)) != tokens(row["text"]):
            invalid_timing.append((lo, hi))
            words = []
        result.append(dict(row, end=hi, words=words))
    return sorted(result, key=lambda row: row["start"]), invalid_timing


def _issue(lo, hi, offset, reason):
    return dict(source_start=round(offset+lo, 3), source_end=round(offset+hi, 3),
                status="NEEDS_ASR_REVIEW", reason=reason)


def failure(start, end, reason, *, attempts=0, language=None):
    return SpeechRows([], dict(status="retryable_failure", attempts=attempts, language=language,
                               vad_seconds=0, confirmed_seconds=0, segment_only=0,
                               intervals=[_issue(0, end-start, start, reason)]))


def inspect(path, start, language, vad_filter, read, *, detected_language, retry=True):
    from faster_whisper.audio import decode_audio
    samples = decode_audio(str(path))
    length = len(samples)/ASR_SAMPLE_RATE
    if not length:
        return failure(start, start, "empty_audio", language=language)
    regions = detect(samples)
    attempts = 1
    try:
        raw = read(path, language, vad_filter=vad_filter)
    except RuntimeError:
        return failure(start, start+length, "recognizer_error", attempts=attempts, language=language)
    detected = language or detected_language()
    rows, invalid = _valid_rows(raw, samples)
    supported = []
    unsupported = []
    for row in rows:
        if any(lo-.18 < row["end"] and hi+.18 > row["start"] for lo, hi in regions):
            supported.append(row)
        else:
            issue = _issue(row["start"], row["end"], start, "asr_without_vad")
            unsupported.append(dict(issue, alternatives=[row["text"]]))
    rows = supported
    alternatives = []
    if retry:
        gaps = sorted(_gaps(regions, rows), key=lambda pair: pair[1]-pair[0], reverse=True)
        with wave.open(str(path), "rb") as wav:
            for index, (lo, hi) in enumerate(gaps[:MAX_RETRIES]):
                lo_sample = max(0, int((lo-.45)*ASR_SAMPLE_RATE))
                hi_sample = min(len(samples), int((min(hi, lo+MAX_RETRY_SECONDS)+.45)*ASR_SAMPLE_RATE))
                shift = lo_sample/ASR_SAMPLE_RATE
                subset = path.with_name(f"retry-{index}.wav")
                wav.setpos(lo_sample)
                with wave.open(str(subset), "wb") as out:
                    out.setparams(wav.getparams())
                    out.writeframes(wav.readframes(hi_sample-lo_sample))
                attempts += 1
                try:
                    # Short bounded window, independent language detection, no further VAD removal.
                    raw = read(subset, None, vad_filter=False)
                except RuntimeError:
                    alternatives.append(_issue(lo, hi, start, "retry_failed"))
                    continue
                extra_rows, _ = _valid_rows(raw, samples[lo_sample:hi_sample])
                for extra in extra_rows:
                    words = [dict(w, start=w["start"]+shift, end=w["end"]+shift) for w in extra["words"]]
                    a, b = extra["start"]+shift, extra["end"]+shift
                    # Do not replace a known line, accept prompt repetitions, or infer word
                    # times from segment-only retries. Keep ambiguous text available for review.
                    overlaps = any(r["start"] < b-.05 and r["end"] > a+.05 for r in rows)
                    centered = lo <= (a+b)/2 <= hi
                    if centered and _timed_retry(extra) and not overlaps:
                        row = dict(extra, start=a, end=b, words=words)
                        rows.append(row)
                    elif centered and not overlaps:
                        alternatives.append(dict(_issue(lo, hi, start, "unconfirmed_retry"),
                                                 alternative=extra["text"]))
    rows.sort(key=lambda row: row["start"])
    issues = unsupported
    for lo, hi in _gaps(regions, rows):
        issue = _issue(lo, hi, start, "vad_without_asr")
        for option in alternatives:
            if option["source_start"] < issue["source_end"] and option["source_end"] > issue["source_start"]:
                issue["reason"] = option["reason"]
                if option.get("alternative"):
                    issue.setdefault("alternatives", []).append(option["alternative"])
        issues.append(issue)
    issues.extend(_issue(lo, hi, start, "invalid_asr_timing") for lo, hi in _union(invalid))
    return SpeechRows(rows, dict(status="uncertain" if issues else "success" if rows else "no_speech_confirmed",
                                 attempts=attempts, language=detected,
                                 vad_seconds=_duration(regions), confirmed_seconds=_duration(_coverage(rows)),
                                 segment_only=sum(not row["words"] for row in rows), intervals=issues,
                                 vad_spans=_absolute(regions, start),
                                 confirmed_spans=_absolute(_coverage(rows), start)))


def _timed_retry(row):
    words = row.get("words", [])
    return (len(words) >= 2 and tokens(" ".join(w["word"] for w in words)) == tokens(row["text"]) and
            all(w.get("probability", 0.) >= .7 and w["end"] > w["start"] for w in words))


def confirm_boundary_agreement(original, retry, offset, start, end, retry_start):
    """Two word-timed reads agree on the neighbors of a short VAD discrepancy."""
    if not 0 < end-start <= .7 or retry.review["status"] != "success":
        return False
    words = [w for row in original for w in row.get("words", []) if tokens(w["word"])]
    left = next((w for w in reversed(words) if 0 <= start-offset-w["end"]+.002 <= .15), None)
    right = next((w for w in words if 0 <= w["start"]-end+offset+.002 <= .15), None)
    if not left or not right:
        return False
    alternate = [w for row in retry for w in row.get("words", []) if tokens(w["word"])]
    pairs = [(a, b) for a, b in zip(alternate, alternate[1:])
             if tokens(a["word"]) == tokens(left["word"]) and tokens(b["word"]) == tokens(right["word"])
             and a.get("probability", 0) >= .8 and b.get("probability", 0) >= .8
             and abs(a["end"]+retry_start-start) <= .45 and abs(b["start"]+retry_start-end) <= .45]
    if len(pairs) != 1:
        return False
    a, b = pairs[0]
    # At least one alternate word reaches into the interval. The downstream
    # VAD gap rule must already have accepted this independent contextual read.
    return a["end"]+retry_start > start+.025 or b["start"]+retry_start < end-.025


def confirm_contextual_coverage(original, alternate, offset, start, end):
    """Reconcile a short VAD edge when a complete independent read heard the same six words."""
    if alternate.review["status"] not in {"success", "uncertain"} or not 0 < end-start <= .7:
        return False
    if any(issue["source_start"] < end and issue["source_end"] > start
           for issue in alternate.review.get("intervals", [])):
        return False
    lo, hi = start-offset, end-offset
    words = [word for row in original for word in row.get("words", []) if tokens(word["word"])]
    left = [word for word in words if lo-2 <= word["end"] <= lo+.02][-3:]
    right = [word for word in words if hi-.02 <= word["start"] <= hi+2][:3]
    if len(left) != 3 or len(right) != 3 or lo-left[-1]["end"] > .25 or right[0]["start"]-hi > .30:
        return False
    anchor = left + right
    expected = [tokens(word["word"]) for word in anchor]
    neighborhood = [word for row in alternate for word in row.get("words", [])
                    if lo-3 <= word["start"] < hi+3 and tokens(word["word"])]
    matching = 0
    for index in range(len(neighborhood)-5):
        part = neighborhood[index:index+6]
        if [tokens(word["word"]) for word in part] != expected:
            continue
        if all(word.get("probability", 0.) >= .8 and abs(word["end"]-old["end"]) <= .55
               for word, old in zip(part, anchor, strict=True)):
            matching += 1
    return matching == 1


def corroborated_context_words(original, primary, alternate, clip_start, window_start, start, end):
    """Use timed words from one model only when another one confirms their text."""
    candidate = merge_verified_retry(original, alternate, clip_start, start, end, retry_start=window_start)
    if candidate is None:
        return None
    new = [row for row in candidate if row not in original]
    text = tokens(" ".join(row["text"] for row in new))
    if not text:
        return None
    primary_words = [word for row in primary for word in row.get("words", [])
                     if start <= window_start + (word["start"] + word["end"]) / 2 < end
                     and tokens(word["word"])]
    if (primary_words and all(word.get("probability", 0.) >= .75 for word in primary_words)
            and tokens(" ".join(word["word"] for word in primary_words)) == text):
        return candidate
    # A text-only retry can corroborate a multiword phrase. Timings still come
    # from the independent model with word boundaries and validated VAD support.
    if len(text) >= 2 and any(
        issue["source_start"] < end and issue["source_end"] > start
        and any(tokens(value) == text for value in [*issue.get("alternatives", []), issue.get("alternative", "")])
        for issue in primary.review.get("intervals", [])
    ):
        return candidate
    return None


def fuse_source_words(original, issue, clip_start, window_start, readings, zip_readings=(), captions=(),
                      alignments=()):
    """Combine timed agreement without voting repeatedly for channels of one model."""
    lo, hi = issue["source_start"], issue["source_end"]
    hits = []
    for model, family, variant, rows in readings:
        for row in rows:
            for word in row.get("words", []):
                key = tokens(word.get("word", ""))
                a, b = word["start"]+window_start, word["end"]+window_start
                score = word.get("probability", 0.)
                if (len(key) == 1 and score >= .80 and b > a and lo <= (a+b)/2 < hi
                        and any(min(y, b)-max(x, a) >= min(.06, (b-a)/2)
                                for x, y in rows.review.get("vad_spans", []))):
                    hits.append(dict(key=key[0], word=word["word"], start=a, end=b, confidence=score,
                                     model=model, family=family, audio_variant=variant))

    def same_slot(a, b):
        common = min(a["end"], b["end"])-max(a["start"], b["start"])
        return common >= .54*min(a["end"]-a["start"], b["end"]-b["start"]) and abs(
            a["start"]-b["start"]) <= .24

    aligned_hits = [dict(start=entry["word"]["start"]+window_start, end=entry["word"]["end"]+window_start,
                         key=tokens(entry["word"]["word"])[0], input=entry) for entry in alignments
                    if len(tokens(entry["word"]["word"])) == 1 and entry["word"]["end"] > entry["word"]["start"]]

    candidates = []
    occupied = [(clip_start+row["start"], clip_start+row["end"]) for row in original]
    for hit in sorted(hits, key=lambda h: (-h["confidence"], h["start"])):
        a, b = hit["start"], hit["end"]
        if a < clip_start or any(x < b-.012 and y > a+.012 for x, y in occupied):
            continue
        related = [word for word in hits if same_slot(hit, word)]
        matching = {word["model"]: word for word in sorted(related, key=lambda h: h["confidence"])
                    if word["key"] == hit["key"]}
        if any(word["key"] != hit["key"] and word["confidence"] >= .86 for word in related):
            continue
        if any(word["key"] != hit["key"] and same_slot(hit, word) for word in aligned_hits):
            continue
        zip_matches = [dict(model=model, family="zipformer", audio_variant=variant,
                            source_video_s=word["start"]+window_start)
                       for model, variant, reading in zip_readings for word in reading["words"]
                       if tokens(word["word"]) == [hit["key"]]
                       and abs(word["start"]+window_start-a) <= .24]
        caption_matches = [word for word in captions if tokens(word["word"]) == [hit["key"]]
                           and abs(word["source_video_s"]-a) <= .19]
        acoustic_agreement = sum(word["confidence"] >= .89 for word in matching.values()) >= 2
        if not ((hit["confidence"] >= .87 and zip_matches)
                or (acoustic_agreement and (caption_matches or hit["confidence"] >= .96))):
            continue
        candidates.append(dict(word=hit["word"], start=round(a-clip_start, 4), end=round(b-clip_start, 4),
                               probability=hit["confidence"], evidence=dict(
                                   time_reference="source_video_s", acoustic=list(matching.values()),
                                   zipformer=zip_matches, captions=caption_matches)))
        occupied.append((a, b))
    for span in aligned_hits:
        entry = span["input"]
        word = entry["word"]
        a, b = span["start"], span["end"]
        if (not lo <= (a+b)/2 < hi or a < clip_start
                or any(x < b-.012 and y > a+.012 for x, y in occupied)):
            continue
        if (any(hit["key"] != span["key"] and hit["confidence"] >= .88 and same_slot(span, hit) for hit in hits)
                or any(hit["key"] != span["key"] and same_slot(span, hit) for hit in aligned_hits)):
            continue
        if not any(x < b and y > a for _, _, _, rows in readings for x, y in rows.review.get("vad_spans", [])):
            continue
        candidates.append(dict(word=word["word"].lower(), start=round(a-clip_start, 4),
                               end=round(b-clip_start, 4), evidence=dict(
                                   time_reference="window_relative_s", window_start=window_start,
                                   forced_alignment=entry)))
        occupied.append((a, b))
    if not candidates:
        return None
    lines = []
    for word in sorted(candidates, key=lambda w: w["start"]):
        if lines and word["start"]-lines[-1][-1]["end"] <= .04:
            lines[-1].append(word)
        else:
            lines.append([word])
    new = [dict(start=words[0]["start"], end=words[-1]["end"], words=words,
                text=" ".join(w["word"].strip() for w in words),
                timing_evidence="word_evidence_fusion_v1") for words in lines]
    remaining = [interval for interval in original.review["intervals"] if interval is not issue]
    rows = sorted([*original, *new], key=lambda row: row["start"])
    known = obligations.words(rows, clip_start)
    events = list(original.review.get("acoustic_events", []))
    residuals = []
    covered = _absolute(_coverage(new), clip_start)
    for span in obligations.difference(issue.get("residual_spans", [[lo, hi]]), covered):
        proof = None
        if not obligations.hypotheses(issue) and obligations.anchors(span, known):
            decoded = [(model, obligations.words(reading, window_start)) for model, _, _, reading in readings]
            proof = obligations.boundary(span, known, decoded, captions)
        if proof:
            events.append(proof)
        else:
            residuals.append(span)
    if residuals:
        remaining.append(obligations.residual(issue, residuals))
    spans = _coverage(rows)
    return SpeechRows(rows, dict(original.review, status="uncertain" if remaining else "success",
                                 intervals=remaining, acoustic_events=events, confirmed_seconds=_duration(spans),
                                 confirmed_spans=_absolute(spans, clip_start)))


def corroborated_timed_subset(original, primary, alternate, clip_start, window_start, start, end,
                             *, source_captions=()):
    """Add a corroborated timed phrase, keeping all unaccounted time."""
    def hits(rows):
        variants = []
        for row in rows:
            words = [w for w in row.get("words", []) if tokens(w["word"])
                     and start-.04 <= w["start"]+window_start
                     and w["end"]+window_start <= end+.04 and w["end"] > w["start"]]
            if words:
                variants.append(words)
        return variants

    candidates = []
    for words in hits(alternate):
        key = tokens(" ".join(w["word"] for w in words))
        if len(key) < 2 or min(word.get("probability", 0.) for word in words) < .82:
            continue
        lo, hi = words[0]["start"]+window_start, words[-1]["end"]+window_start
        if not all(any(a < word["end"]+window_start and b > word["start"]+window_start
                       for a, b in alternate.review.get("vad_spans", [])) for word in words):
            continue
        matches = [other for other in hits(primary)
                   if tokens(" ".join(w["word"] for w in other)) == key and len(other) == len(words)
                   and all(abs(a["start"]-b["start"]) <= .24 and abs(a["end"]-b["end"]) <= .24
                           and a.get("probability", 0.) >= .82 for a, b in zip(other, words))]
        caption_matches = 0
        if not matches and source_captions and len(key) == len(words):
            nearby = [item for item in source_captions
                      if lo-.28 <= item["source_video_s"] <= hi+.28 and tokens(item["word"])]
            for index in range(len(nearby)-len(key)+1):
                sequence = nearby[index:index+len(key)]
                if (tokens(" ".join(item["word"] for item in sequence)) == key
                        and all(abs(a["source_video_s"]-(b["start"]+window_start)) <= .27
                                for a, b in zip(sequence, words, strict=True))):
                    caption_matches += 1
        if len(matches) + caption_matches == 1 and start <= lo < hi <= end:
            candidates.append((lo, hi, words))
    if len(candidates) != 1:
        return None
    lo, hi, words = candidates[0]
    if any(row["start"] < hi-clip_start and row["end"] > lo-clip_start for row in original):
        return None
    shift = window_start-clip_start
    fitted = [dict(w, start=round(w["start"]+shift, 3), end=round(w["end"]+shift, 3)) for w in words]
    line = dict(start=fitted[0]["start"], end=fitted[-1]["end"], words=fitted,
                text=" ".join(w["word"].strip() for w in fitted),
                timing_evidence="timed_phrase_with_source_caption_or_two_asr" if source_captions
                else "two_asr_timed_phrase")
    pending = [row for row in original.review["intervals"]
               if (row["source_start"], row["source_end"]) != (start, end)]
    pending.extend(_issue(a-clip_start, b-clip_start, clip_start, "vad_without_asr")
                   for a, b in ((start, lo), (hi, end)) if b-a > .08)
    rows = sorted([*original, line], key=lambda row: row["start"])
    spans = _coverage(rows)
    return SpeechRows(rows, dict(original.review, status="uncertain" if pending else "success", intervals=pending,
                                 confirmed_seconds=_duration(spans), confirmed_spans=_absolute(spans, clip_start)))


def corroborate_cloud_segment(original, local, segments, clip_start, window_start, start, end):
    """Use segment-level cloud evidence to corroborate locally timed words."""
    repaired = merge_verified_retry(original, local, clip_start, start, end, retry_start=window_start)
    if repaired is None:
        return None
    words = [word for row in repaired if row not in original for word in row["words"]]
    expected = tokens(" ".join(word["word"] for word in words))
    lo = clip_start + words[0]["start"] - window_start
    hi = clip_start + words[-1]["end"] - window_start
    nearby = [segment for segment in segments if lo - .35 <= segment["start"] < hi + .35
              and tokens(segment["text"])]
    matches = 0
    for index, beginning in enumerate(nearby):
        if abs(beginning["start"] - lo) > .35:
            continue
        collected = []
        last_end = beginning["start"]
        for segment in nearby[index:]:
            if segment["start"] - last_end > .45 or segment["end"] > hi + .35:
                break
            collected.extend(tokens(segment["text"]))
            if collected != expected[:len(collected)]:
                break
            last_end = segment["end"]
            if collected == expected:
                matches += abs(last_end - hi) <= .35
                break
    return repaired if matches == 1 else None


def cross_checked_cloud_words(original, primary, alternate, segments, clip_start, window_start, start, end,
                              *, source_captions=()):
    """Materialize a phrase heard by both local models when only Fish could time it."""
    if primary is alternate:
        return None

    def readings(local):
        return {tuple(tokens(text)) for row in local.review.get("intervals", [])
                if row["source_start"] < end and row["source_end"] > start
                for text in [*row.get("alternatives", []), row.get("alternative", "")]
                if len(tokens(text)) >= 2}

    primary_readings, alternate_readings = readings(primary), readings(alternate)
    agreed = primary_readings & alternate_readings
    caption_words = [word for item in source_captions if start-.4 <= item["source_video_s"] <= end+.4
                     for word in tokens(item["word"])]
    if caption_words:
        contiguous = f" {' '.join(caption_words)} "
        agreed.update(reading for reading in primary_readings | alternate_readings
                      if f" {' '.join(reading)} " in contiguous)
    if not agreed:
        return None
    pieces = [segment for segment in segments if len(tokens(segment["text"])) == 1
              and start-.035 <= segment["start"] + window_start < end
              and segment["start"] < segment["end"] <= end-window_start+.035]
    matches = []
    for index in range(len(pieces)):
        for length in {len(words) for words in agreed}:
            phrase = pieces[index:index+length]
            if tuple(word for piece in phrase for word in tokens(piece["text"])) in agreed and all(
                    -.02 <= b["start"] - a["end"] <= .55 for a, b in zip(phrase, phrase[1:])):
                matches.append(phrase)
    if len(matches) != 1:
        return None
    shift = window_start - clip_start
    words = [dict(word=item["text"], start=round(item["start"]+shift, 3),
                  end=round(item["end"]+shift, 3)) for item in matches[0]]
    lo, hi = words[0]["start"], words[-1]["end"]
    if lo < 0 or any(row["start"] < hi and row["end"] > lo for row in original):
        return None
    line = dict(start=lo, end=hi, words=words, text=" ".join(word["word"].strip() for word in words),
                timing_evidence=("fish-word-segments-with-source-captions" if source_captions
                                 else "fish-word-segments-two-local-readings"))
    issues = [row for row in original.review["intervals"]
              if (row["source_start"], row["source_end"]) != (start, end)]
    issues.extend(_issue(a, b, clip_start, "vad_without_asr") for a, b in
                  _gaps([(start-clip_start, end-clip_start)], [line]))
    rows = sorted([*original, line], key=lambda row: row["start"])
    spans = _coverage(rows)
    return SpeechRows(rows, dict(original.review, status="uncertain" if issues else "success", intervals=issues,
                                 confirmed_seconds=_duration(spans), confirmed_spans=_absolute(spans, clip_start)))


NONLEXICAL_EVENT = re.compile(r"\[(?:sound (?:of (?:fighting|breaking glass)|effect)|"
                              r"(?:painful )?groan(?:ing)?|clack noise|rustling noise)\]", re.I)


def corroborate_short_nonlexical_gap(primary, alternate, cloud, window_start, issue):
    """Accept a short acoustic gap with matching lexical context and no disputed words."""
    start, end = issue["source_start"], issue["source_end"]
    if (not .12 <= end-start <= .7 or issue["reason"] != "vad_without_asr"
            or not NONLEXICAL_EVENT.search(cloud["text"])):
        return False
    lo, hi = start-window_start, end-window_start
    segments = [segment for segment in cloud["segments"] if tokens(segment["text"])]
    if any(segment["start"] < hi-.04 and segment["end"] > lo+.04 for segment in segments):
        return False
    anchors = []
    for local in (primary, alternate):
        if any(row["source_start"] < end and row["source_end"] > start
               and (row.get("alternatives") or row.get("alternative")) for row in local.review["intervals"]):
            return False
        words = [word for row in local for word in row.get("words", []) if tokens(word["word"])]
        if any(word["start"] < hi-.04 and word["end"] > lo+.04 for word in words):
            return False
        left = [word for word in words if lo-2.5 <= word["end"] <= lo+.04][-3:]
        if (len(left) != 3 or lo-left[-1]["end"] > .65
                or min(word.get("probability", 0) for word in left) < .8):
            return False
        anchors.append([word for item in left for word in tokens(item["word"])])
    cloud_words = [word for segment in segments if lo-2.5 <= segment["end"] <= lo+.04
                   for word in tokens(segment["text"])]
    return bool(cloud_words) and anchors[0] == anchors[1] == cloud_words[-len(anchors[0]):]


def confirm_contextual_tail(original, primary, alternate, clip_start, window_start, start, end):
    """Corroborate a short VAD tail after the same complete sentence in both reads."""
    if not .12 <= end - start <= .65:
        return False
    anchors = [word for row in original for word in row.get("words", [])
               if tokens(word["word"]) and start - 1.8 <= clip_start + word["end"] <= start + .03][-3:]
    if len(anchors) != 3 or start - (clip_start + anchors[-1]["end"]) > .09:
        return False
    expected = [tokens(word["word"]) for word in anchors]
    sentence_endings = 0
    for context in (primary, alternate):
        if any(row["source_start"] < end and row["source_end"] > start
               for row in context.review["intervals"]):
            return False
        words = [word for row in context for word in row.get("words", []) if tokens(word["word"])]
        matches = [words[index:index+3] for index in range(len(words)-2)
                   if [tokens(word["word"]) for word in words[index:index+3]] == expected
                   and sum(word.get("probability", 0.) >= .9 for word in words[index:index+3]) >= 2
                   and all(word.get("probability", 0.) >= .8
                           and abs(window_start + word["end"] - clip_start - anchor["end"]) <= .19
                           for word, anchor in zip(words[index:index+3], anchors, strict=True))]
        if len(matches) != 1:
            return False
        last = matches[0][-1]
        last_end = window_start + last["end"]
        if abs(last_end - start) > .10 or any(
                word["end"] > last["end"] and window_start + word["start"] < end + .12 for word in words):
            return False
        trailing = [(lo, hi) for lo, hi in context.review.get("vad_spans", []) if lo < end and hi > start]
        if len(trailing) != 1:
            return False
        speech_start, speech_end = trailing[0]
        if not (speech_start < last_end and speech_end <= end and speech_end - last_end <= .4):
            return False
        sentence_endings += last["word"].rstrip().endswith((".", "!", "?"))
    return sentence_endings > 0


def confirmed_next_section_cut(original, primary, alternate, clip_start, window_start, gap_start, clip_end):
    """Confirm a clipped opening marker without deleting or inventing a full word."""
    def words(rows):
        return [word for row in rows for word in row.get("words", []) if tokens(word["word"])]

    tail = words(original)[-2:]
    if len(tail) != 2 or not tail[-1]["word"].strip().endswith((".", "!", "?")):
        return False
    for rows in (primary, alternate):
        context = words(rows)
        for index, marker in enumerate(context[2:-1], start=2):
            digit = context[index+1]
            previous = context[index-2:index]
            if (tokens(marker["word"]) != ["number"]
                    or tokens(digit["word"]) not in [[n] for n in "one two three four five six seven eight nine ten".split()]
                    or [tokens(w["word"]) for w in previous] != [tokens(w["word"]) for w in tail]):
                continue
            onset, finish = marker["start"] + window_start, marker["end"] + window_start
            if (0 < clip_end-onset <= .12 and finish > clip_end+.025
                    and digit["start"]+window_start >= clip_end
                    and .25 <= onset-(previous[-1]["end"]+window_start) <= .8
                    and abs(previous[-1]["end"]+window_start-gap_start) <= .15
                    and abs(tail[-1]["end"]+clip_start-gap_start) <= .12
                    and min(w.get("probability",0) for w in (*previous,marker,digit)) >= .8):
                break
        else:
            return False
    return True


def confirmed_sentence_boundary(original, primary, alternate, window_start, gap_start, clip_end):
    """Independent reads place the next sentence on the other side of a short cut."""
    if not 0 < clip_end - gap_start <= .7:
        return False

    def words(rows):
        return [word for row in rows for word in row.get("words", []) if tokens(word["word"])]

    previous = words(original)[-2:]
    if len(previous) != 2:
        return False
    expected = [tokens(word["word"]) for word in previous]
    next_words = []
    for rows in (primary, alternate):
        if any(row["source_start"] < clip_end and row["source_end"] > gap_start
               for row in rows.review["intervals"]):
            return False
        found = []
        evidence = words(rows)
        for index in range(2, len(evidence) - 1):
            left, last, first, following = evidence[index-2:index+2]
            last_end = last["end"] + window_start
            onset, finish = first["start"] + window_start, first["end"] + window_start
            if ([tokens(left["word"]), tokens(last["word"])] == expected
                    and last["word"].rstrip().endswith((".", "!", "?"))
                    and abs(last_end - gap_start) <= .25
                    and onset - last_end >= .199
                    and clip_end - .18 <= onset <= clip_end + .12
                    and finish >= clip_end + .07
                    and following["start"] + window_start >= clip_end
                    and min(w.get("probability", 0) for w in (left, last, first, following)) >= .8):
                found.append((tokens(first["word"]), tokens(following["word"])))
        if len(found) != 1:
            return False
        next_words.append(found[0])
    return next_words[0] == next_words[1]


def merge_verified_retry(original, retry, offset, start, end, *, retry_start=None):
    """Keep accepted lines; a retry can fill a gap but cannot erase or overwrite a line."""
    if end-start > MAX_RETRY_SECONDS:
        return None
    if retry.review["status"] != "success":
        target_unresolved = any(issue["source_start"] < end and issue["source_end"] > start
                                for issue in retry.review.get("intervals", []))
        if retry_start is None or retry.review["status"] != "uncertain" or target_unresolved:
            return None
    if not any((issue["source_start"], issue["source_end"]) == (start, end)
               for issue in original.review["intervals"]):
        return None
    new = []
    shift = (start if retry_start is None else retry_start)-offset
    for row in retry:
        if retry_start is None and not _timed_retry(row):
            continue
        words = [dict(w, start=w["start"]+shift, end=w["end"]+shift) for w in row.get("words", [])]
        if retry_start is not None:
            words = [w for w in words if start <= offset+(w["start"]+w["end"])/2 < end
                     and any(a < w["end"]+offset and b > w["start"]+offset
                             for a, b in retry.review.get("vad_spans", []))]
        if not words or (retry_start is not None and
                         any(w.get("probability", 0.) < .7 or w["end"] <= w["start"] for w in words)):
            continue
        lo = words[0]["start"] if retry_start is not None else row["start"]+shift
        hi = words[-1]["end"] if retry_start is not None else row["end"]+shift
        if not any(a < hi+offset and b > lo+offset for a, b in retry.review.get("vad_spans", [])):
            continue
        if any(r["start"] < hi and r["end"] > lo for r in [*original, *new]):
            continue
        text = " ".join(w["word"].strip() for w in words) if retry_start is not None else row["text"]
        new.append(dict(row, start=lo, end=hi, words=words, text=text))
    if not new or list(_gaps([(start-offset, end-offset)], new)):
        return None
    issues = [issue for issue in original.review["intervals"]
              if (issue["source_start"], issue["source_end"]) != (start, end)]
    rows = sorted([*original, *new], key=lambda row: row["start"])
    spans = _coverage(rows)
    return SpeechRows(rows, dict(original.review, status="uncertain" if issues else "success", intervals=issues,
                                 attempts=original.review["attempts"]+retry.review["attempts"],
                                 confirmed_seconds=_duration(spans), confirmed_spans=_absolute(spans, offset)))


def _absolute(spans, start):
    return [(round(start+lo, 3), round(start+hi, 3)) for lo, hi in spans]


def summary(reviews):
    return dict(attempts=sum(r["attempts"] for r in reviews), reviewed_windows=len(reviews),
                vad_seconds=_duration([span for r in reviews for span in r.get("vad_spans", [])]),
                confirmed_seconds=_duration([span for r in reviews for span in r.get("confirmed_spans", [])]),
                needs_review=sum(len(r["intervals"]) for r in reviews),
                segment_only=sum(r.get("segment_only", 0) for r in reviews))


def read_cache(path):
    try:
        saved = json.loads(path.read_text())
        return SpeechRows(saved["rows"], saved["review"])
    except (FileNotFoundError, ValueError, KeyError, TypeError):
        return None


def cache_identity(provenance, fingerprint, start, end):
    return [VERSION, provenance, fingerprint, start, end, VAD, MAX_RETRIES, MAX_RETRY_SECONDS]


def cached(path: Path, start, end, generate, *, language=None, refresh=False):
    previous = read_cache(path)
    if not refresh and previous is not None and previous.review["status"] != "retryable_failure":
        return previous
    try:
        rows = generate()
    except EditError:
        rows = failure(start, end, "audio_extraction_failed")
    if not isinstance(rows, SpeechRows):
        # Valid external providers/test doubles may supply segment-level text.
        rows = SpeechRows(rows, dict(status="success" if rows else "no_speech_confirmed", attempts=0,
            vad_seconds=0., confirmed_seconds=_duration([(r["start"],r["end"]) for r in rows]),
            intervals=[], segment_only=sum(not r.get("words") for r in rows), language=language))
    if previous and rows.review["status"] == "retryable_failure":
        return SpeechRows(previous, dict(rows.review, intervals=previous.review["intervals"] + rows.review["intervals"]))
    write_json(path, dict(rows=rows, review=rows.review))
    return rows


def blocks_dubbing(clip, *, automatic):
    if clip.get("speech_reviewed"):
        return False
    return bool((clip.get("asr_review") or {}).get("intervals") or (not automatic and clip.get("speech_warnings")))


def untracked_phrases(reading, start, end, pending):
    """A second decode inside a gap may see dialogue the full-clip VAD missed."""
    candidates = []
    proposals = [(start+r["start"], start+r["end"], r["text"], r.get("words", [])) for r in reading
                 if any(a < start+r["end"] and b > start+r["start"]
                        for a, b in reading.review.get("vad_spans", []))]
    proposals.extend((r["source_start"], r["source_end"], text, [])
                     for r in reading.review.get("intervals", []) for text in obligations.hypotheses(r))
    for lo, hi, text, timed in proposals:
        if not tokens(text):
            continue
        span = [round(max(start, lo), 3), round(min(end, hi), 3)]
        tracked = [*pending, *candidates]
        if any(r["source_start"] < hi and r["source_end"] > lo and
               any(tokens(old) == tokens(text) for old in obligations.hypotheses(r)) for r in tracked):
            continue
        occupied = _union(r.get("event_bounds", obligations.bounds(r)) for r in tracked)
        gaps = list(obligations.difference([span], occupied))
        if timed:
            gaps = [gap for gap in gaps if any(tokens(w["word"]) and
                    gap[0] <= start+(w["start"]+w["end"])/2 < gap[1] for w in timed)]
        if not gaps:
            continue
        proposal = dict(_issue(span[0]-start, span[1]-start, start, "unconfirmed_retry"),
                        context_alternative=text, context_bounds=span, origin="gap_second_read",
                        timed_novel_word=bool(timed))
        candidates.append(obligations.residual(proposal, gaps))
    return candidates


def warnings(review):
    messages = {
        "vad_without_asr": "Возможная речь не подтверждена Whisper. Прослушайте исходник.",
        "asr_without_vad": "Whisper предложил текст без подтверждения VAD. Это может быть тихая речь или ложное распознавание.",
        "unconfirmed_retry": "Повторное распознавание не подтвердило слова.",
        "retry_failed": "Локальный повтор Whisper завершился ошибкой.",
        "invalid_asr_timing": "Часть временных меток Whisper выходит за допустимые границы.",
        "audio_extraction_failed": "Не удалось извлечь звуковую дорожку.",
        "recognizer_error": "Whisper не завершил распознавание.",
        "empty_audio": "Извлечённая звуковая дорожка пуста.",
    }
    return [dict(r, message=messages[r["reason"]]) for r in (review or {}).get("intervals", [])]
