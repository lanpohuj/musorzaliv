"""One review obligation per original speech event. All persisted times are source_video_s."""
import re
from collections import defaultdict
from pathlib import Path

from .speech_integrity import tokens, RUSSIAN_CARDINAL_TOKENS

NUMBERS = {"zero", "one", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty",
           "ninety", "hundred", "thousand", "million", "billion", *RUSSIAN_CARDINAL_TOKENS}


def facts(text):
    from .translation_coverage import EN_NEGATIVE, RU_NEGATIVE, EN_COUNTS
    return dict(negations=[m[0] for exp in (EN_NEGATIVE, RU_NEGATIVE, re.compile(r"\bno\b", re.I))
                           for m in exp.finditer(text)],
                numbers=[t for t in tokens(text) if t in NUMBERS or t in EN_COUNTS or any(c.isdigit() for c in t)])


def bounds(issue):
    return [issue["source_start"], issue["source_end"]]


def event_id(span):
    from .twitch_editor import stable_id
    return stable_id([*span, None])


def hypotheses(issue):
    return list(dict.fromkeys(text for text in [*issue.get("alternatives", []), issue.get("alternative"),
                                                 issue.get("context_alternative")] if text))


def residual(issue, spans):
    """Retain every unexplained sample without scheduling one job per sample run."""
    root = issue.get("event_bounds", bounds(issue))
    return dict(issue, source_start=spans[0][0], source_end=spans[-1][1],
                event_bounds=root, event_id=issue.get("event_id") or event_id(root), residual_spans=spans)


def difference(spans, covered):
    for lo, hi in spans:
        cursor = lo
        for a, b in covered:
            if a >= hi:
                break
            if a > cursor:
                yield [cursor, a]
            cursor = max(cursor, b)
        if cursor < hi:
            yield [cursor, hi]


def words(rows, offset):
    return sorted((dict(word=w["word"], start=round(w["start"] + offset, 3),
                        end=round(w["end"] + offset, 3), probability=w.get("probability"),
                        speaker=row.get("speaker"), role=row.get("role"))
                   for row in rows for w in row.get("words", []) if tokens(w["word"])),
                  key=lambda w: w["start"])


def anchors(span, known):
    lo, hi = span
    left = [w for w in known if w["end"] == lo]
    right = [w for w in known if w["start"] == hi]
    return [left[0], right[0]] if len(left) == len(right) == 1 else []


def boundary(span, known, readings, captions=(), *, require_pair=False):
    """Require matching adjacent lexical anchors and independent coverage inside the gap."""
    pair = anchors(span, known)
    if not pair:
        return None
    lo, hi = span
    expected = [tokens(w["word"]) for w in pair]
    supporting = set()
    for model, decoded in readings:
        for w in decoded:
            if (w["start"] < hi and w["end"] > lo and tokens(w["word"]) not in expected
                    and ((w.get("probability") or 0) >= .7 or any(facts(w["word"]).values()))):
                return None
        for a, b in zip(decoded, decoded[1:]):
            if ([tokens(a["word"]), tokens(b["word"])] == expected
                    and min(a.get("probability") or 0, b.get("probability") or 0) >= .8
                    and a["start"] < lo and b["end"] > hi
                    and a["end"] < pair[1]["end"] and b["start"] > pair[0]["start"]
                    and a["end"] >= b["start"]):
                supporting.add(model)
    if not supporting:
        return None
    near = [c for c in captions if pair[0]["start"]-.1 <= c["source_video_s"] < pair[1]["end"]]
    if any(lo <= c["source_video_s"] < hi and tokens(c["word"]) not in expected for c in near):
        return None
    if any([tokens(a["word"]), tokens(b["word"])] == expected
           and abs(a["source_video_s"]-pair[0]["start"]) <= .19
           and abs(b["source_video_s"]-pair[1]["start"]) <= .19 for a, b in zip(near, near[1:])):
        supporting.add("source_captions")
    if require_pair and len(supporting) < 2:
        return None
    return dict(bounds=span, category="covered_word_boundary", status="nonessential_confirmed",
                anchors=pair, corroboration=sorted(supporting))


def cached_readings(attempts, folder, fingerprint):
    from .asr_review import read_cache

    if not folder or not fingerprint:
        return
    seen = set()
    for attempt in attempts:
        for variant in attempt.get("evidence", {}).get("variants", []):
            proof = variant.get("provenance") or {}
            if proof.get("source_sha256") != fingerprint or not proof.get("bounds"):
                continue
            for item in variant.get("asr", []):
                filename = item.get("cache") or ""
                if filename in seen or not re.fullmatch(r"asr-review-[a-f0-9]{20}\.json", filename):
                    continue
                seen.add(filename)
                rows = read_cache(Path(folder) / filename)
                if rows is not None and rows.review.get("status") in {"success","uncertain"}:
                    yield item["model"]["model"], words(rows, proof["bounds"][0])


def obligation(span, decision, reason, *, known=(), alternatives=(), evidence=(), context=(), identity=None):
    required = {"significant_speech": True, "nonlexical": False, "covered_word_boundary": False,
                "segmentation_error": False, "nonessential_speech": False}.get(decision)
    text = " ".join(w["word"] for w in known)
    speakers = {w.get("speaker") for w in known}
    roles = {w.get("role") for w in known}
    return dict(event_id=identity or event_id(span), bounds=span, time_reference="source_video_s",
                signal_source=reason, alternatives=list(alternatives), confirmed_words=list(known),
                semantic_facts=facts(text),
                speaker=next(iter(speakers)) if len(speakers)==1 else None,
                role=next(iter(roles)) if len(roles)==1 else None,
                lexical_probability=None, probability_reason="no_calibrated_event_estimator",
                substantial_content=required, context=list(context), acoustic_evidence=list(evidence),
                uncertainty=required is None, requires_translation=required, requires_dubbing=required,
                decision=decision, reason=reason)


def adjudicate(transcript, clip_start, records=None, *, folder=None, fingerprint=None):
    """Migrate legacy splits using observed parentage, never arbitrary temporal proximity."""
    from .asr_review import SpeechRows, _union

    review = transcript.review
    known = words(transcript, clip_start)
    events = list(review.get("acoustic_events", []))
    parents = [retry["bounds"] for retry in review.get("automatic_retries", [])
               if retry.get("bounds") and (retry.get("result") == "partially_resolved"
                 or retry.get("method") in {"fuse_timed_words_v1", "align_timed_decoder_hypotheses_v1"})]
    groups = defaultdict(list)
    for issue in review.get("intervals", []):
        lo, hi = bounds(issue)
        parent = issue.get("event_bounds") or next(
            (p for p in parents if p[0] <= lo and hi <= p[1]), [lo,hi])
        groups[tuple(parent)].append(issue)
    obligations = []
    pending = []
    for group, parts in groups.items():
        root = list(group)
        eid = parts[0].get("event_id") or event_id(root)
        previous = {k for p in parts for k in p.get("prior_event_ids", [])}
        previous.update(event_id(bounds(p)) for p in parts if not p.get("event_id") and bounds(p) != root)
        spans = [list(x) for x in _union(span for p in parts for span in p.get("residual_spans", [bounds(p)]))]
        options = list(dict.fromkeys(text for p in parts for text in hypotheses(p)))
        rows = [r for r in (records or {}).values() if r.get("stage") == "source_speech"
                and r.get("segment_id") in previous | {eid}]
        attempts = [a for row in rows for a in row.get("attempts", []) if a.get("executed", bool(a.get("evidence")))]
        evidence = [r["operation_id"] for r in rows]
        captions = [c for a in attempts for c in a.get("evidence", {}).get("source_captions", [])]
        readings = None
        disputed = []
        for span in spans:
            if not options and any(e.get("bounds") == span and e.get("status") == "nonessential_confirmed"
                                   and e.get("category") in {"digital_silence","quiet_boundary",
                                       "corroborated_nonlexical_event","covered_word_boundary"} for e in events):
                continue
            if not options and anchors(span, known):
                if readings is None:
                    readings = list(cached_readings(attempts, folder, fingerprint))
                proof = boundary(span, known, readings, captions, require_pair=True)
                if proof:
                    events.append(proof)
                    continue
            disputed.append(span)
        if not disputed:
            continue
        event = residual(dict(parts[0], event_bounds=root, event_id=eid), disputed)
        event["prior_event_ids"] = sorted(previous)
        if options:
            event["alternatives"] = options
        pending.append(event)
        context = [w for w in known if root[0] - 1 <= w["end"] and w["start"] <= root[1] + 1]
        confirmed = [w for w in context if root[0] < w["end"] and w["start"] < root[1]]
        exhausted = rows and all(row["status"] in {"blocked","superseded"} for row in rows)
        decision = "unresolved" if exhausted else "requires_recovery"
        obligations.append(obligation(root, decision, event["reason"], known=confirmed, alternatives=options,
                                      evidence=evidence, context=context, identity=eid))
    for event in events:
        if event.get("status") == "nonessential_confirmed":
            category = event["category"]
            decision = "covered_word_boundary" if category == "covered_word_boundary" else "nonlexical"
            obligations.append(obligation(event["bounds"], decision, category, evidence=[event]))
    for row in transcript:
        span = [round(clip_start+row[k],3) for k in ("start","end")]
        confirmed = words([row], clip_start)
        obligations.append(obligation(span, "significant_speech", row.get("timing_evidence","source_asr"),
                                      known=confirmed, context=[row["text"]]))
    result = dict(review, intervals=pending, obligations=obligations, acoustic_events=events)
    if review.get("intervals") and not pending:
        result["status"] = "success" if transcript else "no_speech_confirmed"
    if result == review:
        return transcript
    updated = SpeechRows(transcript, result)
    if hasattr(transcript, "cache_name"):
        updated.cache_name = transcript.cache_name
    return updated
