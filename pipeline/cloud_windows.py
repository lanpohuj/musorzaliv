"""Batch unresolved English source events, including later discoveries on a resumed clip.

All ranges here are source_video_s. Fish returns window_relative_s. Never use
a successful HTTP response or the absence of tokens to mark speech as covered.
"""
import math
from .river_analysis_state import RiverAnalysisStop
from .fish_source_review import _validate
from . import asr_review, twitch_editor as editor, twitch_media as media


def plan(clip, intervals):
    """Share padded context between nearby events without sending the whole recording."""
    groups = []
    for event in sorted(intervals, key=lambda e:e["source_start"]):
        lo = max(clip["start"], round(event["source_start"] - 4., 3))
        hi = min(clip["end"], round(event["source_end"] + 4., 3))
        if hi <= lo or hi-lo > 40:
            continue
        if groups and lo <= groups[-1][1] and hi-groups[-1][0] <= 40:
            groups[-1][1] = max(hi,groups[-1][1])
            groups[-1][2].append(event["event_id"])
        else:
            groups.append([lo,hi,[event["event_id"]]])
    return groups


def _cached(folder, fingerprint):
    for path in sorted(folder.glob("fish-asr-*.json")):
        data = editor.read_json(path)
        if not isinstance(data,dict):
            continue
        proof = data.get("provenance")
        if not (isinstance(proof,list) and len(proof) >= 6 and
                proof[:3] == [editor.FISH_ASR_MODEL, fingerprint, "en"]
                and path.name == f"fish-asr-{editor.stable_id(proof)}.json"
                and all(isinstance(v,(float,int)) and math.isfinite(v) for v in proof[3:5])
                and proof[3] < proof[4] and isinstance(data.get("segments"),list)):
            continue
        try:
            _validate(data, proof[4]-proof[3])
        except media.EditError:
            continue
        yield dict(data, cache_name=path.name)


def masked_dialogue(rows, start, available):
    """Cut out the loud surrounding sentences only if Fish missed a known word.

    These are ASR inputs, not edits to the export. Keep original sentence
    boundaries as anchors, even if more fused words arrive on a later pass.
    """
    from .speech_integrity import tokens
    anchors = [r for r in rows if len(tokens(r["text"])) >= 4 and not r.get("timing_evidence")]
    for left,right in zip(anchors,anchors[1:]):
        lo,hi = round(start+left["end"],3),round(start+right["start"],3)
        if not 1.5 <= hi-lo <= 30:
            continue
        ids = [e["event_id"] for e in rows.review["intervals"]
               if e["source_start"] < hi and e["source_end"] > lo]
        if not ids:
            continue
        readings = [w for w in available if w["provenance"][3] < lo and w["provenance"][4] > hi
                    and w["provenance"][5:7] == ["context","verbatim-v1"]]
        if not readings or any(w["provenance"][3:6] == [lo,hi,"context"] for w in available):
            continue
        known = [w for w in asr_review.obligations.words(rows,start)
                 if lo <= w["start"] < w["end"] <= hi and tokens(w["word"])]
        if any(not any(tokens(seg["text"]) == tokens(word["word"]) and
                       abs(w["provenance"][3]+seg["start"]-word["start"]) < .35
                       for w in readings for seg in w["segments"]) for word in known):
            yield lo,hi,ids


def review(rows, clip, source, folder, fingerprint, records, *, dispatch, recover,
           budget, cache_only=False, stopped=lambda:False):
    base = rows.cache_name
    available = list(_cached(folder, fingerprint))
    attempts = [attempt for row in records.values() for attempt in row.get("attempts", [])]
    # First assembly has local context reads but no operation history yet.
    initial = editor.read_json(folder/"source-context-review.json") or {}
    if (initial.get("source_sha256") == fingerprint
            and initial.get("clip_bounds") == [clip["start"],clip["end"]]):
        for item in initial.get("intervals", []):
            bounds = item.get("context_bounds")
            reads = [dict(model=model,cache=name) for model,name in
                     zip(item.get("asr",[]),item.get("context_cache",[])) if model.get("model")]
            if bounds and reads:
                variant = dict(provenance=dict(source_sha256=fingerprint,bounds=bounds),asr=reads)
                attempts.append(dict(evidence=dict(context_bounds=bounds,variants=[variant])))
    ledger = dict(rows.review.get("fish_review") or {})

    def pending(ids):
        return [i for i in rows.review["intervals"] if i["event_id"] in ids]

    def evaluate(ids):
        nonlocal rows
        for issue in pending(ids):
            lo, hi = issue["source_start"], issue["source_end"]
            windows = [w for w in available if w["provenance"][3] < hi and w["provenance"][4] > lo]
            if not windows:
                continue
            nearby = []
            for attempt in attempts:
                evidence = attempt.get("evidence") or {}
                bounds = evidence.get("context_bounds") or evidence.get("bounds")
                if bounds and (bounds[0] >= hi or bounds[1] <= lo):
                    continue
                nearby.append(attempt)
            updated, proof = recover(rows, issue, clip["start"], windows, folder=folder,
                                     fingerprint=fingerprint, attempts=nearby)
            eid = issue["event_id"]
            entry = dict(ledger.get(eid, {}))
            if rows is not updated:
                changes = entry.setdefault("recoveries", [])
                if proof not in changes:
                    entry["recoveries"] = [*changes, proof]
            entry.update(bounds=[lo,hi], time_reference="source_video_s",
                         caches=sorted(w["cache_name"] for w in windows), decision=proof)
            ledger[eid] = entry
            rows = updated

    evaluate({i["event_id"] for i in rows.review["intervals"]})
    for lo,hi,ids in plan(clip,rows.review["intervals"]):
        for variant in ("context","vocals"):
            active = pending(ids)
            if not active or cache_only or budget is None or stopped():
                break
            def covered(event):
                return any(w["provenance"][5:7] == [variant,"verbatim-v1"] and
                           w["provenance"][3] <= event["source_start"] and
                           w["provenance"][4] >= event["source_end"] for w in available)
            if all(covered(e) for e in active):
                continue
            try:
                response = dispatch(source,folder,fingerprint,lo,hi,language="en",
                                    cache_only=False,variant=variant)
            except RiverAnalysisStop:
                raise
            except (media.EditError, OSError) as error:
                for event in active:
                    ledger.setdefault(event["event_id"], {})["error"] = type(error).__name__
                # A marker protects a lost response. Do not pay for a replacement.
                break
            if response is None:
                break
            available.append(response)
            evaluate(ids)
    if not cache_only and budget is not None:
        for lo,hi,ids in masked_dialogue(rows,clip["start"],available):
            if stopped():
                break
            try:
                response = dispatch(source,folder,fingerprint,lo,hi,language="en",
                                    cache_only=False,variant="context")
            except RiverAnalysisStop:
                raise
            except (media.EditError, OSError) as error:
                for eid in ids:
                    ledger.setdefault(eid, {})["error"] = type(error).__name__
                continue
            if response:
                available.append(response)
                evaluate(ids)
    if available and attempts:
        from .cloud_consensus import restore_prefixes, restore_turn_edges
        for handler in (restore_prefixes, restore_turn_edges):
            rows, changes = handler(rows,clip["start"],available,folder=folder,
                                    fingerprint=fingerprint,attempts=attempts)
            if changes:
                retries = rows.review.get("automatic_retries", [])
                rows.review["automatic_retries"] = [*retries,dict(method=handler.__name__,changes=changes)]
    if ledger and rows.review.get("fish_review") != ledger:
        rows = asr_review.SpeechRows(rows,dict(rows.review,fish_review=ledger))
    rows.cache_name = base
    return rows
