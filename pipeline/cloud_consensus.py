"""Correlate source-time Fish segments with independent, sample-bound local reads."""
import math
import re

from . import asr_review as ar, speech_obligation as ob
from .speech_integrity import tokens


def _cloud(window, fingerprint, language):
    """A single Fish response is one witness, even across overlapping windows."""
    proof = window.get("provenance")
    if not isinstance(proof, (list,tuple)) or len(proof) < 5 or list(proof[1:3]) != [fingerprint,language]:
        return []
    start,end = proof[3:5]
    if not all(isinstance(t,(float,int)) and math.isfinite(t) for t in (start,end)) or end <= start:
        return []
    if not isinstance(window.get("text", ""), str) or not isinstance(window.get("segments"), list):
        return []
    if re.search(r"(\[[^\]]+\](?:\s*\[[^\]]+\]){0,3}\s*)\1{2}",window.get("text","")):
        return []
    words = []
    for segment in window.get("segments",[]):
        if not isinstance(segment, dict):
            return []
        lo,hi = segment.get("start"),segment.get("end")
        if (not all(isinstance(t,(float,int)) and math.isfinite(t) for t in (lo,hi))
                or not 0 <= lo <= hi <= end-start+.1 or not isinstance(segment.get("text"),str)):
            return []
        words.append(dict(word=segment["text"],start=round(start+lo,3),end=round(start+hi,3)))
    return words


def _critical(text):
    return any(ob.facts(text).values()) or bool(set(tokens(text)) & {"one","once","neither","nor","no"})


def _matches(a,b):
    return (tokens(a["word"]) == tokens(b["word"]) and abs(a["start"]-b["start"]) <= .2
            and abs(a["end"]-b["end"]) <= .25 and min(a["end"],b["end"]) > max(a["start"],b["start"]))


def _conflict(seq, others):
    for w in others:
        if (seq[0]["start"] <= (w["start"]+w["end"])/2 < seq[-1]["end"]
                and (_critical(w["word"]) or (w.get("probability",1) or 0) >= .85)
                and not any(_matches(w,a) for a in seq)):
            return True
    return False


def _contains(decoded, sequence, *, minimum=0.):
    n = len(sequence)
    return any(all((b.get("probability", 1.) or 0) >= minimum and _matches(a, b)
                   for a, b in zip(sequence, decoded[i:i+n]))
               for i in range(len(decoded)-n+1))


def _agreed(local, windows, lo, hi):
    """Prefer the longest corroborated phrase, preserving exact local timings."""
    candidates = []
    for model, words in local:
        for i in range(len(words)-1):
            seq = []
            for w in words[i:]:
                if (not lo <= w["start"] < w["end"] <= hi
                        or seq and not 0 <= w["start"]-seq[-1]["end"] <= .04
                        or (w.get("probability") or 0) < .6):
                    break
                seq.append(w)
                if len(seq) < 2:
                    continue
                proofs = [window["provenance"] for window, cloud in windows if _contains(cloud, seq)]
                if not proofs:
                    break
                models = {name for name, decoded in local
                          if name != model and _contains(decoded, seq, minimum=.35)}
                if not models:
                    break
                candidates.append((tuple(seq), dict(models=sorted(models | {model}), cloud=proofs,
                                                     time_reference="source_video_s")))
    return sorted(candidates, key=lambda c: (-len(c[0]), -min(w["probability"] for w in c[0])))


def _missing_fact(seq, issue):
    text = " ".join(w["word"] for w in seq)
    for alternative in ob.hypotheses(issue):
        for values in ob.facts(alternative).values():
            if any(tokens(fact) != [] and not set(tokens(fact)) <= set(tokens(text)) for fact in values):
                return True
    return False


def _effect(span, known, local, zip_words, windows, attempts, fingerprint):
    """A sound-effect tag must sit at the matching end of a known word, with
    independent local boundary, acoustic and negative lexical checks."""
    lo,hi = span
    if hi-lo > .7 or any(lo <= w["start"] < hi for w in zip_words):
        return None
    left = [w for w in known if w["end"] == lo]
    if len(left) != 1:
        return None
    anchor = left[0]
    models = {name for name,words in local if any(_matches(w,anchor) and (w.get("probability") or 0) >= .90
                                                  for w in words)}
    if len(models)<2 or any(w["start"]<hi and w["end"]>lo and not _matches(w,anchor)
                            for _,words in local+windows for w in words):
        return None
    for window,cloud in windows:
        for a,b in zip(cloud,cloud[1:]):
            if not (_matches(a,anchor) and lo-.08 <= a["end"] <= min(lo+.12,hi) and hi <= b["start"] <= hi+1.):
                continue
            expression = (r"\b"+re.escape(a["word"].strip(".,!?"))+r"\b[.!?]*\s+\[sound effect\]"
                          r"(?:\s*(?:<\|speaker:\d+\|>|\[[^\]]+\]))*\s+"+re.escape(b["word"].strip(".,!?"))+r"\b")
            if len(re.findall(expression,window.get("text",""),re.I)) != 1:
                continue
            for attempt in attempts:
                for v in attempt.get("evidence",{}).get("variants",[]):
                    event = v.get("audio_events",{})
                    source = v.get("provenance",{})
                    if (source.get("source_sha256") != fingerprint or source.get("variant") != "original_mix"
                            or event.get("target") != span or event.get("status") != "observed"
                            or not event.get("audio") or source.get("audio_sha256") != event["audio"]):
                        continue
                    tags = {t["label"]:t["score"] for t in event.get("tags",{}).get("target",[])}
                    if tags.get("Music",0) >= .7 and tags.get("Speech",0) < .05:
                        return dict(category="corroborated_nonlexical_event",status="nonessential_confirmed",
                                    bounds=span,anchor=anchor,cloud=window["provenance"],models=sorted(models),
                                    audio=event["audio"],tags=tags)
    return None


def _caption_bridge(span, known, local, windows, onsets, attempts):
    """Fill a missing interior word only within the same anchored caption trigram."""
    lo, hi = span
    pair = ob.anchors(span, known)
    if not pair or pair[0]["word"].endswith((".", "?", "!")):
        return
    if any(_critical(w["word"]) and lo <= w["start"] < hi for w in onsets):
        return
    if any(_critical(w["word"]) and lo <= (w["start"] + w["end"])/2 < hi
           for _, seq in local + windows for w in seq):
        return
    support = {}
    for name, decoded in local:
        for left, middle, right in zip(decoded, decoded[1:], decoded[2:]):
            if not (_matches(left, pair[0]) and _matches(right, pair[1])
                    and min(left.get("probability") or 0, right.get("probability") or 0) >= .6
                    and (middle.get("probability") or 0) >= .8
                    and abs(middle["start"]-lo) <= .09 and lo < middle["end"] <= hi
                    and 0 <= middle["start"]-left["end"] <= .04
                    and 0 <= right["start"]-middle["end"] <= .04):
                continue
            support.setdefault(tuple(tokens(middle["word"])), []).append((name,middle))
    if len(support) != 1:
        return
    key, hits = next(iter(support.items()))
    models = sorted({name for name,_ in hits})
    w = max((item for _,item in hits),key=lambda item:item["probability"])
    if (len(models) < 2 or len(key) != 1 or _critical(w["word"]) or w["probability"] < .95
            or any(not _matches(w, item) for _,item in hits)
            or any(_conflict([w], decoded) for _,decoded in windows)):
        return
    expected = [pair[0], w, pair[1]]
    for attempt in attempts:
        cues = attempt["evidence"].get("source_captions", [])
        for i in range(len(cues)-2):
            triple = cues[i:i+3]
            if all(tokens(c["word"]) == tokens(item["word"])
                   and abs(c["source_video_s"]-item["start"]) <= .12
                   for c,item in zip(triple,expected)):
                proof = dict(method="caption_trigram",models=models,captions=triple,
                             time_reference="source_video_s",observed=[w["start"],w["end"]])
                yield [dict(w,start=max(lo,w["start"]),word=w["word"].strip())],proof
                return


def _phrase_joins(rows, offset, spans, local, windows, onsets, attempts):
    """Re-evaluate the preceding seam when a recovered word completes a phrase."""
    joins = {}
    for left, right, tail in zip(rows, rows[1:], rows[2:]):
        if not (left.get("words") and len(right.get("words", [])) == 1 and tail.get("words")
                and (tail["words"][0].get("evidence") or {}).get("method") == "caption_trigram"
                and left.get("timing_evidence") == right.get("timing_evidence") == "word_evidence_fusion_v1"
                and not left["text"].endswith((".", "!", "?"))):
            continue
        triple = ob.words([left,right,tail],offset)[-3:]
        if len(triple) != 3:
            continue
        lo,hi = triple[0]["end"],triple[1]["start"]
        if [lo,hi] not in spans or triple[1]["end"] != triple[2]["start"]:
            continue
        if (any(_critical(w["word"]) and lo <= w["start"] < hi for w in onsets)
                or any((lo <= (w["start"]+w["end"])/2 < hi and _critical(w["word"]))
                       or (lo <= w["start"] < w["end"] <= hi and tokens(w["word"]))
                       for _,seq in local+windows for w in seq)):
            continue
        models = set()
        for name,seq in local:
            for k in range(len(seq)-2):
                part = seq[k:k+3]
                if (all(_matches(x,y) for x,y in zip(triple,part))
                        and all(a["end"] == b["start"] for a,b in zip(part,part[1:]))
                        and part[0]["start"] < lo < hi < part[1]["end"]
                        and min(w.get("probability") or 0 for w in part) >= .5
                        and part[2]["probability"] >= .8):
                    models.add(name)
        if len(models) < 2:
            continue
        for attempt in attempts:
            cues = attempt["evidence"].get("source_captions", [])
            if any(all(tokens(c["word"]) == tokens(w["word"]) and abs(c["source_video_s"]-w["start"]) <= .12
                       for c,w in zip(cues[i:i+3],triple)) for i in range(len(cues)-2)):
                joins[right["start"]] = dict(category="segmentation",bounds=[lo,hi],
                    models=sorted(models),anchors=triple,previous_end=left["end"],time_reference="source_video_s")
                break
    return joins


def recover(transcript, issue, clip_start, windows, *, folder, fingerprint, attempts=()):
    language = transcript.review.get("language","en")
    valid = [(w,decoded) for w in windows if (decoded:=_cloud(w,fingerprint,language))]
    details = dict(valid_windows=len(valid),recovered=[],events=[])
    if not valid or issue not in transcript.review["intervals"]:
        return transcript, details
    attempts = [a for a in attempts if a.get("evidence")]
    captions = [dict(word=c["word"], start=c["source_video_s"]) for attempt in attempts
                for c in attempt["evidence"].get("source_captions", [])]
    local = list(ob.cached_readings(attempts,folder,fingerprint))
    zip_words = list(ob.cached_zip_words(attempts,folder,fingerprint))
    onsets = zip_words + captions
    known = ob.words(transcript,clip_start)
    spans = issue.get("residual_spans") or [ob.bounds(issue)]
    occupied = ar._absolute(ar._coverage(transcript),clip_start)
    additions,covered = [],[]
    for lo,hi in spans:
        if not ob.hypotheses(issue) and issue["reason"]=="vad_without_asr":
            effect = _effect([lo,hi],known,local,onsets,valid,attempts,fingerprint)
            if effect:
                covered.append([lo,hi])
                details["events"].append(effect)
                continue
        if not ob.hypotheses(issue):
            for seq,proof in _caption_bridge([lo,hi],known,local,valid,onsets,attempts):
                w, = seq
                if any(a < w["end"] and w["start"] < b for a,b in occupied+covered):
                    continue
                word = dict(w,start=round(w["start"]-clip_start,4),end=round(w["end"]-clip_start,4),evidence=proof)
                additions.append(dict(start=word["start"],end=word["end"],words=[word],text=w["word"],
                                      timing_evidence="word_evidence_fusion_v1"))
                details["recovered"].append(dict(bounds=[w["start"],w["end"]],text=w["word"],**proof))
                covered.append([w["start"],w["end"]])
        for seq,proof in _agreed(local,valid,lo,hi):
            start,end = seq[0]["start"],seq[-1]["end"]
            if (start < clip_start or _missing_fact(seq,issue)
                    or any(a<end and start<b for a,b in occupied+covered)
                    or any(_conflict(seq,decoded) for _,decoded in local+valid)
                    or any(start<=z["start"]<end and _critical(z["word"])
                           and not any(tokens(z["word"])==tokens(w["word"]) for w in seq) for z in onsets)):
                continue
            words = [dict(word=w["word"],start=round(w["start"]-clip_start,4),
                          end=round(w["end"]-clip_start,4),probability=w["probability"],evidence=proof)
                     for w in seq]
            text = " ".join(w["word"].strip() for w in words)
            additions.append(dict(start=words[0]["start"],end=words[-1]["end"],words=words,text=text,
                                  timing_evidence="word_evidence_fusion_v1"))
            details["recovered"].append(dict(bounds=[start,end],text=text,**proof))
            covered.append([start,end])
    rows = sorted([*transcript,*additions],key=lambda row:row["start"])
    if not ob.hypotheses(issue):
        joins = _phrase_joins(rows,clip_start,spans,local,valid,onsets,attempts)
        if joins:
            rows = [dict(row,phrase_join=joins[row["start"]]) if row["start"] in joins else row for row in rows]
            covered.extend(proof["bounds"] for proof in joins.values())
            details["events"].extend(joins.values())
    if not covered:
        return transcript,details
    residual = list(ob.difference(spans,ar._union(covered)))
    pending = list(transcript.review["intervals"])
    index = pending.index(issue)
    pending[index:index+1] = [ob.residual(issue,residual)] if residual else []
    coverage = ar._coverage(rows)
    review = dict(transcript.review,intervals=pending,status="uncertain" if pending else "success",
                  acoustic_events=[*transcript.review.get("acoustic_events",[]),*details["events"]],
                  confirmed_seconds=ar._duration(coverage),confirmed_spans=ar._absolute(coverage,clip_start))
    return ar.SpeechRows(rows,review), details


def restore_prefixes(transcript, clip_start, windows, *, folder, fingerprint, attempts=()):
    """Recover an omitted word immediately before a confirmed source-row onset.

    A recognizer can skip a word without triggering VAD review. Require exact
    paired word agreement, never moving the confirmed word to fit the prefix.
    """
    language = transcript.review.get("language", "en")
    valid = [(w, decoded) for w in windows if (decoded := _cloud(w, fingerprint, language))]
    if not valid:
        return transcript, []
    local = list(ob.cached_readings(attempts, folder, fingerprint))
    critical_onsets = [w for w in ob.cached_zip_words(attempts, folder, fingerprint) if _critical(w["word"])]
    critical_onsets.extend(dict(word=c["word"], start=c["source_video_s"]) for a in attempts
                            for c in a.get("evidence", {}).get("source_captions", []) if _critical(c["word"]))
    occupied = [(clip_start + row["start"], clip_start + row["end"]) for row in transcript]
    for issue in transcript.review["intervals"]:
        occupied.extend(issue.get("residual_spans") or [ob.bounds(issue)])
    rows, changes = list(transcript), []
    for i, row in enumerate(transcript):
        if not row.get("words") or abs(row["words"][0]["start"] - row["start"]) > .001:
            continue
        anchor = ob.words([row], clip_start)
        if not anchor or tokens(row["text"]) != [t for w in anchor for t in tokens(w["word"])]:
            continue
        first = anchor[0]
        head = first["start"]
        if not any(_matches(first, w) for _, decoded in valid for w in decoded[1:]):
            continue
        nearby = [(model, [w for w in decoded if head-1. <= w["start"] <= head+.06])
                  for model, decoded in local]
        for seq, proof in _agreed(nearby, valid, head-1., first["end"]+.08):
            if len(seq) != 2:
                continue
            prefix, tail = seq
            lo = prefix["start"]
            if (lo < clip_start or lo >= head or abs(prefix["end"]-head) > .04 or not _matches(first,tail)
                    or min(w["probability"] for w in seq) < .85
                    or any(lo < b and a < head-.001 for a,b in occupied)
                    or any(_conflict(seq, decoded) for _, decoded in local)
                    or any(lo <= z["start"] < head and tokens(z["word"]) != tokens(prefix["word"])
                           for z in critical_onsets)):
                continue
            # Additional Fish cuts can differ on duration. They must not put
            # incompatible words in the anchored pair, even with zero duration.
            keys = [tokens(w["word"]) for w in seq]
            if any(lo <= (z["start"]+z["end"])/2 < first["end"] and tokens(z["word"]) not in keys
                   for _, decoded in valid for z in decoded):
                continue
            leading = dict(word=prefix["word"], start=round(lo-clip_start,4), end=row["words"][0]["start"],
                           probability=prefix["probability"], evidence=proof)
            rows[i] = dict(row, start=leading["start"], words=[leading, *row["words"]],
                           text=leading["word"].strip()+" "+row["text"].strip())
            changes.append(dict(bounds=[lo,head], word=prefix["word"], anchor=first["word"], **proof))
            break
    if not changes:
        return transcript, []
    coverage = ar._coverage(rows)
    return ar.SpeechRows(rows, dict(transcript.review, confirmed_seconds=ar._duration(coverage),
                                    confirmed_spans=ar._absolute(coverage,clip_start))), changes


def restore_turn_edges(transcript, clip_start, windows, *, folder, fingerprint, attempts=()):
    """Restore two omitted words straddling a turn, preserving both known edges.

    Fish must supply the exact six-word context on both signal variants.
    Its word clocks can collapse under overlap, so only local aligned readings
    may supply timing. No alternative polarity or quantity is admissible.
    """
    local = list(ob.cached_readings(attempts, folder, fingerprint))
    known = ob.words(transcript, clip_start)
    cloud = [(w, _cloud(w, fingerprint, transcript.review.get("language","en"))) for w in windows]
    pending = list(transcript.review["intervals"])
    changes, additions = [], []
    for i in range(1,len(known)-2):
        lo,hi = known[i]["end"],known[i+1]["start"]
        if not 0 < hi-lo <= 1.5:
            continue
        issues = [e for e in pending if e["source_start"] < hi and e["source_end"] > lo]
        if len(issues) != 2 or any(ob.hypotheses(e) for e in issues):
            continue
        if any(_critical(w["word"]) and lo <= (w["start"]+w["end"])/2 < hi
               for _,seq in local+cloud for w in seq):
            continue
        if any(lo <= c["source_video_s"] < hi and _critical(c["word"])
               for attempt in attempts for c in attempt.get("evidence",{}).get("source_captions",[])):
            continue
        pairs = []
        for model,decoded in local:
            for k in range(len(decoded)-5):
                seq = decoded[k:k+6]
                if not (all(_matches(x,y) for x,y in zip(known[i-1:i+3],seq[:2]+seq[4:]))
                        and all((w.get("probability") or 0) >= .8 for w in seq[:2]+seq[4:])
                        and all(w["start"] < w["end"] for w in seq)
                        and all(0 <= b["start"]-a["end"] <= .2 for a,b in zip(seq,seq[1:]))):
                    continue
                pairs.append((model,seq))
        def keys(seq):
            return [tokens(w["word"]) for w in seq]
        for model,seq in pairs:
            a,b = seq[2:4]
            if (not a["word"].endswith((".","!","?")) or min(a["probability"],b["probability"]) < .7
                    or not lo < a["end"] <= b["start"] < hi or abs(lo-a["start"])>.1 or abs(hi-b["end"])>.04
                    or _critical(a["word"]) or _critical(b["word"])):
                continue
            support = {name for name,other in pairs if keys(seq)==keys(other)
                       and min(other[2]["probability"],other[3]["probability"]) >= .5
                       and _matches(a,other[2]) and _matches(b,other[3])}
            if len(support)<2 or any(keys(other)!=keys(seq) and
                    min(other[2]["probability"],other[3]["probability"])>=.5 for _,other in pairs):
                continue
            witnesses = {}
            for window,decoded in cloud:
                groups = [decoded[k:k+6] for k in range(len(decoded)-5) if keys(decoded[k:k+6])==keys(seq)]
                # The cloud clock may collapse several adjacent words to one
                # onset. Require a unique lexical sequence and both central
                # words near the gap. Only local pairs supply the waveform edges.
                if len(groups)==1 and all(abs(x["start"]-y["start"])<=2.
                                          for x,y in zip(groups[0][2:4],seq[2:4])):
                    witnesses[window["provenance"][5]] = window["provenance"]
            if not {"context","vocals"} <= witnesses.keys():
                continue
            # Use the union of independently measured support, never extend into
            # silence or through a confirmed anchor to erase a residual span.
            ends = [other[2]["end"] for name,other in pairs if name in support and keys(seq)==keys(other)
                    and _matches(a,other[2]) and _matches(b,other[3]) and other[2]["probability"]>=.8
                    and other[2]["end"] <= b["start"]]
            parts = [(lo,max([a["end"],*ends]),a),(b["start"],hi,b)]
            if not all(any(left<=x<y<=right for left,right,_ in parts)
                       for e in issues for x,y in e.get("residual_spans",[ob.bounds(e)])):
                continue
            proof = dict(models=sorted(support),cloud=list(witnesses.values()),time_reference="source_video_s",
                         bounds=[lo,hi],sequence=[w["word"] for w in seq],events=[e["event_id"] for e in issues])
            for left,right,w in parts:
                word = dict(word=w["word"],start=round(left-clip_start,4),end=round(right-clip_start,4),
                            probability=w["probability"],evidence=proof)
                additions.append(dict(start=word["start"],end=word["end"],words=[word],text=w["word"],
                                      timing_evidence="word_evidence_fusion_v1"))
            changes.append(proof)
            pending = [e for e in pending if e not in issues]
            break
    if not additions:
        return transcript,[]
    rows = sorted([*transcript,*additions],key=lambda r:r["start"])
    coverage = ar._coverage(rows)
    return ar.SpeechRows(rows,dict(transcript.review,intervals=pending,
        status="uncertain" if pending else "success",confirmed_seconds=ar._duration(coverage),
        confirmed_spans=ar._absolute(coverage,clip_start))),changes
