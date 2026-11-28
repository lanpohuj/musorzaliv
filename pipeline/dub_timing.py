"""Build clip-relative speech evidence and preserve PCM across timing edits."""
from pathlib import Path
import wave

import numpy as np

MAX_TEMPO = 1.30
MIN_TEMPO = .84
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


def redistribute_pauses(path, heard, spare):
    """Extend at most three existing sentence breaks inside a dense source turn."""
    with wave.open(str(path)) as src:
        params = src.getparams()
        frames = np.frombuffer(src.readframes(src.getnframes()), dtype="<i2")
    rate = params.framerate
    words = [word for row in heard for word in row["words"]]
    spacers = []
    for left, right in zip(words, words[1:]):
        if right["start"]-left["end"] < .09 or not left["word"].rstrip().endswith((".", "!", "?", ";", "…")):
            continue
        lo, hi = round(left["end"]*rate), round(right["start"]*rate)
        guard = round(.012 * rate)
        points = range(max(guard, lo + guard), min(len(frames) - guard, hi - guard) + 1, guard)
        if not len(points):
            continue
        peak, at = min((int(np.max(np.abs(frames[at-guard:at+guard].astype(np.int32)))), at) for at in points)
        if peak <= 160:
            spacers.append(at)
    spacers = spacers[:3]
    if not spacers:
        return heard, []
    # Keep natural sentence breaks below a perceptible extra half second.
    count = min(round(.42*rate), int(spare*rate)//len(spacers))
    if count < round(.06*rate):
        return heard, []
    pad = np.zeros(count, dtype="<i2")
    cuts = [0, *spacers, len(frames)]
    with wave.open(str(path), "wb") as dst:
        dst.setparams(params)
        for i, (lo, hi) in enumerate(zip(cuts, cuts[1:])):
            if i:
                dst.writeframesraw(pad.tobytes())
            dst.writeframesraw(frames[lo:hi].tobytes())

    def shift(seconds):
        return seconds + count/rate * sum(at/rate <= seconds for at in spacers)

    shifted = [{**row, "words": [{**word, "start": shift(word["start"]), "end": shift(word["end"])}
                                 for word in row["words"]]} for row in heard]
    return shifted, [[at/rate, count/rate] for at in spacers]


def uncovered_speech(spans, timeline, minimum=1.55):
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
