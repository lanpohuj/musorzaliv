"""Plan bounded passes without limiting the number of publishable clips."""
import math
import re
from difflib import SequenceMatcher
from typing import Literal

Quality = Literal["fast", "standard", "deep"]
DEFAULT_QUALITY = "standard"
PROFILES = {
    "fast": (4, .4, 16, 6, .6, 28),
    "standard": (6, .7, 26, 12, 1.1, 48),
    "deep": (10, 1.25, 44, 18, 1.7, 72),
}
RANK_BATCH_SIZE = 24


def budgets(duration, quality, candidate_count=None):
    minutes = duration / 60
    dense_base, dense_rate, dense_max, review_base, review_rate, review_max = PROFILES[quality]
    reviews = min(review_max, review_base + math.ceil(minutes * review_rate))
    return {
        "dense": min(dense_max, dense_base + math.ceil(minutes * dense_rate)),
        "reviews": min(reviews, candidate_count) if candidate_count is not None else reviews,
    }


def _normalized(text):
    return " ".join(re.findall(r"\w+", text.casefold()))


def unique_candidates(seeds):
    """Collapse exact IDs and overlapping proposals with matching payoff evidence."""
    kept, duplicates = [], []
    by_id = {}
    for seed in seeds:
        same = by_id.get(seed["candidate_id"])
        if same is None:
            evidence = _normalized(seed.get("evidence", ""))
            for anchor in kept:
                if abs(seed["peak"] - anchor["peak"]) > 3:
                    continue
                shared = min(anchor["end"], seed["end"]) - max(anchor["start"], seed["start"])
                if shared <= 0 or shared < .5 * min(anchor["end"]-anchor["start"], seed["end"]-seed["start"]):
                    continue
                other = _normalized(anchor.get("evidence", ""))
                a, b = _normalized(seed.get("title", "")), _normalized(anchor.get("title", ""))
                # Numeric distinctions, actors and negation often distinguish adjacent plays.
                if evidence and evidence == other and a == b and "audience_views" not in seed:
                    same = anchor
                    break
                if (len(evidence) >= 35 and len(other) >= 35 and a and a == b
                        and re.findall(r"\d+|\b(?:не|not|never)\b", evidence) ==
                            re.findall(r"\d+|\b(?:не|not|never)\b", other)
                        and SequenceMatcher(None, evidence, other).ratio() >= .96):
                    same = anchor
                    break
        if same is None:
            kept.append(seed)
            same = seed
        else:
            duplicates.append((seed, same))
        by_id[seed["candidate_id"]] = same
    return kept, duplicates


def dense_windows(peaks, duration):
    """Normalize overlaps across the entire source and spread early checks in time."""
    # Adjacent base windows sample the same source grid. Rounding to frames removes
    # floating-point differences before tiling.
    points = sorted({round(12 * p) / 12 for p in peaks if 0 <= p < duration})
    windows = []
    for peak in points:
        start, end = max(0., round(peak-1.5, 3)), min(duration, round(peak+2.5, 3))
        if windows and start <= windows[-1][1] and end-windows[-1][0] <= 8:
            windows[-1] = windows[-1][0], end
        else:
            windows.append((start, end))
    return diverse_order(windows, lambda window: (window[0]+window[1])/2, duration)


def diverse_order(items, at, duration):
    """Round-robin across time bands while preserving order inside each band."""
    from collections import defaultdict, deque
    bands = defaultdict(deque)
    width = max(20., min(120., duration / 8))
    for item in items:
        bands[int(at(item)//width)].append(item)
    ordered = []
    while bands:
        for key in sorted(bands):
            ordered.append(bands[key].popleft())
            if not bands[key]:
                del bands[key]
    return ordered


def analysis_estimate(duration, quality, provider, model, coarse_windows):
    limits = budgets(duration, quality)
    bounds = dict(quality=quality, coarse_windows=coarse_windows, dense_windows=limits["dense"],
                  reviews=limits["reviews"])
    if provider != "River":
        return bounds
    from .twitch_river import RIVER_RATES, river_cost
    if model in RIVER_RATES:
        # Input/output per logical call based on the observed 981 s source.
        # Each deep candidate can use one refinement and two exact-cut checks.
        base, dense, review = coarse_windows, limits["dense"], limits["reviews"]
        logic = base+ dense + review*3 + math.ceil(review/RANK_BATCH_SIZE)+2
        central = river_cost(dict(input_tokens=base*45_000+dense*10_000+review*62_000,
                                  output_tokens=base*2200+dense*1100+review*3400), model)
        bounds.update(estimated_usd=round(central, 3), approximate_upper_usd=round(central*1.7, 3),
                      planned_generation_slots=logic)
    return bounds


def cached_dialogue(windows, get_rows, start, end):
    """Read one cached window when possible, otherwise assign overlap to two neighbors."""
    tiles = [(lo, hi, start, end) for lo, hi in windows if lo <= start and end <= hi]
    for lo, hi, a, b in tiles:
        base = get_rows(lo, hi)
        if base is not None:
            return _slice_rows(base, lo, start, a, b)
    result = []
    owned = start
    for i, (lo, hi) in enumerate(windows):
        cut = min(end, (hi + windows[i+1][0])/2 if i+1 < len(windows) else hi)
        if cut <= owned:
            continue
        if lo > owned:
            return None
        base = get_rows(lo, hi)
        if base is None:
            return None
        rows = _slice_rows(base, lo, start, owned, cut)
        if rows is None:
            return None
        result.extend(rows)
        owned = cut
        if owned >= end:
            return result
    return None


def _slice_rows(rows, offset, origin, start, end):
    shifted = []
    for row in rows:
        lo, hi = offset+row["start"], offset+row["end"]
        if hi <= start or lo >= end:
            continue
        words = row.get("words", [])
        if lo < start or hi > end:
            if not words:
                return None
            # Assign the intersection word to only one side of an ASR overlap.
            words = [w for w in words if start <= offset+(w["start"]+w["end"])/2 < end]
            if not words:
                continue
            lo, hi = offset+words[0]["start"], offset+words[-1]["end"]
            row = dict(row, text=" ".join(w["word"].strip() for w in words))
        shifted.append(dict(row, start=round(max(start, lo)-origin, 3), end=round(min(end, hi)-origin, 3),
                            words=[dict(w, start=round(max(start, offset+w["start"])-origin, 3),
                                        end=round(min(end, offset+w["end"])-origin, 3)) for w in words]))
    return shifted
