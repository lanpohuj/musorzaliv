"""Whole-source segmentation. All persisted timestamps here are on the source clock."""
from bisect import bisect_left, bisect_right, insort
from collections import Counter
from difflib import SequenceMatcher
from math import sqrt
import re
from typing import Literal

from pydantic import BaseModel, Field, FiniteFloat

from . import twitch_media as media
from .twitch_editor import stable_id

VERSION = "full-story-v1"
Mode = Literal["highlights", "stories"]
MIN_PART = 1.
LONG_YOUTUBE_SECONDS = 8*60
STOP = set(("the a an this that of for in on with to when and or at by is was are be been it they them you we "
            "he she so i me our your its not will can if from as do did have has but just one then what how "
            "это эта этот как или что где для про при они она уже ещё она был была через такое про мне тому "
            "его ему её все вот тебя тебя себя есть они так тут там надо").split())
ADVERTISEMENT = re.compile(r"\b(?:today.s sponsor|sponsored by|paid promotion|ad break|use (?:my|promo) code|"
                           r"спонсор выпуска|рекламная интеграция|промокод)\b", re.I)
TRANSITION = re.compile(r"^(?:[.!? ]*)(?:(?:all right|alright|okay),? )?(?:moving on|next up|"
                        r"number (?:one|two|three|four|five|six|seven|eight|nine|ten)[:,]|"
                        r"now let.s (?:talk|move)|let.s move on|the next (?:one|point|part|argument)|"
                        r"перейд[её]м|следующая (?:часть|тема)|"
                        r"следующий (?:пример|пункт)|а теперь)\b", re.I)
CONTINUATION = re.compile(r"^(?:[.!? ]*)(?:oh,? and |and (?:then |so |that |how |what )|"
                          r"that.s (?:just|why) |(?:yes|no|of course|да|нет|конечно)[,:!]|no thanks[, ]|"
                          r"и (?:ещё|потом|поэтому|как) |"
                          r"это (?:значит|потому))", re.I)
DIRECT_REACTION = re.compile(r"^(?:you (?:must be |are |re |gotta be )?(?:kidding|joking|messing|fucking)|"
                             r"are you (?:serious|kidding|joking)|ты (?:серь[её]зно|шутишь))\b", re.I)
EXAMPLE_CUE = re.compile(r"\b(?:this right here|look at (?:this|what happens)|here.s (?:an|another) example|вот пример)\b", re.I)
NUMBERED_TOPIC = re.compile(
    r"(?:^|\b(?:another|next|now|leads us to|takes us to)\b.{0,48})"
    r"(?:point|tip|mistake|lesson|chapter|example)\s+(?:number\s+)?"
    r"(?:\d{1,2}|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen)\b",
    re.I)


class BoundaryReview(BaseModel):
    boundary: FiniteFloat
    natural: bool
    left_closes: bool
    right_opens: bool
    explanation: str = Field(max_length=600)


class PartReview(BaseModel):
    category: Literal["recommended", "potential", "transition", "advertising", "intro", "repeat", "filler", "uncertain"]
    score: int = Field(ge=0, le=100)
    confidence: int = Field(ge=0, le=100)
    standalone: bool
    hook_at: FiniteFloat | None
    payoff_at: FiniteFloat | None
    title: str = Field(max_length=110)
    setup: str = Field(max_length=500)
    development: str = Field(max_length=500)
    payoff: str = Field(max_length=500)
    ending: str = Field(max_length=500)
    story_summary: str = Field(max_length=600)
    reason: str = Field(max_length=600)
    connection_to_previous: str = Field(default="", max_length=350)
    connection_to_next: str = Field(default="", max_length=350)


def default_mode(state):
    long_video = state.get("source_info", {}).get("duration", 0) >= LONG_YOUTUBE_SECONDS
    return "stories" if state.get("youtube_url") and long_video else "highlights"


def review_limit(duration, quality):
    multiplier = {"fast": 1, "standard": 2, "deep": 3}.get(quality, 2)
    return min(12, max(2, (int(duration)//300+1)*multiplier))


def _words(text):
    return Counter(word for word in re.findall(r"[^\W\d_]+", text.casefold())
                   if len(word) >= 3 and word not in STOP)


def _similar(a, b):
    return sum(value*b.get(key, 0) for key, value in a.items()) / (
        sqrt(sum(value**2 for value in a.values()) * sum(value**2 for value in b.values())) or 1)


def _speech(evidence, duration):
    return sorted((dict(start=max(0., row["start"]), end=min(duration, row["end"]), text=row["text"])
                   for row in evidence.get("speech", []) if row["start"] < duration and row["end"] > max(0, row["start"])),
                  key=lambda row: row["start"])


def pauses(speech):
    stop = 0.
    for row in speech:
        if row["start"] > stop:
            yield stop, row["start"]
        stop = max(stop, row["end"])


def dependent_boundary(previous, following):
    """Reject a line break inside a sentence, list, or immediate answer."""
    left = previous.rstrip().rstrip("\"'»”")
    right = following.strip()
    if TRANSITION.search(right):
        return bool(left.endswith((",", ";", ":")))
    return (not left.endswith((".", "?", "!", "…")) or bool(CONTINUATION.search(right))
            or bool(DIRECT_REACTION.search(right) or EXAMPLE_CUE.search(left))
            or bool(left.endswith("?") and re.match(r"^(?:yes|no|well|of course|да|нет|конечно)\b", right, re.I)))


def _near(sorted_times, at, radius):
    index = bisect_left(sorted_times, at-radius)
    return index < len(sorted_times) and bool(sorted_times[index] <= at+radius)


def _candidates(speech, markers, scenes, duration):
    ordered = sorted(speech, key=lambda row: (row["start"]+row["end"])/2)
    centers = [(row["start"]+row["end"])/2 for row in ordered]
    vocabulary = [_words(row["text"]) for row in ordered]
    gaps = list(pauses(speech))
    boundaries = [(lo+hi)/2 for lo, hi in gaps if hi-lo >= .10]
    points = {}

    def add(at, strength, reasons):
        at = round(at, 3)
        if not MIN_PART <= at <= duration-MIN_PART:
            return
        if at in points:
            old, previous = points[at]
            points[at] = max(old, strength), sorted(set(previous + reasons))
        else:
            points[at] = strength, reasons

    for lo, hi in gaps:
        gap = hi-lo
        if gap < .10 or not lo:
            continue
        at = (lo+hi)/2
        split = bisect_left(centers, at)
        previous = sum(vocabulary[bisect_left(centers, at-24):split], Counter())
        following = sum(vocabulary[split:bisect_right(centers, at+24)], Counter())
        shift = 1-_similar(previous, following) if sum(previous.values()) >= 13 and sum(following.values()) >= 13 else 0
        scene = _near(scenes, at, 1.3)
        explicit = split < len(ordered) and bool(TRANSITION.search(ordered[split]["text"].strip()))
        ad = split < len(ordered) and bool(ADVERTISEMENT.search(ordered[split]["text"]))
        if 0 < split < len(ordered) and dependent_boundary(ordered[split-1]["text"], ordered[split]["text"]):
            continue
        sentence = bool(split)
        strength = max(0., (shift-.50)*4.5) + min(gap, 3.)*.65 + .6*scene + .4*bool(sentence)
        strength += 1.9*explicit + 2.6*ad
        if strength >= 1.25:
            labels = ["Пауза между репликами"]
            if shift >= .64:
                labels.append("Словарь темы меняется")
            if scene:
                labels.append("Рядом монтажная склейка")
            if explicit or ad:
                labels.append("Явный речевой переход" if explicit else "Начало рекламной реплики")
            add(at, strength, labels)

    for left, right in zip(speech, speech[1:]):
        if (0 <= right["start"]-left["end"] <= .8
                and NUMBERED_TOPIC.search(right["text"][:115])
                and not dependent_boundary(left["text"], right["text"])):
            at = (right["start"]+left["end"])/2
            if not any(line["start"] < at < line["end"] for line in speech):
                add(at, 5.2, ["Новый нумерованный пункт после законченной реплики"])

    for row in markers:
        at = row["at"]
        nearest = min(boundaries[max(0, bisect_left(boundaries, at)-1):bisect_left(boundaries, at)+1],
                      key=lambda point: abs(point-at), default=None)
        if any(line["start"] < at < line["end"] for line in speech):
            if nearest is None or abs(at-nearest) > 4.5:
                continue
            at = nearest
        add(at, 6 if row.get("origin", "chapter") == "chapter" else 4.8,
            ["Глава или тематическая заставка" + (f" «{row['text']}»" if row.get("text") else "")])

    if not speech:
        for at in scenes:
            add(at, .9, ["Монтажная склейка, смысл требует проверки"])
    # Keep evidence peaks, not every nearby syllable or visual cut.
    chosen = []
    for point, (strength, _) in sorted(points.items(), key=lambda item: (-item[1][0], item[0])):
        radius = 4. if strength >= 4.8 else 8.
        if not _near(chosen, point, radius):
            insort(chosen, point)
    return [(at, *points[at]) for at in chosen]


def _partition(candidates, duration):
    times = [0., *(at for at, _, _ in candidates), duration]
    scores = [0.]
    parents = [0]
    for i, end in enumerate(times[1:], 1):
        strength = candidates[i-1][1] if i < len(times)-1 else 0
        best = (-float("inf"), 0)
        earliest = bisect_left(times, end-260, hi=i)
        for j in range(max(0, earliest-1), i):
            seconds = end-times[j]
            if seconds < MIN_PART and i != len(times)-1:
                continue
            # Length preferences apply only among plausible semantic evidence points.
            cost = ((40-seconds)/20 if seconds < 40 else (seconds-120)/40 if seconds > 120 else .12*abs(seconds-75)/35)
            if seconds > 120:
                cost = min(cost, 3.3)
            candidate = scores[j] + (strength-2.85 if strength else 0) - cost
            best = max(best, (candidate, j))
        scores.append(best[0])
        parents.append(best[1])
    i = len(times)-1
    cuts = [duration]
    while i:
        i = parents[i]
        cuts.append(times[i])
    return list(reversed(cuts))


def ad_point(start, end, speech, scenes, payoff):
    if not 40 <= end-start <= 120 or not speech:
        return None
    cuts = sorted(scenes)
    choices = []
    before = {row["end"]: row["text"] for row in speech}
    after = {row["start"]: row["text"] for row in speech}
    offset = max(8, (end-start)*.22)
    for lo, hi in pauses(speech):
        if hi-lo < .65 or lo < start or hi > end:
            continue
        if lo in before and hi in after and dependent_boundary(before[lo], after[hi]):
            continue
        at = media.frames((lo+hi)/2) / media.FPS
        if (not start+offset <= at <= end-offset or not lo+.18 < at < hi-.18
                or payoff is not None and abs(at-payoff) <= 5):
            continue
        if not _near(cuts, at, 1.75):
            continue
        choices.append((min(hi-lo, 3.) - abs(at-(start+end)/2)/(end-start), at))
    return round(max(choices)[1], 3) if choices else None


def _make_part(source_id, start, end, evidence, start_reasons, end_reasons):
    rows = [row for row in evidence["speech"] if row["start"] < end and row["end"] > start]
    scenes = evidence.get("scenes", [])
    marker = next((m for m in evidence.get("markers", []) if abs(m["at"]-start) <= 4.5 and m.get("text")), None)
    text = " ".join(row["text"] for row in rows)
    topics = [word for word, count in _words(text).most_common(20) if count >= 2][:6]
    excerpt = lambda row: " ".join(row["text"].split())[:220]
    duration = end-start
    if ADVERTISEMENT.search(" ".join(row["text"] for row in rows[:3])) and (duration < 90 or marker):
        category = "advertising"
        warning = "Рекламная формулировка в начале. Проверьте, где завершается интеграция."
    elif not rows:
        category = "transition" if duration < 20 else "uncertain"
        warning = "Речь в интервале не найдена. Просмотрите действие, музыку или заставку."
    else:
        category = "potential"
        warning = "Есть реплики и границы по локальным сигналам. Самостоятельность и развязку нужно подтвердить."
    title = marker["text"] if marker else excerpt(rows[0]) if rows else "Участок без распознанной речи"
    mid = rows[len(rows)//2] if rows else None
    reasons = "Начало: " + "; ".join(start_reasons) + ". Конец: " + "; ".join(end_reasons) + "."
    length_note = ("Короткое исключение: подтверждайте законченный сюжет или объедините с соседней частью."
                   if duration < 40 else "Длинное исключение: нет достаточно надёжной внутренней границы."
                   if duration > 120 else "")
    return dict(story_id=stable_id([VERSION, source_id, start, end]), start=start, end=end,
                duration=round(duration, 6), category=category, title=title.strip()[:110],
                hook_time=None, setup=excerpt(rows[0]) if rows else "", development=excerpt(mid) if mid else "",
                payoff="", ending=excerpt(rows[-1]) if rows else "",
                story_summary=text[:430], topics=topics, connection_to_previous="", connection_to_next="", confidence=None,
                recommended_ad_point=ad_point(start, end, rows, scenes, rows[-1]["start"] if rows else None),
                boundary_reason=reasons, recommendation_reason=warning, score=None,
                duration_explanation=length_note, reviewed=False, decision=None)


def _link(rows):
    for i, row in enumerate(rows):
        row["connection_to_previous"] = (row.get("verified_previous") or rows[i-1]["title"]) if i else ""
        row["connection_to_next"] = (row.get("verified_next") or rows[i+1]["title"]) if i+1 < len(rows) else ""
    return rows


def build(source_id, duration, evidence, boundary_reviews=()):
    evidence = {**evidence, "speech": _speech(evidence, duration), "scenes": sorted(evidence.get("scenes", []))}
    candidates = _candidates(evidence["speech"], evidence.get("markers", []), evidence["scenes"], duration)
    cuts = _partition(candidates, duration)
    reasons = {at: labels for at, _, labels in candidates}
    reasons.update({0.: ["Начало исходника"], duration: ["Конец исходника"]})
    for original, proposal, explanation in boundary_reviews:
        if original not in cuts[1:-1]:
            continue
        i = cuts.index(original)
        if (abs(original-proposal) <= 8 and cuts[i-1]+MIN_PART <= proposal <= cuts[i+1]-MIN_PART
                and not any(row["start"] < proposal < row["end"] for row in evidence["speech"])):
            cuts[i] = proposal
            reasons[proposal] = [*reasons[original], f"Визуальная перепроверка: {explanation}"]
    rows = [_make_part(source_id, lo, hi, evidence, reasons[lo], reasons[hi]) for lo, hi in zip(cuts, cuts[1:])]
    for i, row in enumerate(rows):
        if not row["story_summary"]:
            continue
        for previous in rows[max(0, i-5):i]:
            if (len(row["story_summary"]) >= 140 and not previous["reviewed"]
                    and SequenceMatcher(None, row["story_summary"].casefold(), previous["story_summary"].casefold()).ratio() > .91):
                row.update(category="repeat", recommendation_reason="Почти дословно повторяет начало предыдущей части. Проверьте видеоряд.")
                break
    return dict(version=VERSION, source_id=source_id, duration=duration, time_reference="source_video_s",
                parts=_link(rows), revision=0, edits=[])


def contested_edges(story_map, evidence):
    scenes = sorted(evidence.get("scenes", []))
    return [left["end"] for left, right in zip(story_map["parts"], story_map["parts"][1:])
            if left["duration"] < 40 or right["duration"] < 40 or not _near(scenes, left["end"], 1.6)]


def annotate(row, verdict, speech, scenes):
    times = verdict.hook_at, verdict.payoff_at
    verified = (verdict.standalone and all(value is not None for value in times)
                and 0 <= times[0] <= 12 and times[0] < times[1] < row["duration"]
                and all(value.strip() for value in (verdict.setup, verdict.development, verdict.payoff, verdict.ending))
                and verdict.score >= 55 and verdict.confidence >= 60 and not row.get("disputed_boundary"))
    category = verdict.category if verdict.category != "recommended" or verified else "uncertain"
    hook = row["start"] + times[0] if verified else None
    payoff = row["start"] + times[1] if verified else None
    reason = verdict.reason
    if verdict.category == "recommended" and not verified:
        reason += " Рекомендация не подтверждена проверкой границ, доказательств или оценки."
    return dict(row, category=category, score=verdict.score, confidence=verdict.confidence,
                title=verdict.title.strip() or row["title"], setup=verdict.setup, development=verdict.development,
                payoff=verdict.payoff, ending=verdict.ending, story_summary=verdict.story_summary,
                recommendation_reason=reason, reviewed=True, hook_time=hook, payoff_time=payoff,
                verified_previous=verdict.connection_to_previous, verified_next=verdict.connection_to_next,
                recommended_ad_point=ad_point(row["start"], row["end"], speech, scenes, payoff) if verified else None)


def edit(story_map, evidence, operation, story_id, *, start=None, end=None, at=None):
    duration = story_map["duration"]
    evidence = {**evidence, "speech": _speech(evidence, duration)}
    parts = [row.copy() for row in story_map["parts"]]
    index = next((i for i, row in enumerate(parts) if row["story_id"] == story_id), None)
    current = parts[index] if index is not None else None
    action = ["Граница изменена редактором"]
    if operation != "recover" and current is None:
        raise media.EditError("Часть уже изменилась. Обновите карту.")

    def changed(lo, hi, keep=None, decision=None):
        if lo is None or hi is None or not 0 <= lo < hi <= duration or hi-lo < MIN_PART:
            raise media.EditError("Выберите интервал от 1 с внутри исходника.")
        row = _make_part(story_map["source_id"], lo, hi, evidence, action, action)
        row["decision"] = decision
        row["manual_boundary"] = True
        if keep:
            row["story_id"] = keep
        return row

    if operation in {"approve", "reject"}:
        current["decision"] = "approved" if operation == "approve" else "rejected"
    elif operation == "bounds":
        if start is None or end is None or (not index and start != 0) or (index == len(parts)-1 and end != duration):
            raise media.EditError("Первая и последняя границы совпадают с исходником.")
        parts[index] = changed(start, end, story_id, current["decision"])
        if index and start != current["start"]:
            parts[index-1] = changed(parts[index-1]["start"], start, parts[index-1]["story_id"], parts[index-1]["decision"])
        if index+1 < len(parts) and end != current["end"]:
            parts[index+1] = changed(end, parts[index+1]["end"], parts[index+1]["story_id"], parts[index+1]["decision"])
    elif operation == "split":
        parts[index:index+1] = [changed(current["start"], at), changed(at, current["end"])]
    elif operation == "merge":
        if index+1 == len(parts):
            raise media.EditError("После этой части нет соседней части.")
        parts[index:index+2] = [changed(current["start"], parts[index+1]["end"])]
    elif operation == "recover":
        replacement = changed(start, end)
        affected = [i for i, row in enumerate(parts) if row["start"] < end and row["end"] > start]
        lo, hi = affected[0], affected[-1]
        leading = [changed(parts[lo]["start"], start)] if parts[lo]["start"] < start else []
        trailing = [changed(end, parts[hi]["end"])] if end < parts[hi]["end"] else []
        parts[lo:hi+1] = leading+[replacement]+trailing
    else:
        raise media.EditError("Неизвестное действие со смысловой картой.")
    before = {row["story_id"]: [row["start"], row["end"], row["decision"]] for row in story_map["parts"]}
    after = {row["story_id"]: [row["start"], row["end"], row["decision"]] for row in parts}
    audit = [dict(story_id=key, before=before.get(key), after=after.get(key))
             for key in dict.fromkeys([*before, *after]) if before.get(key) != after.get(key)]
    return dict(story_map, parts=_link(parts), revision=story_map["revision"]+1,
                edits=[*story_map["edits"], dict(operation=operation, changes=audit)])
