"""Source-clock discourse grouping, boundary optimization and evidence review."""
from bisect import bisect_left, bisect_right
from collections import Counter
from math import log1p
import re
from typing import Literal
from pydantic import Field, FiniteFloat

from . import full_story as legacy_story

VERSION = "narrative-v2"
Genre = Literal["auto", "gameplay", "commentary", "interview", "comedy", "mixed"]
LABELS = {"gameplay": "Игровой эпизод", "commentary": "Аргумент", "interview": "Обсуждение",
          "comedy": "Сценка", "mixed": "Сюжетная часть"}
ROLES = {
    "commentary": "thesis → explanation → evidence or example → conclusion",
    "gameplay": "problem → action → outcome → reaction",
    "interview": "question → discussion → answer or standalone insight",
    "comedy": "setup → development → punchline → reaction",
    "mixed": "setup → development → conclusion appropriate to the segment",
}
CONTEXT_SECONDS = 32
_END = re.compile(r'[.!?…][\"»”\']*$')
_QUESTION = re.compile(r'\?[\"»”\']*$')
_LINK = re.compile(
    r"^(?:and (?:when|if|that|so|then|this|you)|but (?:it doesn.t end there|like i said|that.s|before)|"
    r"so (?:i think|much of|that|what|for example)|because |for (?:example|instance)|"
    r"i (?:mean|feel like|was sitting|was thinking)|"
    r"так (?:вот|например)|потому что|например[, ]|и когда|но это ещё не всё|если )\b", re.I)
_CLOSURE = re.compile(
    r"\b(?:therefore|in (?:short|summary|conclusion|the end)|the (?:point|bottom line) is|"
    r"this (?:means|is why|shows)|that.s (?:why|the point)|all i.m saying|as a result|"
    r"вывод|в итоге|подвед[её]м итог|поэтому|в результате|таким образом)\b", re.I)
_EXAMPLE = re.compile(r"\b(?:for example|for instance|look at|here.s (?:an|another) example|"
                      r"compared (?:to|with)|such as|suppose|let.s say|например|вот пример|для сравнения)\b", re.I)
_PROOF = re.compile(r"\b(?:because|according to|evidence|research|interview|the reason|"
                    r"потому что|согласно|доказательств\w*|причина)\b", re.I)
_START = re.compile(r"^(?:(?:all right|alright|okay|now|but|and|so)[, ]+){0,2}"
                    r"(?:moving on|next (?:up|topic|question)|let.s (?:get into it|talk about|turn to)|"
                    r"back to (?:the topic|the story)|promo out (?:of )?the way|another (?:topic|question)|"
                    r"теперь (?:перейд[её]м|поговорим)|перейд[её]м|следующий вопрос|верн[её]мся к теме)\b", re.I)
_NUMBER = re.compile(r"^(?:and |now |but )?(?:(?:point |question |lesson |mistake |tip )?number\s+|"
                     r"(?:lesson |point |question |mistake |tip )|пункт |вопрос )"
                     r"(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten)\b", re.I)
_AXIS = re.compile(r"\b(?:on a (?:\w+ ){0,2}(?:level|front)|from (?:a|the) \w+ (?:perspective|standpoint)|"
                   r"с (?:другой|технической|финансовой) стороны)\b", re.I)
_OUTRO = re.compile(r"\b(?:thank(?:s| you) (?:for watching|for listening)|link (?:is )?in (?:the )?description|"
                    r"becoming a member|subscribe (?:to my|for more)|спасибо за просмотр|ссылка в описании)\b", re.I)
_RECAP = re.compile(r"^(?:so yeah(?:,? guys)?|to wrap up|let.s recap|overall|подвед[её]м итог)\b", re.I)
_TERMINAL_EVALUATION = re.compile(r"\b(?:it.s just (?:silly|pointless)|that.s the problem|"
                                  r"has not worked|did not work|это не работает|в этом проблема)\b", re.I)
_RESULT = {
    "gameplay": re.compile(r"\b(?:we (?:won|lost|found|escaped|made it)|i (?:won|lost|found|escaped)|"
                           r"finally|victory|mission complete|побед\w*|выиграл\w*|спасл\w*)\b", re.I),
    "interview": re.compile(r"\b(?:the answer is|my answer|i would say|i think|in my experience|"
                            r"мой ответ|я думаю|из моего опыта)\b", re.I),
    "comedy": re.compile(r"\b(?:punchline|joke|turns out|the twist|plot twist|шутка|оказалось|панчлайн)\b", re.I),
}
_TOPIC_LABELS = (
    ("Отношения и персонажи", r"\b(?:romantic|relationship|marriage|girlfriend|роман\w*|отношени\w*)\b"),
    ("Юмор и тон", r"\b(?:humor|funny|jokes?|edginess|comed\w*|юмор\w*|шут\w*)\b"),
    ("Темп и задания", r"\b(?:boring|repetitive|missions|chores|minigames|mini games|скуч\w*|задани\w*)\b"),
    ("Техническое состояние", r"\b(?:technical|fps|bugs?|performance|frame rate|баг\w*|производительност\w*)\b"),
    ("Цена и затраты", r"\b(?:price|expensive|costs?|budget|цена|дорог\w*|затрат\w*)\b"),
)


class Review(legacy_story.PartReview):
    final_at: FiniteFloat | None
    final_evidence: str = Field(max_length=450)
    missing_setup: bool
    continues_after: bool
    story_completeness: Literal["verified", "missing_evidence"]
    hook_quality: Literal["strong", "moderate", "weak", "unverified"]
    standalone_clarity: Literal["verified", "context_needed", "unverified"]
    retention_potential: Literal["strong", "moderate", "weak", "unverified"]
    boundary_confidence: Literal["verified", "contested", "provisional"]


def sentences(dialogue, duration):
    """Join incomplete ASR rows before evaluating narrative transitions."""
    result, pending = [], None
    for row in legacy_story._speech({"speech": dialogue}, duration):
        if pending and row["start"] < pending["end"]-.10:
            a = legacy_story._words(pending["text"])
            b = legacy_story._words(row["text"])
            if legacy_story._similar(a, b) > .7:
                if row["end"] > pending["end"]:
                    pending = row
                continue
        if pending and (not _END.search(pending["text"]) and row["start"]-pending["end"] <= 2.5
                        and pending["end"]-pending["start"] < 33 and not _START.search(row["text"])):
            pending = dict(start=pending["start"], end=max(row["end"], pending["end"]), text=pending["text"]+" "+row["text"])
        else:
            if pending:
                result.append(pending)
            pending = row.copy()
    if pending:
        result.append(pending)
    return result


def classify(rows, duration, requested="auto", source_kind=None):
    if requested != "auto":
        return dict(kind=requested, origin="manual", ambiguous=False, signals={})
    text = " ".join(row["text"] for row in rows)
    questions = sum(bool(_QUESTION.search(row["text"])) for row in rows)
    signals = dict(
        commentary=sum(bool(_START.search(row["text"]) or _NUMBER.search(row["text"]) or _CLOSURE.search(row["text"])) for row in rows),
        interview=questions,
        comedy=len(re.findall(r"\b(?:punchline|joke|laughter|comedian|prank|розыгрыш|аплодисменты)\b", text, re.I)),
        gameplay=4 if source_kind == "twitch" else 0)
    voiced_fraction = min(1., sum(row["end"]-row["start"] for row in rows)/max(duration, 1.))
    kind = "mixed"
    if signals["commentary"] >= 3 and voiced_fraction > .35:
        kind = "commentary"
    elif questions >= 3 and questions/max(1, len(rows)) >= .16:
        kind = "interview"
    elif signals["comedy"] >= 3:
        kind = "comedy"
    elif source_kind == "twitch":
        kind = "gameplay"
    return dict(kind=kind, origin="local", ambiguous=kind == "mixed" or (kind == "commentary" and questions >= 4
                and questions/max(1,len(rows)) >= .16), signals=signals)


def _words_without_fill(text):
    return legacy_story._words(text)


def _embedding(rows, idf):
    bag = sum((_words_without_fill(row["text"]) for row in rows), Counter())
    return {term: log1p(count)*idf.get(term, 1) for term, count in bag.items()}


def _context_signals(rows, index, centers, idf):
    at = rows[index]["start"]
    left = rows[bisect_left(centers, at-CONTEXT_SECONDS, hi=index):index]
    right = rows[index:bisect_right(centers, at+CONTEXT_SECONDS, lo=index)]
    a, b = _embedding(left, idf), _embedding(right, idf)
    overlap = legacy_story._similar(a, b) if len(a) >= 6 and len(b) >= 6 else None
    recurring = {word for word in a.keys() & b.keys() if min(a[word], b[word]) > 1.2}
    return overlap, recurring


def _dependent(left, right):
    return bool(_LINK.search(right) or _EXAMPLE.search(right[:38]) or _CLOSURE.search(right[:42])
                or _QUESTION.search(left) or legacy_story.dependent_boundary(left, right))


def candidates(rows, duration, evidence, genre):
    """Keep evidence for rejected joins as well as possible cuts."""
    centers = [(row["start"]+row["end"])/2 for row in rows]
    document_counts = Counter(term for row in rows for term in _words_without_fill(row["text"]))
    idf = {term: 1+log1p(len(rows)/(count+1)) for term, count in document_counts.items()}
    numbered = [row["start"] for row in rows if _NUMBER.search(row["text"])]
    explicit_times = [row["start"] for row in rows if _START.search(row["text"])]
    scenes = sorted(evidence.get("scenes", []))
    markers = sorted(evidence.get("markers", []), key=lambda row: row["at"])
    loudness = sorted(evidence.get("audio_changes", []))
    output = []

    for index, (left, right) in enumerate(zip(rows, rows[1:]), 1):
        if right["start"] < left["end"]-.015:
            continue
        gap = max(0., right["start"]-left["end"])
        # The gap is assigned to the preceding argument, preserving the first word of the new topic.
        at = right["start"]
        if not 1 <= at <= duration-1:
            continue
        text, preceding = right["text"], left["text"]
        shift, recurring = _context_signals(rows, index, centers, idf)
        scene = legacy_story._near(scenes, at, 1.5)
        audio = legacy_story._near(loudness, at, 1.0)
        explicit = bool(_START.search(text))
        number = bool(_NUMBER.search(text))
        enumerated = number and (sum(abs(other-at) <= 19 for other in numbered) > 1
                                 or legacy_story._near(explicit_times, at, 4.))
        metadata = any(abs(mark["at"]-at) <= 2.5 and mark.get("origin", "chapter") != "speech" for mark in markers)
        recap = at > duration*.85 and bool(_RECAP.search(text))
        axis = bool(_AXIS.search(text[:115])) and not _LINK.search(text) and at < duration*.95
        promoting = bool(legacy_story.ADVERTISEMENT.search(text[:125]))
        ending = at > duration*.82 and bool(_OUTRO.search(text))
        closure = bool(_CLOSURE.search(preceding)) and bool(_END.search(preceding))
        narrative_result = bool(_RESULT.get(genre) and _RESULT[genre].search(preceding) and _END.search(preceding))
        linked = _dependent(preceding, text)
        if explicit and _END.search(preceding) and not _QUESTION.search(preceding):
            linked = False
        if promoting or ending:
            linked = bool(not _END.search(preceding))
        clear_shift = shift is not None and shift < (.13 if genre in {"commentary", "interview"} else .19)
        semantic = explicit or (number and not enumerated) or axis or promoting or ending or recap
        topics_renew = (closure or narrative_result) and (clear_shift or (not recurring and gap >= .7))
        if genre == "interview" and _QUESTION.search(text) and not linked and (clear_shift or closure):
            topics_renew = True
        supported = (semantic or metadata and not enumerated or topics_renew) and not linked
        # Short-form visual cues can corroborate a result; they cannot create an argument out of a paragraph.
        weight = (6.8 if explicit else 0) + (4.6 if number and not enumerated else 0) + (5.1 if axis else 0)
        weight += (6.3 if promoting or ending or recap else 0) + (4.2 if metadata and not enumerated else 0)
        weight += (3.7 if topics_renew else 0) + .42*scene + .22*audio + min(gap, 2)*.31
        reasons = []
        for condition, label in (
            (explicit, "явный переход к новой теме"), (number and not enumerated, "новый номер аргумента"),
            (enumerated, "нумерация внутри списка или вступления"), (axis, "переход к отдельному аспекту"),
            (promoting, "начало рекламного сообщения"), (ending, "обращение к зрителю в финале"),
            (recap, "начало итоговой оценки всего видео"),
            (metadata, "глава или визуальная заставка"), (topics_renew, "завершение тезиса и смена темы"),
            (scene, "монтажная склейка рядом"), (gap >= .25, "пауза"),
            (linked, "реплики образуют одну мысль или вопрос с ответом")):
            if condition:
                reasons.append(label)
        output.append(dict(at=at, supported=bool(supported), strength=round(weight, 3), reasons=reasons,
                           overlap=round(shift, 4) if shift is not None else None,
                           recurring_terms=sorted(recurring)[:8], previous=preceding[:270], following=text[:270],
                           before_end=left["end"], linked=linked, visual_cut=scene, gap=gap))
    if not rows:
        # With no dialogue, chapter metadata proposes a boundary. Cuts alone stay diagnostics.
        output = [dict(at=mark["at"], supported=True, strength=5., reasons=["глава источника"],
                       overlap=None, recurring_terms=[], previous="", following="", before_end=mark["at"])
                  for mark in markers if 1 <= mark["at"] <= duration-1]
    return sorted(output, key=lambda row: row["at"])


def _optimize(points, duration):
    """Optimize all shared boundaries of disjoint, chronologically ordered story groups."""
    accepted = [row for row in points if row["supported"]]
    ad_anchors = [row["at"] for row in points if row.get("gap", 0.) >= .65
                  and row.get("visual_cut") and not row.get("linked")]
    times = [0., *(row["at"] for row in accepted), duration]
    values, parents = [0.], [-1]
    best_earlier, accounted = 0, 0
    for index, end in enumerate(times[1:], 1):
        first = bisect_left(times, end-260, hi=index)
        if first:
            best_earlier = max([best_earlier, *range(accounted, first)],
                               key=values.__getitem__)
            accounted = first
        options = [*range(first, index)]
        if first:
            options.insert(0, best_earlier)
        reward = accepted[index-1]["strength"]-3.3 if index <= len(accepted) else 0
        def score(parent):
            span = end-times[parent]
            if span < 1 and index != len(times)-1:
                return -float("inf")
            if span > 120:
                duration_cost = min(1.35, (120-span)**2/14000)
            else:
                duration_cost = max(0., (40-span)/37)*1.3 + .006*max(0., 60-span, span-90)
            first_ad = bisect_left(ad_anchors, times[parent]+.22*span)
            ad_bonus = .08 if 40 <= span <= 120 and first_ad < len(ad_anchors) and ad_anchors[first_ad] <= end-.22*span else 0.
            return values[parent]+reward-duration_cost+ad_bonus
        prior = max(options, key=score)
        values.append(score(prior))
        parents.append(prior)
    chosen = [duration]
    index = len(times)-1
    while index > 0:
        index = parents[index]
        chosen.append(times[index])
    return list(reversed(chosen))


def _quote(row):
    return dict(start=row["start"], end=row["end"], text=row["text"][:450]) if row else None


def completeness(start, end, dialogue, genre, *, sentences_ready=False, scenes=()):
    rows = dialogue if sentences_ready else sentences(dialogue, max(end, max((r["end"] for r in dialogue), default=end)))
    inside = [r for r in rows if start <= r["start"] < end and r["end"] <= end+.015]
    previous = next((r for r in reversed(rows) if r["end"] <= start+.015), None)
    following = next((r for r in rows if r["start"] >= end-.015), None)
    crossing = [r for r in rows if any(r["start"]+.02 < at < r["end"]-.02 for at in (start, end))]
    question = next((r for r in inside if _QUESTION.search(r["text"])), None) if genre == "interview" else None
    thesis = question or next((r for r in inside if len(_words_without_fill(r["text"])) >= 4
                   and not (_START.match(r["text"]) and len(_words_without_fill(r["text"])) < 6)), None)
    evidence = [r for r in inside if r is not thesis and (_PROOF.search(r["text"]) or _EXAMPLE.search(r["text"]))]
    examples = [r for r in inside if _EXAMPLE.search(r["text"])]
    result_pattern = _RESULT.get(genre)
    tail = [r for r in inside if r is not thesis and r["end"] > start+(end-start)*.60
            and _END.search(r["text"]) and not _QUESTION.search(r["text"])]
    conclusion = next((r for r in reversed(tail) if _CLOSURE.search(r["text"]) or _TERMINAL_EVALUATION.search(r["text"]) or
                       (result_pattern and result_pattern.search(r["text"]))), None)
    if conclusion and len(_words_without_fill(conclusion["text"])) < 5:
        position = inside.index(conclusion)
        if position:
            preceding = inside[position-1]
            if conclusion["start"]-preceding["end"] <= 3 and not _QUESTION.search(preceding["text"]):
                conclusion = dict(start=preceding["start"], end=conclusion["end"],
                                  text=preceding["text"]+" "+conclusion["text"])
    last = inside[-1] if inside else None
    first = inside[0] if inside else None
    left_dep = bool(previous and first and first["start"]-previous["end"] <= 8
                    and not _START.search(first["text"]) and _dependent(previous["text"], first["text"]))
    right_dep = bool(last and following and following["start"]-last["end"] <= 8
                     and not _START.search(following["text"]) and _dependent(last["text"], following["text"]))
    outside = [r for r in rows if end-.015 <= r["start"] <= end+CONTEXT_SECONDS]
    extension = None
    if not conclusion or right_dep:
        for row in outside:
            if _START.search(row["text"]) or _NUMBER.search(row["text"]):
                break
            if _CLOSURE.search(row["text"]) and _END.search(row["text"]) and not _QUESTION.search(row["text"]):
                extension = row
                break
    # Keep the observed last line distinct from an evidenced conclusion.
    if right_dep:
        conclusion = None
    completeness_state = "evidence" if thesis and conclusion and not crossing and not left_dep else "missing_evidence"
    review_flags = []
    for condition, flag in ((not thesis,"Нет подтверждённого тезиса или завязки"), (not conclusion,"Нет подтверждённого вывода или развязки"),
                            (crossing,"Граница пересекает распознанную фразу"), (left_dep,"Начало зависит от предыдущей реплики"),
                            (right_dep,"Следующая реплика продолжает мысль"), (extension,"Возможный вывод находится за концом клипа")):
        if condition:
            review_flags.append(flag)
    return dict(status="NEEDS_REVIEW", rubric=ROLES[genre], thesis=_quote(thesis),
                supporting=[_quote(r) for r in evidence[:5]], examples=[_quote(r) for r in examples[:4]],
                conclusion=_quote(conclusion), last_line=_quote(last),
                before=_quote(previous), after=_quote(following), crossing=[_quote(row) for row in crossing],
                previous_link="Начало зависит от предыдущего контекста." if left_dep else "",
                next_link="После границы продолжается та же мысль." if right_dep else "",
                extend_to=extension["end"] if extension else None, extension_evidence=_quote(extension),
                flags=review_flags,
                metrics=dict(story_completeness=completeness_state,
                             hook_quality="candidate" if thesis and thesis["start"]-start <= 12 else "unverified",
                             standalone_clarity="context_needed" if left_dep or right_dep else "unverified",
                             retention_potential="unverified",
                             boundary_confidence="contested" if crossing or left_dep or right_dep else "provisional"))


def apply_review(row, review, window_start, speech, scenes):
    offset = row["start"]-window_start
    offsets = {name: getattr(review, name)-offset if getattr(review, name) is not None else None
               for name in ("hook_at", "payoff_at")}
    amended = review.model_copy(update=offsets)
    final = window_start+review.final_at if review.final_at is not None else None
    arc = row["narrative"]
    valid = (final is not None and row["start"] <= final < row["end"]
             and offsets["payoff_at"] is not None and row["start"]+offsets["payoff_at"] <= final+.02
             and bool(review.final_evidence.strip()) and not (review.missing_setup or review.continues_after)
             and not arc["crossing"] and not arc["extend_to"]
             and review.story_completeness == "verified" and review.standalone_clarity == "verified"
             and review.boundary_confidence == "verified")
    if not valid:
        amended = amended.model_copy(update={"standalone": False})
    updated = legacy_story.annotate(row, amended, speech, scenes)
    verified = valid and review.standalone and not row.get("disputed_boundary")
    arc = {**arc, "status": "VERIFIED" if verified else "NEEDS_REVIEW"}
    if verified:
        arc["conclusion"] = dict(start=final, end=final, text=review.final_evidence, origin="multimodal")
    arc["metrics"] = {key: getattr(review, key) for key in arc["metrics"]}
    if not verified:
        arc["metrics"].update(story_completeness="missing_evidence", boundary_confidence="contested")
    updated["narrative"] = arc
    return updated


def update_edited(story_map, previous, evidence):
    if story_map.get("version") != VERSION:
        return story_map
    genre = story_map["classification"]["kind"]
    rows = sentences(evidence.get("speech", []), story_map["duration"])
    old_by_id = {row["story_id"]: row for row in previous["parts"]}
    for index, part in enumerate(story_map["parts"], 1):
        old = old_by_id.get(part["story_id"])
        if old and (old["start"], old["end"]) == (part["start"], part["end"]):
            continue
        part.update(narrative=completeness(part["start"], part["end"], rows, genre, sentences_ready=True),
                    title=f"{LABELS[genre]} {index}", start_reason="Граница редактора", end_reason="Граница редактора",
                    split_alternatives=[], end_alternatives=[])
        part["decision"] = None
    legacy_story._link(story_map["parts"])
    story_map["chapters"] = _chapters(story_map["parts"])
    return story_map


def _chapters(parts):
    chapters = []
    for part in parts:
        arc = part["narrative"]
        argument = dict(story_id=part["story_id"], start=part["start"], end=part["end"],
                        thesis=arc["thesis"], supporting=arc["supporting"], examples=arc["examples"],
                        conclusion=arc["conclusion"], previous=arc["previous_link"], next=arc["next_link"])
        if chapters and arc["previous_link"] and _NUMBER.search((arc["thesis"] or {}).get("text", "")):
            chapters[-1]["arguments"].append(argument)
            chapters[-1].update(end=part["end"], transition=part["end_reason"])
        else:
            chapters.append(dict(start=part["start"], end=part["end"], title=part["title"], arguments=[argument],
                                 transition=part["end_reason"]))
    return chapters


def build(source_id, duration, evidence, *, genre="auto", source_kind=None, corrections=()):
    rows = sentences(evidence.get("speech", []), duration)
    classification = classify(rows, duration, genre, source_kind)
    kind = classification["kind"]
    points = candidates(rows, duration, evidence, kind)
    headings = {marker.get("index") for marker in evidence.get("markers", []) if marker.get("index") is not None}
    numbered_guide = kind == "commentary" and len(headings) >= 3
    classification["structure"] = "numbered_guide" if numbered_guide else "continuous"
    if numbered_guide:
        # Recurring numbered guide cards are authored chapter structure. Review those turns
        # for completeness separately from a continuous argument with a brief on-screen list.
        guided = legacy_story.build(source_id, duration, evidence)
        section_points = {row["end"]: row["boundary_reason"] for row in guided["parts"][:-1]}
        points = [dict(row, supported=False) for row in points if row["at"] not in section_points]
        points.extend(dict(at=at, supported=True, strength=5., reasons=["граница главы нумерованного руководства", label],
                           overlap=None, recurring_terms=[], previous="", following="", before_end=at)
                      for at, label in section_points.items())
        points.sort(key=lambda row: row["at"])
    timed_words = sorted((word["start"], word["end"]) for word in evidence.get("words", []))
    starts = [lo for lo, _ in timed_words]
    def crosses_word(at):
        index = bisect_right(starts, at)
        return any(lo+.025 < at < hi-.025 for lo, hi in timed_words[max(0,index-8):index])

    for point in points:
        if crosses_word(point["at"]):
            point["supported"] = False
            point["reasons"] = [*point["reasons"], "время попадает внутрь распознанного слова"]
    cuts = _optimize(points, duration)
    logs = {point["at"]: point for point in points}
    for old, at, reason in corrections:
        if old not in cuts[1:-1]:
            continue
        index = cuts.index(old)
        if (abs(at-old) <= 8 and cuts[index-1]+1 <= at <= cuts[index+1]-1 and not crosses_word(at)
                and not any(row["start"]+.02 < at < row["end"]-.02 for row in rows)):
            cuts[index] = at
            logs[at] = dict(logs[old], at=at, reasons=[*logs[old]["reasons"], reason])
    reasons = {0.: ["Начало записи"], duration: ["Конец записи"], **{at: point["reasons"] for at,point in logs.items()}}
    prepared = {**evidence, "speech": rows}
    parts = []
    for i, (lo, hi) in enumerate(zip(cuts, cuts[1:]), 1):
        part = legacy_story._make_part(source_id, lo, hi, prepared, reasons[lo], reasons[hi])
        arc = completeness(lo, hi, rows, kind, sentences_ready=True)
        topic_text = " ".join(row["text"] for row in rows if lo <= row["start"] < hi)
        content = arc["thesis"]["text"] if arc["thesis"] else ""
        topic = next((name for name, rx in _TOPIC_LABELS if re.search(rx, content, re.I)), None)
        if not topic:
            topic = next((name for name, rx in _TOPIC_LABELS if len(re.findall(rx, topic_text, re.I)) >= 4), None)
        part["title"] = f"{LABELS[kind]} {i} · {topic}" if topic else f"{LABELS[kind]} {i}"
        first_line = next((row["text"] for row in rows if lo <= row["start"] < hi), "")
        if part["category"] == "advertising" or (lo > duration*.88 and _OUTRO.search(first_line)):
            part["category"] = "advertising"
            part["title"] = "Рекламная вставка"
        elif lo == 0 and _START.search(logs.get(hi, {}).get("following", "")) and not arc["conclusion"]:
            part.update(category="intro", title="Вступление и план разбора")
        elif lo > duration*.85 and _RECAP.search(first_line):
            part["title"] = "Итог обзора"
        part.update(narrative=arc, start_reason=" · ".join(reasons[lo]), end_reason=" · ".join(reasons[hi]),
                    payoff=arc["conclusion"]["text"] if arc["conclusion"] else "",
                    recommendation_reason="Проверьте завершённость. "+(" ".join(arc["flags"]) or "Найдены реплики для проверки."))
        beats = [arc["thesis"], (arc["examples"] or arc["supporting"] or [None])[0], arc["conclusion"]]
        excerpts = list(dict.fromkeys(beat["text"][:175] for beat in beats if beat))
        part["story_summary"] = " / ".join(excerpts)
        alternates = [point for point in points if lo+20 < point["at"] < hi-20 and (
            point["supported"] or (hi-lo > 150 and not point.get("linked") and point.get("visual_cut")
            and point["overlap"] is not None and point["overlap"] <= .23))]
        part["split_alternatives"] = sorted(alternates, key=lambda p: -p["strength"])[:4]
        part["end_alternatives"] = sorted((p for p in points if p["supported"] and p["at"] != hi
                                           and abs(p["at"]-hi) <= 10 and p["at"] > lo+1),
                                          key=lambda p: -p["strength"])[:3]
        parts.append(part)
    for left, right in zip(parts, parts[1:]):
        local = logs.get(left["end"], {})
        if local.get("recurring_terms") or re.search(r"\b(?:part (?:one|two|three|\d+)|часть \d+)\b", local.get("following", ""), re.I):
            left["narrative"]["next_link"] = "Соседняя часть продолжает общую тему."
            right["narrative"]["previous_link"] = "Часть связана с общим тезисом."
    legacy_story._link(parts)
    chapters = _chapters(parts)
    return dict(version=VERSION, source_id=source_id, duration=duration, time_reference="source_video_s",
                parts=parts, classification=classification, chapters=chapters,
                boundary_candidates=[dict(p, selected=p["at"] in cuts) for p in points],
                grouped_boundaries=sum(not p["supported"] for p in points), revision=0, edits=[])
