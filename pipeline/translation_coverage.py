"""Indexed translation evidence for Studio. All times are clip-relative."""
from collections import Counter
from contextlib import contextmanager
from difflib import SequenceMatcher
import math

from pydantic import BaseModel, Field
from typing import Literal
import re

from .river_analysis_state import RiverAnalysisStop, RiverUncertain
from .dub_timing import TIMING_REVIEW
from .speech_integrity import RUSSIAN_CARDINAL_TOKENS, THOUSAND_FORMS, tokens
from .twitch_media import EditError

VERSION = "translation-coverage-v1"
NEEDS_REVIEW = "NEEDS_TRANSLATION_REVIEW"
PENDING_REVIEW = "pending_review"
EDIT_PENDING = "Изменённый перевод требует сверки."
NEIGHBOR_PENDING = "Соседняя реплика изменилась. Сверьте связь по смыслу."
NO_VERDICT = "Проверка не вернула результат для этого блока."


class ReviewRequired(EditError):
    pass


Speaker = Literal["streamer", "guest", "unknown"]
Emotion = Literal["neutral", "excited", "surprised", "sarcastic", "whispering", "angry", "amused", "tense"]


class TextLine(BaseModel):
    id: str
    text: str = Field(min_length=1, max_length=400)


Boundary = Literal["setup", "inside", "resolution"]


class FullLine(TextLine):
    boundary: Boundary = "inside"
    speaker: Speaker
    emotion: Emotion


class FullBatch(BaseModel):
    lines: list[FullLine]


class AdaptedBatch(BaseModel):
    lines: list[TextLine]


class Verdict(BaseModel):
    boundary: Boundary = "inside"
    id: str
    status: Literal["equivalent", "changed", "uncertain", "wording_only"]
    source_quote: str
    reason: str


class AuditBatch(BaseModel):
    lines: list[Verdict]


class OccurrenceAudit(BaseModel):
    lines: list[Verdict] = Field(min_length=1)


NUMBERED_HOOK = re.compile(r"^[1-9][0-9]?\.(?=\s|$)")


def dependent_fragment(block):
    """Do not spend on a free-standing function word while its context is disputed."""
    if block.get("manual_text") or block.get("coverage_status") == "human_verified":
        return False
    text = (block.get("verified_source_text") or block.get("source_text") or "").strip()
    return text.casefold().strip(",") in {"and", "but", "or", "not", "of", "in", "to", "the", "a", "an"}


def source_blocks(identity, transcript, *, previous_blocks=()):
    from .twitch_editor import stable_id
    blocks = []
    protected = {b["source_end"] for b in previous_blocks
                 if b.get("manual_text") or b["coverage_status"] in {"equivalent", "human_verified"}}
    protected.update(b["source_start"] for b in previous_blocks
                     if b.get("manual_text") or b["coverage_status"] in {"equivalent", "human_verified"})
    previous_fused = False
    for index, row in enumerate(transcript):
        speaker = row.get("speaker") or row.get("role")
        fused = row.get("timing_evidence") == "word_evidence_fusion_v1"
        for start, end, text in split_row(row):
            previous = blocks[-1] if blocks else None
            previous_speaker = previous["source_speaker"] if previous else None
            compatible = (previous_speaker == speaker or previous_speaker in {None, "unknown"}
                          or speaker in {None, "unknown"})
            numbered_hook = previous and NUMBERED_HOOK.fullmatch(previous["source_text"])
            max_gap = .04 if fused or previous_fused else (.6 if numbered_hook else .28)
            # Acoustic recovery can split a syntactic dependency at a pause.
            # Preserve speaker changes, real sentence boundaries and overlapping speech.
            if (previous and speaker == previous_speaker and not row.get("phrase_join")
                    and not re.match(r"(?:next|now|meanwhile|anyway)\b", text, re.I)
                    and previous["source_end"] not in protected and start not in protected):
                left = previous["source_text"].lower().split()
                right = text.lower().split()
                dependent = {"and", "but", "or", "the", "to", "in", "with", "not", "of"}
                if left[-1] in dependent or (len(right) <= 2 and right[0] in dependent and index+1 < len(transcript)):
                    max_gap = .55
            join = row.get("phrase_join") or {}
            if (previous and fused and previous_fused and start == row["start"]
                    and join.get("previous_end") == previous["source_end"] and join.get("category") == "segmentation"):
                max_gap = round(start-previous["source_end"], 9)
            # Fused times and the original decoder are independently rounded to
            # milliseconds. Join at most one quantization unit of overlap when
            # the turn advances. Keep the original word timestamps unchanged.
            min_gap = -.001 if fused or previous_fused else 0.
            if (previous and compatible and end > previous["source_end"]
                    and min_gap <= round(start-previous["source_end"], 9) <= max_gap
                    and len(previous["source_text"])+len(text) < 280
                    and (previous["source_text"][-1] not in ".?!" or numbered_hook)):
                previous["source_text"] += " " + text
                previous["source_end"] = end
                if previous_speaker in {None, "unknown"} and speaker not in {None, "unknown"}:
                    previous["source_speaker"] = speaker
                if previous["source_rows"][-1] != index:
                    previous["source_rows"].append(index)
            else:
                blocks.append(dict(source_text=text, source_start=start, source_end=end,
                                   source_speaker=speaker, source_rows=[index]))
            previous_fused = fused
    def boundary_key(block):
        return block["source_text"], block["source_start"], block["source_end"]

    verified = {}
    for block in previous_blocks:
        if block.get("manual_text") or block["coverage_status"] in {"equivalent", "human_verified"}:
            verified.setdefault(boundary_key(block), []).append(block["id"])
    for block in blocks:
        prior_ids = verified.get(boundary_key(block), [])
        block["id"] = prior_ids[0] if len(prior_ids) == 1 else stable_id(
            [VERSION, identity, block["source_rows"], block["source_text"], block["source_start"], block["source_end"]])
        block.update(start=block["source_start"], end=block["source_end"], speaker=block["source_speaker"] or "unknown")
    return blocks


def split_row(row):
    text = row["text"].strip()
    if not tokens(text):
        return
    words = row.get("words") or []
    if not words or tokens(" ".join(w["word"] for w in words)) != tokens(text):
        yield row["start"], row["end"], text
        return
    chunk = []
    for word in words:
        if chunk and ((chunk[-1]["word"].rstrip().endswith((".", "!", "?"))
                       and not (len(chunk) == 1 and NUMBERED_HOOK.fullmatch(chunk[0]["word"].strip())))
                      or word["start"] - chunk[-1]["end"] > .6):
            yield chunk[0]["start"], chunk[-1]["end"], " ".join(w["word"].strip() for w in chunk)
            chunk = []
        chunk.append(word)
    if chunk:
        yield chunk[0]["start"], chunk[-1]["end"], " ".join(w["word"].strip() for w in chunk)


def batches(rows):
    batch = []
    characters = 0
    for row in rows:
        size = len(row["source_text"])
        if batch and (len(batch) >= 6 or characters+size > 1050):
            yield batch
            batch, characters = [], 0
        batch.append(row)
        characters += size
    if batch:
        yield batch


def unique_lines(lines, ids):
    counts = Counter(line.id for line in lines)
    return {line.id: line for line in lines if line.id in ids and counts[line.id] == 1}


def usable_text(text):
    return bool(re.search(r"[а-яё]", text, re.IGNORECASE) and not re.search(r"[\[\]一-鿿]", text))


ENGLISH_FUNCTION_WORDS = frozenset(
    "a an and are as at be but for from has have he her him i in into is it me my no not of on or she that the them they this to was we were will with you your".split()
)


ENGLISH_THOUSANDS = re.compile(r"(?<![\w.,])\d{1,3}(?:[ \u00a0]*,[ \u00a0]*\d{3})+(?!\d)")
RUSSIAN_THOUSANDS = re.compile(r"(?<![\w.,])\d{1,3}(?:[ \u00a0\u202f]+\d{3})+(?!\d)")
SOURCE_NUMBER = re.compile(r"(?<![\w.,])(?P<number>\d+)(?!(?:[.,]\d|\w))")
ORDINAL_LABEL = re.compile(r"\b(?:chapter|episode|part|step|stage|level|mistake|number)\s+$", re.I)
RUSSIAN_ORDINAL_STEMS = ("перв", "втор", "треть", "четверт", "пят", "шест", "седьм",
                         "восьм", "девят", "десят")


RUSSIAN_SCALES = {**dict.fromkeys(THOUSAND_FORMS, 1000),
                  "миллион": 1_000_000, "миллиона": 1_000_000, "миллионов": 1_000_000}


def russian_spoken_integers(words):
    total = group = 0
    previous = None
    for word in (*words, ""):
        if word in RUSSIAN_SCALES:
            total += (group or 1) * RUSSIAN_SCALES[word]
            group, previous = 0, None
            continue
        item = RUSSIAN_CARDINAL_TOKENS.get(word)
        value = int(item) if item is not None else None
        if value is None or (previous is not None and (value >= previous or previous % 10)):
            if total or group or previous is not None:
                yield str(total + group)
            total = group = 0
        if value is not None:
            group += value
        previous = value


def spoken_numbers(source, russian):
    source = ENGLISH_THOUSANDS.sub(lambda match: re.sub(r"\D", "", match[0]), source)
    russian = RUSSIAN_THOUSANDS.sub(lambda match: re.sub(r"\D", "", match[0]), russian)
    russian_words = tokens(russian)
    digits = {match["number"] for match in SOURCE_NUMBER.finditer(russian)}
    digits.update(russian_spoken_integers(russian_words))
    scale_pattern = "|".join(RUSSIAN_SCALES)
    for match in re.finditer(rf"(?<![\w.,])(?:(?:от|между)\s+(?P<lower>\d+)\s+(?:до|и)\s+)?"
                             rf"(?P<upper>\d+)\s+(?P<scale>{scale_pattern})\b", russian.casefold()):
        for value in (match["lower"], match["upper"]):
            if value is not None:
                digits.add(str(int(value) * RUSSIAN_SCALES[match["scale"]]))
    ordinal_suffixes = r"(?:ый|ой|ий|ая|яя|ое|ее|е|ую|юю|ые|ие|ого|его|ому|ему|ым|им|ом|ем|ых|их|ей)"
    for match in SOURCE_NUMBER.finditer(source):
        number = match["number"]
        if number in digits:
            continue
        source_duration = re.match(r"[ -]+(second|minute|hour|day)s?\b", source[match.end():], re.I)
        time_stems = {"second": "секунд", "minute": "минут", "hour": "часов", "day": "днев"}
        if source_duration:
            stem = time_stems[source_duration[1].lower()]
            if any(word.startswith(prefix + stem) for word in russian_words
                   for prefix, value in RUSSIAN_CARDINAL_TOKENS.items() if value == number):
                continue
        index = int(number)-1
        if (0 <= index < len(RUSSIAN_ORDINAL_STEMS)
                and (ORDINAL_LABEL.search(source[:match.start()]) or match.start() == 0 and NUMBERED_HOOK.match(source))
                and any(re.fullmatch(RUSSIAN_ORDINAL_STEMS[index] + ordinal_suffixes, word) for word in russian_words)):
            continue
        yield number


EN_NEGATIVE = re.compile(
    r"\b(?:not(?!\s+(?:only|just)\b)|never|nothing|nobody|nowhere|none|neither|without|cannot|[a-z]+n['’]t)\b", re.I)
RU_NEGATIVE = re.compile(
    r"\b(?:не|ни|нет|нельзя|без|никак\w*|никто|никог\w*|ничег\w*|ничто|нигде|никуда|некого|нечего|"
    r"невозможн\w*|запрещ\w*|отсутств\w*|лиш[её]н\w*|отказ\w*|незачем|негде|некуда|некому|нечем|нечему|ничем)\b", re.I)
EN_COUNTS = dict(zip(
    "two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split(),
    map(str, range(2, 20)), strict=True))
EN_COUNTS.update(twice="2", thrice="3")
RU_COUNTS = {"дважды": "2", "вдвое": "2", "оба": "2", "обе": "2", "обоих": "2", "пара": "2", "пару": "2",
             "двое": "2", "трое": "3", "трижды": "3", "четверо": "4", "пятеро": "5", "шестеро": "6"}


def semantic_issue(source, russian):
    """A missing signal triggers review. Presence alone never verifies meaning."""
    if not russian:
        return None
    # An isolated personal pronoun cannot license a new negative predicate
    # borrowed from an adjacent sentence, even with an equivalent verdict.
    if (re.fullmatch(r"i|me|you|he|him|she|her|it|we|us|they|them", " ".join(tokens(source)), re.I)
            and RU_NEGATIVE.search(russian)):
        return dict(reason="К отдельному местоимению добавлено отрицание. Проверьте контекст реплики.",
                    source_quote=source, coverage_status="suspected", grounded=True, structural=True,
                    structural_kind="negation")
    negative = EN_NEGATIVE.search(source)
    if negative and not RU_NEGATIVE.search(russian):
        return dict(reason="В переводе требуется подтвердить отрицание исходной реплики.", source_quote=negative[0],
                    coverage_status="suspected", grounded=True, structural=True, structural_kind="negation")
    missing = next(spoken_numbers(source, russian), None)
    if missing is not None:
        return dict(reason="Число из оригинала не подтверждено в русском тексте.", source_quote=missing,
                    coverage_status="suspected", grounded=True, structural=True, structural_kind="number")
    words = tokens(source)
    ru = tokens(russian)
    counts = {RU_COUNTS.get(w, RUSSIAN_CARDINAL_TOKENS.get(w, w)) for w in ru}
    tens = {"twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"}
    for i, word in enumerate(words):
        value = EN_COUNTS.get(word)
        if not value or value in counts or (i and words[i-1] in tens):
            continue
        if i and ORDINAL_LABEL.search(words[i-1] + " ") and int(value) <= len(RUSSIAN_ORDINAL_STEMS):
            if any(w.startswith(RUSSIAN_ORDINAL_STEMS[int(value)-1]) for w in ru):
                continue
        if i+1 < len(words) and words[i+1] in {"hundred", "thousand", "million", "billion"}:
            continue
        return dict(reason="Проверьте количество, названное в исходной реплике.", source_quote=word,
                    coverage_status="suspected", grounded=True, structural=True, structural_kind="number")


def surface_issue(block):
    """Catch unspoken-English residue and simple numeric losses without requiring literal translation."""
    source = block.get("verified_source_text") or block["source_text"]
    russian = block.get("adapted_text", "")
    def keep_unverified_quote(match):
        name = next(group for group in match.groups() if group is not None)
        words = name.split()
        # An explicit, source-attested title is legitimate spoken content.
        # Quoting an ordinary English clause does not exempt it from review.
        title_words = [word for word in words if word[0].isupper()
                       and word.casefold() not in ENGLISH_FUNCTION_WORDS]
        if (len(title_words) >= 2 and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9 :&'’-]*", name)
                and re.search(r"(?<!\w)" + re.escape(name) + r"(?!\w)", source)):
            return " "
        return match.group()

    dialogue = re.sub(r'«([^»]+)»|“([^”]+)”|"([^"]+)"', keep_unverified_quote, russian)
    for match in re.finditer(r"[a-z]+(?:['’-][a-z]+)*(?:[ ]+[a-z]+(?:['’-][a-z]+)*){1,}", dialogue):
        phrase = match.group()
        words = tokens(phrase)
        if any(w in ENGLISH_FUNCTION_WORDS for w in words):
            return dict(reason="В тексте для озвучки осталась английская фраза.", source_quote=phrase,
                        coverage_status="suspected", grounded=True, structural=True, structural_kind="english")
    issue = semantic_issue(source, russian)
    if issue:
        return issue
    for identifier in re.findall(r"\b[A-Z]{1,5}\d{1,2}\b", source):
        compact = re.sub(r"[^\w]", "", russian.casefold())
        aliases = {"R2": ("rdr2", "reddead2", "reddeadredemption2", "рдр2", "реддед2")}
        if not any(term in compact for term in (identifier.casefold(), *aliases.get(identifier, ()))):
            return dict(reason="Игровое обозначение из исходной реплики требует сверки.",
                        source_quote=identifier, coverage_status="suspected", grounded=True, structural=True,
                        structural_kind="identifier")
    return None


def coverage(block, verdict):
    issue = surface_issue(block)
    if issue:
        return issue
    if verdict is None:
        return dict(coverage_status=PENDING_REVIEW, reason=NO_VERDICT, grounded=False, structural=False, source_quote="")
    if verdict.status in {"equivalent", "wording_only"}:
        return dict(coverage_status="equivalent", reason="", grounded=False, structural=False, source_quote="",
                    audit_boundary=getattr(verdict, "boundary", "inside"))
    original = tokens(block.get("verified_source_text") or block["source_text"])
    quote = tokens(verdict.source_quote)
    grounded = bool(quote) and any(original[i:i+len(quote)] == quote for i in range(len(original)))
    return dict(coverage_status="suspected", reason=verdict.reason, grounded=grounded,
                source_quote=verdict.source_quote)


def timing(blocks, duration):
    sequence = ordered(blocks)
    for index, block in enumerate(sequence):
        start, end = block["start"], block["end"]
        source_start, source_end = block["source_start"], block["source_end"]
        bounded = all(math.isfinite(x) for x in (start, end, source_start, source_end))
        previous = sequence[index-1] if index else None
        joins_previous = (previous and block.get("speaker") and previous.get("speaker") == block["speaker"]
                          and previous.get("emotion") == block.get("emotion")
                          and 0 <= start-previous["end"] <= .45 and end-previous["start"] <= 12
                          and tokens(block["source_text"]) in (["now"], ["so"], ["well"]))
        if not bounded or not (0 <= start < end <= duration+.001 and end-start >= (.15 if joins_previous else .17)
                               and start <= source_end+.5 and end >= source_start-.5):
            block["timing_status"] = "misaligned"
        elif block.get("timing_status") not in {"tts_review", TIMING_REVIEW, "rechecking_audio"}:
            block["timing_status"] = "ready"
    active = []
    for right in sequence:
        active = [left for left in active if left["end"] > right["start"]]
        if active:
            for block in (*active, right):
                if block["timing_status"] == "ready":
                    block["timing_status"] = "overlap"
        active.append(right)


def ordered(blocks):
    return sorted(blocks, key=lambda b: (b["start"], b["end"], b["source_rows"][0]))


def ready(blocks, *, audio_pending=False):
    return bool(blocks) and all(b["coverage_status"] in {"equivalent", "human_verified"} and (b["timing_status"] == "ready" or audio_pending and b["timing_status"] == "rechecking_audio")
               and usable_text(b["adapted_text"]) for b in blocks)


def apply_edits(clip, edits):
    blocks = [dict(block) for block in clip.get("translation_blocks", [])]
    by_id = {block["id"]: block for block in blocks}
    if len({edit.id for edit in edits}) != len(edits) or any(e.id not in by_id for e in edits):
        raise EditError("Список смысловых блоков изменился. Обновите задачу.")
    changed_ids = set()
    for edit in edits:
        block = by_id[edit.id]
        text = edit.text.strip()
        text_changed = block["adapted_text"] != text
        changed = any(block[key] != value for key, value in
                      (("adapted_text", text), ("start", edit.start), ("end", edit.end), ("speaker", edit.speaker)))
        if text and not usable_text(text):
            raise EditError("Введите русский текст реплики без ремарок в квадратных скобках.")
        if changed:
            block.update(adapted_text=text, start=edit.start, end=edit.end, speaker=edit.speaker,
                         timing_status="ready")
            block.pop("timing_reason", None)
            block.pop("tts_recognized", None)
            clip.update(preview_key=None, spoken=[])
        if text_changed:
            changed_ids.add(edit.id)
            block.update(coverage_status=PENDING_REVIEW if text else "missing", manual_text=bool(text),
                         reason=EDIT_PENDING, grounded=False, structural=False, source_quote="")
        issue = surface_issue(block) if text else None
        if edit.confirmed and text and (not issue or issue["structural_kind"] != "english"):
            block.update(coverage_status="human_verified", reason="", verified_text=text,
                         manual_text=block.get("manual_text", False))
    for i, block in enumerate(blocks):
        if block["coverage_status"] == "equivalent" and any(
                neighbor["id"] in changed_ids for neighbor in blocks[max(0,i-1):i+2]):
            block.update(coverage_status=PENDING_REVIEW, reason=NEIGHBOR_PENDING)
    publish(clip, blocks)


def refresh_review_counts(clip):
    blocks = clip.get("translation_blocks")
    if blocks is None:
        return
    for block in blocks:
        # Older drafts stored unreviewed edits and missing verdicts as suspicions.
        if block["coverage_status"] == "suspected" and block.get("reason") in {EDIT_PENDING, NEIGHBOR_PENDING, NO_VERDICT}:
            block.update(coverage_status=PENDING_REVIEW, grounded=False, structural=False, source_quote="")
    counts = Counter(block["coverage_status"] for block in blocks)
    clip.update(translation_missing=counts["missing"], translation_pending=counts[PENDING_REVIEW],
                translation_suspicions=counts["suspected"])


def publish(clip, blocks, *, audio_pending=False):
    for block in blocks:
        issue = surface_issue(block) if block["adapted_text"] else None
        if issue and (block["coverage_status"] != "human_verified" or issue["structural_kind"] == "english"):
            block.update(issue)
    for left, right in zip(blocks, blocks[1:]):
        previous = tokens(left["adapted_text"])
        if (len(previous) >= 4 and previous == tokens(right["adapted_text"])
                and tokens(left["source_text"]) != tokens(right["source_text"])
                and right["coverage_status"] != "human_verified"):
            right.update(coverage_status="suspected", reason="Русский текст дублирует соседний исходный блок.")
    timing(blocks, clip["end"]-clip["start"])
    complete = ready(blocks, audio_pending=audio_pending)
    clip.update(translation_blocks=blocks, translation_status="verified" if complete else NEEDS_REVIEW,
                scripted=complete,
                speaker_attribution={b["id"]: dict(speaker_role=b.get("source_speaker") or "unknown",
                    dubbing_voice=b["speaker"] if b["speaker"] in {"streamer", "guest"} else "streamer")
                    for b in blocks},
                turns=[dict(translation_id=b["id"], start=b["start"], end=b["end"], role=b["speaker"] if b["speaker"] in {"streamer", "guest"} else "streamer",
                            voice_assignment="default" if b["speaker"] == "unknown" else "assigned",
                            english=b["source_text"], russian=b["adapted_text"], emotion=b["emotion"],
                            source_span=dict(rows=b["source_rows"], start=round(clip["start"]+b["source_start"],3),
                                             end=round(clip["start"]+b["source_end"],3),
                                             token_count=len(tokens(b["source_text"]))))
                       for b in ordered(blocks) if usable_text(b["adapted_text"])])
    refresh_review_counts(clip)


def neighboring(all_blocks, batch, before, after, *, with_russian=False):
    i = all_blocks.index(batch[0])
    j = all_blocks.index(batch[-1])
    left = all_blocks[i-1] if i else None
    right = all_blocks[j+1] if j+1 < len(all_blocks) else None
    context = dict(previous=left["source_text"] if left else before,
                   following=right["source_text"] if right else after)
    if with_russian:
        context["previous_russian"] = left["adapted_text"] if left else ""
        context["following_russian"] = right["adapted_text"] if right else ""
    return context


@contextmanager
def resumable_batch(batch):
    # Keep request rows and neighboring text stable until all calls in the
    # batch return. Completed responses already live in the stage cache.
    snapshot = [dict(block) for block in batch]
    try:
        yield
    except RiverAnalysisStop:
        for block, original in zip(batch, snapshot):
            block.clear()
            block.update(original)
        raise


def delivery_repair_block(turn, blocks):
    ids = turn.get("semantic_ids")
    if not ids:
        return None
    by_id = {block["id"]: block for block in blocks}
    units = [by_id.get(id_) for id_ in ids]
    if any(not unit or unit.get("manual_text")
           or unit["coverage_status"] not in {"equivalent", "human_verified"} for unit in units):
        return None
    from .twitch_editor import stable_id

    return dict(id=stable_id(["delivery", ids]), source_text=" ".join(unit["source_text"] for unit in units),
                translated_text=" ".join(unit["translated_text"] for unit in units), adapted_text=turn["russian"])


def compact_dub(block, call, *, available_seconds):
    return repair_dub_text(block, call, "compact-dub", dict(available_seconds=round(available_seconds, 2)))


class EvidenceRepairLine(BaseModel):
    id: str
    text: str
    repair_type: Literal["NO_TEXT_CHANGE_REQUIRED", "VERIFY_ASR_AGAIN", "RESOLVE_ENTITY",
                         "CORRECT_PRONUNCIATION", "REPHRASE_WITH_SAME_MEANING", "REPAIR_TRANSLATION",
                         "COMPACT_DELIVERY", "MERGE_SPEECH_BLOCKS", "SPLIT_SPEECH_BLOCK", "INSUFFICIENT_EVIDENCE"]
    explanation: str
    canonical_name: str | None = None
    spoken_form: str | None = None
    display_form: str | None = None


class EvidenceRepairBatch(BaseModel):
    lines: list[EvidenceRepairLine]


class StudioRecoveryLine(EvidenceRepairLine):
    repair_type: Literal["KEEP_EXISTING_AUDIO", "VERIFY_WITH_ALIGNMENT", "RECHECK_WITH_ALTERNATIVE_ASR",
                         "REBUILD_CAPTION_ALIGNMENT", "RESOLVE_ENTITY", "CORRECT_PRONUNCIATION",
                         "REPHRASE_WITH_SAME_MEANING", "REPAIR_TRANSLATION", "COMPACT_DELIVERY",
                         "INSUFFICIENT_EVIDENCE"]


class StudioRecoveryBatch(BaseModel):
    lines: list[StudioRecoveryLine]


def evidence_grounded_compact(block, call, *, available_seconds, previous, following, readings):
    return evidence_grounded_repair(block, call, issue="TIMING_OVERFLOW", available_seconds=available_seconds,
                                    previous=previous, following=following, readings=readings)


def disputed_source_identity(source, alternatives):
    """Find one disputed name between independently matched source words."""
    original = list(re.finditer(r"[A-Za-z]+(?:'[A-Za-z]+)?", source))
    words = [m[0].casefold() for m in original]
    disputed = []
    for index in range(3, len(words)-3):
        name = original[index][0]
        if not re.fullmatch(r"[A-Z][a-z]{2,}", name):
            continue
        left = " ".join(words[index-3:index])
        after = index + 1 + (words[index+1] == "that")
        right = " ".join(words[after:after+3])
        if len(right.split()) != 3:
            continue
        pattern = r"(?:^| )" + re.escape(left) + r" ([a-z]+(?: [a-z]+){0,2}) " + re.escape(right) + r"(?:$| )"
        readings = [match.group(1) for text in alternatives
                    if (match := re.search(pattern, " ".join(tokens(text))))]
        original_middle = " ".join(words[index:after])
        if len(readings) >= 2 and any(reading != original_middle for reading in readings):
            if not any(set(reading.split()) & {"no", "not", "never", "without", "neither", "nor"} for reading in readings):
                disputed.append(name)
    return disputed[0] if len(disputed) == 1 else None


def subtitle_identity(source, alternatives, caption):
    """Replace a disputed identity only when original-language captions and ASR agree."""
    name = disputed_source_identity(source, alternatives)
    if not name:
        return None
    original = list(re.finditer(r"[A-Za-z]+(?:'[A-Za-z]+)?", source))
    indices = [index for index, match in enumerate(original) if match[0] == name]
    if len(indices) != 1:
        return None
    index = indices[0]
    after = index + 1 + (original[index+1][0].casefold() == "that")
    left = [match[0].casefold() for match in original[index-2:index]]
    right = [match[0].casefold() for match in original[after:after+3]]
    caption_words = re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", caption)
    lowered = [word.casefold() for word in caption_words]
    names = {word for i, word in enumerate(caption_words) if i >= 2
             and lowered[i-2:i] == left and lowered[i+1:i+4] == right
             and re.fullmatch(r"[A-Z][a-zA-Z]{2,}", word)}
    if len(names) != 1:
        return None
    replacement = names.pop()
    anchor = " ".join([*left, replacement.casefold(), *right])
    if replacement == name or not any(f" {anchor} " in f" {' '.join(tokens(text))} " for text in alternatives):
        return None
    return source[:original[index].start()] + replacement + source[original[after-1].end():]


def audit_neutral_source_reference(block, call, *, name, alternatives, previous, following):
    candidate = (block.get("first_translation") or "").strip()
    current = block["adapted_text"]
    from .dub_recovery import critical_tokens
    if (not usable_text(candidate) or tokens(candidate) == tokens(current)
            or critical_tokens(candidate) != critical_tokens(current)):
        return None
    row = dict(id=block["id"], source=block["source_text"], full=block["translated_text"], russian=candidate)
    context = dict(disputed_source_identity=name, source_readings=alternatives, previous=previous, following=following)
    audit = unique_lines(call("audit-neutral-source-reference", [row], context, AuditBatch).lines, {row["id"]})
    return candidate if coverage(dict(block, adapted_text=candidate), audit.get(row["id"]))[
        "coverage_status"] == "equivalent" else None


def audit_delivery_rewrite(block, call, candidate, *, previous, following, strategy, requirement):
    from .dub_recovery import same_atomic_facts

    if not same_atomic_facts(block["adapted_text"], candidate):
        return False
    row = dict(id=block["id"], source=block.get("verified_source_text") or block["source_text"],
               full=block["translated_text"], russian=candidate)
    answers = unique_lines(call("audit-evidence-grounded-dub-repair", [row],
                               {"previous": previous, "following": following,
                                "recovery_strategy": strategy, "required": requirement},
                               AuditBatch).lines, {row["id"]})
    answer = answers.get(row["id"])
    return (answer is not None and answer.status == "equivalent"
            and coverage(dict(block, adapted_text=candidate), answer)["coverage_status"] == "equivalent")


def evidence_grounded_repair(block, call, *, issue, available_seconds, previous, following, readings,
                              rejected=(), synthesis_text=None, known_entities=(), audio_recheck=None,
                              timing_evidence=None, strategy=None, acoustics=None, source_labels=()):
    if block.get("manual_text"):
        return None
    row = dict(id=block["id"], source=block.get("verified_source_text") or block["source_text"],
               russian=block["adapted_text"], full=block["translated_text"])
    latin_spans = re.compile(r"\b[A-Za-z][A-Za-z'-]+(?: [A-Za-z][A-Za-z'-]+){0,4}\b")
    alternate_spellings = sorted({
        name for reading in readings for name in latin_spans.findall(reading)
        if re.search(rf"(?<!\w){re.escape(name)}(?!\w)", row["source"], re.I)
        and not re.search(rf"(?<!\w){re.escape(name)}(?!\w)", row["russian"], re.I)
    })
    context = dict(available_seconds=round(available_seconds, 2), issue=issue,
                   previous=previous, following=following, recognized=readings,
                   **({"source_names_written_by_asr": alternate_spellings} if alternate_spellings else {}),
                   **({"rejected": list(rejected)} if rejected else {}),
                   **({"local_audio_recheck": audio_recheck} if audio_recheck else {}),
                   **({"measured_timing": timing_evidence} if timing_evidence else {}),
                   **({"recovery_strategy": strategy} if strategy else {}),
                   **({"acoustic_evidence": acoustics} if acoustics else {}),
                   **({"source_frame_labels": list(source_labels)} if source_labels else {}),
                   **({"synthesis_text": synthesis_text} if synthesis_text else {}))
    for entity in known_entities:
        candidate = phonetic_candidate(row, entity.get("canonical_name"), entity.get("spoken_form"),
                                       entity.get("display_form"))
        if (candidate and candidate["tts_text"] not in rejected
                and issue != "TIMING_OVERFLOW" and strategy in (None, "pronunciation")):
            return candidate
    schema = StudioRecoveryBatch if strategy else EvidenceRepairBatch
    proposals = unique_lines(call("evidence-grounded-dub-repair", [row], context, schema).lines, {row["id"]})
    item = proposals.get(row["id"])
    if strategy and item and item.repair_type in {"KEEP_EXISTING_AUDIO", "VERIFY_WITH_ALIGNMENT",
                                                "RECHECK_WITH_ALTERNATIVE_ASR", "REBUILD_CAPTION_ALIGNMENT"}:
        return dict(local_action=item.repair_type, explanation=item.explanation)
    allowed = {"COMPACT_DELIVERY"} if issue == "TIMING_OVERFLOW" else {
        "RESOLVE_ENTITY", "CORRECT_PRONUNCIATION", "REPHRASE_WITH_SAME_MEANING", "REPAIR_TRANSLATION"}
    if not item or item.repair_type not in allowed:
        return None
    if strategy == "contextual_entity_rephrase" and item.repair_type != "REPHRASE_WITH_SAME_MEANING":
        return None
    structured_rephrase = strategy in {"phrase_restructure", "name_boundary", "clear_name_delivery"}
    if (structured_rephrase or strategy in {"rephrase", "spoken_name_rephrase", "translate_common_term", "plain_clauses"}) and item.repair_type in {
            "CORRECT_PRONUNCIATION", "RESOLVE_ENTITY"}:
        return None
    if strategy in {"pronunciation", "phonetic_component"} and item.repair_type not in {
            "CORRECT_PRONUNCIATION", "RESOLVE_ENTITY"}:
        return None
    if item.repair_type == "CORRECT_PRONUNCIATION" or (
            item.repair_type == "RESOLVE_ENTITY" and item.canonical_name and item.spoken_form):
        candidate = phonetic_candidate(row, item.canonical_name, item.spoken_form, item.display_form)
        if not candidate or candidate["tts_text"] in rejected or item.text.strip() != row["russian"]:
            return None
        variants = [dict(row, russian=candidate["tts_text"])]
        if candidate["canonical_text"] != row["russian"]:
            variants.append(dict(row, id=row["id"] + "-canonical", russian=candidate["canonical_text"]))
        ids = {variant["id"] for variant in variants}
        audits = unique_lines(call("audit-evidence-grounded-dub-repair", variants, context, AuditBatch).lines, ids)
        return candidate if all(vid in audits and audits[vid].status == "equivalent" for vid in ids) else None
    if not usable_text(item.text):
        return None
    revised = item.text.strip()
    if structured_rephrase or strategy == "plain_clauses":
        original_words = tokens(row["russian"])
        revised_words = tokens(revised)
        if SequenceMatcher(None, original_words, revised_words, autojunk=False).ratio() >= .84:
            return None
    if strategy == "spoken_name_rephrase" and re.search(r"[A-Za-z]", revised):
        return None
    if (tokens(revised) == tokens(row["russian"]) or revised in rejected
            or issue == "TIMING_OVERFLOW" and len(revised) >= len(row["russian"])):
        return None
    from .dub_recovery import critical_tokens, same_atomic_facts
    if strategy == "atomic_claims":
        if item.repair_type != "REPHRASE_WITH_SAME_MEANING" or not same_atomic_facts(row["russian"], revised):
            return None
    elif critical_tokens(revised) != critical_tokens(row["russian"]):
        return None
    variants = [dict(row, russian=revised)]
    pronunciation = None
    if structured_rephrase and (item.canonical_name or item.spoken_form):
        pronunciation = phonetic_candidate(dict(row, russian=revised), item.canonical_name,
                                            item.spoken_form, item.display_form)
        if not pronunciation or pronunciation["tts_text"] in rejected:
            return None
        if strategy in {"name_boundary", "clear_name_delivery"}:
            # The exact entity already matched both texts. Keep the semantic
            # judge focused on the proposition and the entity's grammatical role.
            name = pronunciation["canonical_name"]
            pattern = rf"(?<!\w){re.escape(name)}(?!\w)"
            canonical_row = dict(row, **{key: re.sub(pattern, "<ENTITY>", text, flags=re.I)
                                 for key, text in (("source", row["source"]),
                                                   ("russian", pronunciation["canonical_text"]),
                                                   ("full", row["full"]))})
            checked = unique_lines(call("audit-source-name-semantics-v2", [canonical_row],
                                       {"entity_placeholder": "<ENTITY>"}, AuditBatch).lines, {row["id"]})
            return pronunciation if coverage(dict(block, source_text=row["source"], adapted_text=revised),
                                              checked.get(row["id"]))["coverage_status"] == "equivalent" else None
        variants.append(dict(row, id=row["id"]+"-spoken", russian=pronunciation["tts_text"]))
    ids = {variant["id"] for variant in variants}
    audit_stage = ("audit-neutral-source-reference" if strategy == "contextual_entity_rephrase"
                   else "audit-evidence-grounded-dub-repair")
    audits = unique_lines(call(audit_stage, variants,
                              context, AuditBatch).lines, ids)
    if pronunciation and not all(value in audits and audits[value].status == "equivalent" for value in ids):
        return None
    verdict = audits.get(row["id"])
    if strategy in {"atomic_claims", "contextual_entity_rephrase"} and (
            verdict is None or verdict.status != "equivalent"):
        return None
    if coverage(dict(block, source_text=row["source"], adapted_text=revised),
                verdict)["coverage_status"] == "equivalent":
        return pronunciation or revised
    return None


def phonetic_candidate(row, canonical, spoken, display=None):
    """Allow one explicitly anchored foreign phrase and keep the approved display text."""
    if (not canonical or not spoken
            or not re.fullmatch(r"[A-Za-z][A-Za-z' -]{2,79}", canonical)
            or not re.fullmatch(r"[А-Яа-яЁё][А-Яа-яЁё -]{2,79}", spoken)
            or not 1 <= len(canonical.split()) <= 5 or not 1 <= len(spoken.split()) <= 5):
        return None
    pattern = rf"(?<!\w){re.escape(canonical)}(?!\w)"
    if not re.search(pattern, row["source"], re.I):
        return None
    if display and display.casefold() != canonical.casefold():
        if not re.fullmatch(r"[А-Яа-яЁё][А-Яа-яЁё -]{2,79}", display) or len(display.split()) > 5:
            return None
        pattern = rf"(?<!\w){re.escape(display)}(?!\w)"
    matches = list(re.finditer(pattern, row["russian"], re.I))
    if len(matches) != 1:
        return None
    start, end = matches[0].span()
    text = row["russian"][:start] + spoken + row["russian"][end:]
    canonical_text = row["russian"][:start] + canonical + row["russian"][end:]
    from .dub_recovery import critical_tokens
    if critical_tokens(text) != critical_tokens(row["russian"]) or critical_tokens(canonical_text) != critical_tokens(text):
        return None
    return dict(canonical_name=canonical, source_evidence=row["source"], display_text=row["russian"],
                display_form=display, canonical_text=canonical_text, spoken_form=spoken,
                pronunciation_candidates=[spoken], tts_text=text)


def source_label_pronunciation(turn, correction):
    """Bind an attested on-screen spelling to an already-spoken source entity."""
    observed, canonical = correction["observed"], correction["canonical"]
    label, spoken = correction["source_label"], correction["spoken"]
    numeric_alias = (correction.get("kind") == "speaker_alias"
                     and re.fullmatch(r"\d{1,2}\s*-\s*\d{1,2}", observed)
                     and re.search(r"\b(?:me|i am|i'm|my name is|joining me)\b", turn["english"], re.I))
    if (not canonical or not (numeric_alias or re.fullmatch(r"[A-Za-z][A-Za-z' -]{2,79}", observed))
            or not re.fullmatch(r"[А-Яа-яЁё][А-Яа-яЁё -]{2,90}", spoken)):
        return None
    if not re.search(rf"(?<!\w){re.escape(canonical)}(?!\w)", label, re.I):
        return None
    pattern = rf"(?<!\w){re.escape(observed)}(?!\w)"
    source, source_count = re.subn(pattern, lambda _: canonical,
                                   turn.get("verified_english") or turn["english"], flags=re.I)
    display_form = correction.get("display_form")
    written_alias = correction.get("written_alias") if numeric_alias else None
    written = display_form or written_alias
    display_pattern = rf"(?<!\w){re.escape(written)}(?!\w)" if written else pattern
    display, display_count = re.subn(display_pattern, lambda _: display_form or canonical, turn["russian"], flags=re.I)
    if source_count != 1 or display_count != 1:
        return None
    row = dict(source=source, russian=display)
    pronunciation = phonetic_candidate(row, canonical, spoken, display_form)
    if not pronunciation:
        return None
    variants = [variant for variant in correction.get("audible_forms", [])[:3]
                if phonetic_candidate(row, canonical, variant, display_form)]
    previous = turn.get("phonetic_repair") or {}
    previous_speech = previous.get("tts_text", turn["russian"])
    actual, count = re.subn(display_pattern, lambda _: spoken, previous_speech, flags=re.I)
    if count != 1:
        return None
    readings = list(dict.fromkeys(
        re.sub(display_pattern, lambda _: variant, previous_form, flags=re.I)
        for previous_form in [previous_speech, *previous.get("audible_forms", [])]
        for variant in [spoken, *variants] if previous_form != previous_speech or variant != spoken
    ))[:16]
    entity_forms = [*previous.get("entity_forms", []), dict(spoken=spoken, variants=variants)]
    return dict(turn, russian=display, verified_english=source,
                phonetic_repair=dict(pronunciation, origin="source_frame", source_label=label,
                                     tts_text=actual, audible_forms=readings, entity_forms=entity_forms,
                                     prefer_cached=(observed.casefold() == canonical.casefold()
                                                    and previous.get("prefer_cached", True)),
                                     diagnosed_mispronunciation=bool(correction.get("confirmed_wrong_sound")
                                                                     or previous.get("diagnosed_mispronunciation"))))


def pronunciation_candidates(block, call, recognized):
    context = dict(recognized=recognized)
    repaired = repair_dub_text(block, call, "pronunciation-dub", context)
    if repaired:
        yield repaired
        context["rejected_wording"] = repaired
    expected_words, heard_words = tokens(block["adapted_text"]), tokens(recognized)
    matcher = SequenceMatcher(None, expected_words, heard_words, autojunk=False)
    context["wording_mismatches"] = [
        {"expected": " ".join(expected_words[i:j]), "heard": " ".join(heard_words[k:l])}
        for operation, i, j, k, l in matcher.get_opcodes() if operation != "equal"
    ][:6]
    rewritten = repair_dub_text(block, call, "rephrase-dub", context)
    if rewritten:
        yield rewritten


def repair_dub_text(block, call, stage, context):
    """Use a candidate only when an independent audit confirms the full source meaning."""
    if block.get("manual_text"):
        return None
    full = block["adapted_text"] if block.get("coverage_status") == "human_verified" else block["translated_text"]
    row = dict(id=block["id"], source=block["source_text"], full=full, russian=block["adapted_text"])
    # Only the semantic audit needs the full Russian draft. A fresh paraphrase
    # should start from the source so it doesn't copy the rejected structure.
    request_row = {key: row[key] for key in ("id", "source")} if stage == "rephrase-dub" else row
    candidates = unique_lines(call(stage, [request_row], context, AdaptedBatch).lines, {row["id"]})
    candidate = candidates.get(row["id"])
    if candidate is None or not usable_text(candidate.text):
        return None
    # A punctuation-only edit cannot resolve a mismatch in the spoken tokens.
    candidate_words = tokens(candidate.text)
    if candidate_words in (tokens(row["russian"]), tokens(context.get("rejected_wording", ""))):
        return None
    if stage == "compact-dub" and len(candidate.text.strip()) >= len(row["russian"]):
        return None
    audited = dict(row, russian=candidate.text.strip())
    audit_context = {key: context[key] for key in ("previous", "following") if key in context}
    verdicts = unique_lines(call("audit-"+stage, [audited], audit_context, AuditBatch).lines, {row["id"]})
    assessment = coverage(dict(block, adapted_text=audited["russian"]), verdicts.get(row["id"]))
    if assessment["coverage_status"] == "equivalent":
        return audited["russian"]
    return None


def reuse_trimmed_translation(blocks, previous):
    """Recover verified text for the same words at the same time after an editorial end trim."""
    saved = {}
    for block in previous:
        if block["coverage_status"] in {"equivalent", "human_verified"}:
            saved.setdefault(tuple(tokens(block["source_text"])), []).append(block)
    result = []
    for block in blocks:
        matched = [old for old in saved.get(tuple(tokens(block["source_text"])), [])
                   if abs(old["source_start"]-block["source_start"]) <= .08
                   and abs(old["source_end"]-block["source_end"]) <= .08]
        if len(matched) != 1:
            continue
        old = matched[0]
        fields = ("translated_text", "adapted_text", "coverage_status", "emotion", "speaker", "manual_text")
        result.append(dict(block, **{key: old[key] for key in fields if key in old}, adaptation_done=True, timing_status="ready"))
    return result


def process(blocks, previous, call, *, before="", after="", narration_style=None, defer_optional=None):
    """Use exact IDs for completeness and bounded repairs; semantic findings remain reviewable evidence."""
    previous = {b["id"]: b for b in previous}
    for block in blocks:
        saved = previous.get(block["id"])
        if saved:
            source_speaker = block["source_speaker"]
            source_rows = block["source_rows"]
            block.update(saved)
            block["source_rows"] = source_rows
            if source_speaker and not block.get("manual_text") and block["coverage_status"] != "human_verified":
                block.update(source_speaker=source_speaker, speaker=source_speaker)
            issue = surface_issue(block) if block["adapted_text"] else None
            if issue and (block["coverage_status"] != "human_verified" or issue["structural_kind"] == "english"):
                block.update(issue)
            elif not issue and block.get("structural_kind") == "number" and block["coverage_status"] == "suspected":
                block.update(coverage_status=PENDING_REVIEW, reason="", grounded=False)
                for key in ("structural_kind", "structural", "source_quote"):
                    block.pop(key, None)
        else:
            block.update(translated_text="", adapted_text="", speaker=block["source_speaker"] or "unknown",
                         emotion="neutral", coverage_status="missing", timing_status="ready")

    def request(stage, rows, context, schema):
        try:
            result = call(stage, rows, context, schema)
        except RiverAnalysisStop:
            raise
        except EditError:
            # A failed/invalid batch remains incomplete. Its smaller repair can still succeed.
            return {}
        return unique_lines(result.lines, {row["id"] for row in rows})

    def original(row):
        return dict(id=row["id"], source=row.get("verified_source_text") or row["source_text"],
                    speaker=row["source_speaker"])

    def texts(row):
        pair = dict(original(row), full=row["translated_text"], russian=row["adapted_text"])
        if narration_style:
            pair["emotion"] = row["emotion"]
        return pair

    def apply_full(block, line):
        if line and usable_text(line.text):
            block.update(translated_text=line.text.strip(), adapted_text=line.text.strip(),
                         translation_boundary=getattr(line, "boundary", "inside"),
                         speaker=block["source_speaker"] or line.speaker, emotion=line.emotion, coverage_status=PENDING_REVIEW)
            return True
        return False

    def context_for(batch, targets, *, with_russian=False):
        context = neighboring(blocks, batch, before, after, with_russian=with_russian)
        if len(targets) != len(batch):
            context["neighbors_by_id"] = {
                block["id"]: neighboring(blocks, [block], before, after, with_russian=with_russian)
                for block in targets
            }
        return context

    def audit(rows, context, stage):
        return request(stage, [texts(b) for b in rows], context, AuditBatch)

    for batch in batches(blocks):
        with resumable_batch(batch):
            pending = [b for b in batch if b["coverage_status"] not in {"equivalent", "human_verified"}]
            for b in pending:
                if not b["adapted_text"] and usable_text(b["translated_text"]):
                    b.update(adapted_text=b["translated_text"], coverage_status=PENDING_REVIEW)
            missing = [b for b in pending if not b["translated_text"] and not b.get("manual_text")]
            if missing:
                full = request("full", [original(b) for b in missing], context_for(batch, missing), FullBatch)
                for b in missing:
                    if not apply_full(b, full.get(b["id"])) and not b.get("missing_repair_attempted"):
                        b["missing_repair_attempted"] = True
                        nearby = neighboring(blocks, [b], before, after)
                        recovered = request("missing-repair", [original(b)], nearby, FullBatch)
                        apply_full(b, recovered.get(b["id"]))
            available = [b for b in pending if usable_text(b["adapted_text"])]
            if not available:
                continue
            # Adaptation is optional. It cannot erase the original full translation.
            new = [b for b in available if not b.get("manual_text") and not b.get("adaptation_done")]
            if new:
                try:
                    adapted = request("adapt", [texts(b) for b in new], context_for(batch, new), AdaptedBatch)
                except RiverUncertain as error:
                    if defer_optional is None or any(
                        not usable_text(b["translated_text"]) or b["adapted_text"] != b["translated_text"] for b in new
                    ):
                        raise
                    # The independent semantic audit can certify the intact full
                    # translation. Keep the paid adaptation dispatch unresolved.
                    defer_optional(error)
                    for b in new:
                        b["adaptation_request_id"] = error.pending.get("request_id")
                    adapted = {}
                for b in new:
                    line = adapted.get(b["id"])
                    if line and usable_text(line.text):
                        from .narration import accept_register
                        if not narration_style or accept_register(b["source_text"],b["translated_text"],line.text,
                                                                   b["emotion"],narration_style):
                            b["adapted_text"] = line.text.strip()
                        else:
                            b["rejected_register"] = line.text.strip()
                    b["adaptation_done"] = True
    for batch in batches(blocks):
        with resumable_batch(batch):
            available = [b for b in batch if b["coverage_status"] not in {"equivalent", "human_verified"}
                         and usable_text(b["adapted_text"])]
            if not available:
                continue
            context = context_for(batch, available, with_russian=True)
            # Repeated identical lines can be omitted even by a one-line audit.
            # Bind the next independent verdict to its specific occurrence.
            counts = Counter(b["source_text"] for b in blocks)
            repeated = [b for b in available if counts[b["source_text"]] > 1
                        and b.get("reason") == NO_VERDICT and not b.get("occurrence_audited")]
            regular = [b for b in available if b not in repeated]
            verdicts = audit(regular, context, "audit") if regular else {}
            if repeated:
                targets = [dict(texts(b), clip_relative_s=[b["source_start"],b["source_end"]]) for b in repeated]
                verdicts.update(request("audit-occurrences", targets, context, OccurrenceAudit))
                for b in repeated:
                    b["occurrence_audited"] = True
            for b in available:
                verdict = verdicts.get(b["id"])
                if verdict is None and not b.get("missing_audit_attempted"):
                    b["missing_audit_attempted"] = True
                    nearby = neighboring(blocks, [b], before, after, with_russian=True)
                    verdict = audit([b], nearby, "audit-missing").get(b["id"])
                assessment = coverage(b, verdict)
                if assessment["coverage_status"] == "suspected" and not b.get("manual_text"):
                    nearby = neighboring(blocks, [b], before, after, with_russian=True)
                    if b["adapted_text"] != b["translated_text"]:
                        b["rejected_adaptation"] = b["adapted_text"]
                        b["adapted_text"] = b["translated_text"]
                        verdict = audit([b], nearby, "audit-full").get(b["id"])
                        assessment = coverage(b, verdict)
                    if (assessment.get("structural") or verdict and verdict.status == "changed" and assessment["grounded"]) and not b.get("repair_attempted"):
                        b["repair_attempted"] = True
                        target = [dict(texts(b), finding=assessment["reason"], quote=assessment["source_quote"])]
                        repaired = request("semantic-repair", target, nearby, FullBatch)
                        original_translation = b["translated_text"]
                        if apply_full(b, repaired.get(b["id"])):
                            b["first_translation"] = original_translation
                            assessment = coverage(b, audit([b], nearby, "audit-repair").get(b["id"]))
                b.update(assessment)
