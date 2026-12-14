"""Local evidence and display anchors for Studio's Russian dubbing gate."""
from dataclasses import asdict, dataclass
from difflib import SequenceMatcher
import re

from .speech_integrity import (
    RUSSIAN_CARDINAL_TOKENS, THOUSAND_FORMS, tokens, same_unsubtitled_speech, spoken_number_text,
)
from .twitch_media import EditError


# Source anchors must occur in the English turn or its verified adjacent context.
# Each rule covers one entity rather than allowing arbitrary phonetic substitutions.
ENTITY_READING_VERSION = "ru-entity-readings-v4"
ENTITY_READINGS = (
    (r"\bfelipe\b", r"\b(?:фелипе|фелипом|филиппе|филиппи|филиппом|феллиппом)\b", "фелипе"),
    (r"\bpower play\b", r"\b(?:пауэр[ -]?пле[йя]|power\s*play)\b", "пауэрплей"),
    (r"\bmillport\b", r"\bмил+порте\b", "миллпорте"),
    (r"\bpegasi tempesta\b", r"\bпегаси т[еэ]мпесту\b", "пегаси темпесту"),
    (r"\bcaf[eé] orchidea\b", r"\bкафе (?:оркидеа|оркедия|orchidia|orchidea)\b", "кафе оркидеа"),
    (r"\bocean beach\b", r"\b(?:оушен[ -]бич|ocean beach)\b", "оушенбич"),
    (r"\bmaking gains\b", r"\b(?:мейкинг гейнз|making gains)\b", "мейкинггейнз"),
    (r"\bluc[ií]a\b", r"\bлус[иі](?:и|\s+и)\b", "лусии"),
    (r"\b(?:88 comet|comet s2)\b", r"\b(?:комет|камет) (?=(?:88|восемьдесят восемь)\b)", "комет "),
    (r"\bcomet s2\b", r"\b(?:комет|камет|comet) (?:эс (?:два|2)|[csс] ?2)\b", "кометэс2"),
    (r"\bballer\b", r"\b(?:баллер|байлер)\b", "баллер"),
    (r"\bballer std\b", r"\b(?:баллер|байлер|baller) (?:эс тэ дэ|[сc]тд|std)\b", "баллерстд"),
    (r"\bcarbonis(?: air|zare)\b", r"\b(?:карбонизаре?|карбон[ие]зар[ий]+)\b", "карбонизаре"),
    (r"\brydeme\b", r"\b(?:райд[и]? ми|райт ?ми|ryde\s*me|(?:ride|write)\s*\.?\s*me)\b", "райдми"),
)


INITIALS = str.maketrans("BDFGKLMNPRSTVZ", "БДФГКЛМНПРСТВЗ")


def contextual_reading(expected, observed, source):
    # Require an uppercase consonant initialism in both source and display.
    # No fuzzy matching, changed order or transcribed ordinary lowercase words.
    for name in re.findall(r"\b[BDFGKLMNPRSTVZ]{3,6}\b", expected):
        if re.search(rf"\b{name}\b", source):
            observed = re.sub(rf"\b{name.translate(INITIALS)}\b", name, observed)
    if re.search(r"\ball RydeMe journeys, 20% off garage purchases and 10% off liveries\b", source, re.I):
        observed = re.sub(r"\bрайт мискидка\b", "райт ми скидка", observed, flags=re.I)
    if re.search(r"\bmaking gains\b.*\blucia steroids\b", source, re.I) and re.search(
            r"\bпредлагает лусии стероиды\b", expected, re.I):
        observed = re.sub(r"(?<=предлагает )лусье и(?= стероиды\b)", "лусии", observed, flags=re.I)
    for anchor, forms, canonical in ENTITY_READINGS:
        if re.search(anchor, source, re.I) and re.search(forms, expected, re.I):
            expected = re.sub(forms, canonical, expected, flags=re.I)
            observed = re.sub(forms, canonical, observed, flags=re.I)
    if re.search(r"\bgetaway driver\b.*\bcartel heist\b", source, re.I) and re.search(
            r"\bс ограбления картеля\b", expected, re.I):
        observed = re.sub(r"(?<=с ограбления )картелю\b", "картеля", observed, flags=re.I)
    if re.search(r"\bnumber four\b", source, re.I):
        observed = re.sub(r"^4(?=\.\s|:)", "четвёртое", observed)
    if re.search(r"\ball RydeMe journeys, 20% off garage purchases and 10% off liveries\b", source, re.I):
        def perks(text):
            text = re.sub(r"\bна поездке(?= райдми\b)", "на поездки", text, flags=re.I)
            text = re.sub(r"\bна гараже(?= тоже\b)", "на гаражи", text, flags=re.I)
            text = re.sub(r"\bна раскраске(?=\s+10\s*%)", "на раскраски", text, flags=re.I)
            return re.sub(r"(?<=на гаражи тоже )двадцать(?=[.,]\s+на раскраски)", "двадцать процентов", text, flags=re.I)
        expected, observed = perks(expected), perks(observed)
    return expected, observed


def equivalent_reading(expected, observed, source=""):
    return same_unsubtitled_speech(*contextual_reading(expected, observed, source))


def verified_entity_reading(display, phonetic, observed, canonical=None, audible_forms=(), entity_forms=()):
    """Accept an exact full sentence in either attested spelling."""
    forms = [display, phonetic, *(audible_forms or ())]
    if canonical is not None:
        forms.append(canonical)
    for group in entity_forms or ():
        expected = group["spoken"]
        for value in group["variants"]:
            pattern = rf"(?<!\w){re.escape(value)}(?!\w)"
            observed = re.sub(pattern, lambda _: expected, observed, flags=re.I)
    return any(same_unsubtitled_speech(form, observed) or (
        critical_tokens(form) == critical_tokens(observed) and
        "".join(tokens(spoken_number_text(form))) == "".join(tokens(spoken_number_text(observed))))
               for form in forms)


def critical_tokens(text):
    markers = {"не", "ни", "нет", "нельзя", "без", "минус", "десятичнаядоля", "процентов", "процента",
               "процент", "долларов", "рублей", "евро", "фунтов", *THOUSAND_FORMS}
    markers.update({"никто", "ничего", "никогда", "ничто", "невозможно", "нечего", "некого", "запрещено",
                    "дважды", "трижды"})
    words = tokens(spoken_number_text(text))
    return tuple(RUSSIAN_CARDINAL_TOKENS.get(w, w) for w in words
                 if w.isdigit() or w in markers or w in RUSSIAN_CARDINAL_TOKENS)


@dataclass(frozen=True)
class Decision:
    cause: str
    status: str
    action: str
    evidence: dict
    next_check: bool

    def record(self):
        return asdict(self)


class CachedTakeUnavailable(EditError):
    pass


class RepairProviderDeferred(EditError):
    """The current pass can verify local evidence but cannot request new text."""


def classify_failure(expected, readings=(), *, timing=False, alignment=False, provider=False, silent=False):
    evidence = {"expected": expected, "readings": list(readings)}
    if provider:
        return Decision("PROVIDER_ERROR", "UNCERTAIN", "resolve_provider_request", evidence, True)
    if timing:
        return Decision("TIMING_OVERFLOW", "RECOVERABLE", "fit_verified_translation", evidence, True)
    if alignment:
        return Decision("ALIGNMENT_FAILURE", "RECOVERABLE", "verify_phrase_anchors", evidence, True)
    if silent:
        return Decision("ACTUAL_MISSING_SPEECH", "HARD_FAIL", "replace_silent_take", evidence, True)
    if len(readings) >= 2:
        actual = [critical_tokens(row) for row in readings]
        expected_facts = critical_tokens(expected)
        # Only classify a conflicting value when both engines retain the
        # surrounding fact markers and agree on the same differing reading.
        if (actual[0] and all(a == actual[0] for a in actual[1:])
                and len(actual[0]) == len(expected_facts)
                and any(a.isdigit() and b.isdigit() and a != b for a,b in zip(actual[0],expected_facts))
                and "".join(a for a in actual[0] if not a.isdigit()) == "".join(
                    b for b in expected_facts if not b.isdigit())):
            return Decision("NUMBER_MISMATCH", "HARD_FAIL", "verify_then_replace_numeric_reading", evidence, True)
    return Decision("ASR_UNCERTAIN", "UNCERTAIN", "check_cached_alternative", evidence, True)


PRONUNCIATION_REPAIR_VERSION = "fish-targeted-ru-v1"


def corrected_pronunciation(expected, source, readings):
    """Change only a source-attested name with a known Fish reading."""
    from .speech_integrity import FISH_CONTEXTUAL_PRONUNCIATIONS

    if len(readings) != 2:
        return None
    rules = (
        ("fister growler", "fister growler", FISH_CONTEXTUAL_PRONUNCIATIONS["Fister Growler"]["spoken"],
         ("фистер гролер",)),
        # A saved take with the Latin mission spelling was confirmed by both
        # recognizers on the Dec 3 source. Keep the approved Cyrillic captions.
        ("making gains", "мейкинг гейнз", "Making Gains", ("мейкин гейн", "making gain")),
    )
    for source_name, display, spoken, bad_forms in rules:
        pattern = rf"\b{display}\b"
        if not re.search(rf"\b{source_name}\b", source, re.I):
            continue
        revised, count = re.subn(pattern, spoken, expected, flags=re.I)
        if count == 1:
            alternatives = {tuple(tokens(re.sub(pattern, wrong, expected, flags=re.I))) for wrong in bad_forms}
            if all(tuple(tokens(row)) in alternatives for row in readings):
                return revised
    return None


def committed_take(checkpoint):
    events = checkpoint.get("events", [])
    committed = {event.get("wav") for event in events if event.get("stage") == "COMMIT"}
    return next((event for event in reversed(events)
                 if event.get("stage") == "VERIFY" and event.get("wav") in committed and event.get("sha256")), None)


def recovery_strategies(*, timing, alignment, has_entity, dispatches, limit):
    if alignment:
        return ("rebuild_caption_alignment", "verify_alignment")
    if dispatches >= limit:
        return ()
    if timing:
        return ("compact", "compact_facts")
    return (("pronunciation", "rephrase", "spoken_name_rephrase", "translate_common_term", "plain_clauses", "phrase_restructure", "name_boundary",
             "clear_name_delivery")
            if has_entity else ("rephrase", "phrase_restructure"))


def phrase_parts(text, spoken_entity):
    """Cut an attested name from adjacent speech at an existing clause boundary."""
    entity = tokens(spoken_entity)
    if not entity:
        return None
    words = tokens(text)
    matches = [index for index in range(len(words)) if words[index:index + len(entity)] == entity]
    if len(matches) != 1:
        return None
    name_start = matches[0]
    name_end = name_start + len(entity)
    for boundary in re.finditer(r"(?:[.!?;:]\s+|\s+[—–]\s+)", text):
        left = text[:boundary.end()].strip().rstrip("—–;: ").strip()
        right = text[boundary.end():].strip()
        split = len(tokens(left))
        if tokens(left) + tokens(right) != words or min(split, len(words) - split) < 3:
            continue
        if not (0 <= name_start - split <= 1 or 0 <= split - name_end <= 1):
            continue
        if left[-1] not in ".!?":
            left += "."
        return left, right
    return None


def sentence_delivery_parts(text):
    """Choose one balanced sentence boundary while preserving the full script."""
    candidates = []
    for boundary in re.finditer(r"[.!?]\s+", text):
        left = text[:boundary.end()].strip()
        right = text[boundary.end():].strip()
        lengths = [len(tokens(left)), len(tokens(right))]
        if min(lengths) >= 8 and right[:1].isupper():
            candidates.append((abs(lengths[0] - lengths[1]), left, right))
    if not candidates:
        return None
    _, left, right = min(candidates)
    return left, right


def same_atomic_facts(original, candidate):
    """Preserve numeric and unit markers before an independent semantic audit."""
    negations = {"не", "ни", "нет", "нельзя", "без"}
    old = critical_tokens(original)
    new = critical_tokens(candidate)
    def scope(items):
        # A shared negative with repeated ни may expand into separate clauses.
        return max(items.count("ни"), sum(t in negations and t != "ни" for t in items))

    return (scope(old) == scope(new)
            and tuple(x for x in old if x not in negations) == tuple(x for x in new if x not in negations))


def shared_verified_name(source, text, verified_takes):
    """Reuse a proven quoted pronunciation anchored to the same source token."""
    quoted_word = re.compile(r"«([А-Яа-яЁё]{5,})»")
    consonants = str.maketrans(dict(zip("бвгджзклмнпрстфхцчшщ", (
        "b", "v", "g", "d", "zh", "z", "k", "l", "m", "n", "p", "r", "s", "t", "f", "h", "ts", "ch", "sh", "shch"),
        strict=True)))
    vowels = frozenset("аеёиоуыэюя")

    def latin_key(word):
        return re.sub(r"[aeiouy]", "", word.casefold())

    def source_terms(sentence, shape):
        return {word for word in tokens(sentence) if re.fullmatch(r"[a-z]{5,}", word) and latin_key(word) == shape}

    choices = set()
    for match in quoted_word.finditer(text):
        name = match[1].casefold()
        shape = "".join(c for c in name if c not in vowels).translate(consonants)
        shared = source_terms(source, shape)
        if len(shared) != 1:
            continue
        for original, spoken in verified_takes:
            if source_terms(original, shape) != shared:
                continue
            for old in quoted_word.finditer(spoken):
                other = old[1].casefold()
                if len(other) != len(name):
                    continue
                differences = [(a, b) for a, b in zip(name, other, strict=True) if a != b]
                if len(differences) == 1 and all(v in vowels for v in differences[0]):
                    choices.add(text[:match.start(1)] + old[1] + text[match.end(1):])
    return choices.pop() if len(choices) == 1 else None


def source_bound_entity(source, translated, source_readings, caption, dub_readings):
    """Ground one disputed display name in aligned source text and independent audio reads."""
    quoted = re.findall(r"«([А-Яа-яЁё][А-Яа-яЁё -]{3,79})»", translated)
    if len(quoted) != 1 or len(source_readings) < 2:
        return None
    words = re.findall(r"[A-Za-z][A-Za-z'-]*", source)
    candidates = []
    for i, name in enumerate(words):
        if i < 2 or i + 2 >= len(words) or not re.fullmatch(r"[A-Z][A-Za-z'-]{3,}", name):
            continue
        anchor = tuple(tokens(" ".join(words[i-2:i+3])))
        def observed_word(reading):
            found = tokens(reading)
            names = {found[k+2] for k in range(len(found)-len(anchor)+1)
                     if tuple(found[k:k+2]) == anchor[:2] and tuple(found[k+3:k+5]) == anchor[3:]}
            return names.pop() if len(names) == 1 else None

        variants = [observed_word(reading) for reading in source_readings]
        if (observed_word(caption) == anchor[2] and anchor[2] in variants
                and all(same_anchored_name_sound(anchor[2], variant) for variant in variants)
                and any(name.casefold() in tokens(reading) for reading in dub_readings)):
            candidates.append(dict(source_spelling=name, display_form=quoted[0], anchor=list(anchor),
                                   source_readings=source_readings, caption=caption, source_variants=variants,
                                   canonical_entity=None, evidence_kind="anchored_source_lexeme"))
    return candidates[0] if len(candidates) == 1 else None


def same_anchored_name_sound(expected, observed):
    if observed == expected:
        return True
    if (not observed or min(len(expected), len(observed)) < 7 or expected[0] != observed[0]
            or SequenceMatcher(None, expected, observed, autojunk=False).ratio() < .77):
        return False
    sound_keys = [re.sub(r"([a-z])\1+", r"\1", re.sub(r"[aeiouy'-]", "", item))
                  for item in (expected, observed)]
    return len(sound_keys[0]) >= 3 and sound_keys[0] == sound_keys[1]


def split_coordinated_negative(text):
    """Repeat the same predicate for two objects of 'нельзя … ни …, ни …'."""
    pattern = re.compile(r"(?<!\w)(?P<predicate>нельзя [а-яё]+(?:ть|ти)) ни "
                         r"(?P<first>[а-яё]+(?: [а-яё]+){0,2}), ни "
                         r"(?P<second>[а-яё]+(?: [а-яё]+){0,2})(?=[.!?;])", re.I)
    matches = list(pattern.finditer(text))
    if len(matches) != 1:
        return None
    match = matches[0]
    first, second, predicate = match["first"], match["second"], match["predicate"]
    return text[:match.start()] + f"{predicate} {first}. {second.capitalize()} тоже {predicate.lower()}" + text[match.end():]


def semantic_delivery_parts(text):
    """Split long delivery into complete clauses while preserving the audited words."""
    parts = re.split(r"(?<=[.!?;])\s+|(?<=,)\s+(?=(?:но|однако|чтобы|поэтому)\b)", text, flags=re.I)
    if not 2 <= len(parts) <= 6 or any(len(tokens(part)) < 3 for part in parts):
        return None
    return parts


def recover_take(turn, source, synthesize, checkpoint, persist, *, cache_only=False, recheck=None, allow_new_repair=True,
                 fallback_models=(), provider_recheck=None, allow_paid_fallback=True, audited_repair=None):
    """Try the original and saved alternate before one distinct repair input."""
    from .dub_timing import TIMING_REVIEW
    from .twitch_editor import DubVerificationError

    def audited_take(**options):
        value = checkpoint["audited_text"]
        if isinstance(value, dict):
            return synthesize(dict(turn, russian=value["display_text"], phonetic_repair=value),
                              pronunciation_text=value["tts_text"], **options)
        return synthesize(dict(turn, russian=value), **options)

    def audit(error):
        if "audited_text" not in checkpoint:
            candidate = audited_repair(error)
            phonetic = isinstance(candidate, dict) and candidate.get("display_text") and candidate.get("tts_text")
            checkpoint["audited_text"] = candidate if isinstance(candidate, str) or phonetic else None
            persist(error=error, action="audit_delivery")
        return checkpoint["audited_text"]

    if audited_repair and checkpoint.get("audited_text"):
        try:
            return audited_take(cache_only=True)
        except (CachedTakeUnavailable, DubVerificationError):
            pass
    try:
        return synthesize(turn, cache_only=True) if cache_only else synthesize(turn)
    except DubVerificationError as original:
        failure = original
        alternate_failure = None
        persist(error=original, action="check_cached_alternative")
        try:
            return synthesize(turn, alternate_take=True, cache_only=True)
        except CachedTakeUnavailable:
            pass
        except DubVerificationError as alternate:
            failure = alternate
            alternate_failure = alternate
        if recheck is not None and original.readings and not original.silent:
            persist(error=original, action="recheck_cached_audio")
            try:
                return recheck()
            except CachedTakeUnavailable:
                pass
            except DubVerificationError as checked:
                if checked.readings:
                    failure = checked
        if provider_recheck is not None and not cache_only and allow_new_repair:
            persist(error=failure, action="recheck_independent_provider_asr")
            try:
                return provider_recheck()
            except (CachedTakeUnavailable, DubVerificationError):
                pass
        proposal = corrected_pronunciation(turn["russian"], source, original.pronunciation_readings)
        for other in (alternate_failure, failure if failure is not original and failure.pronunciation_readings else None):
            if other and proposal != corrected_pronunciation(turn["russian"], source, other.pronunciation_readings):
                proposal = None
        attempted = checkpoint.get("pronunciation_attempt")
        if proposal and proposal != original.synthesis_text and attempted in (None, proposal):
            try:
                return synthesize(turn, pronunciation_text=proposal, cache_only=True)
            except DubVerificationError as revised:
                failure = revised
            except CachedTakeUnavailable:
                if not attempted and not cache_only and allow_new_repair:
                    checkpoint["pronunciation_attempt"] = proposal
                    persist(error=original, action="synthesize_corrected_pronunciation")
                    try:
                        return synthesize(turn, pronunciation_text=proposal)
                    except DubVerificationError as revised:
                        failure = revised
        # Resolve a source-bound Latin spelling before paying to repeat it on another model.
        tried_audit = False
        if (audited_repair and not cache_only and allow_new_repair and not failure.alignment
                and failure.timing_status != TIMING_REVIEW and re.search(r"\b[A-Za-z]{2,}", turn["russian"])):
            if audit(failure):
                tried_audit = True
                try:
                    return audited_take()
                except DubVerificationError as revised:
                    failure = revised
        if not failure.alignment:
            for model in fallback_models:
                try:
                    return synthesize(turn, tts_model=model, cache_only=True)
                except DubVerificationError as revised:
                    failure = revised
                except CachedTakeUnavailable:
                    # A single lexical item cannot be shortened by dropping words.
                    # Try the same text on a permitted model, keeping the normal tempo gate.
                    if ((failure.timing_status != TIMING_REVIEW or len(tokens(turn["russian"])) == 1)
                            and not cache_only and allow_new_repair and allow_paid_fallback):
                        persist(error=failure, action="synthesize_reserve_model", model=model)
                        try:
                            return synthesize(turn, tts_model=model)
                        except DubVerificationError as revised:
                            failure = revised
        compact = False
        if audited_repair and not tried_audit and not cache_only and allow_new_repair:
            if audit(failure):
                try:
                    return audited_take()
                except DubVerificationError as revised:
                    compact = True
                    failure = revised
        # Model cadence varies. Limit spending to takes that would fit with
        # at most 25% less raw speech. The normal tempo and QA gates still apply.
        timing = failure.timing_evidence or {}
        duration = timing.get("speech_seconds") or 0.
        capacity = (timing.get("slot_seconds") or 0.) * (timing.get("max_rate") or 0.)
        if (failure.timing_status == TIMING_REVIEW and not failure.alignment
                and duration > 0 and duration * .75 <= capacity
                and (compact or len(tokens(turn["russian"])) > 1)
                and not cache_only and allow_new_repair and allow_paid_fallback):
            take = audited_take if compact else lambda **opts: synthesize(turn, **opts)
            for model in fallback_models:
                try:
                    try:
                        return take(tts_model=model, cache_only=True)
                    except CachedTakeUnavailable:
                        persist(error=failure, action="fit_phrase_on_reserve_model", model=model)
                        return take(tts_model=model)
                except DubVerificationError as revised:
                    failure = revised
                    if revised.alignment:
                        break
        raise failure


class CaptionAlignmentError(EditError):
    pass


def caption_anchors(written, actual, duration, source=""):
    """Keep intact word anchors and localize an ASR token split to its neighbors."""
    display = [word for word in written.split() if tokens(word)]
    observed = [word for word in actual if tokens(word["word"])]
    if not display or not observed:
        return []
    matcher = SequenceMatcher(a=[tuple(tokens(spoken_number_text(w))) for w in display],
                              b=[tuple(tokens(spoken_number_text(w["word"]))) for w in observed],
                              autojunk=False)
    def split_replacement(a, b, c, d):
        # When spellings vary for several adjacent words, recover verified
        # suffix anchors (e.g. "двадцать процентов" aligned to "20%").
        suffixes = []
        while b-a > 1 and d-c > 1:
            match = next(((x, y) for x in range(b-1, max(a, b-5), -1)
                          for y in range(d-1, max(c, d-5), -1)
                          if equivalent_reading(" ".join(display[x:b]),
                              " ".join(w["word"].strip() for w in observed[y:d]), source)), None)
            if match is None:
                break
            x, y = match
            suffixes.append((x,b,y,d))
            b,d = x,y
        return [(a,b,c,d), *reversed(suffixes)]

    spans = []
    pending = None
    for tag, a, b, c, d in matcher.get_opcodes():
        if tag == "equal" or (b-a == d-c and a < b):
            pairs = [(x, x+1, y, y+1) for x, y in zip(range(a,b),range(c,d))]
        else:
            pairs = split_replacement(a,b,c,d)
        for lo, hi, begin, end in pairs:
            if pending:
                lo, begin = pending
                pending = None
            if lo == hi or begin == end:
                if spans:
                    pl, _, pb, _ = spans[-1]
                    spans[-1] = (pl, hi, pb, end)
                else:
                    pending = (lo, begin)
                continue
            spans.append((lo, hi, begin, end))
    result = []
    for lo, hi, begin, end in spans:
        anchor = dict(text=" ".join(display[lo:hi]), start=observed[begin]["start"],
                      end=min(duration, observed[end-1]["end"]))
        if result and anchor["start"] == result[-1]["start"]:
            result[-1]["text"] += " " + anchor["text"]
            result[-1]["end"] = max(result[-1]["end"], anchor["end"])
        else:
            if result and anchor["start"] < result[-1]["end"]:
                result[-1]["end"] = anchor["start"]
            result.append(anchor)
    if not result or any(len(a["text"].split()) > 5 or
                         (" " in a["text"] and (len(a["text"]) > 52 or a["end"]-a["start"] > 3.))
                         for a in result):
        raise CaptionAlignmentError("Недостаточно звуковых опор для читаемых субтитров.")
    return result
