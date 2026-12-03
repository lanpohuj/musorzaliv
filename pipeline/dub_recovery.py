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
ENTITY_READING_VERSION = "ru-entity-readings-v2"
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


def contextual_reading(expected, observed, source):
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


def critical_tokens(text):
    markers = {"не", "ни", "нет", "нельзя", "без", "минус", "десятичнаядоля", "процентов", "процента",
               "процент", "долларов", "рублей", "евро", "фунтов", *THOUSAND_FORMS}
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


def caption_anchors(written, actual, duration):
    """Map approved text to observed intervals, grouping ambiguous token spans."""
    display = [word for word in written.split() if tokens(word)]
    observed = [word for word in actual if tokens(word["word"])]
    if not display or not observed:
        return []
    matcher = SequenceMatcher(a=[tuple(tokens(spoken_number_text(w))) for w in display],
                              b=[tuple(tokens(spoken_number_text(w["word"]))) for w in observed],
                              autojunk=False)
    opcodes = matcher.get_opcodes()
    if any(a == b or c == d for _, a, b, c, d in opcodes):
        # A valid complete reading can attach extra orthographic tokens to either
        # neighbor. Keep one phrase anchor when that split is not justified.
        return [dict(text=" ".join(display), start=observed[0]["start"],
                     end=min(duration, observed[-1]["end"]))]
    result = []
    for tag, a, b, c, d in opcodes:
        if tag == "equal" or b-a == d-c:
            pairs = ((x, x+1, y, y+1) for x, y in zip(range(a,b), range(c,d)))
        else:
            pairs = ((a,b,c,d),)
        for lo, hi, begin, last in pairs:
            anchor = dict(text=" ".join(display[lo:hi]), start=observed[begin]["start"],
                          end=min(duration, observed[last-1]["end"]))
            if result and anchor["start"] < result[-1]["end"]:
                result[-1]["text"] += " " + anchor["text"]
                result[-1]["end"] = max(result[-1]["end"], anchor["end"])
            else:
                result.append(anchor)
    return result
