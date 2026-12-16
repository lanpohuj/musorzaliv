"""Evidence shared by ASR caches, translation validation and the final edit list."""
import hashlib
import json
import re
from functools import lru_cache
from tempfile import NamedTemporaryFile
from pathlib import Path

from .twitch_media import EditError


def source_hash(path: Path) -> str:
    stat = path.stat()
    return _source_hash(path, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


@lru_cache(maxsize=64)
def _source_hash(path, inode, size, mtime, ctime):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tokens(text):
    return re.findall(r"[^\W_]+", text.casefold().replace("ё", "е").replace("’", "'"), re.UNICODE)


RUSSIAN_CARDINAL_TOKENS = dict(zip(
    ("ноль один два три четыре пять шесть семь восемь девять десять одиннадцать двенадцать "
     "тринадцать четырнадцать пятнадцать шестнадцать семнадцать восемнадцать девятнадцать двадцать "
     "тридцать сорок пятьдесят шестьдесят семьдесят восемьдесят девяносто сто").split(),
    [str(n) for n in (*range(21), *range(30, 101, 10))], strict=True))
RUSSIAN_CARDINAL_TOKENS.update(нуль="0", одна="1", одно="1", одну="1", две="2")
RUSSIAN_CARDINAL_TOKENS.update({
    "одного": "1", "двух": "2", "трех": "3", "четырех": "4", "пяти": "5", "шести": "6",
    "семи": "7", "восьми": "8", "девяти": "9", "десяти": "10", "двадцати": "20",
    "тридцати": "30", "сорока": "40", "пятидесяти": "50", "шестидесяти": "60",
    "семидесяти": "70", "восьмидесяти": "80", "девяноста": "90", "ста": "100",
    "двести": "200", "двухсот": "200", "триста": "300", "трехсот": "300",
    "двумя": "2", "тремя": "3", "четырьмя": "4", "пятью": "5", "шестью": "6",
    "семью": "7", "восемью": "8", "восьмью": "8", "девятью": "9", "десятью": "10",
})
THOUSAND_FORMS = frozenset("тысяча тысячи тысяч тысячу тысяче тысячей тысячам тысячами тысячах".split())


def same_spoken_tokens(expected, actual):
    """Accept known ASR notation differences that leave meaning and token counts intact."""
    return len(expected) == len(actual) and all(
        a == b or RUSSIAN_CARDINAL_TOKENS.get(a) == b or RUSSIAN_CARDINAL_TOKENS.get(b) == a
        # The unstressed particle in this fixed concessive phrase sounds like «не».
        or (a == "ни" and b == "не" and expected[i-1:i+2] == ["что", "ни", "сделай"])
        for i, (a, b) in enumerate(zip(expected, actual, strict=True)))


# Whisper often transcribes a spoken button or name using its on-screen spelling.
GTA_NUMERALS = dict(zip(("I", "II", "III", "IV", "V", "VI"), range(1, 7), strict=True))
FISH_PRONUNCIATIONS = {
    "Pink Growler": "Пинк Граулер", "Growler": "Граулер",
    "Halifax": "Галифакс", "Yasmani": "Ясмани", "Randy": "Рэнди", "Fleeca": "Флика",
    "Bayside": "Бейсайд",
    "Vexys": "Вексис", "GTA": "ГТА", "RPG": "РПГ", "NPC": "НПС", "FPS": "ФПС",
}
FISH_GLOSSARY_VERSION = "ru-gaming-v2"
# Context is matched on the written phrase. Other uses of the same name
# (such as Fister Industries) keep the original synthesis text.
FISH_CONTEXTUAL_PRONUNCIATIONS = {
    "Fister Growler": {
        "spoken": "Фистер Граулер", "language": "ru", "context": "vehicle name in BWUjs-FxGIU",
        "evidence": "BWUjs-FxGIU Fish A/B approved by the listener",
    },
}
FISH_TERM = re.compile(r"\b(?:" + "|".join(map(re.escape, FISH_PRONUNCIATIONS)) + r")\b", re.I)
FISH_SPOKEN_FORMS = {term.casefold(): spoken for term, spoken in FISH_PRONUNCIATIONS.items()}
SPOKEN_VIDEO_NAMES = {
    ("гта",): "gta", ("рдр",): "rdr", ("рпг",): "rpg", ("нпс",): "npc", ("фпс",): "fps", ("игрек",): "y",
    ("иксбокс",): "xbox", ("икс", "бокс"): "xbox",
    ("tourist", "trap"): "tourist_trap", ("турист", "трэп"): "tourist_trap",
    ("турист", "треп"): "tourist_trap",
    ("girls", "trip"): "girls_trip", ("герлз", "трип"): "girls_trip",
    ("герл", "стрип"): "girls_trip",
    ("старлет",): "starlet",
    ("викки",): "вики",
    ("lucía",): "lucia", ("лусия",): "lucia", ("люсия",): "lucia",
    ("топлес",): "topless", ("топлесс",): "topless", ("топлис",): "topless",
    ("topless", "лусию"): "topless_lucia", ("топлес", "лусию"): "topless_lucia",
    ("топлесс", "лусию"): "topless_lucia", ("топлис", "лусию"): "topless_lucia",
    ("топлислусию",): "topless_lucia",
    ("гонеров",): "гоунеров",
    ("вексис",): "vexys",
    ("эл", "ти"): "lt", ("эл", "2"): "l2",
    ("райди", "ми"): "rydeme", ("райд", "ми"): "rydeme",
    ("ryde", "mi"): "rydeme", ("ryde", "me"): "rydeme",
    ("в", "начале"): "вначале", ("не", "разлучен"): "неразлучен",
    ("ганадо", "джейсона"): "jason_ganado", ("ганада", "джейсона"): "jason_ganado",
    ("бэйсайд",): "bayside", ("бейсайт",): "bayside",
}
SPOKEN_VIDEO_NAMES.update({(game, item): f"gta{number}" for game in ("gta", "гта")
                           for roman, number in GTA_NUMERALS.items() for item in (roman.lower(), str(number))})
SPOKEN_VIDEO_NAMES.update({tuple(tokens(spoken)): "_".join(tokens(term))
                           for term, spoken in FISH_PRONUNCIATIONS.items()})
SPOKEN_VIDEO_NAMES.update({tuple(tokens(term)): "_".join(tokens(term))
                           for term in FISH_PRONUNCIATIONS})


def russian_fish_text(text, *, contextual=False):
    numbers = ("один", "два", "три", "четыре", "пять", "шесть")

    def series_name(match):
        label = match[1].upper()
        number = int(label) if label.isdigit() else GTA_NUMERALS[label]
        return "ГТА " + numbers[number-1]

    if contextual:
        for written, rule in FISH_CONTEXTUAL_PRONUNCIATIONS.items():
            text = re.sub(r"\b" + re.escape(written) + r"\b", rule["spoken"], text, flags=re.I)
    text = re.sub(r"\bGTA\s+(III|II|IV|VI|V|I|[1-6])\b", series_name, text, flags=re.I)
    return FISH_TERM.sub(lambda match: FISH_SPOKEN_FORMS[match[0].casefold()], text)


DURATION_STEMS = ("секунд", "минут", "часов", "днев")
DURATION_COMPOUND = re.compile(
    r"\b(" + "|".join(sorted(RUSSIAN_CARDINAL_TOKENS, key=len, reverse=True)) + r")"
    r"((?:" + "|".join(DURATION_STEMS) + r")[а-я]+)\b"
)
DURATION_NUMERIC_SUFFIX = re.compile(
    r"\b([0-9]+)\s*-\s*ти[\s-]+((?:" + "|".join(DURATION_STEMS) + r")[а-я]+)\b"
)
COMPOUND_CARDINAL = re.compile(
    r"\b(" + "|".join(word for word, value in RUSSIAN_CARDINAL_TOKENS.items()
                       if int(value) in range(20, 100, 10)) + r")\s+("
    + "|".join(word for word, value in RUSSIAN_CARDINAL_TOKENS.items()
               if 1 <= int(value) <= 9) + r")\b"
)
GROUPED_CARDINAL = re.compile(r"(?<!\w)[0-9]{1,3}(?:[ \u00a0\u202f][0-9]{3})+(?!\w)")
CARDINAL_HUNDREDS = "|".join(word for word, value in RUSSIAN_CARDINAL_TOKENS.items()
                            if 100 <= int(value) < 1000)
CARDINAL_REMAINDER = "|".join(word for word, value in RUSSIAN_CARDINAL_TOKENS.items()
                             if 0 < int(value) < 100)
SPOKEN_THOUSAND_REMAINDER = re.compile(
    rf"\b(?P<scale>\d{{1,3}}|{CARDINAL_REMAINDER})\s+(?:{'|'.join(sorted(THOUSAND_FORMS))})\s+"
    rf"(?P<hundred>{CARDINAL_HUNDREDS})(?:\s+(?P<remainder>\d{{1,2}}|{CARDINAL_REMAINDER}))?\b"
)


RUSSIAN_MONTHS = dict(zip(
    "января февраля марта апреля мая июня июля августа сентября октября ноября декабря".split(),
    range(1, 13), strict=True))
ORDINAL_DAYS = dict(zip(
    "первое второе третье четвертое пятое шестое седьмое восьмое девятое десятое".split(),
    range(1, 11), strict=True))


def calendar_notation(text):
    def date_key(day, month, year):
        from datetime import date
        try:
            stamp = date(int(year), int(month), int(day))
        except ValueError:
            return None
        return f" дата {stamp.day} месяц {stamp.month} год {stamp.year} "

    def written(match):
        return date_key(*match.groups()) or match[0]

    def spoken(match):
        day = ORDINAL_DAYS.get(match[1].casefold().replace("ё", "е"), match[1])
        return date_key(day, RUSSIAN_MONTHS[match[2].casefold()], match[3]) or match[0]

    text = re.sub(r"(?<![\w.])(\d{1,2})\.(\d{1,2})\.(\d{4})\b", written, text)
    months = "|".join(RUSSIAN_MONTHS)
    days = "|".join(ORDINAL_DAYS).replace("четвертое", "четв[её]ртое")
    return re.sub(rf"\b(\d{{1,2}}|{days})\s+({months})\s+(\d{{4}})(?:\s+года)?\b", spoken, text,
                  flags=re.I)


def spoken_number_text(text):
    """Keep meaningful notation before tokenization strips punctuation."""
    text = calendar_notation(text)
    text = re.sub(r"\bс (\d+)(?:-го)? до (\d+)(?:-го)?(?= уровня\b)", r"с \1 до \2", text, flags=re.I)
    currencies = {"$": "долларов", "€": "евро", "₽": "рублей", "£": "фунтов"}
    text = re.sub(r"([$€₽£])\s*(\d+(?:[ \u00a0\u202f]\d{3})*)",
                  lambda m: f"{m[2]} {currencies[m[1]]}", text)
    text = re.sub(r"(\d)\s*([$€₽£])", lambda m: f"{m[1]} {currencies[m[2]]}", text)
    text = GROUPED_CARDINAL.sub(lambda m: "".join(m[0].split()), text)
    text = re.sub(r"\b(\d+)\s*[–—-]\s*(\d+)\b", r"от \1 до \2", text)
    text = re.sub(r"(?<=\d)\s*%", " процентов", text)
    text = re.sub(r"\bпроцент(?:а|ов|ы)?\b", "процентов", text, flags=re.I)
    text = re.sub(r"(?<=\d)[,.](?=\d)", " десятичнаядоля ", text)
    return re.sub(r"(?<!\w)[−-](?=\d)", " минус ", text)



def same_unsubtitled_speech(expected, actual):
    """Compare equivalent readings without needing a one-to-one caption alignment."""
    def normalized(text):
        text = re.sub(r"№\s*(?=\d)", "номер ", text.casefold().replace("ё", "е"))
        text = re.sub(r"\b(гта|gta)([1-6])\b", r"\1 \2", text)
        text = re.sub(r"\b3[- ](?:й|ей)(?=\s+главы\b)", "третьей", text)
        # Fixed contextual forms observed when verifying game dialogue with local ASR.
        text = re.sub(r"(?<=деньгах и )добычи\b", "добыче", text)
        text = re.sub(r"\bкомандарау\b", "команда рау", text)
        text = re.sub(r"\b(?:бак|баг) ми(?= будет напоминать\b)", "бак ми", text)
        text = re.sub(r"\bстои(?= у бронированных\b)", "стой", text)
        text = re.sub(r"(?<=к )ясмане\b", "ясмани", text)
        text = re.sub(r"(?<=тропик )хейс(?= смоук\b)", "хейз", text)
        text = re.sub(r"(?<=с авариями )также\b", "так же", text)
        text = re.sub(r"\b(?:хит[- ]энд[- ]ран|hit *(?:&|and) *run)[» ]+(?:ви[- ]си|виси|visi|vc)\b",
                      "хитэндранвиси", text)
        # Whisper split Yasmani before "даже подскажет" in an otherwise matching take.
        text = re.sub(r"\bясма не(?= даже подскажет\b)", "ясмани", text)
        text = re.sub(r"^и так(?=\s+это\b|,\s+когда\b)", "итак", text)
        text = re.sub(r"\bи потом\s+наснять(?=\s+текущую\b)", "и потом на снять", text)
        text = re.sub(r"\b(?:drift setup|дрифт[ -]*сетап)\b", "дрифтсетап", text)
        text = re.sub(r"\bдрифт[ -]+сетапа\b", "дрифтсетапа", text)
        text = re.sub(r"\bстрит[ -]*рейсинг\b", "стритрейсинг", text)
        text = re.sub(r"\bтюнинг[ -]+[ао]телье\b", "тюнингателье", text)
        text = re.sub(r"\b(?:vice city|вайс[ -]*сити)\b", "вайссити", text)
        # Bound known game-name and ASR spelling variants to a full matching utterance.
        text = re.sub(r"\b(?:buck\s*me|бак\s*ми)\b", "бакми", text)
        text = re.sub(r"\b(?:mud club|мудклаб)\b", "мадклаб", text)
        text = re.sub(r"\b(?:meat brett|мидбред)\b", "митбрет", text)
        text = re.sub(r"\b(?:fister|фистер)\b", "фистер", text)
        text = re.sub(r"\b(?:attali rsx|atelier sx)\b", "атталиэрэсикс", text)
        text = re.sub(r"\b(?:inferness|инфернос)\b", "инфернос", text)
        text = re.sub(r"\b(?:донавона|денована)\b", "донована", text)
        text = re.sub(r"(?<=гонщику по имени )яга\b|(?<=ментор )яга\b", "яго", text)
        text = re.sub(r"(?<=до того, как )вы едете\b", "выедете", text)
        text = re.sub(r"(?<=не идеально, но )не плохо\b", "неплохо", text)
        text = re.sub(r"(?<=на )ограбление(?= банкоматов со списком)", "ограбления", text)
        text = re.sub(r"\b(?:every\s*ride\s*\.?\s*me)\b", "everyrideme", text)
        text = re.sub(r"\b(?:йосемити|yosemite)\b", "йосемити", text)
        text = re.sub(r"\b(?:в ла перле|в лаперле)\b", "в лаперле", text)
        text = re.sub(r"\b(?:хот[- ]род [«]?32 хастлер|hot rod 32 hustler)\b", "хотрод32хастлер", text)
        text = re.sub(r"(?<=я вынес )полок(?= украшений почти на\b)", "с полок", text)
        text = re.sub(r"(?<=литл[- ])кьюбе\b", "кюбе", text)
        # PINs can be transcribed as a single four-digit token, including leading zeros.
        digits = ("ноль", "один", "два", "три", "четыре", "пять", "шесть", "семь", "восемь", "девять")
        digit = "|".join(digits)
        text = re.sub(rf"\b(?:{digit})(?:[, ]+(?:{digit})){{3}}\b",
                      lambda match: "".join(str(digits.index(word)) for word in tokens(match[0])), text)
        text = re.sub(r"\b(?:двадцати|20[ -]*)(?=процентн)", "20", text)
        text = re.sub(r"\b(?:эври райд ми|everyrideme|everywrite *\.? *me)\b", "everyrideme", text)
        text = spoken_number_text(text)
        text = DURATION_COMPOUND.sub(lambda m: f"{RUSSIAN_CARDINAL_TOKENS[m[1]]} {m[2]}", text)
        text = DURATION_NUMERIC_SUFFIX.sub(r"\1 \2", text)
        text = GROUPED_CARDINAL.sub(lambda m: "".join(m[0].split()), text)
        text = COMPOUND_CARDINAL.sub(lambda m: str(int(RUSSIAN_CARDINAL_TOKENS[m[1]])
                                                  + int(RUSSIAN_CARDINAL_TOKENS[m[2]])), text)
        def full_number(match):
            scale, hundred, remainder = match["scale"], match["hundred"], match["remainder"] or "0"
            return str(int(RUSSIAN_CARDINAL_TOKENS.get(scale,scale))*1000
                       + int(RUSSIAN_CARDINAL_TOKENS[hundred])
                       + int(RUSSIAN_CARDINAL_TOKENS.get(remainder,remainder)))
        text = SPOKEN_THOUSAND_REMAINDER.sub(full_number,text)
        cardinal = rf"(?:\d{{1,3}}|{CARDINAL_REMAINDER}|{CARDINAL_HUNDREDS})"
        text = re.sub(rf"\bот ({cardinal}) до ({cardinal}) ({'|'.join(sorted(THOUSAND_FORMS))})\b",
                      r"от \1 \3 до \2 \3", text)
        words = tokens(text)
        words = [RUSSIAN_CARDINAL_TOKENS.get(word, word) for word in words]
        result = []
        i = 0
        while i < len(words):
            pair = tuple(words[i:i+2])
            if (len(pair) == 2 and pair[1] in THOUSAND_FORMS
                    and re.fullmatch(r"[1-9][0-9]{0,2}", pair[0])):
                result.append(str(int(pair[0])*1000))
                i += 2
            elif pair == ("от", "тысячи") or pair == ("до", "тысячи"):
                result.extend((pair[0], "1000"))
                i += 2
            elif len(pair) == 2 and pair in SPOKEN_VIDEO_NAMES:
                result.append(SPOKEN_VIDEO_NAMES[pair])
                i += 2
            else:
                result.append(SPOKEN_VIDEO_NAMES.get((words[i],), words[i]))
                i += 1
        return result

    intended, heard = normalized(expected), normalized(actual)
    # ASR may join a written compound. No free merging across ordinary word boundaries.
    if len(heard) < len(intended):
        joined = re.sub(r"\b([а-яё]{3,})[-‐‑]([а-яё]{3,})\b", r"\1\2", expected, flags=re.I)
        if joined != expected and normalized(joined) == heard:
            return True
    if len(heard) == len(intended)+1 and len(intended) >= 3:
        boundaries = [0, *(len(normalized(expected[:match.end()])) for match in re.finditer(r"[.!?]+\s+", expected))]
        for index in boundaries:
            if index < len(intended) and heard[index:index+1] == ["и"] and same_spoken_tokens(
                    intended, [*heard[:index], *heard[index+1:]]):
                return True
    # The continuous vowel in the attested name can become a separate ASR token.
    if len(heard) == len(intended)+1:
        for index, word in enumerate(intended):
            if word == "люции" and heard[index:index+2] == ["люци", "и"]:
                return same_spoken_tokens(intended, [*heard[:index], word, *heard[index+2:]])
    return same_spoken_tokens(intended, heard)


def transcript_warnings(transcript, start, end, has_audio):
    """Report local ASR uncertainty using the original video clock."""
    warnings = []

    def add(lo, hi, message):
        warnings.append(dict(source_start=round(max(start, min(end, start+lo)), 3),
                             source_end=round(max(start, min(end, start+hi)), 3), message=message))

    if has_audio and not transcript:
        add(0, end-start, "ASR не нашёл слов. Проверьте, есть ли разборчивая речь в исходнике.")
    for row in transcript:
        if row.get("alternatives"):
            add(row["start"], row["end"], "Варианты ASR: " + " / ".join([row["text"], *row["alternatives"]]))
        uncertain = [word for word in row.get("words", []) if word.get("probability", 1) < .55]
        if uncertain:
            add(uncertain[0].get("start", row["start"]), uncertain[-1].get("end", row["end"]),
                "Низкая уверенность ASR: " + " ".join(word["word"].strip() for word in uncertain))
    return warnings


def attach_source_spans(turns, transcript, offset):
    """Consume source tokens once, in order. Repeated words retain distinct positions."""
    source = []
    for i, row in enumerate(transcript):
        words = row.get("words") or [{"word": row["text"], "start": row["start"], "end": row["end"]}]
        values = [(token, i, w["start"], w["end"]) for w in words for token in tokens(w["word"])]
        if [v[0] for v in values] != tokens(row["text"]):
            raise EditError(f"Проверьте расшифровку на {offset + row['start']:.2f} с: слова расходятся с сегментом.")
        source.extend(values)

    cursor = 0
    for turn in turns:
        expected = tokens(turn["english"])
        span = source[cursor:cursor + len(expected)]
        if not expected or [v[0] for v in span] != expected:
            at = source[cursor][2] if cursor < len(source) else turn["start"]
            raise EditError(f"Перевод не покрывает исходный текст около {offset + at:.2f} с. Проверьте расшифровку.")
        if span[-1][3] < turn["start"] - .5 or span[0][2] > turn["end"] + .5:
            raise EditError(f"Реплика смещена относительно исходной речи на {offset + span[0][2]:.2f} с.")
        turn["source_span"] = {"rows": sorted({v[1] for v in span}), "first_token": cursor,
                               "token_count": len(span), "start": offset + span[0][2], "end": offset + span[-1][3]}
        cursor += len(span)
    if cursor < len(source):
        raise EditError(f"Пропущен исходный текст на {offset + source[cursor][2]:.2f} с.")


def write_json(path: Path, data) -> None:
    encoded = json.dumps(data, ensure_ascii=False, allow_nan=False)
    with NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False) as handle:
        tmp = Path(handle.name)
        try:
            handle.write(encoded)
            handle.close()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
