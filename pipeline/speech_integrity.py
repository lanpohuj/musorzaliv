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
})


def same_spoken_tokens(expected, actual):
    """Accept known ASR notation differences that leave meaning and token counts intact."""
    return len(expected) == len(actual) and all(
        a == b or RUSSIAN_CARDINAL_TOKENS.get(a) == b or RUSSIAN_CARDINAL_TOKENS.get(b) == a
        # The unstressed particle in this fixed concessive phrase sounds like «не».
        or (a == "ни" and b == "не" and expected[i-1:i+2] == ["что", "ни", "сделай"])
        for i, (a, b) in enumerate(zip(expected, actual, strict=True)))


# Whisper often transcribes a spoken button or name using its on-screen spelling.
SPOKEN_VIDEO_NAMES = {
    ("гта",): "gta", ("рпг",): "rpg", ("игрек",): "y",
    ("эл", "ти"): "lt", ("эл", "2"): "l2",
    ("райди", "ми"): "rydeme", ("райд", "ми"): "rydeme",
    ("ryde", "mi"): "rydeme", ("ryde", "me"): "rydeme",
    ("в", "начале"): "вначале",
    ("ганадо", "джейсона"): "jason_ganado", ("ганада", "джейсона"): "jason_ganado",
}


def same_unsubtitled_speech(expected, actual):
    """Compare equivalent readings without needing a one-to-one caption alignment."""
    def normalized(text):
        words = tokens(re.sub(r"№\s*(?=\d)", "номер ", text))
        words = [RUSSIAN_CARDINAL_TOKENS.get(word, word) for word in words]
        result = []
        i = 0
        while i < len(words):
            pair = tuple(words[i:i+2])
            if (len(pair) == 2 and pair[1] in {"тысяча", "тысячи", "тысяч", "тысячу"}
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

    return same_spoken_tokens(normalized(expected), normalized(actual))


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


def check_speech_regions(regions, rows):
    words = sorted((w["start"], w["end"]) for row in rows for w in row.get("words", []))
    for region in regions:
        start, end = region["start"]/16000, region["end"]/16000
        if not any(lo < end and hi > start for lo, hi in words):
            raise EditError(f"Обнаружена речь на {start:.2f} с клипа без слов ASR.")
        cursor = start
        for lo, hi in words:
            if hi < cursor or lo > end:
                continue
            if lo - cursor > .65:
                break
            cursor = max(cursor, hi)
        if end - cursor > .65:
            raise EditError(f"Детектор слышит речь около {cursor:.2f} с клипа без подтверждённых слов ASR.")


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
