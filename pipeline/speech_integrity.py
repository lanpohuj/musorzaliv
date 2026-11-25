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
