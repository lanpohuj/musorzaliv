"""Local CTC evidence for a Russian dub after the ordinary ASR checks disagree."""
from functools import lru_cache
from itertools import groupby
from difflib import SequenceMatcher
from collections import Counter
import json
import os
from pathlib import Path
import re

import numpy as np

from .speech_integrity import source_hash, spoken_number_text, tokens

VERSION = "wav2vec2-ru-ctc-v2"
MODEL_DIR = Path(__file__).resolve().parent.parent / ".local-data" / "dub-ctc"
DIGITS = "ноль один два три четыре пять шесть семь восемь девять десять".split()


def reference(text):
    text = re.sub(r"(?<!\w)(\d{1,2})\s*[xх×]\s*(\d{1,2})(?!\w)", r"\1 на \2", text, flags=re.I)
    words = tokens(spoken_number_text(text))
    return " ".join(DIGITS[int(word)] if word.isascii() and word.isdecimal() and int(word) < len(DIGITS)
                    else word for word in words)


def reference_variants(display, expected, source):
    """A borrowed name can retain a written double consonant with one spoken release."""
    yield expected
    variant = expected
    if re.search(r"\b[A-Z][a-z]+([a-z])\1[a-z]*\b", source):
        for word in re.findall(r"\b[А-ЯЁ][а-яё]+\b", display):
            shorter = re.sub(r"([бвгджзклмнпрстфхцчшщ])\1", r"\1", word, flags=re.I)
            if shorter != word:
                variant = re.sub(rf"\b{re.escape(word)}\b", shorter, variant, flags=re.I)
    for item in re.finditer(r"\b([А-ЯЁ][а-яё]+)-([А-ЯЁ][а-яё]+)\b", display):
        first, second = item.groups()
        if first[-1].casefold() == second[0].casefold():
            variant = variant.replace(item[0], first + second[1:])
    if variant != expected:
        yield variant


def align(logits, vocab, text):
    """CTC Viterbi path with optional word delimiters and mandatory repeated-letter blanks."""
    letters = "".join(text.split())
    if not letters or any(letter not in vocab for letter in letters) or len(logits) < len(letters):
        return None
    blank = vocab["<pad>"]
    labels = np.asarray([vocab[letter] for letter in letters])
    states = np.full(2 * len(labels) + 1, blank, dtype=int)
    states[1::2] = labels
    jump = np.zeros(len(states), dtype=bool)
    jump[3::2] = labels[1:] != labels[:-1]
    # Bound each event to a real emission. CTC word delimiters have no lexical value.
    emits = logits.copy()
    if "|" in vocab:
        emits[:, blank] = np.maximum(emits[:, blank], emits[:, vocab["|"]])
    if "ё" in vocab and "е" in vocab:
        e, yo = vocab["е"], vocab["ё"]
        emits[:, e] = np.maximum(emits[:, e], emits[:, yo])
    traces = np.empty((len(emits), len(states)), dtype=np.int8)
    previous = np.full(len(states), -np.inf)
    previous[0] = 0
    for i, frame in enumerate(emits):
        advance = np.r_[-np.inf, previous[:-1]]
        skip = np.where(jump, np.r_[-np.inf, -np.inf, previous[:-2]], -np.inf)
        options = np.vstack((previous, advance, skip))
        traces[i] = options.argmax(axis=0)
        previous = options.max(axis=0) + frame[states]
    state = len(states) - 2 + int(previous[-1] > previous[-2])
    if not np.isfinite(previous[state]):
        return None
    path = np.empty(len(emits), dtype=int)
    for i in range(len(emits)-1, -1, -1):
        path[i] = state
        state -= int(traces[i, state])
    peaks = []
    best = emits.max(axis=1)
    for i, label in enumerate(labels):
        frames = np.flatnonzero(path == 2*i+1)
        if not len(frames):
            return None
        peak = frames[np.argmax(emits[frames, label])]
        peaks.append((int(frames[0]), int(frames[-1]), float(emits[peak, label] - best[peak])))
    return dict(peaks=peaks, score=float(previous[path[-1]] - best.sum()))


def agreed_words(text, readings):
    expected = text.split()
    aligned = []
    for reading in readings:
        spoken = reference(reading).split()
        matcher = SequenceMatcher(a=expected, b=spoken, autojunk=False)
        matched = {i for a, b, n in matcher.get_matching_blocks() for i in range(a, a+n)}
        # A change of whitespace can leave an identical sequence of graphemes.
        for tag, a, b, c, d in matcher.get_opcodes():
            if tag == "replace" and "".join(expected[a:b]) == "".join(spoken[c:d]):
                matched.update(range(a, b))
        aligned.append(matched)
    votes = Counter(index for match in aligned for index in match)
    return {index for index, count in votes.items() if count >= 2}


def assess(logits, vocab, text, duration, *, independent_readings=()):
    text = reference(text)
    fit = align(logits, vocab, text)
    if fit is None or not duration > 0:
        return dict(verified=False, reason="unsupported_or_incomplete_reference")
    blank = vocab["<pad>"]
    reverse = {value: char for char, value in vocab.items()}
    greedy = "".join(reverse[label] for label, _ in groupby(logits.argmax(axis=1))
                     if label != blank and len(reverse[label]) == 1).replace("|", " ").strip()
    seconds_per_frame = duration / len(logits)
    words = []
    index = 0
    for word in text.split():
        spans = fit["peaks"][index:index+len(word)]
        index += len(word)
        margins = [span[2] for span in spans]
        words.append(dict(word=word, start=round(spans[0][0]*seconds_per_frame, 5),
                          end=round(min(duration,(spans[-1][1]+1)*seconds_per_frame), 5),
                          margins=[round(x, 3) for x in margins]))
    common = agreed_words(text, independent_readings)
    critical = set(DIGITS) | {"не", "ни", "без", "нет", "нельзя", "минус", "процентов"}
    def supported(i, word):
        margins = word["margins"]
        typical = sum(value >= -2.5 for value in margins)
        if typical == len(margins):
            return True
        return (i in common and word["word"] not in critical and min(margins) >= -13.
                and typical >= max(1, len(margins)*2/3))
    unsupported = [i for i, word in enumerate(words) if not supported(i, word)]
    # A free CTC read containing additional critical terms is counter-evidence,
    # even if the supplied reference can be aligned to a subset of the signal.
    expected_critical = [word for word in text.split() if word in critical]
    free_critical = [word for word in reference(greedy).split() if word in critical]
    similarity = SequenceMatcher(a="".join(text.split()), b="".join(reference(greedy).split()),
                                 autojunk=False).ratio()
    verified = bool(words) and not unsupported and free_critical == expected_critical and similarity >= .87
    return dict(verified=verified, words=words, free_reading=greedy, score=round(fit["score"], 3),
                unsupported=unsupported, similarity=round(similarity, 3))


def model_path():
    folder = Path(os.environ.get("TWITCH_DUB_CTC_DIR") or MODEL_DIR)
    model = folder / "model.onnx"
    if model.is_file() and (folder / "vocab.json").is_file():
        return model
    return None


@lru_cache(maxsize=1)
def session(model, fingerprint):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    return (ort.InferenceSession(str(model), sess_options=options, providers=["CPUExecutionProvider"]),
            json.loads((model.parent / "vocab.json").read_text()))


def provenance():
    model = model_path()
    if model:
        result = dict(method=VERSION, model_sha256=source_hash(model),
                      vocab_sha256=source_hash(model.parent / "vocab.json"), sample_rate=16000)
        alternate = model.parent / "gigaam" / "model.int8.onnx"
        if alternate.is_file() and alternate.with_name("tokens.txt").is_file():
            result["independent_asr_sha256"] = source_hash(alternate)
        return result
    return None


@lru_cache(maxsize=1)
def independent_session(model, fingerprint):
    try:
        import sherpa_onnx
    except ImportError:
        return None
    return sherpa_onnx.OfflineRecognizer.from_nemo_ctc(
        str(model), str(model.with_name("tokens.txt")), num_threads=3, feature_dim=64)


def independent_reading(path, proof):
    if not proof or "independent_asr_sha256" not in proof:
        return ""
    from faster_whisper.audio import decode_audio

    model = model_path().parent / "gigaam" / "model.int8.onnx"
    recognizer = independent_session(model, proof["independent_asr_sha256"])
    if recognizer is None:
        return ""
    stream = recognizer.create_stream()
    stream.accept_waveform(16000, decode_audio(str(path), sampling_rate=16000).tolist())
    recognizer.decode_stream(stream)
    return stream.result.text


def emissions(path):
    from faster_whisper.audio import decode_audio

    model = model_path()
    if not model:
        return None
    y = decode_audio(str(path), sampling_rate=16000).astype(np.float32, copy=False)
    if not 1600 <= len(y) <= 16000*40 or not np.isfinite(y).all() or np.max(np.abs(y)) < .005:
        return None
    run, vocab = session(model, source_hash(model))
    samples = (y - y.mean()) / (y.var() + 1e-7)**.5
    logits = run.run(None, {run.get_inputs()[0].name: samples[None, :]})[0][0]
    return logits, vocab
