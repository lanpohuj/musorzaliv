"""Local CTC evidence for a Russian dub after the ordinary ASR checks disagree."""
from functools import lru_cache
from itertools import groupby
from difflib import SequenceMatcher
from collections import Counter
import json
from importlib.metadata import PackageNotFoundError, version
import os
from pathlib import Path
import re

import numpy as np

from .speech_integrity import (RUSSIAN_CARDINAL_TOKENS, THOUSAND_FORMS, source_hash,
                               spoken_number_text, tokens)

VERSION = "wav2vec2-ru-ctc-v2"
MODEL_DIR = Path(__file__).resolve().parent.parent / ".local-data" / "dub-ctc"
ASSET_HASHES = {
    "model.onnx": "cbdb8961f4eea83fce782311e3ab6d6581aeceeb8caefa44518a9e73ed35d18a",
    "vocab.json": "94af9bc439fe8a64657b1898505fe2bd1a78e2ef8ad24b7dbdc3c6f921cf0953",
    "gigaam/model.int8.onnx": "784d77aaa7a0899a247e72c71d667792087ee4dec985db1f57961767a5f6014f",
    "gigaam/tokens.txt": "142de7570b3de5b3035ce111a89c228e80e6085273731d944093ddf24fa539cd",
}
DIGITS = "ноль один два три четыре пять шесть семь восемь девять десять".split()
NUMBER_WORDS = {**{str(value): word for value, word in enumerate(DIGITS)},
                **{value: word for word, value in reversed(list(RUSSIAN_CARDINAL_TOKENS.items()))
                   if 10 < int(value) < 101}}
UNIT_WORDS = {
    "доллар": "доллар доллара долларов", "евро": "евро", "рубль": "рубль рубля рублей",
    "метр": "метр метра метров", "километр": "километр километра километров",
    "секунда": "секунда секунды секунд", "минута": "минута минуты минут",
    "процент": "процент процента процентов",
}
CRITICAL_FORMS = {**RUSSIAN_CARDINAL_TOKENS,
                  **{word: unit for unit, forms in UNIT_WORDS.items() for word in forms.split()},
                  **dict.fromkeys(THOUSAND_FORMS, "1000"),
                  **{word: word for word in ("не", "ни", "без", "нет", "нельзя", "минус")}}


def spoken_number(word):
    if word in NUMBER_WORDS:
        return NUMBER_WORDS[word]
    if word.isascii() and word.isdecimal() and 20 < int(word) < 100:
        number = int(word)
        return f"{NUMBER_WORDS[str(number//10*10)]} {DIGITS[number%10]}"
    return word


def reference(text):
    text = re.sub(r"(?<!\w)(\d{1,2})\s*[xх×]\s*(\d{1,2})(?!\w)", r"\1 на \2", text, flags=re.I)
    words = tokens(spoken_number_text(text))
    return " ".join(map(spoken_number, words))


def reference_variants(display, expected, source):
    """Offer exact pronunciation and orthographic variants for the same reference."""
    from .speech_integrity import russian_fish_text

    yield expected
    spoken = russian_fish_text(expected)
    if spoken != expected:
        yield spoken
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


FINAL_DEVOICING = str.maketrans("бвгджз", "пфктшс")


def localized_name_variants(text, phonetic, source):
    """Compare constrained sound spellings only inside one source-attested name."""
    canonical = phonetic.get("canonical_name", "")
    spoken = reference(phonetic.get("spoken_form", "")).split()
    if not canonical or not spoken or not re.search(rf"(?<!\w){re.escape(canonical)}(?!\w)", source, re.I):
        return
    words = reference(text).split()
    offsets = [i for i in range(len(words)) if words[i:i + len(spoken)] == spoken]
    if len(offsets) != 1:
        return
    offset = offsets[0]
    variants = {}
    for i, word in enumerate(spoken, offset):
        simple = re.sub(r"([бвгджзклмнпрстфхцчшщ])\1", r"\1", word)
        for reduced in {word, simple}:
            for candidate in {reduced, reduced[:-1] + reduced[-1].translate(FINAL_DEVOICING)}:
                if candidate != word and candidate not in CRITICAL_FORMS and word not in CRITICAL_FORMS:
                    variants.setdefault(i, set()).add(candidate)
    for i, forms in variants.items():
        for variant in sorted(forms):
            yield " ".join([*words[:i], variant, *words[i + 1:]]), (i,)
    # Compare a single post-tonic /o/ candidate. Its stress and independent
    # readings must be checked from this WAV before the candidate can pass.
    for i, word in enumerate(spoken, offset):
        vowels = [j for j, letter in enumerate(word) if letter in "аеёиоуыэюя"]
        if len(vowels) < 2 or word[vowels[-1]] != "о" or word in CRITICAL_FORMS:
            continue
        j = vowels[-1]
        reduced = word[:j] + "а" + word[j + 1:]
        if reduced in CRITICAL_FORMS:
            continue
        revised = [sorted(variants[k])[0] if k in variants else item for k, item in enumerate(words)]
        revised[i] = reduced
        yield " ".join(revised), tuple(sorted({*variants, i}))
    if len(variants) > 1:
        combined = [sorted(variants[i])[0] if i in variants else word for i, word in enumerate(words)]
        yield " ".join(combined), tuple(variants)


def measured_vowel_reduction(path, logits, vocab, expected, variant, readings, free_reading):
    """Require the reduced vowel to be quieter than the preceding vowel in the same name."""
    words = reference(expected).split()
    candidate = variant.split()
    reductions = [(i, j) for i, word in enumerate(words) if len(word) == len(candidate[i])
                  for j, (old, new) in enumerate(zip(word, candidate[i])) if (old, new) == ("о", "а")]
    if not reductions:
        return []
    from faster_whisper.audio import decode_audio

    fit = align(logits, vocab, variant)
    if fit is None:
        return None
    samples = decode_audio(str(path), sampling_rate=16000)
    independent = [reference(reading).split() for reading in readings]
    freely_decoded = reference(free_reading).split()
    evidence = []
    for i, j in reductions:
        if not any(words[i] in reading and candidate[i] not in reading for reading in independent):
            return None
        if candidate[i] not in freely_decoded and not any(
                candidate[i] in reading and words[i] not in reading for reading in independent):
            return None
        preceding = max(index for index in range(j) if words[i][index] in "аеёиоуыэюя")
        offset = sum(map(len, candidate[:i]))
        stress_frame = fit["peaks"][offset + preceding][0]
        reduction_frame = fit["peaks"][offset + j][0]
        if reduction_frame - stress_frame < 3:
            return None

        def rms(frame):
            center = round((frame + .5) * len(samples) / len(logits))
            window = samples[max(0, center - 480):center + 480]
            return float(np.sqrt(np.mean(window**2)))

        stressed, reduced = rms(stress_frame), rms(reduction_frame)
        if stressed < .01 or stressed < 2.2 * reduced:
            return None
        evidence.append(dict(word=words[i], audible=candidate[i], stressed_frame=stress_frame,
                             reduced_frame=reduction_frame, stressed_rms=stressed, reduced_rms=reduced))
    return evidence


def entity_readings(readings, phonetic, target):
    if not phonetic:
        return readings
    canonical = phonetic.get("canonical_name", "")
    spoken = phonetic.get("spoken_form", "")
    if not canonical or not spoken:
        return readings
    for variant in reference_variants(spoken, spoken, canonical):
        if f" {reference(variant)} " in f" {reference(target)} ":
            pattern = rf"(?<!\w){re.escape(canonical)}(?!\w)"
            written = canonical.split()
            audible = variant.split()
            result = []
            for reading in readings:
                substituted, count = re.subn(pattern, lambda _: variant, reading, flags=re.I)
                if not count and len(written) == len(audible) and len(written) > 1:
                    # Some engines render a name as CamelCase or attach a
                    # Latin suffix to an acronym. Only corroborate the exact
                    # trailing component. CTC still measures the other words.
                    separated = re.sub(r"(?<=[A-Za-z])(?=[A-Z][a-z])", " ", reading)
                    suffix = rf"(?<=[A-Za-z]\s){re.escape(written[-1])}(?!\w)"
                    substituted = re.sub(suffix, lambda _: audible[-1], separated, flags=re.I)
                result.append(substituted)
            return result
    return readings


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


def assess(logits, vocab, text, duration, *, independent_readings=(), strong_words=()):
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
    def supported(i, word):
        margins = word["margins"]
        typical = sum(value >= -2.5 for value in margins)
        if typical == len(margins):
            return True
        return (i not in strong_words and i in common and word["word"] not in CRITICAL_FORMS and min(margins) >= -13.
                and typical >= max(1, len(margins)*2/3))
    unsupported = [i for i, word in enumerate(words) if not supported(i, word)]
    # A free CTC read containing additional critical terms is counter-evidence,
    # even if the supplied reference can be aligned to a subset of the signal.
    expected_critical = [CRITICAL_FORMS[word] for word in text.split() if word in CRITICAL_FORMS]
    free_critical = [CRITICAL_FORMS[word] for word in reference(greedy).split() if word in CRITICAL_FORMS]
    similarity = SequenceMatcher(a="".join(text.split()), b="".join(reference(greedy).split()),
                                 autojunk=False).ratio()
    verified = bool(words) and not unsupported and free_critical == expected_critical and similarity >= .87
    return dict(verified=verified, words=words, free_reading=greedy, score=round(fit["score"], 3),
                unsupported=unsupported, similarity=round(similarity, 3),
                **({"critical_mismatch": {"reference": expected_critical, "free": free_critical}}
                   if free_critical != expected_critical else {}))


def model_folder():
    return Path(os.environ.get("TWITCH_DUB_CTC_DIR") or MODEL_DIR)


def asset_status(folder, name):
    asset = folder / name
    if not asset.is_file():
        return "missing"
    if folder == MODEL_DIR and source_hash(asset) != ASSET_HASHES[name]:
        return "checksum_mismatch"
    return "verified" if folder == MODEL_DIR else "custom"


def installation_status():
    folder = model_folder()
    dependencies = {}
    for package in ("onnxruntime", "sherpa-onnx"):
        try:
            dependencies[package] = version(package)
        except PackageNotFoundError:
            dependencies[package] = None
    assets = {name: asset_status(folder, name) for name in ASSET_HASHES}
    ready = (all(state in {"verified", "custom"} for state in assets.values())
             and bool(dependencies["onnxruntime"]) and dependencies["sherpa-onnx"] == "2.0.3")
    return dict(ready=ready, assets=assets, dependencies=dependencies,
                **({} if ready else {"repair": "bash tools/setup_studio_acoustics.sh"}))


def model_path():
    folder = model_folder()
    model = folder / "model.onnx"
    if all(asset_status(folder, name) in {"verified", "custom"} for name in ("model.onnx", "vocab.json")):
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
        if all(asset_status(model.parent, name) in {"verified", "custom"}
               for name in ("gigaam/model.int8.onnx", "gigaam/tokens.txt")):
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
