"""Offline English CTC evidence for time-anchored source hypotheses."""
from functools import lru_cache
from pathlib import Path
from itertools import groupby
import json

import numpy as np

from .dub_acoustics import align
from .speech_integrity import source_hash, tokens
from .twitch_editor import read_json, stable_id, write_json


ROOT = Path(__file__).resolve().parents[1] / ".local-data" / "source-acoustics" / "wav2vec2-en"
VERSION = "wav2vec2-en-ctc-v1"
STEP = .020
FRAME_CENTER = .0125


def assets():
    model, vocab = ROOT / "model.onnx", ROOT / "vocab.json"
    return (model, vocab) if all(p.is_file() for p in (model, vocab)) else None


@lru_cache(maxsize=1)
def session(model, model_hash, vocab, vocab_hash):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    return ort.InferenceSession(str(model), sess_options=options, providers=["CPUExecutionProvider"]), json.loads(
        vocab.read_text())


def forced_words(logits, vocab, hypothesis, start, anchor):
    text = " ".join(tokens(hypothesis)).upper()
    if not text or len(text) > 80:
        return []
    forced = align(logits, vocab, text)
    if forced is None:
        return []
    words, index = [], 0
    for word in text.split():
        letters = forced["peaks"][index:index+len(word)]
        index += len(word)
        scores = [score for _, _, score in letters]
        if min(scores) < -2.0 or sum(score >= -.3 for score in scores) < (len(scores)+1)//2:
            return []
        spans = [dict(unit=letter, start=round(start+first*STEP+FRAME_CENTER, 4),
                      end=round(start+(last+1)*STEP+FRAME_CENTER, 4), margin=round(score, 3))
                 for letter, (first, last, score) in zip(word, letters, strict=True)]
        words.append(dict(word=word, start=spans[0]["start"], end=spans[-1]["end"], graphemes=spans))
    return words if abs(words[0]["start"]-anchor) <= .24 else []


def recognize(path, proof, model_paths):
    from faster_whisper.audio import decode_audio

    model, vocabulary = model_paths
    identity = dict(version=VERSION, model_sha256=source_hash(model), vocab_sha256=source_hash(vocabulary),
                    audio_sha256=proof["audio_sha256"], bounds=proof["bounds"], runtime="onnxruntime-cpu",
                    time_reference="window_relative_s")
    key = stable_id(identity)
    archive = path.with_name(f"source-ctc-{key}.npz")
    record = archive.with_suffix(".json")
    sess, vocab = session(model, identity["model_sha256"], vocabulary, identity["vocab_sha256"])
    if not archive.is_file() or not record.is_file():
        audio = decode_audio(str(path), sampling_rate=16000)
        if len(audio) < 400 or np.max(np.abs(audio)) < .003:
            return None, vocab, {}, identity
        samples = (audio-audio.mean()) / np.sqrt(audio.var()+1e-7)
        logits = sess.run(None, {sess.get_inputs()[0].name: samples[None, :]})[0][0]
        ids = {i: label for label, i in vocab.items()}
        partial = archive.with_suffix(".partial.npz")
        np.savez_compressed(partial, logits=logits)
        partial.replace(archive)
        decoded = "".join(ids[label] for label, _ in groupby(logits.argmax(axis=1))
                          if len(ids[label]) == 1).replace("|", " ")
        write_json(record, dict(free_text=decoded, provenance=identity))
    with np.load(archive) as data:
        logits = data["logits"]
    return logits, vocab, read_json(record), identity


def supports(logits, vocab, hypothesis, onset, window_start):
    """Verify the label acoustically in a bounded neighbourhood of its observed onset."""
    anchor = onset-window_start
    lo = max(0, round((anchor-.19)/STEP))
    hi = min(len(logits), round((anchor+.72)/STEP))
    if hi <= lo:
        return []
    words = forced_words(logits[lo:hi], vocab, hypothesis, lo*STEP, anchor)
    if not words:
        return []
    first = max(lo, round((words[0]["start"]-FRAME_CENTER)/STEP))
    last = min(hi, round((words[-1]["end"]-FRAME_CENTER)/STEP))
    ids = {index: unit for unit, index in vocab.items()}
    # Check both lexical boundaries. A character match inside a longer greedy
    # token would otherwise allow a partial reading such as "do" in "don't".
    decoded = logits[max(0, first-12):min(len(logits), last+12)].argmax(axis=1)
    offset = max(0, first-12)
    units = []
    for label, frames in groupby(decoded):
        width = sum(1 for _ in frames)
        if len(ids[label]) == 1:
            units.append((offset, offset+width, ids[label]))
        offset += width
    before = [unit for a, b, unit in units if b <= first]
    after = [unit for a, b, unit in units if a >= last]
    if (before and before[-1] != "|") or (after and after[0] != "|"):
        return []
    greedy = "".join(unit for a, b, unit in units if a < last and b > first and unit != "|")
    return words if greedy.casefold() == "".join(tokens(hypothesis)) else []


def greedy_onsets(logits, vocab):
    """Window-relative word onsets, with no forced hypothesis or language model."""
    ids = {i: label for label, i in vocab.items()}
    offset, words, chars = 0, [], []
    for label, frames in groupby(logits.argmax(axis=1)):
        unit = ids[label]
        if unit == "|":
            if chars:
                words.append(("".join(chars).casefold(), onset))
                chars = []
        elif len(unit) == 1:
            if not chars:
                onset = offset*STEP + FRAME_CENTER
            chars.append(unit)
        offset += sum(1 for _ in frames)
    if chars:
        words.append(("".join(chars).casefold(), onset))
    return words
