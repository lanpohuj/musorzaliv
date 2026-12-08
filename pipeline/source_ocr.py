"""Collect bounded, source-linked text hints for disputed names."""
from difflib import SequenceMatcher
import json
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory

from . import twitch_editor as editor, twitch_media as media
from .speech_integrity import source_hash

VERSION = "apple-vision-source-labels-v1"
HELPER = Path(__file__).resolve().parents[1] / "macos" / "RecognizeSourceText.swift"
WORD = re.compile(r"[A-Za-z][A-Za-z'’-]+")
NAME = re.compile(r"\b[A-Z][A-Za-z'’-]+(?:\s+[A-Z][A-Za-z'’-]+){1,4}\b")


def candidates(text, transcript):
    source = [word.casefold() for word in WORD.findall(transcript)]
    for name in NAME.findall(text[:160]):
        words = WORD.findall(name)
        if len(words) > 5:
            continue
        for size in range(len(words), 1, -1):
            for index in range(len(words) - size + 1):
                label = words[index:index + size]
                expected = [word.casefold() for word in label]
                for start in range(len(source) - size + 1):
                    observed = source[start:start + size]
                    similarity = [SequenceMatcher(None, a, b, autojunk=False).ratio()
                                  for a, b in zip(expected, observed)]
                    limit = .55 if size >= 3 and sum(value >= .88 for value in similarity) >= 2 else .72
                    if min(similarity) >= limit and max(similarity) == 1 and sum(similarity) / size >= .83:
                        yield " ".join(word.title() if word.isupper() else word for word in label)


def collect(job_folder, source, source_sha256, *, block_id, transcript, start, end):
    if sys.platform != "darwin" or not HELPER.is_file() or end <= start:
        return []
    path = job_folder / "source-frame-labels-v1.json"
    state = editor.read_json(path) or {}
    if state and state.get("source_sha256") != source_sha256:
        return []
    state["source_sha256"] = source_sha256
    observations = state.setdefault("automatic_observations", {})
    identity = editor.stable_id([VERSION, source_hash(HELPER), source_sha256, block_id, transcript, start, end])
    if identity in observations:
        return observations[identity]

    timestamps = sorted({round(start + (min(end, start + 8) - start) * fraction, 3)
                         for fraction in (.08, .43, .80)})
    try:
        with TemporaryDirectory(prefix="studio-ocr-") as folder:
            frames = [Path(folder) / f"frame-{index}.jpg" for index in range(len(timestamps))]
            for at, frame in zip(timestamps, frames):
                media.ffmpeg("-ss", str(at), "-i", str(source), "-frames:v", "1", "-vf",
                             "scale='min(1280,iw)':-2", str(frame), timeout=12)
            output = media.run_media(["/usr/bin/swift", str(HELPER), *map(str, frames)], timeout=30)
            batches = [json.loads(line) for line in output.splitlines()]
            if len(batches) != len(frames):
                return []
            grouped = {}
            for frame, at, readings in zip(frames, timestamps, batches):
                for reading in readings:
                    confidence = reading["confidence"]
                    raw = reading["text"]
                    if confidence < .82:
                        continue
                    for name in set(candidates(raw, transcript)):
                        item = dict(source_sha256=source_sha256, source_video_s=at, frame_sha256=source_hash(frame),
                                    raw_ocr_text=raw, canonical_name=name, confidence=confidence, block_id=block_id,
                                    context=transcript, verification_status="ocr_and_asr_candidate")
                        grouped.setdefault(name.casefold(), {})[at] = item
    except (media.EditError, OSError, ValueError, TypeError, KeyError):
        # Leave recoverable subprocess failures uncached.
        return []
    labels = [evidence for group in grouped.values() if len(group) >= 2 for evidence in group.values()]
    observations[identity] = sorted(labels, key=lambda item: (-len(item["canonical_name"]), -item["confidence"],
                                                              item["source_video_s"], item["canonical_name"]))[:12]
    editor.write_json(path, state)
    return observations[identity]
