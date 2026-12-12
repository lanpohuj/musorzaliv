"""Offline speaker clusters with conservative assignment to the configured voice profiles."""
from collections import Counter
from importlib.metadata import version
import os
from pathlib import Path
import site
from tempfile import TemporaryDirectory

from . import twitch_editor as editor, twitch_media as media
from .speech_integrity import source_hash

ROOT = Path(__file__).resolve().parents[1] / ".local-data"


def assign_rows(rows, spans, *, verified_profiles=None):
    profiles = verified_profiles or {}
    result = []
    for row in rows:
        lo, hi = row["start"], row["end"]
        overlap = Counter()
        for span in spans:
            shared = min(hi, span["end"]) - max(lo, span["start"])
            if shared > 0:
                overlap[span["cluster"]] += shared
        ranked = overlap.most_common(2)
        cluster = None
        if ranked and hi > lo:
            candidate, seconds = ranked[0]
            runner_up = ranked[1][1] if len(ranked) == 2 else 0.
            if seconds >= .75*(hi-lo) and runner_up <= .2*(hi-lo):
                cluster = candidate
        profile = profiles.get(cluster, {})
        role = profile.get("role", "unknown")
        result.append(dict(row, speaker=role, speaker_cluster=cluster,
                           speaker_identity=profile.get("identity"), speaker_role=role,
                           editorial_relevance="unknown",
                           speaker_evidence="verified_profile" if role != "unknown"
                           else "acoustic_cluster" if cluster is not None else "ambiguous"))
    return result


def load_models():
    model_dir = Path(os.environ.get("TWITCH_SPEAKER_MODEL_DIR", ROOT / "speaker-models"))
    segmentation, embedding = (model_dir / name for name in ("segmentation.onnx", "embedding.onnx"))
    if not all(path.is_file() and path.stat().st_size for path in (segmentation, embedding)):
        return None
    sherpa = local_runtime()
    return (sherpa, segmentation, embedding) if sherpa is not None else None


def local_runtime():
    runtime = ROOT / "speaker-runtime"
    if runtime.is_dir():
        site.addsitedir(str(runtime))
    try:
        import sherpa_onnx as sherpa
    except ImportError:
        return None
    return sherpa


def diarize(source, folder, start, end, fingerprint):
    models = load_models()
    if models is None:
        return None
    sherpa, segmentation, embedding = models
    settings = dict(min_duration_on=.3, min_duration_off=.5)
    identity = editor.stable_id(["sherpa-diarization-v1", version("sherpa-onnx"), source_hash(segmentation),
                                 source_hash(embedding), fingerprint, start, end, settings])
    path = folder / f"speaker-{identity}.json"
    saved = editor.read_json(path)
    if saved is not None:
        return saved
    config = sherpa.OfflineSpeakerDiarizationConfig(
        segmentation=sherpa.OfflineSpeakerSegmentationModelConfig(
            pyannote=sherpa.OfflineSpeakerSegmentationPyannoteModelConfig(model=str(segmentation))),
        embedding=sherpa.SpeakerEmbeddingExtractorConfig(model=str(embedding)),
        clustering=sherpa.FastClusteringConfig(num_clusters=-1, threshold=.5),
        **settings,
    )
    if not config.validate():
        raise media.EditError("Конфигурация локального распознавания говорящих недоступна.")
    engine = sherpa.OfflineSpeakerDiarization(config)
    if engine.sample_rate != media.ASR_SAMPLE_RATE:
        raise media.EditError("Частота дискретизации модели говорящих не совпадает с аудио Studio.")
    from faster_whisper.audio import decode_audio
    with TemporaryDirectory(dir=folder, prefix="speaker-") as directory:
        audio = Path(directory) / "source.wav"
        media.wav(source, audio, start, end)
        samples = decode_audio(str(audio), sampling_rate=engine.sample_rate)
        spans = [dict(start=round(item.start, 3), end=round(item.end, 3), cluster=item.speaker)
                 for item in engine.process(samples).sort_by_start_time()]
    saved = dict(id=identity, spans=spans, time_reference="clip_relative_s")
    editor.write_json(path, saved)
    return saved
