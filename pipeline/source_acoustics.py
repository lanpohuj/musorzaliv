"""Time-preserving audio variants for source speech review."""
from dataclasses import dataclass
from functools import lru_cache
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
import wave
import json
import re

import numpy as np

from . import asr_review, twitch_editor as editor, twitch_media as media
from .speech_integrity import source_hash, tokens


@dataclass(frozen=True)
class Variant:
    name: str
    graph: str
    stereo: bool = False


MIX = Variant("original_mix", "")
VARIANTS = {
    "corroborate_timed_source_evidence": (MIX,),
    "check_stereo_channels": (
        Variant("left", "pan=mono|c0=c0", True),
        Variant("right", "pan=mono|c0=c1", True),
        Variant("mid", "pan=mono|c0=0.5*c0+0.5*c1", True),
        Variant("side", "pan=mono|c0=0.5*c0-0.5*c1", True),
    ),
    "denoise_speech_band": (Variant("speech_band", "highpass=f=120,lowpass=f=5200,afftdn=nr=10:nf=-42:tn=1"),),
    "enhance_center_dialogue": (
        Variant("center_dialogue", "dialoguenhance=original=0:enhance=2:voice=4,pan=mono|c0=FC", True),
    ),
    "separate_vocals_and_effects": (Variant("spleeter_vocals", "", True),),
}
VARIANTS["corroborate_with_zipformer"] = (MIX, *VARIANTS["denoise_speech_band"],
                                       *VARIANTS["separate_vocals_and_effects"])
VARIANTS["align_source_captions_to_processed_speech"] = (
    MIX, *VARIANTS["denoise_speech_band"], *VARIANTS["enhance_center_dialogue"])
VERSION = "source-acoustics-v1"
SEPARATION_ROOT = Path(__file__).resolve().parents[1] / ".local-data" / "source-acoustics"


@lru_cache(maxsize=2)
def local_reader(configuration):
    return editor.LocalSpeech({"whisper": json.loads(configuration)})


def reusable_reader(reader):
    if isinstance(reader, editor.LocalSpeech):
        return local_reader(json.dumps(reader._resolve_transcriber_cfg(), sort_keys=True))
    return reader


def zipformer_model():
    model = SEPARATION_ROOT / "sherpa-onnx-zipformer-small-en-2023-06-26"
    paths = tuple(model / name for name in ("tokens.txt", "encoder-epoch-99-avg-1.int8.onnx",
                                           "decoder-epoch-99-avg-1.onnx", "joiner-epoch-99-avg-1.int8.onnx"))
    return paths if all(path.is_file() for path in paths) else None


@lru_cache(maxsize=1)
def zipformer_reader(paths, checksums):
    from .speaker_diarization import local_runtime

    sherpa = local_runtime()
    if sherpa is None:
        raise media.EditError("Локальный Zipformer недоступен без Sherpa ONNX.")
    names = ("tokens", "encoder", "decoder", "joiner")
    return sherpa.OfflineRecognizer.from_transducer(
        **dict(zip(names, map(str, paths), strict=True)), num_threads=2, provider="cpu")


def recognize_zipformer(path, provenance, paths):
    from faster_whisper.audio import decode_audio

    checksums = tuple(source_hash(model) for model in paths)
    binding = dict(audio=provenance, model="zipformer-small-en-2023-06-26",
                   weights=checksums, runtime=version("sherpa-onnx"), provider="cpu")
    cache = path.with_name(f"zipformer-{editor.stable_id(binding)}.json")
    result = editor.read_json(cache)
    if result is None:
        reader = zipformer_reader(paths, checksums)
        stream = reader.create_stream()
        stream.accept_waveform(16000, decode_audio(str(path)))
        reader.decode_stream(stream)
        response = stream.result
        words = []
        for value, expression_time in zip(response.tokens, response.timestamps, strict=True):
            if not words or value.startswith((" ", "▁")):
                words.append(dict(word=value.lstrip(" ▁"), start=float(expression_time)))
            else:
                words[-1]["word"] += value
        result = dict(text=response.text, words=words, provenance=binding)
        editor.write_json(cache, result)
    return result, cache.name


def corroborating_zip_timing(reading, verified_rows, offset, lo, hi):
    """Corroborate complete timed words with an independently decoded phrase."""
    expected = [word for row in verified_rows for word in row.get("words", []) if tokens(word["word"])]
    if not expected or len(expected) < 2 or any(word.get("probability", 0.) < .82 for word in expected):
        return False
    words = reading["words"]
    matches = 0
    for index in range(len(words)-len(expected)+1):
        section = words[index:index+len(expected)]
        if all(tokens(a["word"]) == tokens(b["word"]) and abs(a["start"]+offset-b["start"]) <= .35
               for a, b in zip(section, expected, strict=True)):
            matches += lo-.15 <= section[0]["start"]+offset < hi
    return matches == 1


def separation_models():
    root = SEPARATION_ROOT / "sherpa-onnx-spleeter-2stems-fp16"
    models = (root / "vocals.fp16.onnx", root / "accompaniment.fp16.onnx")
    return models if all(path.is_file() for path in models) else None


@lru_cache(maxsize=2)
def separator(vocals, accompaniment, checksums):
    from .speaker_diarization import local_runtime

    sherpa = local_runtime()
    if sherpa is None or not hasattr(sherpa, "OfflineSourceSeparation"):
        raise media.EditError("Локальный Sherpa ONNX без поддержки разделения звука.")
    config = sherpa.OfflineSourceSeparationConfig(
        model=sherpa.OfflineSourceSeparationModelConfig(
            spleeter=sherpa.OfflineSourceSeparationSpleeterModelConfig(vocals=str(vocals),
                                                                        accompaniment=str(accompaniment)),
            num_threads=2, provider="cpu"))
    if not config.validate():
        raise media.EditError("Модели локального разделения несовместимы с Sherpa ONNX.")
    return sherpa.OfflineSourceSeparation(config)


@lru_cache(maxsize=16)
def _audio_streams(source, fingerprint):
    result = media.run_media([media.executable("ffprobe"), "-v", "error", "-select_streams", "a",
                              "-show_entries", "stream=index,codec_name,channels,channel_layout:stream_tags=language,title",
                              "-of", "json", str(source)], timeout=30)
    return tuple(json.loads(result)["streams"])


def audio_streams(source, fingerprint):
    return _audio_streams(source, fingerprint)


def aligned_stereo(stem, shift, count):
    track = stem.T[max(0, shift):]
    if shift < 0:
        track = np.pad(track, ((-shift,0),(0,0)))
    return np.pad(track[:count], ((0,max(0,count-len(track))),(0,0)))


def background_stem(source, work, start, end):
    models = separation_models()
    if not models or end-start > 60:
        return None
    hashes = tuple(source_hash(p) for p in models)
    identity = editor.stable_id(["background-v1", source_hash(source), start, end, hashes])
    path = work / f"background-{identity}.wav"
    record = path.with_suffix(".json")
    proof = editor.read_json(record) or {}
    if path.is_file() and source_hash(path) == proof.get("sha256"):
        return path, proof
    with TemporaryDirectory(dir=work) as temp:
        output = Path(temp)/"bed.wav"
        proof = separate_interval(source, start, end, output, models, hashes, background=True)
        proof.update(sha256=source_hash(output), models=hashes, bounds=[start,end], time_reference="source_video_s")
        output.replace(path)
        editor.write_json(record, proof)
    return path, proof


def separate_interval(source, start, end, target, models, checksums, *, track=0, background=False):
    from scipy.signal import correlate, correlation_lags, resample_poly

    with TemporaryDirectory(dir=target.parent, prefix="separation-") as directory:
        original = Path(directory) / "stereo.wav"
        media.ffmpeg("-ss", str(start), "-i", str(source), "-t", str(end-start),
                     "-map", f"0:a:{track}", "-ar", "44100", "-ac", "2", "-c:a", "pcm_s16le", str(original))
        with wave.open(str(original), "rb") as audio:
            pcm = np.frombuffer(audio.readframes(audio.getnframes()), dtype="<i2")
        samples = np.ascontiguousarray(pcm.reshape(-1, 2).T, dtype=np.float32) / 32768
        result = separator(*models, checksums).process(sample_rate=44100, samples=samples)
        if len(result.stems) != 2 or result.sample_rate != 44100:
            raise media.EditError("Локальное разделение вернуло неожиданный формат дорожек.")
        voice = np.asarray(result.stems[0].data)
        remainder = np.asarray(result.stems[1].data)
        if voice.shape != remainder.shape or voice.ndim != 2 or voice.shape[0] != 2:
            raise media.EditError("Локальное разделение вернуло несовместимые дорожки.")
        count = min(samples.shape[1], voice.shape[1])
        if abs(samples.shape[1] - voice.shape[1]) > 4410:
            raise media.EditError("Локальное разделение меняет длительность окна.")
        reconstructed = (voice[:, :count] + remainder[:, :count]).mean(axis=0)[::8]
        reference = samples[:, :count].mean(axis=0)[::8]
        correlation = correlate(reconstructed, reference, method="fft")
        lags = correlation_lags(len(reconstructed), len(reference))
        close = abs(lags) <= 220
        shift = int(lags[close][np.argmax(correlation[close])]) * 8
        similarity = np.max(correlation[close]) / max(np.linalg.norm(reconstructed)*np.linalg.norm(reference), 1e-6)
        if similarity < .6 or abs(shift) > 882:
            raise media.EditError("Не удалось подтвердить временную шкалу дорожки после разделения.")
        if background:
            bed = aligned_stereo(remainder, shift, samples.shape[1])
            if not np.isfinite(bed).all():
                raise media.EditError("Некорректный фоновый сигнал.")
            with wave.open(str(target), "wb") as stream:
                stream.setparams((2, 2, 44100, 0, "NONE", "not compressed"))
                stream.writeframes(np.clip(bed*32768,-32768,32767).astype("<i2").tobytes())
            return dict(raw_shift_samples=shift, reconstruction_similarity=round(float(similarity),4))
        voice = voice.mean(axis=0)
        if shift > 0:
            voice = voice[shift:]
        elif shift < 0:
            voice = np.pad(voice, (-shift, 0))
        count = samples.shape[1]
        voice = np.pad(voice[:count], (0, max(0, count-len(voice))))
        pcm = np.clip(resample_poly(voice, 160, 441)*32768, -32768, 32767).astype("<i2")
        with wave.open(str(target), "wb") as stream:
            stream.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            stream.writeframes(pcm.tobytes())
    return dict(raw_shift_samples=shift, reconstruction_similarity=round(float(similarity), 4))


def audio_variant(source, folder, fingerprint, start, end, variant, *, track=0):
    provenance = dict(version=VERSION, source_sha256=fingerprint, bounds=[start, end],
                      time_reference="source_video_s", filter=variant.graph, variant=variant.name,
                      sample_rate=media.ASR_SAMPLE_RATE, channels=1)
    if track:
        provenance["audio_track"] = track
    models = separation_models() if variant.name == "spleeter_vocals" else None
    if models:
        from .speaker_diarization import local_runtime

        local_runtime()
        provenance.update(separator="spleeter-2stem-fp16", runtime=version("sherpa-onnx"),
                          model_hashes=[source_hash(path) for path in models], provider="cpu",
                          input_sample_rate=44100)
    target = folder / f"source-audio-{editor.stable_id(provenance)}.wav"
    metadata = target.with_suffix(".json")
    alignment = editor.read_json(metadata) if models else {}
    if not target.is_file() or alignment is None:
        with TemporaryDirectory(dir=folder, prefix="acoustic-") as directory:
            temp = Path(directory) / "audio.wav"
            filters = ["-af", variant.graph] if variant.graph else []
            if models:
                alignment = separate_interval(source, start, end, temp, models, tuple(provenance["model_hashes"]),
                                              track=track)
            else:
                media.ffmpeg("-ss", str(start), "-i", str(source), "-t", str(end-start), "-map", f"0:a:{track}",
                             *filters, "-ar", str(media.ASR_SAMPLE_RATE), "-ac", "1", "-c:a", "pcm_s16le", str(temp))
            with wave.open(str(temp), "rb") as audio:
                seconds = audio.getnframes() / audio.getframerate()
            if abs(seconds - (end - start)) > .07:
                raise media.EditError("Аудиовариант не сохраняет временную шкалу исходного окна.")
            temp.replace(target)
            if models:
                editor.write_json(metadata, alignment)
    if alignment:
        provenance["alignment"] = alignment
    provenance["audio_sha256"] = source_hash(target)
    return target, provenance


def recognize(reader, folder, path, provenance, language):
    start, end = provenance["bounds"]
    fingerprint = provenance["source_sha256"]
    reader = reusable_reader(reader)
    model = reader.provenance(language, False)
    identity = asr_review.cache_identity(dict(model=model, audio_variant=provenance, local_window_retry=False),
                                         fingerprint, start, end)
    cache = folder / f"asr-review-{editor.stable_id(identity)}.json"
    result = asr_review.cached(cache, start, end, lambda: reader.review_audio(path, start, language),
                               language=language)
    return result, cache.name, model


def pcm_evidence(path, start, end):
    with wave.open(str(path), "rb") as audio:
        rate = audio.getframerate()
        audio.setpos(max(0, round(start * rate)))
        samples = np.frombuffer(audio.readframes(round((end - start) * rate)), dtype="<i2").astype(float)
    if not samples.size:
        return {"samples": 0}
    peak = float(np.max(np.abs(samples)))
    rms = float(np.sqrt(np.mean(samples * samples)))
    return dict(samples=len(samples), peak_dbfs=round(20*np.log10(max(peak, 1.)/32768), 2),
                rms_dbfs=round(20*np.log10(max(rms, 1.)/32768), 2), exact_digital_silence=peak == 0.)


@lru_cache(maxsize=1)
def event_tagger(paths, weights):
    from .speaker_diarization import local_runtime

    sherpa = local_runtime()
    if sherpa is None:
        return None
    model, labels = map(str, paths)
    model_config = sherpa.AudioTaggingModelConfig(ced=model, num_threads=2, provider="cpu")
    return sherpa.AudioTagging(sherpa.AudioTaggingConfig(model_config, labels, 8))


def audio_event_evidence(path, provenance, lo, hi):
    """Describe an exact disputed window and its context with independent AudioSet tags."""
    root = SEPARATION_ROOT / "sherpa-onnx-ced-tiny-audio-tagging-2024-04-19"
    paths = tuple(root / name for name in ("model.int8.onnx", "class_labels_indices.csv"))
    if not all(item.is_file() for item in paths):
        return {"status": "waiting_resource", "resource": "ced-tiny-audioset"}
    weights = tuple(source_hash(item) for item in paths)
    tagger = event_tagger(paths, weights)
    if tagger is None:
        return {"status": "waiting_resource", "resource": "sherpa-onnx"}
    from faster_whisper.audio import decode_audio

    minimum_samples = 3200
    binding = dict(method="ced-audioset-tiny-int8-v2", weights=list(weights), minimum_samples=minimum_samples,
                   runtime=version("sherpa-onnx"), audio=provenance["audio_sha256"],
                   target=[lo, hi], context=provenance["bounds"], time_reference="source_video_s")
    cache = path.with_name(f"audio-events-{editor.stable_id(binding)}.json")
    saved = editor.read_json(cache)
    if saved is not None:
        return saved
    samples = decode_audio(str(path))
    offset = provenance["bounds"][0]
    tags, padding = {}, {}
    for name, start, end in (("target", lo, hi), ("context", lo-1, hi+1)):
        audio = samples[max(0, round((start-offset)*16000)):max(0, round((end-offset)*16000))]
        if not audio.size:
            continue
        extra = max(0, minimum_samples-audio.size)
        if extra:
            padding[name] = extra
            audio = np.pad(audio, (extra//2, extra-extra//2))
        stream = tagger.create_stream()
        stream.accept_waveform(16000, audio)
        tags[name] = [dict(label=item.name, score=round(item.prob, 5)) for item in tagger.compute(stream)]
    # AudioSet tags are multilabel estimates. Speech and effects may coexist.
    result = dict(binding, tags=tags, zero_padding_samples=padding, status="observed", editorial_relevance="unknown")
    editor.write_json(cache, result)
    return result


FUSION_STRATEGY = "fuse_timed_words_v1"
ALIGNMENT_STRATEGY = "align_timed_decoder_hypotheses_v1"


def confirmed_pause(duration, peaks, vad, lexical, vocal):
    """Require acoustic near-silence AND independent agreement for a sub-phoneme gap."""
    return (0 < duration <= .06 and bool(peaks) and max(peaks) < -65
            and not vad and not lexical and not vocal)


def review_fusion(job, clip, original, issue, readers, fingerprint, start, end, streams, captions, evidence,
                  *, align_local=False):
    from . import source_alignment

    folder = job.folder / clip["id"]
    language = original.review.get("language")
    zip_model = zipformer_model() if language == "en" else None
    variants = (MIX, VARIANTS["denoise_speech_band"][0])
    readings, zip_readings, alignments = [], [], []
    ctc_model = source_alignment.assets() if language == "en" else None
    failures = 0
    for track, stream in enumerate(streams):
        prepared = variants
        if stream.get("channels") == 2 and separation_models():
            prepared = (*variants, VARIANTS["separate_vocals_and_effects"][0])
        for variant in prepared:
            try:
                path, proof = audio_variant(job.source, folder, fingerprint, start, end, variant, track=track)
            except (media.EditError, OSError, RuntimeError) as error:
                evidence["variants"].append(dict(audio_track=track, variant=variant.name, failure=str(error)))
                failures += 1
                continue
            identity = f"{track}:{variant.name}"
            details = dict(audio=path.name, provenance=proof, asr=[])
            evidence["variants"].append(details)
            local_hypotheses = []
            if variant == MIX:
                details["signal"] = pcm_evidence(path, issue["source_start"]-start, issue["source_end"]-start)
                try:
                    details["audio_events"] = audio_event_evidence(path, proof, issue["source_start"], issue["source_end"])
                except (OSError, RuntimeError, ValueError) as error:
                    details["audio_events"] = dict(status="unavailable", error=str(error))
            for reader in readers:
                rows, cache, model = recognize(reader, folder, path, proof, language)
                details["asr"].append(dict(cache=cache, model=model))
                if rows.review["status"] == "retryable_failure":
                    failures += 1
                else:
                    readings.append((model["model"], "whisper", identity, rows))
                    if align_local:
                        local_hypotheses.extend((word["word"], start+word["start"], model["model"])
                            for row in rows for word in row.get("words", [])
                            if word.get("probability", 0.) >= .72)
            if zip_model:
                zip_reading, cache = recognize_zipformer(path, proof, zip_model)
                zip_readings.append(("zipformer-small-en-2023-06-26", identity, zip_reading))
                details["zipformer"] = dict(cache=cache, text=zip_reading["text"])
            if ctc_model and (align_local or variant in (MIX, variants[1])):
                logits, vocab, decoded, model = source_alignment.recognize(path, proof, ctc_model)
                details["ctc"] = dict(decoded=decoded.get("free_text"), model=model, verified=[])
                if logits is None:
                    continue
                hypotheses = [(word["word"], start+word["start"], "zipformer") for word in
                              (zip_reading["words"] if zip_model else [])]
                hypotheses.extend((word["word"], word["source_video_s"], "youtube_en_orig") for word in captions)
                hypotheses.extend(local_hypotheses)
                lo, hi = issue["source_start"], issue["source_end"]
                for spelling, onset, origin in hypotheses:
                    word = tokens(spelling)
                    if not (lo-.23 <= onset <= hi+.1 and len(word) == 1 and len(word[0]) >= 2):
                        continue
                    for aligned in source_alignment.supports(logits, vocab, spelling, onset, start):
                        measured = dict(word=aligned, model=model, audio_variant=identity, hypothesis_origin=origin,
                                        hypothesis_source_video_s=onset)
                        alignments.append(measured)
                        details["ctc"]["verified"].append(measured)
    evidence["artifact_identity"] = editor.stable_id(evidence["variants"])
    result = asr_review.fuse_source_words(original, issue, clip["start"], start, readings, zip_readings, captions,
                                          alignments)
    if result is None:
        lo, hi = issue["source_start"], issue["source_end"]
        mixes = [item for item in evidence["variants"] if "signal" in item]
        peaks = [item["signal"].get("peak_dbfs", 0) for item in mixes]
        tags = [item["audio_events"].get("tags", {}).get("target", []) for item in mixes]
        vocal = any(not group or any(re.search(r"speech|voice|shout|sing|yell|whisper|conversation",
                                                  t["label"], re.I) for t in group) for group in tags)
        vad = any(a < hi and b > lo for *_, rows in readings for a, b in rows.review.get("vad_spans", []))
        lexical = bool(captions or alignments or issue.get("alternatives")) or any(
            w["start"]+start < hi and w["end"]+start > lo
            for *_, rows in readings for row in rows for w in row.get("words", []))
        lexical |= any(lo-.1 <= start+w["start"] <= hi for _, _, z in zip_readings for w in z["words"])
        pause = (not failures and len(mixes) == len(streams) and len({r[0] for r in readings}) >= 2
                 and not evidence.get("speaker_spans") and confirmed_pause(hi-lo, peaks, vad, lexical, vocal))
        evidence["event_decision"] = dict(category="quiet_boundary" if pause else "unresolved",
            lexical_evidence=lexical, voice_activity=vad, possible_vocal_event=vocal,
            peak_dbfs=peaks, editorial_relevance="nonessential" if pause else "unknown")
        if pause:
            return (*_nonessential(original, issue, "quiet_boundary"), evidence)
        return original, "retryable_failure" if failures and not readings else "unresolved", evidence
    lo, hi = issue["source_start"], issue["source_end"]
    remains = any(row["source_start"] < hi and row["source_end"] > lo for row in result.review["intervals"])
    return result, "partially_resolved" if remains else "verified", evidence


def review_window(job, clip, original, operation, primary, alternate, fingerprint, speaker_map):
    folder = job.folder / clip["id"]
    strategy = operation["next_action"]
    lo, hi = operation["evidence"]["segment"][:2]
    issue = next((item for item in original.review["intervals"]
                  if (item["source_start"], item["source_end"]) == (lo, hi)), None)
    if issue is None:
        return original, "not_applicable", {"bounds": [lo, hi], "reason": "interval_already_reconciled"}
    language = original.review.get("language")
    primary, alternate = reusable_reader(primary), reusable_reader(alternate)
    independent = alternate and primary.provenance(language, False)["model"] != alternate.provenance(language, False)["model"]
    if not independent and strategy not in {FUSION_STRATEGY, ALIGNMENT_STRATEGY}:
        return original, "waiting_resource", {"bounds": [lo, hi], "reason": "independent_local_asr_unavailable"}
    padding = 1.6 if strategy == ALIGNMENT_STRATEGY else 3.25
    start, end = max(clip["start"], lo-padding), min(clip["end"], hi+padding)
    speakers = [span for span in (speaker_map or {}).get("spans", [])
                if span["start"]+clip["start"] < hi and span["end"]+clip["start"] > lo]
    evidence = dict(bounds=[lo, hi], time_reference="source_video_s", context_bounds=[start, end],
                    speaker_spans=speakers, speaker_time_reference="clip_relative_s",
                    speaker_role="unknown", editorial_relevance="unknown", variants=[])
    streams = audio_streams(job.source, fingerprint)
    if not streams:
        return original, "not_applicable", dict(evidence, reason="no_audio_streams")
    evidence["streams"] = list(streams)
    if strategy == "verify_cached_word_tail":
        if len(streams) != 1 or issue["reason"] != "vad_without_asr":
            return original, "not_applicable", evidence
        if check_cached_tail(job.source, folder, fingerprint, clip, original, issue, evidence):
            remaining = [r for r in original.review["intervals"] if r is not issue]
            repaired = asr_review.SpeechRows(original, dict(original.review, intervals=remaining,
                status="uncertain" if remaining else "success"))
            return repaired, "verified", dict(evidence, category="covered_word_boundary")
        return original, "unresolved", evidence
    if strategy in {FUSION_STRATEGY, ALIGNMENT_STRATEGY}:
        if strategy == ALIGNMENT_STRATEGY:
            from . import source_alignment

            if language != "en":
                return original, "not_applicable", dict(evidence, reason="ctc_model_requires_english")
            if not source_alignment.assets():
                return original, "waiting_resource", dict(evidence, reason="english_ctc_weights_unavailable")
        if not independent and language != "en":
            return original, "waiting_resource", dict(evidence, reason="independent_local_asr_unavailable")
        state = job.read()
        captions = media.youtube_caption_words(state.get("youtube_url") or state.get("source_url"),
                                              job.folder, fingerprint, cached_only=True)
        evidence["source_captions"] = [item for item in captions if lo-.3 <= item["source_video_s"] <= hi+.3]
        readers = (primary, alternate) if independent else (primary,)
        return review_fusion(job, clip, original, issue, readers, fingerprint,
                             start, end, streams, evidence["source_captions"], evidence,
                             align_local=strategy == ALIGNMENT_STRATEGY)
    channels = streams[0]["channels"]
    variants = [item for item in VARIANTS[strategy] if not item.stereo or channels == 2]
    if not variants:
        return original, "not_applicable", dict(evidence, reason="source_has_no_stereo_track")
    if strategy == "separate_vocals_and_effects" and separation_models() is None:
        return original, "waiting_resource", dict(evidence, reason="local_source_separation_weights_unavailable")
    zip_model = None
    if strategy == "corroborate_with_zipformer":
        if language != "en":
            return original, "not_applicable", dict(evidence, reason="zipformer_model_requires_english")
        zip_model = zipformer_model()
        if zip_model is None:
            return original, "waiting_resource", dict(evidence, reason="zipformer_weights_unavailable")
        if separation_models() is None:
            variants = [variant for variant in variants if variant.name != "spleeter_vocals"]
    state = job.read()
    captions = media.youtube_caption_words(state.get("youtube_url") or state.get("source_url"),
                                          job.folder, fingerprint, cached_only=True)
    evidence["source_captions"] = [item for item in captions if lo-.25 <= item["source_video_s"] <= hi+.25]
    if strategy == "align_source_captions_to_processed_speech" and not evidence["source_captions"]:
        return original, "not_applicable", dict(evidence, reason="no_timed_source_words_in_window")
    old_review = editor.read_json(folder / "source-context-review.json") or {}
    old_context = next((item for item in old_review.get("intervals", [])
                        if item.get("bounds") == [lo, hi] and item.get("cloud_cache")), None)
    proposals = []
    for variant in variants:
        path, provenance = audio_variant(job.source, folder, fingerprint, start, end, variant)
        stats = pcm_evidence(path, lo-start, hi-start)
        readings = [recognize(reader, folder, path, provenance, language) for reader in (primary, alternate)]
        evidence["variants"].append(dict(audio=path.name, provenance=provenance, signal=stats,
                                         asr=[dict(cache=cache, model=model) for _, cache, model in readings]))
        a, b = (row[0] for row in readings)
        if any(rows.review["status"] == "retryable_failure" for rows in (a, b)):
            evidence["variants"][-1]["recognizer_failure"] = True
            continue
        repaired = asr_review.corroborated_context_words(original, a, b, clip["start"], start, lo, hi)
        if repaired is None:
            repaired = asr_review.corroborated_timed_subset(original, a, b, clip["start"], start, lo, hi)
        if repaired is None and evidence["source_captions"]:
            for first, second in ((a, b), (b, a)):
                repaired = asr_review.corroborated_timed_subset(original, first, second, clip["start"],
                    start, lo, hi, source_captions=evidence["source_captions"])
                if repaired is not None:
                    break
        if zip_model:
            zip_reading, zip_cache = recognize_zipformer(path, provenance, zip_model)
            evidence["variants"][-1]["zipformer"] = dict(cache=zip_cache, text=zip_reading["text"])
            if repaired is None:
                for side in (a, b):
                    subset = asr_review.merge_verified_retry(original, side, clip["start"], lo, hi, retry_start=start)
                    if subset is not None and corroborating_zip_timing(
                            zip_reading, [row for row in subset if row not in original], start-clip["start"],
                            lo-clip["start"], hi-clip["start"]):
                        repaired = subset
                        break
        if (repaired is None and old_context and old_review.get("source_sha256") == fingerprint):
            cloud_cache = Path(old_context["cloud_cache"])
            cloud = editor.read_json(folder / cloud_cache.name)
            if cloud and cloud.get("segments"):
                shift = old_context["context_bounds"][0] - start
                segments = [dict(row, start=row["start"]+shift, end=row["end"]+shift)
                            for row in cloud["segments"]]
                evidence["cached_cloud_asr"] = cloud_cache.name
                repaired = asr_review.cross_checked_cloud_words(original, a, b, segments, clip["start"],
                                                                start, lo, hi, source_captions=captions)
                if repaired is None and asr_review.corroborate_short_nonlexical_gap(
                        a, b, dict(cloud, segments=segments), start, issue):
                    proposals.append(_nonessential(original, issue, "corroborated_nonlexical_event"))
        if repaired is not None:
            remains = any(item["source_start"] < hi and item["source_end"] > lo
                          for item in repaired.review["intervals"])
            proposals.append((repaired, "partially_resolved" if remains else "verified"))
        elif (variant == MIX and channels == 1 and stats.get("exact_digital_silence") and not evidence["source_captions"]
              and not speakers and not any(item.get("alternatives") for rows in (a, b)
                                           for item in rows.review.get("intervals", [])
                                           if item["source_start"] < hi and item["source_end"] > lo)):
            proposals.append(_nonessential(original, issue, "digital_silence"))
    evidence["artifact_identity"] = editor.stable_id(evidence["variants"])
    signatures = {tuple(row["text"].casefold() for row in result if row not in original)
                  for result, _ in proposals}
    if len(signatures) == 1:
        result, verdict = min(proposals, key=lambda option: len(option[0].review["intervals"]))
        return result, verdict, evidence
    result = ("retryable_failure" if all(item.get("recognizer_failure") for item in evidence["variants"])
              else "unresolved")
    return original, result, evidence


def _nonessential(original, issue, category):
    pending = [row for row in original.review["intervals"] if row is not issue]
    events = [*original.review.get("acoustic_events", []),
              dict(bounds=[issue["source_start"], issue["source_end"]], category=category,
                   status="nonessential_confirmed")]
    return asr_review.SpeechRows(original, dict(original.review, intervals=pending, acoustic_events=events,
                                              status="uncertain" if pending else "success")), "nonessential_confirmed"


def spoken_anchor(value):
    """Support two-pair readings of four-digit years. Other numbers require exact spelling."""
    normalized = tokens(value)
    if len(normalized) != 1 or not re.fullmatch(r"[1-9]\d[1-9]\d", normalized[0]):
        return normalized
    units = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
    tens = "zero ten twenty thirty forty fifty sixty seventy eighty ninety".split()

    def pair(n):
        if n < 20:
            return [units[n]]
        return [tens[n//10]] + ([units[n%10]] if n%10 else [])

    return pair(int(normalized[0][:2])) + pair(int(normalized[0][2:]))


def anchored_tail(words, cloud, zip_words, ctc_words, lo, hi):
    """Check the last word and the next onset across three independent decoders."""
    if not 0 < hi-lo <= .7:
        return False
    pairs = [(a, b) for a, b in zip(words, words[1:])
             if abs(a["end"]-lo) <= .045 and hi <= b["start"] <= hi+1.1]
    if len(pairs) != 1:
        return False
    left, right = pairs[0]
    anchor = spoken_anchor(left["word"])
    following = tokens(right["word"])
    if not anchor or len(following) != 1 or sum(map(len, anchor)) < 4:
        return False
    cloud_pairs = [(a,b) for a,b in zip(cloud, cloud[1:])
                   if tokens(a["text"]) == tokens(left["word"]) and tokens(b["text"]) == following
                   and abs(a["start"]-left["start"]) <= .24 and lo-.04 <= a["end"] <= b["start"]
                   and hi <= b["start"] <= right["start"]+.55]
    if len(cloud_pairs) != 1:
        return False
    a, b = cloud_pairs[0]
    for reading in (zip_words, ctc_words):
        sequence = [tokens(w) for w, _ in reading]
        expected = [[w] for w in anchor + following]
        if sum(sequence[i:i+len(expected)] == expected and abs(t-a["start"]) <= .22
               and abs(reading[i+len(anchor)][1]-b["start"]) <= .36
               and reading[i+len(anchor)][1] >= hi
               for i, (_, t) in enumerate(reading)) != 1:
            return False
    return True


def check_cached_tail(source, folder, fingerprint, clip, original, issue, evidence):
    from . import source_alignment as ctc

    lo, hi = issue["source_start"], issue["source_end"]
    start, end = max(clip["start"], lo-4.), min(clip["end"], hi+4.)
    proof = [editor.FISH_ASR_MODEL, fingerprint, "en", start, end, media.ASR_AUDIO_FILTER]
    cache = folder / f"fish-asr-{editor.stable_id(proof)}.json"
    cloud = editor.read_json(cache) or {}
    if (cloud.get("provenance") != proof or not cloud.get("segments") or not zipformer_model()
            or not ctc.assets() or issue.get("alternatives") or original.review.get("language") != "en"):
        return False
    path, provenance = audio_variant(source, folder, fingerprint, start, end, MIX)
    z, name = recognize_zipformer(path, provenance, zipformer_model())
    logits, vocab, _, model = ctc.recognize(path, provenance, ctc.assets())
    if logits is None:
        return False
    words = [dict(w, start=w["start"]+clip["start"]-start, end=w["end"]+clip["start"]-start)
             for row in original for w in row.get("words", [])]
    decoded = ctc.greedy_onsets(logits, vocab)
    evidence.update(context_bounds=[start,end], cloud_cache=cache.name, zipformer_cache=name,
                    ctc=model, decoded_window_words=decoded, artifact_identity=editor.stable_id([proof, name, model]))
    return anchored_tail(words, cloud["segments"], [(w["word"].casefold(), w["start"]) for w in z["words"]],
                         decoded, lo-start, hi-start)


def music_boundary(*, left, right, onset, following, lo, hi, zip_words, ctc, mix, vocals, before, music, cloud):
    """Require the same lexical transition in a separate decoder and a measured vocal drop."""
    if music < .5 or vocals > min(mix-12, before-15) or not cloud or not ctc or not zip_words:
        return False
    sequence = tokens(re.sub(r"<[^>]*>|\[[^\]]*\]", " ", cloud))
    anchor = tokens(left)
    after = tokens(right) if right else []
    if len(anchor) != 1 or len(anchor[0]) < 4 or right and len(after) != 1:
        return False
    if after:
        if not any(sequence[i:i+2] == anchor+after for i in range(len(sequence)-1)):
            return False
    elif sequence[-1:] != anchor:
        return False
    for reading in (ctc,zip_words):
        if any(lo <= t < hi for _,t in reading):
            return False
    prior = [(w,t) for w,t in zip_words if t < lo]
    later = [(w,t) for w,t in zip_words if t >= hi]
    if not prior or tokens(prior[-1][0]) != anchor or abs(prior[-1][1]-onset) > .25:
        return False
    if not any(abs(t-prior[-1][1]) < .16 for w,t in ctc):
        return False
    if right:
        return bool(later and tokens(later[0][0]) == after and abs(later[0][1]-following) < .25
                    and any(abs(t-later[0][1]) < .18 for _,t in ctc))
    return not later and not any(t >= hi for _,t in ctc)


def adjudicate_music(source, folder, fingerprint, clip, original):
    """Check musical transitions against existing contextual Fish reads, without new requests."""
    from . import source_alignment as ctc, speech_obligation as obligations
    pending = original.review.get("intervals", [])
    if (not pending or original.review.get("language") != "en" or not zipformer_model()
            or not ctc.assets() or not separation_models() or not any(folder.glob("fish-asr-*.json"))):
        return original
    streams = audio_streams(source, fingerprint)
    if len(streams) != 1 or streams[0]["channels"] != 2:
        return original
    known = obligations.words(original, clip["start"])
    result = original
    for issue in pending:
        lo, hi = obligations.bounds(issue)
        if issue["reason"] != "vad_without_asr" or obligations.hypotheses(issue):
            continue
        start,end = max(clip["start"],lo-4.),min(clip["end"],hi+4.)
        key = [editor.FISH_ASR_MODEL, fingerprint, "en", start, end, media.ASR_AUDIO_FILTER]
        cache = folder / f"fish-asr-{editor.stable_id(key)}.json"
        cloud = editor.read_json(cache) or {}
        if cloud.get("provenance") != key or not cloud.get("segments"):
            continue
        left = next((w for w in reversed(known) if w["end"] == lo),None)
        right = next((w for w in known if w["start"] >= hi),None)
        if not left or lo-start < .4 or (right and right["start"] >= end) or (not right and end-hi < 1.):
            continue
        boundary = right["start"] if right else hi
        if any(lo < w["end"] and w["start"] < boundary for w in known):
            continue
        adjacent = [r for r in result.review["intervals"] if r is not issue
                    and r["source_start"] < boundary and r["source_end"] > lo]
        # Only a standalone interjection proposed without any VAD is eligible.
        if any(not right or r.get("origin") != "gap_second_read" or r["source_end"] > right["end"]
               or not obligations.hypotheses(r)
               or any(len(tokens(x)) != 1 or any(obligations.facts(x).values())
                      for x in obligations.hypotheses(r))
               for r in adjacent):
            continue
        if adjacent:
            reads = [editor.read_json(folder / t["cache_name"]) for t in original.review.get("automatic_retries",[])
                     if t.get("method")=="gap_second_read" and abs(t["bounds"][0]-lo)<.001
                     and boundary <= t["bounds"][1] <= right["end"]
                     and re.fullmatch(r"asr-review-[a-f0-9]{20}.json",t.get("cache_name",""))]
            if not reads or any(not r or r["rows"] or r["review"].get("vad_spans") for r in reads):
                continue
        wav, proof = audio_variant(source,folder,fingerprint,start,end,MIX)
        tags = audio_event_evidence(wav,proof,lo,boundary).get("tags",{}).get("target",[])
        music = max((t["score"] for t in tags if t["label"] == "Music"),default=0.)
        if music < .5 or any(re.search(r"speech|conversation|singing|shout",t["label"],re.I) for t in tags):
            continue
        vocals, stem = audio_variant(source,folder,fingerprint,start,end,VARIANTS["separate_vocals_and_effects"][0])
        z, name = recognize_zipformer(wav,proof,zipformer_model())
        logits,vocab,_,model = ctc.recognize(wav,proof,ctc.assets())
        if logits is None:
            continue
        def level(path,a,b):
            return pcm_evidence(path,a-start,b-start)["rms_dbfs"]
        facts = dict(left=left["word"],right=right["word"] if right else None,onset=left["start"]-start,
                     following=boundary-start if right else None,lo=lo-start,hi=boundary-start,
                     zip_words=[(w["word"],w["start"]) for w in z["words"]],ctc=ctc.greedy_onsets(logits,vocab),
                     mix=level(wav,lo,boundary),vocals=level(vocals,lo,boundary),before=level(vocals,lo-.4,lo),
                     music=music,cloud=cloud.get("text"))
        if not music_boundary(**facts):
            continue
        for part in [issue,*adjacent]:
            result,_ = _nonessential(result,part,"corroborated_nonlexical_event")
            result.review["acoustic_events"][-1].update(method="music_boundary_v1",window=proof,
                stem=stem,zipformer=name,ctc_model=model,cloud_cache=cache.name,
                measurements=facts,measurement_time_reference="window_relative_s")
        result.cache_name = original.cache_name
    return result
