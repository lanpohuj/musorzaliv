"""Bounded Fish ASR evidence. Inputs in source_video_s, response in window_relative_s."""
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from time import time

import httpx

from . import automation, source_acoustics, twitch_editor as editor, twitch_media as media
from .speech_integrity import tokens


def _validate(result, seconds):
    duration = result.get("duration")
    if (not isinstance(duration, (float, int)) or not math.isfinite(duration)
            or duration <= 0 or abs(duration-seconds) > .25):
        raise media.EditError("Fish ASR: длительность ответа не совпала с окном.")
    segments = result.get("segments")
    if not isinstance(segments, list):
        raise media.EditError("Fish ASR: отсутствует разметка слов.")
    # Preserve the entire paid response. Reject repetitive decoder loops as
    # evidence rather than silently deduplicating real repeated dialogue.
    words = []
    for row in segments:
        if (not isinstance(row, dict) or not isinstance(row.get("text"), str)
                or not all(isinstance(row.get(k), (int, float)) for k in ("start", "end"))
                or not 0 <= row["start"] <= row["end"] <= duration+.1):
            raise media.EditError("Fish ASR: повреждены отметки времени.")
        words.extend(tokens(row["text"]))
    _reject_loop(words)
    if isinstance(result.get("text"), str):
        _reject_loop(tokens(result["text"]))


def _reject_loop(words):
    for size in range(1, min(16, len(words)//4)+1):
        length = size * max(4, math.ceil(20/size))
        for i in range(len(words)-length+1):
            if words[i:i+length-size] == words[i+size:i+length]:
                raise media.EditError("Fish ASR: циклический повтор в ответе. Требуется независимое чтение.")


def _check_pending(folder, fingerprint, start, end):
    # A changed boundary or filter cannot make a lost response safe to replay.
    # Other windows remain independent. Legacy requests use the same prefix.
    for marker in folder.glob("fish-asr-*.request"):
        record = editor.read_json(marker)
        prior = record.get("provenance") if isinstance(record, dict) else None
        if not (isinstance(prior, list) and len(prior) >= 5
                and all(isinstance(t, (int, float)) and math.isfinite(t) for t in prior[3:5])):
            raise editor.FishSynthesisUncertain()
        if prior[1] == fingerprint and prior[3] < end and prior[4] > start:
            raise editor.FishSynthesisUncertain()


def _submit(fish, payload, path, proof):
    from fishaudio.core.request_options import RequestOptions

    model, _, language, start, end = proof[:5]
    budget = automation.active_budget.get()
    if budget is None:
        raise media.EditError("Для Fish ASR требуется журнал расходов Studio.")
    # Missing credentials must not leave a pending charge.
    client = fish.client
    pending = path.with_suffix(".request")
    seconds = math.ceil(end-start)
    reservation = budget.reserve("Fish Audio", seconds * .16 / 3600, model=model,
                                 operation="source_asr", reason="recovery")
    try:
        with pending.open("x", encoding="utf-8") as marker:
            json.dump(dict(reservation=reservation, provenance=proof), marker)
    except OSError:
        budget.release(reservation)
        raise
    if path.exists() or path.with_suffix(".rejected").exists():  # Another worker completed between the cache lookup and lock.
        budget.release(reservation)
        pending.unlink()
        return None
    try:
        # transcribe-2-pro is verbatim by default. The installed SDK exposes
        # include_timestamps, which serializes as ignore_timestamps=false.
        response = editor.remote_call("Fish Audio", lambda: client.asr.transcribe(
            audio=payload, language=language, include_timestamps=True,
            request_options=RequestOptions(additional_headers={"model": model}, timeout=180, max_retries=0)),
            endpoint="source_asr", max_attempts=1)
    except (media.EditError, automation.ProviderBalanceExhausted) as error:
        cause = error.__cause__
        response = getattr(cause, "response", None)
        status = (getattr(cause, "status", None) or getattr(cause, "status_code", None)
                  or getattr(response, "status_code", None))
        preflight = isinstance(cause, (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout))
        if not preflight and status not in {400, 401, 402, 403, 404, 413, 415, 422, 429}:
            raise editor.FishSynthesisUncertain() from error
        budget.release(reservation)
        pending.unlink()
        if preflight or status == 429:
            delay = max(5, editor.river_retry_after(response) or 0) if response is not None else 15
            deferred = automation.FishUnavailable(status or 503, time()+delay)
            budget.stop_provider("Fish Audio", deferred)
            raise deferred from error
        raise
    rate = .06 if datetime.now(timezone.utc) < datetime(2027, 1, 1, 8, tzinfo=timezone.utc) else .16
    billed = response.duration
    if not math.isfinite(billed) or billed <= 0:
        billed = seconds
    cost = math.ceil(billed) * rate / 3600
    saved = dict(response.model_dump(), provenance=proof, reservation=reservation, estimated_usd=cost)
    # Never expose a malformed or looping result to directory-level cache readers.
    try:
        _validate(saved, end-start)
    except media.EditError:
        editor.write_json(path.with_suffix(".rejected"), saved)
        budget.settle(reservation, cost)
        pending.unlink()
        raise
    editor.write_json(path, saved)
    budget.settle(reservation, cost)
    pending.unlink()
    return saved


def transcribe(source, folder, fingerprint, start, end, *, language="en", cache_only=False,
               variant="mix", fish=None):
    """Reuse verified provenance, never retry an uncertain dispatch or a malformed paid result."""
    if not (0 <= start < end and math.isfinite(end) and end-start <= 3600):
        raise media.EditError("Fish ASR: недопустимые границы исходного окна.")
    folder = Path(folder)
    proof = [editor.FISH_ASR_MODEL, fingerprint, language, start, end]
    if variant == "mix":
        # Older filtered windows retain their original identity and pending markers.
        proof.append(media.ASR_AUDIO_FILTER)
    elif variant in ("context", "vocals"):
        if variant == "vocals" and not source_acoustics.separation_models():
            raise media.EditError("Fish ASR: разделение вокала недоступно.")
        recipe = (source_acoustics.MIX if variant == "context" else
                  source_acoustics.VARIANTS["separate_vocals_and_effects"][0])
        audio, metadata = source_acoustics.audio_variant(source, folder, fingerprint, start, end, recipe)
        proof.extend([variant, "verbatim-v1", metadata])
    else:
        raise media.EditError("Fish ASR: неизвестный тип аудио.")
    path = folder / f"fish-asr-{editor.stable_id(proof)}.json"
    hit = True
    if not path.exists():
        if path.with_suffix(".rejected").exists():
            raise media.EditError("Fish ASR: ответ был отклонён при проверке. Повторный запрос не отправлен.")
        if path.with_suffix(".request").exists():
            raise editor.FishSynthesisUncertain()
        if cache_only:
            return None
        _check_pending(folder, fingerprint, start, end)
        if variant == "mix":
            with TemporaryDirectory(dir=folder) as root:
                audio = Path(root)/"window.wav"
                media.wav(source, audio, start, end)
                payload = audio.read_bytes()
        else:
            payload = audio.read_bytes()
        owned = fish is None
        if owned:
            fish = editor.FishVoices()
        try:
            hit = _submit(fish, payload, path, proof) is None
        finally:
            if owned:
                fish.close()
    saved = editor.read_json(path)
    if not isinstance(saved, dict) or saved.get("provenance") != proof:
        raise media.EditError("Fish ASR: источник кэшированного ответа не подтверждён.")
    _validate(saved, end-start)
    return dict(saved, cache_hit=hit, cache_name=path.name, estimated_usd=saved.get("estimated_usd"))
