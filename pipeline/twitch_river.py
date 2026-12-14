"""River inference using timestamped frames and locally processed speech."""

from __future__ import annotations

import base64
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
from hashlib import sha256
from io import BytesIO
import json
import math
import os
from pathlib import Path
import re
from random import uniform
import subprocess
from tempfile import gettempdir
from time import monotonic, sleep, time
from uuid import uuid4

import httpx
from PIL import Image, ImageDraw, ImageFont
from pydantic import BaseModel, ValidationError

from .highlight_trace import record_remote
from .twitch_editor import CameraReview, EditingModel, SCAN_FPS, DENSE_FPS, read_json, remote_call, river_request_id, river_retry_after, write_json
from .river_analysis_state import RiverAnalysisStop, RiverUnavailable, RiverUncertain, positive_env, river_recovery
from .twitch_media import EditError, executable, probe

RIVER_URL = "https://api.river.ai/v1"
RIVER_MODEL = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
RIVER_FLASH = "deepseek-ai/DeepSeek-V4.1-Flash"
RIVER_GLM = "zai-org/GLM-5.3-Flash"
RIVER_VISION = "nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4"
# Uncached input, cached input and all completion tokens, per million tokens.
RIVER_RATES = {
    RIVER_MODEL: (.12, .0024, .48),
    RIVER_FLASH: (.12, .0024, .48),
    RIVER_GLM: (.12, .024, .40),
    RIVER_VISION: (.15, .02, .45),
}
RIVER_DATA = Path(os.environ.get("TWITCH_RIVER_AUDIT_DIR") or Path(__file__).resolve().parents[1] / ".local-data")
OPENROUTER_RECOVERY_MODEL = "deepseek/deepseek-v4.1-flash"
RIVER_DENSE_FPS = 3
RIVER_TIMEOUT_SECONDS = {"TEXT": 45., "SCAN": 120., "REVIEW": 90.}
BOARD_COLUMNS = 3
BOARD_ROWS = 4


class InvalidRiverResponse(EditError):
    """The paid request returned, but its structured response was unusable."""


@contextmanager
def generation_slot(timeout, checkpoint, rate_file=None):
    # A shared lock coordinates the native backend, isolated analysis and LIVE.
    deadline = monotonic() + timeout
    path = Path(gettempdir()) / f"musorzaliv-river-{os.getuid()}-0.lock"
    while True:
        if checkpoint is not None:
            checkpoint()
        with path.open("a") as handle:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                pass
            else:
                rate = (read_json(rate_file) or {}) if rate_file else {}
                if rate.get("cooldown_until", 0.) > time():
                    raise RiverUnavailable(429, retry_at=rate["cooldown_until"])
                pause = rate.get("next_dispatch", 0.) - time()
                if pause > 0:
                    if pause > deadline - monotonic():
                        raise RiverUnavailable(429, retry_at=rate["next_dispatch"])
                    sleep(pause)
                if checkpoint is not None:
                    checkpoint()
                yield rate
                return
        remaining = deadline - monotonic()
        if remaining <= 0:
            raise RiverUnavailable(None, retry_at=time()+15)
        sleep(min(.15, remaining))


def configuration_error() -> str | None:
    if os.environ.get("TWITCH_RIVER_MODEL", "").strip() not in {"", RIVER_MODEL}:
        return f"River: укажите TWITCH_RIVER_MODEL={RIVER_MODEL} в окружении Studio."
    if (RIVER_DATA / "river-model-mismatch.json").exists():
        return "River вернул другую модель. Платные запросы приостановлены. Проверьте журнал River."
    return None


def model_name() -> str:
    if error := configuration_error():
        raise RiverAnalysisStop(error)
    return RIVER_MODEL


def river_cost(usage: dict, model=RIVER_MODEL) -> float:
    input_rate, cached_rate, output_rate = RIVER_RATES[model]
    prompt = usage["input_tokens"]
    cached = min(prompt, max(0, usage.get("cached_tokens", 0)))
    return ((prompt - cached) * input_rate + cached * cached_rate
            + usage["output_tokens"] * output_rate) / 1_000_000


def _response_json(response) -> dict:
    try:
        data = response.json()
    except ValueError:
        return {}
    return data if isinstance(data, dict) else {}


def _usage(data: dict) -> dict:
    usage = data.get("usage")
    if not isinstance(usage, dict):
        return {}
    prompt, output = usage.get("prompt_tokens"), usage.get("completion_tokens")
    if any(type(value) is not int or value < 0 for value in (prompt, output)):
        return {}
    details = usage.get("prompt_tokens_details")
    cached = details.get("cached_tokens", 0) if isinstance(details, dict) else 0
    return dict(input_tokens=prompt, output_tokens=output,
                cached_tokens=min(prompt, max(0, cached)) if type(cached) is int else 0)


def _audit(event, *, attempt_id, job_id, operation, **metrics):
    RIVER_DATA.mkdir(mode=0o700, exist_ok=True)
    row = dict(timestamp=datetime.now(timezone.utc).isoformat(), event=event,
               attempt_id=attempt_id, job_id=job_id, operation=operation, requested_model=RIVER_MODEL,
               returned_model=None, request_id=None, input_tokens=None, cached_tokens=None,
               output_tokens=None, estimated_cost=None)
    row.update(metrics)
    fd = os.open(RIVER_DATA / "river-requests.jsonl", os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
    try:
        os.write(fd, (json.dumps(row, ensure_ascii=False) + "\n").encode())
    finally:
        os.close(fd)


def _decode(video: Path, *args: str, seek: float | None = None) -> bytes:
    try:
        position = ["-ss", str(seek)] if seek is not None else []
        result = subprocess.run(
            [executable("ffmpeg"), "-nostdin", "-v", "error", "-threads", "2", *position, "-i", str(video), *args, "-"],
            capture_output=True, timeout=90,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise EditError("Не удалось извлечь кадры и звуковые метки для River.") from error
    if result.returncode:
        raise EditError("FFmpeg не смог прочитать фрагмент для River.")
    return result.stdout


def timestamped_frames(video: Path, fps: float, width: int, height: int, *, start=0., duration=None, counts=None) -> list[dict]:
    span = ["-t", str(duration)] if duration is not None else []
    raw = _decode(video, *span, "-an", "-vf", f"fps={fps}:start_time=0,scale={width}:{height},setsar=1",
                  "-pix_fmt", "rgb24", "-threads", "2", "-f", "rawvideo", seek=start)
    frame_bytes = width * height * 3
    count = len(raw) // frame_bytes
    if not count:
        raise EditError("Во фрагменте для River нет читаемых кадров.")
    if counts is not None:
        counts.append(count)
    stamp_height = 27
    row_height = height + stamp_height
    board_count = BOARD_COLUMNS * BOARD_ROWS
    font = ImageFont.load_default(size=20)
    content = []
    for first in range(0, count, board_count):
        stop = min(count, first + board_count)
        rows = math.ceil((stop - first) / BOARD_COLUMNS)
        board = Image.new("RGB", (width * BOARD_COLUMNS, row_height * rows), "#11151e")
        draw = ImageDraw.Draw(board)
        for i in range(first, stop):
            row, col = divmod(i - first, BOARD_COLUMNS)
            x, y = col * width, row * row_height
            frame = Image.frombytes("RGB", (width, height), raw[i * frame_bytes:(i + 1) * frame_bytes])
            board.paste(frame, (x, y + stamp_height))
            draw.text((x + 7, y + 2), f"{start + i / fps:.2f} s", fill="white", font=font)
        output = BytesIO()
        board.save(output, format="JPEG", quality=82)
        data = base64.b64encode(output.getvalue()).decode("ascii")
        content.append({"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + data}})
    return content


def camera_frames(video: Path, duration: float) -> list[dict]:
    """Keep larger individual frames and coordinate rulers outside the video."""
    count = min(9, max(3, math.ceil(duration / 4) + 1))
    content = []
    for index in range(count):
        seconds = index * max(0, duration - .12) / (count - 1)
        raw = _decode(video, "-an", "-vf", "scale=960:540", "-frames:v", "1",
                      "-pix_fmt", "rgb24", "-f", "rawvideo", seek=seconds)
        if not raw:
            continue
        frame = Image.frombytes("RGB", (960, 540), raw)
        canvas = Image.new("RGB", (1002, 572), "#151722")
        canvas.paste(frame, (42, 32))
        draw = ImageDraw.Draw(canvas)
        for tick in range(0, 1001, 100):
            x = min(42 + round(960 * tick / 1000), 973)
            y = min(32 + round(540 * tick / 1000), 557)
            draw.text((x, 12), str(tick), fill="white")
            draw.text((3, y), str(tick), fill="white")
        output = BytesIO()
        canvas.save(output, format="JPEG", quality=87)
        content.append({"type": "text", "text": f"Frame at {seconds:.2f} s"})
        content.append({"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," +
                        base64.b64encode(output.getvalue()).decode("ascii")}})
    if not content:
        raise EditError("Не удалось получить кадры для проверки вебки.")
    return content


def audio_peaks(video: Path, *, start=None, duration=None) -> list[float]:
    import numpy as np

    span = ("-t", str(duration)) if duration is not None else ()
    raw = _decode(video, *span, "-vn", "-ac", "1", "-ar", "8000", "-f", "s16le", seek=start)
    samples = np.frombuffer(raw, dtype="<i2")
    per_block = 2000
    blocks = len(samples) // per_block
    if blocks < 4:
        return []
    signal = samples[:blocks * per_block].reshape(blocks, per_block).astype(np.float32)
    rms = np.sqrt(np.mean(signal * signal, axis=1))

    med = max(250.0, float(np.median(rms)))
    mad = float(np.median(np.abs(rms - med)))
    normalizer = max(100.0, mad * 1.4826)
    z = (rms - med) / normalizer

    k = min(blocks, 6)
    kernel = np.ones(k) / k
    rolling_rms = np.convolve(rms, kernel, mode="same")
    rolling_z = (rolling_rms - med) / normalizer
    p85 = float(np.percentile(rms, 85))

    activation = 0.55 * z + 0.45 * rolling_z

    candidates = []
    for i in range(2, blocks):
        prior = max(med, float(np.median(rms[max(0, i - 6):i])))
        is_spike = z[i] >= 2.0
        is_sustained = rolling_z[i] >= 1.5 and rms[i] >= p85
        is_jump = rms[i] >= prior * 1.65 and z[i] >= 1.3
        if is_spike or is_sustained or is_jump:
            candidates.append(i)

    candidates.sort(key=lambda i: -activation[i])
    peaks = []
    for i in candidates:
        if all(abs(i - old) >= 4 for old in peaks):
            peaks.append(i)
            if len(peaks) == 20:
                break
    return [round(i * 0.25, 2) for i in sorted(peaks)]


def strict_schema(model: type[BaseModel]) -> dict:
    schema = model.model_json_schema()

    def visit(node):
        if isinstance(node, dict):
            if node.get("type") == "object":
                node["additionalProperties"] = False
            for value in node.values():
                visit(value)
        elif isinstance(node, list):
            for value in node:
                visit(value)

    visit(schema)
    return schema


class RiverEditor(EditingModel):
    provider = "River"
    requires_scan_transcript = True
    supports_dense_focus = True
    job_id = None

    def __init__(self):
        self.model = model_name()
        key = os.environ.get("RIVER_API_KEY", "").strip()
        if not key:
            raise EditError("Задайте RIVER_API_KEY, чтобы запустить анализ Twitch через River.")
        self.rate_key = sha256(key.encode()).hexdigest()[:20]
        self.client = httpx.Client(base_url=RIVER_URL + "/",
                                   headers={"Authorization": f"Bearer {key}"})
        self._available = frozenset()
        self._refresh_catalog_at = 0.
        reserve_key = os.environ.get("TWITCH_OPENROUTER_RECOVERY_KEY", "").strip()
        self.independent = (httpx.Client(base_url="https://openrouter.ai/api/v1/",
                                         headers={"Authorization": f"Bearer {reserve_key}"}) if reserve_key else None)

    def fallback(self, requested, images, estimate):
        candidates = (RIVER_FLASH, RIVER_VISION) if images else (RIVER_FLASH, RIVER_GLM)
        if monotonic() >= self._refresh_catalog_at:
            self._refresh_catalog_at = monotonic() + 300
            self._available = frozenset()
            try:
                response = self.client.get("models", timeout=8.)
                response.raise_for_status()
                self._available = frozenset(
                    row["id"] for row in _response_json(response).get("data", [])
                    if isinstance(row, dict) and isinstance(row.get("id"), str))
            except (httpx.HTTPError, TypeError):
                return None
        return next((name for name in candidates if name != requested and name in self._available
                     and river_cost(estimate, name) <= river_cost(estimate)), None)

    def close(self):
        self.client.close()
        if getattr(self, "independent", None) is not None:
            self.independent.close()

    def query_independent(self, payload, estimate, schema, timeout):
        from .automation import active_budget

        budget = active_budget.get()
        model = OPENROUTER_RECOVERY_MODEL
        provider = "OpenRouter"
        outbound = {key: value for key, value in payload.items() if key not in ("model", "reasoning_effort")}
        outbound.update(model=model, reasoning={"effort": "none"},
                        provider=dict(require_parameters=True, allow_fallbacks=False, ignore=["river"],
                                      max_price=dict(prompt=.12, completion=.48, request=0, image=0)))

        def request():
            reservation = budget.reserve(provider, estimate, model=model,
                                         operation=schema.__name__, reason="provider_fallback")
            try:
                record_remote("ai_dispatch", "started", method="POST", projected_usd=estimate,
                              requested_model=model, provider=provider)
            except Exception:
                budget.release(reservation)
                raise
            try:
                response = self.independent.post("chat/completions", json=outbound, timeout=timeout)
            except (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout):
                budget.release(reservation)
                raise
            data = _response_json(response)
            cost = data.get("usage", {}).get("cost") if isinstance(data.get("usage"), dict) else None
            if type(cost) in (int, float) and math.isfinite(cost) and cost >= 0:
                budget.settle(reservation, cost)
            elif response.status_code in {400, 401, 402, 403, 404, 413, 422, 429} and not data.get("id"):
                budget.release(reservation)
            if response.is_error:
                try:
                    response.raise_for_status()
                except httpx.HTTPStatusError as error:
                    error.river_request_id = generation_id(response)
                    raise
            return response

        def generation_id(response):
            candidate = _response_json(response).get("id")
            return candidate if isinstance(candidate, str) and re.fullmatch(r"gen-[A-Za-z0-9_-]{1,160}", candidate) else None

        def reported_usage(response):
            data = _response_json(response)
            usage = _usage(data)
            cost = data.get("usage", {}).get("cost") if usage else None
            if type(cost) in (int, float) and math.isfinite(cost) and cost >= 0:
                usage["estimated_usd"] = cost
            return dict(usage, requested_model=model, generation_id=generation_id(response))

        response = remote_call(provider, request, usage_from_response=reported_usage,
                               endpoint="chat_completions", max_attempts=1, river_post=True,
                               before_attempt=self.analysis_checkpoint)
        try:
            data = response.json()
            choice = data["choices"][0]
            if data.get("model") != model or choice.get("finish_reason") == "length":
                raise ValueError("model mismatch or truncated output")
            result = schema.model_validate_json(choice["message"]["content"])
        except (KeyError, IndexError, TypeError, ValueError):
            raise InvalidRiverResponse("Резервный провайдер вернул неподтверждённый ответ.") from None
        tokens = _usage(data)
        return result, dict(input=tokens.get("input_tokens", 0), output=tokens.get("output_tokens", 0),
                            cached=tokens.get("cached_tokens", 0), provider=provider, model=model)

    def query(self, prompt: str, schema: type[BaseModel], video: Path | None = None,
              *, fps: float = SCAN_FPS, focus=None, focus_fps=None) -> tuple[BaseModel, dict]:
        content = [{"type": "text", "text": prompt}]
        counts = []
        if video and schema is CameraReview:
            content[0]["text"] += "\nThe rulers label 0–1000 in the video image, excluding margins."
            content.extend(camera_frames(video, probe(video).duration))
            counts.append(sum(part["type"] == "image_url" for part in content))
        elif video:
            info = probe(video)
            long_edge = 384 if fps == SCAN_FPS else 448
            ratio = long_edge / max(info.width, info.height)
            width = max(2, round(info.width * ratio / 2) * 2)
            height = max(2, round(info.height * ratio / 2) * 2)
            samples_per_second = min(fps, RIVER_DENSE_FPS) if focus is not None or fps <= DENSE_FPS else fps
            peaks = audio_peaks(video) if info.audio else []
            content[0]["text"] += (
                "\nThe available media are ordered contact sheets. Read each row left to right. "
                "The timestamp above each tile is seconds since the window began. Camera boxes "
                "are relative to one individual tile's video image, excluding the timestamp strip. "
                "Only local ASR provides spoken words and timings. Do not invent dialogue, speaker "
                "identity, or sound effects from still frames. Unknown speaker is valid. "
                f"Mixed audio level jumps, useful only as cues (seconds): {peaks}."
            )
            content.extend(timestamped_frames(video, samples_per_second, width, height, counts=counts))
            if focus is not None:
                start, end = max(0, focus-2), min(info.duration, focus+2)
                if end > start:
                    content.append({"type": "text", "text": "Dense replay around the proposed action. Same timestamp origin."})
                    content.extend(timestamped_frames(video, focus_fps or fps, width, height, start=start, duration=end-start, counts=counts))
        translation = schema.__name__ in {"FullBatch", "AdaptedBatch", "AuditBatch"}
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": content}],
            "temperature": 0.2,
            "max_completion_tokens": 2400 if translation else 8192,
            "response_format": {"type": "json_schema", "json_schema": {
                "name": schema.__name__, "strict": True, "schema": strict_schema(schema),
            }},
        }
        payload["reasoning_effort"] = "low" if video and schema.__name__ != "Scan" else "none"

        kind = "TEXT" if video is None else "SCAN" if schema.__name__ == "Scan" and fps == SCAN_FPS else "REVIEW"
        timeout = httpx.Timeout(
            connect=positive_env("TWITCH_RIVER_CONNECT_TIMEOUT", 8.),
            read=positive_env(f"TWITCH_RIVER_{kind}_READ_TIMEOUT", RIVER_TIMEOUT_SECONDS[kind]),
            write=positive_env("TWITCH_RIVER_WRITE_TIMEOUT", 25.),
            pool=positive_env("TWITCH_RIVER_POOL_TIMEOUT", 15.),
        )
        image_count = sum(part["type"] == "image_url" for part in content)
        routing = river_recovery.get()
        rate_key = getattr(self, "rate_key", None)
        breaker = RIVER_DATA / f"river-model-cooldown-{rate_key}.json" if rate_key else None
        effort = payload["reasoning_effort"]

        def projected_tokens():
            text_bytes = sum(len(part["text"].encode()) for part in content if part["type"] == "text")
            return dict(input_tokens=image_count * 1600 + text_bytes + 1500,
                        output_tokens=payload["max_completion_tokens"])

        from .automation import active_budget
        independent = (routing is not None and not image_count and getattr(self, "independent", None) is not None
                       and active_budget.get() is not None)
        if routing:
            if (independent and routing.get("http_status") in {429, 503}
                    and routing.get("requested_model") != OPENROUTER_RECOVERY_MODEL):
                return self.query_independent(payload, river_cost(projected_tokens()), schema, timeout)
            previous = routing.get("requested_model", RIVER_MODEL)
            fallback = self.fallback(previous, image_count, projected_tokens())
            if fallback is None:
                raise RiverUncertain(dict(routing, recovered_from=routing["token"]))
            payload["model"] = fallback
        elif routing is not None and breaker and (read_json(breaker) or {}).get(kind, 0) > time():
            payload["model"] = self.fallback(self.model, image_count, projected_tokens()) or self.model

        def request():
            rate_key = getattr(self, "rate_key", None)
            rate_file = RIVER_DATA / f"river-rate-{rate_key}.json" if rate_key else None
            # The other worker may still be reading a full video response. No POST yet.
            queue_wait = max(timeout.pool, timeout.connect + timeout.write + max(RIVER_TIMEOUT_SECONDS.values()))
            with generation_slot(queue_wait, self.analysis_checkpoint, rate_file) as rate:
                primary = model_name()
                requested = payload["model"]
                if requested != primary and (routing is None or requested not in RIVER_RATES):
                    raise RiverAnalysisStop("Запрос River заблокирован: модель вне проверенного списка.")
                payload["reasoning_effort"] = "minimal" if requested == RIVER_GLM else effort
                body = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()
                # Approximate charge reservation from the measured sheet size and output cap.
                estimate = river_cost(projected_tokens(), requested)
                from .automation import active_budget
                budget = active_budget.get()
                reason = "lost_response_recovery" if routing else (
                    "fallback_model" if requested != self.model else "retry" if attempt else "production")
                reservation = budget.reserve("River", estimate, model=requested,
                                             operation=schema.__name__, reason=reason) if budget else None
                audit = dict(attempt_id=uuid4().hex, job_id=self.job_id, operation=schema.__name__,
                             requested_model=requested)
                try:
                    _audit("dispatch", **audit, estimated_cost=estimate)
                    record_remote("ai_dispatch", "started", method="POST", payload_bytes=len(body),
                                  input_images=image_count, input_frames=sum(counts), projected_usd=estimate,
                                  read_timeout=timeout.read, requested_model=requested)
                except Exception:
                    if budget:
                        budget.release(reservation)
                    raise
                try:
                    response = self.client.post("chat/completions", content=body, timeout=timeout,
                                                headers={"Content-Type": "application/json"})
                except httpx.TransportError as error:
                    if budget and isinstance(error, (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout)):
                        budget.release(reservation)
                    _audit("transport_error", **audit, error_type=type(error).__name__)
                    raise
                retry_after = river_retry_after(response)
                if rate_file and response.status_code in {429, 503}:
                    interval = min(15., max(1., 2 * rate.get("interval", .5)))
                    cooldown = time() + max(interval, retry_after or 0.)
                    write_json(rate_file, dict(interval=interval, cooldown_until=cooldown,
                                               next_dispatch=cooldown))
                elif rate_file and rate and response.is_success:
                    interval = max(.25, rate.get("interval", .5) * .85)
                    write_json(rate_file, dict(interval=interval, next_dispatch=time() + interval + uniform(0., .1)))
                data = _response_json(response)
                returned = data.get("model")
                mismatch = returned is not None and returned != requested
                request_id = river_request_id(response)
                usage = _usage(data)
                cost = river_cost(usage, requested) if usage and not mismatch else None
                if budget:
                    if cost is not None:
                        budget.settle(reservation, cost)
                    elif not mismatch and (response.status_code == 402 or (
                        response.status_code in {400, 401, 403, 404, 413, 422, 429} and not request_id
                    )):
                        budget.release(reservation)
                safe_model = returned if isinstance(returned, str) and re.fullmatch(
                    r"[A-Za-z0-9_.-]{1,80}/[A-Za-z0-9_.:-]{1,120}", returned) else None
                if mismatch:
                    write_json(RIVER_DATA / "river-model-mismatch.json",
                               dict(request_id=request_id, requested_model=requested, returned_model=safe_model))
                _audit("model_mismatch" if mismatch else "response", **audit, **usage,
                       request_id=request_id, returned_model=safe_model, estimated_cost=cost,
                       http_status=response.status_code, retry_after_seconds=retry_after)
                if mismatch:
                    return response
            if response.is_error:
                response.raise_for_status()
            return response

        def reported_usage(response):
            data = _response_json(response)
            usage = _usage(data)
            if usage:
                requested = payload["model"]
                usage["requested_model"] = requested
                if data.get("model") not in (None, requested):
                    usage["model_mismatch"] = True
            return usage

        record_remote("ai_payload", "ready", input_images=image_count, input_frames=sum(counts),
                      requested_fps=fps, focus=focus, focus_fps=focus_fps, read_timeout=timeout.read)
        usage = {"input": 0, "output": 0}
        for attempt in range(1 if routing else 2):
            try:
                response = remote_call(self.provider, request, usage_from_response=reported_usage,
                                       endpoint="chat_completions", max_attempts=1 if routing else 2,
                                       river_post=True, before_attempt=self.analysis_checkpoint)
            except EditError as error:
                if independent and not routing and isinstance(error, RiverUnavailable):
                    return self.query_independent(payload, river_cost(projected_tokens()), schema, timeout)
                rejected = getattr(error.__cause__, "response", None)
                detail = _response_json(rejected).get("error") if rejected is not None else None
                if (attempt == 0 and routing == {} and payload["model"] == self.model
                        and rejected is not None and rejected.status_code in {400, 404, 422}
                        and not river_request_id(rejected) and isinstance(detail, dict)
                        and detail.get("code") in ("model_not_found", "model_unavailable", "unsupported_model")
                        and (fallback := self.fallback(self.model, image_count, projected_tokens()))):
                    if breaker:
                        write_json(breaker, dict(read_json(breaker) or {}, **{kind: time() + 120}))
                    payload["model"] = fallback
                    continue
                raise
            returned = _response_json(response).get("model")
            if returned is not None and returned != payload["model"]:
                request_id = river_request_id(response)
                detail = f" Идентификатор River: {request_id}." if request_id else ""
                raise RiverAnalysisStop("River вернул другую модель. Платные запросы приостановлены." + detail)
            truncated = False
            tokens = {}
            try:
                data = response.json()
                tokens = _usage(data)
                usage["input"] += tokens.get("input_tokens", 0)
                usage["output"] += tokens.get("output_tokens", 0)
                if tokens.get("cached_tokens"):
                    usage["cached"] = usage.get("cached", 0) + tokens["cached_tokens"]
                choice = data["choices"][0]
                truncated = choice.get("finish_reason") == "length"
                if truncated:
                    raise ValueError("truncated")
                result = schema.model_validate_json(choice["message"]["content"])
                if payload["model"] != self.model:
                    usage["model"] = payload["model"]
                    record_remote("ai_model", "fallback_valid", requested_model=payload["model"])
                return result, usage
            except (json.JSONDecodeError, KeyError, IndexError, TypeError, ValueError, ValidationError):
                at_output_limit = truncated or tokens.get("output_tokens", 0) >= payload["max_completion_tokens"]
                record_remote("ai_response", "invalid_schema", generation=attempt+1, will_retry=attempt==0 and not routing,
                              truncated=at_output_limit, max_completion_tokens=payload["max_completion_tokens"])
                if attempt == 0 and not routing:
                    content[0]["text"] += "\nReturn complete JSON. Keep each evidence field concise."
                    if at_output_limit and effort != "none":
                        effort = "none"
                    elif at_output_limit:
                        payload["max_completion_tokens"] = payload["max_completion_tokens"] * 3 // 2
                    elif routing == {}:
                        payload["model"] = self.fallback(payload["model"], image_count, projected_tokens()) or payload["model"]
                    continue
                request_id = river_request_id(response)
                detail = f" Идентификатор River: {request_id}." if request_id else ""
                raise InvalidRiverResponse(f"River вернул неполный ответ. Повторите этап.{detail}") from None
        raise AssertionError("unreachable")
