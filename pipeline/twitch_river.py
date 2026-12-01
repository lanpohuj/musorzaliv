"""River inference using timestamped frames and locally processed speech."""

from __future__ import annotations

import base64
from contextlib import contextmanager
import fcntl
from io import BytesIO
import json
import math
import os
from pathlib import Path
import subprocess
from tempfile import gettempdir
from time import monotonic, sleep

import httpx
from PIL import Image, ImageDraw, ImageFont
from pydantic import BaseModel, ValidationError

from .highlight_trace import record_remote
from .twitch_editor import CameraReview, EditingModel, SCAN_FPS, DENSE_FPS, remote_call, river_request_id
from .river_analysis_state import positive_env
from .twitch_media import EditError, executable, probe

RIVER_URL = "https://api.river.ai/v1"
RIVER_MODEL = "nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4"
RIVER_RATES = {RIVER_MODEL: (0.07, 0.37), "Qwen/Qwen3.8-27B-FP8": (0.10, 2.00)}
RIVER_DENSE_FPS = 3
RIVER_TIMEOUT_SECONDS = {"TEXT": 45., "SCAN": 120., "REVIEW": 90.}
BOARD_COLUMNS = 3
BOARD_ROWS = 4


class InvalidRiverResponse(EditError):
    """The paid request returned, but its structured response was unusable."""


@contextmanager
def generation_slot(timeout, checkpoint):
    # Local Studio HTTP, analysis workers and LIVE share two advisory locks.
    deadline = monotonic() + timeout
    while True:
        if checkpoint is not None:
            checkpoint()
        for index in range(2):
            path = Path(gettempdir()) / f"musorzaliv-river-{os.getuid()}-{index}.lock"
            with path.open("a") as handle:
                try:
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                yield
                return
        remaining = deadline - monotonic()
        if remaining <= 0:
            raise httpx.PoolTimeout("River generation concurrency limit")
        sleep(min(.15, remaining))


def model_name() -> str:
    return os.environ.get("TWITCH_RIVER_MODEL", "").strip() or RIVER_MODEL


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

    def __init__(self):
        key = os.environ.get("RIVER_API_KEY", "").strip()
        if not key:
            raise EditError("Задайте RIVER_API_KEY, чтобы запустить анализ Twitch через River.")
        self.model = model_name()
        self.client = httpx.Client(base_url=RIVER_URL + "/",
                                   headers={"Authorization": f"Bearer {key}"})

    def close(self):
        self.client.close()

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
        if self.model == RIVER_MODEL:
            payload["reasoning_effort"] = "medium" if video else "none"
        elif self.model == "Qwen/Qwen3.8-27B-FP8":
            payload["reasoning_effort"] = "low" if video else "none"

        kind = "TEXT" if video is None else "SCAN" if schema.__name__ == "Scan" and fps == SCAN_FPS else "REVIEW"
        timeout = httpx.Timeout(
            connect=positive_env("TWITCH_RIVER_CONNECT_TIMEOUT", 8.),
            read=positive_env(f"TWITCH_RIVER_{kind}_READ_TIMEOUT", RIVER_TIMEOUT_SECONDS[kind]),
            write=positive_env("TWITCH_RIVER_WRITE_TIMEOUT", 25.),
            pool=positive_env("TWITCH_RIVER_POOL_TIMEOUT", 15.),
        )
        image_count = sum(part["type"] == "image_url" for part in content)
        rates = RIVER_RATES.get(self.model)

        def request():
            body = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()
            with generation_slot(timeout.pool, self.analysis_checkpoint):
                # Approximate charge reservation from the measured sheet size and output cap.
                estimate = None
                if rates:
                    text_bytes = sum(len(part["text"].encode()) for part in content if part["type"] == "text")
                    estimate = ((image_count * 1600 + text_bytes + 1500) * rates[0]
                                + payload["max_completion_tokens"] * rates[1]) / 1_000_000
                from .automation import active_budget
                budget = active_budget.get()
                reservation = budget.reserve("River", estimate) if budget else None
                try:
                    record_remote("ai_dispatch", "started", method="POST", payload_bytes=len(body),
                                  input_images=image_count, input_frames=sum(counts), projected_usd=estimate or 0.,
                                  read_timeout=timeout.read)
                except Exception:
                    if budget:
                        budget.release(reservation)
                    raise
                try:
                    response = self.client.post("chat/completions", content=body, timeout=timeout,
                                                headers={"Content-Type": "application/json"})
                except (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout):
                    if budget:
                        budget.release(reservation)
                    raise
            if budget:
                usage = reported_usage(response)
                if usage:
                    budget.settle(reservation, (usage["input_tokens"] * rates[0] + usage["output_tokens"] * rates[1]) / 1_000_000)
                elif response.status_code == 402 or (
                    response.status_code in {400, 401, 403, 404, 413, 422, 429} and not river_request_id(response)
                ):
                    budget.release(reservation)
            if response.is_error:
                response.raise_for_status()
            return response

        def reported_usage(response):
            try:
                usage = response.json().get("usage") or {}
                return {"input_tokens": int(usage["prompt_tokens"]), "output_tokens": int(usage["completion_tokens"])}
            except (ValueError, TypeError, KeyError, AttributeError):
                return {}

        record_remote("ai_payload", "ready", input_images=image_count, input_frames=sum(counts),
                      requested_fps=fps, focus=focus, focus_fps=focus_fps, read_timeout=timeout.read)
        usage = {"input": 0, "output": 0}
        for attempt in range(2):
            response = remote_call(self.provider, request, usage_from_response=reported_usage,
                                   endpoint="chat_completions", max_attempts=2, river_post=True,
                                   before_attempt=self.analysis_checkpoint)
            try:
                data = response.json()
                tokens = data.get("usage") or {}
                usage["input"] += int(tokens.get("prompt_tokens") or 0)
                usage["output"] += int(tokens.get("completion_tokens") or 0)
                choice = data["choices"][0]
                if choice.get("finish_reason") == "length":
                    raise ValueError("truncated")
                return schema.model_validate_json(choice["message"]["content"]), usage
            except (json.JSONDecodeError, KeyError, IndexError, TypeError, ValueError, ValidationError):
                record_remote("ai_response", "invalid_schema", generation=attempt+1, will_retry=attempt==0)
                if attempt == 0:
                    content[0]["text"] += "\nReturn the complete JSON object, with no prose outside it."
                    continue
                request_id = river_request_id(response)
                detail = f" Идентификатор River: {request_id}." if request_id else ""
                raise InvalidRiverResponse(f"River вернул неполный ответ. Повторите этап.{detail}") from None
        raise AssertionError("unreachable")
