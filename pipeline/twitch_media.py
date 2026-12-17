"""Source media, a frame-aligned edit timeline, and verified Twitch exports."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import errno
import fcntl
from importlib.util import find_spec
import json
import math
import os
from pathlib import Path
import re
from selectors import DefaultSelector, EVENT_READ
import shutil
import signal
import subprocess
import sys
from time import monotonic
from urllib.parse import parse_qs, urlsplit
from uuid import uuid4

from .caption_display import normalize_caption_display_text
from .subtitles import format_ass_time
from .overlay import title_event, title_style
from .studio_appearance import Appearance, FONT_FILES, ass_color, gameplay_geometry, measuring_font, safe_area, title_lines

ASR_AUDIO_FILTER = "highpass=f=85,dynaudnorm"
ASR_SAMPLE_RATE = 16000
FPS = 30
RATE = 48000
SAMPLES_PER_FRAME = RATE // FPS
LAYOUT_VERSION = 9
CAPTION_BAND = 24
CAPTION_FONT = Path(__file__).resolve().parents[1] / "assets/fonts/DelaGothicOne-Regular.ttf"
LOCAL_CAPTION_FONT = CAPTION_FONT.with_name("ObelixPro.ttf")
VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".webm", ".m4v"}
MAX_UPLOAD = 20 * 1024**3
MAX_AD_UPLOAD = 500 * 1024**2
SOURCE_DISK_RESERVE = 1024**3
YOUTUBE_QUALITY_DEFAULT = "1080"
SOURCE_DOWNLOAD_PROGRESS = [
    "--progress", "--newline", "--progress-delta", "1",
    "--progress-template", (
        'download:studio:download {"progress":%(progress.{status,downloaded_bytes,total_bytes,'
        'total_bytes_estimate,speed,eta})j,"info":%(info.{vcodec,acodec})j}'
    ),
    "--progress-template", "postprocess:studio:merge",
]


class EditError(Exception):
    """An actionable error that can be displayed in the local UI."""


class SourceError(EditError):
    def __init__(self, code: str, stage: str, message: str, action: str, *, exit_code=None, retryable=True):
        super().__init__(message)
        self.code = code
        self.stage = stage
        self.action = action
        self.exit_code = exit_code
        self.retryable = retryable
        self.diagnostic_id = uuid4().hex[:12]

    def public(self) -> dict:
        return dict(code=self.code, stage=self.stage, message=str(self), action=self.action,
                    exit_code=self.exit_code, retryable=self.retryable, diagnostic_id=self.diagnostic_id)


@dataclass(frozen=True)
class Media:
    duration: float
    width: int
    height: int
    audio: bool
    video_codec: str = ""
    audio_codec: str = ""
    audio_duration: float | None = None
    format_name: str = ""


def executable(name: str) -> str:
    bundled = Path(__file__).resolve().parents[1] / "bin" / name
    if bundled.is_file() and not shutil.which(name):
        return str(bundled)
    return shutil.which(name) or name


def run_media(args: list[str], *, timeout: float = 240, cwd: Path | None = None) -> str:
    try:
        result = subprocess.run(args, capture_output=True, text=True, timeout=timeout, cwd=cwd)
    except FileNotFoundError as exc:
        raise EditError(f"Установите {Path(args[0]).name} и повторите запуск.") from exc
    except subprocess.TimeoutExpired as exc:
        raise EditError(f"{Path(args[0]).name} не завершился за отведённое время.") from exc
    if result.returncode:
        detail = "\n".join(result.stderr.strip().splitlines()[-3:])[-500:]
        raise EditError(f"{Path(args[0]).name}: {detail or 'ошибка обработки файла'}")
    return result.stdout


def ffmpeg(*args: str, timeout: float = 240, cwd: Path | None = None) -> str:
    return run_media(
        [executable("ffmpeg"), "-nostdin", "-hide_banner", "-loglevel", "error", "-y", *args],
        timeout=timeout, cwd=cwd,
    )


def probe(path: Path, *, require_video: bool = True) -> Media:
    data = json.loads(run_media([
        executable("ffprobe"), "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path),
    ], timeout=30))
    streams = data.get("streams", [])
    video = next((s for s in streams if s["codec_type"] == "video"
                  and not s.get("disposition", {}).get("attached_pic")), {})
    audio = next((s for s in streams if s["codec_type"] == "audio"), {})
    stream = video if require_video else audio
    try:
        duration = float(stream.get("duration", "N/A"))
    except (ValueError, TypeError):
        duration = float(data.get("format", {}).get("duration", 0))
    if not stream or not math.isfinite(duration) or duration <= 0:
        raise EditError("Файл не содержит читаемой дорожки нужного типа.")
    width, height = video.get("width", 0), video.get("height", 0)
    for entry in video.get("side_data_list", []):
        if entry.get("rotation", 0) % 180:
            width, height = height, width
            break
    try:
        audio_duration = float(audio["duration"])
    except (KeyError, ValueError, TypeError):
        audio_duration = None
    return Media(duration, width, height, bool(audio), video.get("codec_name", ""),
                 audio.get("codec_name", ""), audio_duration, data.get("format", {}).get("format_name", ""))


YOUTUBE_HOSTS = {"youtube.com", "www.youtube.com", "m.youtube.com", "music.youtube.com",
                 "youtu.be", "www.youtu.be", "youtube-nocookie.com", "www.youtube-nocookie.com"}


def youtube_url(raw: str) -> str:
    """Return a canonical URL for a single YouTube video, or an empty string for other hosts."""
    cleaned = raw.strip().strip(" \t\r\n<>()[]{}\"'«»“”,.;!?")
    error = SourceError("youtube_url", "url", "Нужна ссылка на конкретное видео YouTube.",
                        "Скопируйте ссылку «Поделиться» и вставьте её целиком.", retryable=False)
    try:
        url = urlsplit(cleaned)
    except ValueError:
        raise error from None
    if url.hostname not in YOUTUBE_HOSTS:
        return ""
    if any(character.isspace() for character in cleaned) or url.scheme not in {"http", "https"} or url.netloc.lower() != url.hostname:
        raise error
    if url.path.rstrip("/") == "/watch" and url.hostname not in {"youtu.be", "www.youtu.be"}:
        ids = parse_qs(url.query, keep_blank_values=True).get("v", [])
        video_id = ids[0] if len(ids) == 1 else ""
    else:
        prefix = "" if url.hostname in {"youtu.be", "www.youtu.be"} else "(?:shorts|live|embed|v)/"
        match = re.fullmatch(r"/" + prefix + r"([A-Za-z0-9_-]{11})/?", url.path)
        video_id = match.group(1) if match else ""
    if not re.fullmatch(r"[A-Za-z0-9_-]{11}", video_id):
        raise error
    return f"https://www.youtube.com/watch?v={video_id}"


def _youtube_command(url: str, output: Path, *, quality=YOUTUBE_QUALITY_DEFAULT) -> list[str]:
    from .downloader import find_js_runtime

    install = "Обновите зависимости Studio командой .venv-twitch/bin/python -m pip install -r requirements-twitch.txt."
    if not find_spec("yt_dlp"):
        raise SourceError("ytdlp_missing", "dependencies", "В Python-окружении Studio отсутствует yt-dlp.", install)
    runtime = find_js_runtime()
    if not runtime:
        raise SourceError("youtube_js_missing", "dependencies", "Studio не нашла JavaScript-движок для YouTube.",
                          "Установите Deno или Node.js 22+ и перезапустите Studio.")
    if not find_spec("yt_dlp_ejs"):
        raise SourceError("youtube_ejs_missing", "dependencies", "В Python-окружении Studio отсутствует yt-dlp-ejs.", install)
    for name in ("ffmpeg", "ffprobe"):
        if not shutil.which(executable(name)):
            raise SourceError(f"{name}_missing", "dependencies", f"Studio не нашла {name}.",
                              "Установите FFmpeg и перезапустите Studio.")
    if quality is None:
        # Jobs created before quality was stored can have resumable 720p format-ID files.
        formats = ["-f", "bv[height<=720][ext=mp4]+ba[ext=m4a]/b[height<=720][ext=mp4]/"
                   "bv[height<=720]+ba/b[height<=720]/b"]
    else:
        height = "" if quality == "best" else f"[height<={quality}]"
        formats = ["-f", f"bv*{height}+ba[ext=m4a]/bv*{height}+ba/b{height}",
                   "-S", "res,fps,vcodec:h264,proto"]
    command = [
        sys.executable, "-m", "yt_dlp", "--ignore-config", "--no-playlist", "--continue", "--part",
        *SOURCE_DOWNLOAD_PROGRESS, "--socket-timeout", "25",
        "--retries", "2", "--fragment-retries", "3",
        "--retry-sleep", "http:exp=1:4", "--retry-sleep", "fragment:exp=1:4",
        "--extractor-retries", "1", "--abort-on-unavailable-fragments",
        "--js-runtimes", runtime, "--ffmpeg-location", executable("ffmpeg"),
        *formats,
        "--merge-output-format", "mp4", "--remux-video", "mp4", "--embed-chapters",
        "--max-filesize", "20G", "-o", str(output.with_suffix(".%(ext)s")),
    ]
    return [*command, "--", url]


def youtube_caption_words(url, folder, fingerprint, *, cached_only=False):
    """Cache only the original English automatic subtitles for the bound source."""
    from tempfile import TemporaryDirectory
    from .speech_integrity import write_json

    if not url:
        return []
    try:
        url = youtube_url(url)
    except SourceError:
        return []
    if not url:
        return []
    video_id = url.rsplit("=", 1)[-1]
    path = folder / f"youtube-caption-en-orig-{video_id}-{fingerprint}.json"
    try:
        saved = json.loads(path.read_text())
    except (OSError, ValueError):
        saved = None
    if isinstance(saved, dict) and saved.get("source_sha256") == fingerprint:
        return saved.get("words", [])
    if cached_only:
        return []
    try:
        with TemporaryDirectory(dir=folder, prefix="subtitles-") as directory:
            prefix = Path(directory) / "source"
            subprocess.run([
                sys.executable, "-m", "yt_dlp", "--ignore-config", "--skip-download",
                "--write-auto-subs", "--sub-langs", "en-orig", "--sub-format", "json3",
                "--no-playlist", "--socket-timeout", "10", "--retries", "0",
                "-o", str(prefix.with_suffix(".%(ext)s")), "--", url,
            ], timeout=25, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            raw = json.loads(prefix.with_suffix(".en-orig.json3").read_text())
    except (subprocess.SubprocessError, OSError, ValueError):
        return []
    words = []
    for event in raw.get("events", []):
        start = event.get("tStartMs")
        if not isinstance(start, int):
            continue
        for segment in event.get("segs", []):
            text = segment.get("utf8", "").strip()
            offset = segment.get("tOffsetMs", 0)
            if text and type(offset) is int and 0 <= start + offset and not text.startswith("["):
                words.append(dict(source_video_s=(start + offset)/1000, word=text))
    if words:
        write_json(path, dict(source_sha256=fingerprint, video_id=video_id, track="en-orig",
                              kind="youtube_automatic", words=words))
    return words


def _youtube_event(line: str) -> dict | None:
    if line == "studio:metadata":
        return {"stage": "metadata", "message": "Получаем информацию о видео…"}
    if line == "studio:merge" or line.startswith(("[Merger]", "[VideoRemuxer]", "[EmbedChapters]")):
        return {"stage": "merge", "message": "Объединяем дорожки и сохраняем MP4…"}
    if line.startswith("total_size=") and line.removeprefix("total_size=").isdigit():
        return {"stage": "video", "message": "Скачиваем запись Twitch…",
                "downloaded_bytes": int(line.removeprefix("total_size="))}
    if not line.startswith("studio:download "):
        return None
    try:
        event = json.loads(line.removeprefix("studio:download "))
        progress, info = event["progress"], event["info"]
        if progress.get("status") not in {"downloading", "finished"}:
            return None
        audio_only = info.get("vcodec") == "none" and info.get("acodec") != "none"
        total = progress.get("total_bytes") or progress.get("total_bytes_estimate")
        return {"stage": "audio" if audio_only else "video",
                "message": "Скачиваем аудио…" if audio_only else "Скачиваем видео…",
                "downloaded_bytes": progress.get("downloaded_bytes"),
                "total_bytes": total, "total_estimated": bool(total and not progress.get("total_bytes")),
                "speed": progress.get("speed"), "eta": progress.get("eta")}
    except (ValueError, KeyError, TypeError, AttributeError):
        return None


def _run_source_download(command, stage: Path, progress) -> subprocess.CompletedProcess:
    """Drain both streams and bound both the run and time without progress."""
    with (stage / ".download.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SourceError("source_busy", "download", "Предыдущая загрузка ещё завершается.",
                              "Подождите немного и повторите этап.") from None
        with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              start_new_session=True, pass_fds=(lock.fileno(),)) as child, DefaultSelector() as readable:
            readable.register(child.stdout, EVENT_READ)
            started = last_activity = monotonic()
            last_position = ("metadata", None)
            last_report = started
            next_disk_check = started + 10
            diagnostics = deque(maxlen=100)
            buffer = b""
            try:
                if progress:
                    progress(_youtube_event("studio:metadata"))
                while readable.get_map() or child.poll() is None:
                    now = monotonic()
                    if now >= next_disk_check:
                        next_disk_check = now + 10
                        if shutil.disk_usage(stage).free < SOURCE_DISK_RESERVE:
                            raise SourceError("source_disk", "download", "Свободного места меньше 1 ГиБ.",
                                              "Освободите место на диске и повторите этап.")
                    idle_limit = 600 if last_position[0] == "merge" else 180
                    if now - last_activity > idle_limit or now - started > 8 * 3600:
                        phase = last_position[0]
                        raise SourceError("source_timeout", phase if phase in {"metadata", "merge"} else "download",
                                          "Загрузчик слишком долго не продвигается.",
                                          "Повторите этап. Доступные части загрузки сохранены.")
                    if not readable.get_map():
                        try:
                            child.wait(timeout=1)
                        except subprocess.TimeoutExpired:
                            pass
                        continue
                    if not readable.select(timeout=1):
                        continue
                    chunk = os.read(child.stdout.fileno(), 65536)
                    if not chunk:
                        readable.unregister(child.stdout)
                        chunk = b"\n"
                    lines = (buffer + chunk).replace(b"\r", b"\n").split(b"\n")
                    buffer = lines.pop()[-65536:]
                    for raw in lines:
                        line = raw.decode(errors="replace").strip()
                        event = _youtube_event(line)
                        if not event:
                            if line and not line.startswith("studio:"):
                                diagnostics.append(line[-2048:])
                            continue
                        position = (event["stage"], event.get("downloaded_bytes"))
                        if (position[1] or 0) > MAX_UPLOAD:
                            raise SourceError("source_too_large", "download", "Размер видео превышает 20 ГиБ.",
                                              "Подготовьте локальную копию меньшего размера.", retryable=False)
                        if position != last_position:
                            last_activity = now
                        if event["stage"] != last_position[0] or now - last_report >= 1:
                            if progress:
                                progress(event)
                            last_report = now
                        last_position = position
                return subprocess.CompletedProcess(command, child.wait(), "", "\n".join(diagnostics))
            finally:
                if child.poll() is None or readable.get_map():
                    try:
                        os.killpg(child.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass


def _youtube_failure(stderr: str, returncode: int | None) -> SourceError:
    # Match fixed phrases and retain the exit code. The subprocess text can contain signed URLs.
    lines = stderr.lower().splitlines()
    failure = "\n".join(line for line in lines if line.startswith("error:")) or "\n".join(lines)
    local = "Проверьте доступность ролика в браузере или выберите разрешённый локальный файл."
    if "http error 429" in failure or ("confirm you" in failure and "http error 429" in stderr.lower()):
        code, stage, message, action = ("youtube_rate_limited", "metadata", "YouTube ограничил запросы (HTTP 429).",
                                        "Подождите и повторите загрузку. " + local)
    elif ("confirm you" in failure and "bot" in failure) or "login required" in failure:
        code, stage, message, action = ("youtube_sign_in", "metadata", "YouTube требует подтвердить вход.",
                                        "Откройте ролик в браузере. Для разрешённой записи можно выбрать локальный файл.")
    elif any(token in failure for token in ("private video", "video is private", "video unavailable", "not available in your country",
                                            "members-only", "sign in to confirm your age", "has been removed")):
        code, stage, message, action = "youtube_unavailable", "metadata", "YouTube сообщает, что ролик недоступен.", local
    elif "no space left on device" in failure or "disk quota exceeded" in failure:
        code, stage, message, action = ("source_disk", "download", "Место на диске закончилось.",
                                        "Освободите место на диске и повторите этап.")
    elif any(token in failure for token in ("postprocessing", "[merger]", "unable to merge")):
        code, stage, message, action = ("source_merge", "merge", "FFmpeg не смог объединить или сохранить дорожки.",
                                        "Проверьте FFmpeg и свободное место, затем повторите этап.")
    elif "http error 403" in failure:
        code, stage, message, action = "youtube_forbidden", "download", "YouTube отказал в доступе (HTTP 403).", local
    elif ("challenge solving failed" in stderr.lower() or "error solving n challenge" in stderr.lower()) and (
            "format is not available" in failure or "no video formats found" in failure):
        code, stage, message, action = ("youtube_js_challenge", "metadata", "Не удалось пройти проверку форматов YouTube.",
                                        "Проверьте совместимость yt-dlp, EJS и JavaScript-движка. " + local)
    elif "format is not available" in failure or "no video formats found" in failure:
        code, stage, message, action = ("youtube_format", "metadata", "YouTube не предоставил пригодный видеоформат.", local)
    elif any(token in failure for token in ("timed out", "connection reset", "network is unreachable", "unable to download",
                                            "connection refused", "temporary failure in name resolution")):
        code, stage, message, action = ("source_network", "download", "Загрузка прервалась из-за сетевого сбоя.",
                                        "Проверьте соединение и повторите этап. Доступные части загрузки сохранены.")
    else:
        code, stage, message, action = ("source_download_failed", "download", "yt-dlp завершил загрузку с ошибкой.",
                                        "Повторите этап. Если ошибка сохранится, сохраните идентификатор диагностики.")
    return SourceError(code, stage, message, action, exit_code=returncode)


def _validate_source_mp4(path: Path, *, provider="YouTube") -> None:
    try:
        info = probe(path)
        if (not info.audio_codec or not info.video_codec or not info.width or not info.height
                or "mp4" not in info.format_name.split(",")):
            raise EditError("MP4 streams missing")
        ffmpeg("-ss", str(max(0, info.duration - .5)), "-xerror", "-i", str(path), "-map", "0:v:0",
               "-map", "0:a:0", "-t", "0.25", "-f", "null", "-", timeout=30)
    except EditError:
        raise SourceError("source_invalid", "probe", f"Файл {provider} повреждён или не содержит читаемых видео и звука.",
                          "Повторите загрузку или выберите исправный локальный файл.") from None


def fetch_youtube(url: str, folder: Path, *, quality=YOUTUBE_QUALITY_DEFAULT, progress=None) -> Path:
    if progress:
        progress({"stage": "url", "message": "Проверяем ссылку YouTube…"})
    url = youtube_url(url)
    if not url:
        raise SourceError("youtube_url", "url", "Нужна ссылка на конкретное видео YouTube.",
                          "Скопируйте ссылку «Поделиться».", retryable=False)
    from .speech_integrity import source_hash, write_json

    source = folder / "source.mp4"
    marker = folder / "youtube-source.json"
    video_id = url.rsplit("=", 1)[1]
    if source.is_file():
        try:
            if marker.exists():
                binding = json.loads(marker.read_text())
                reusable = (isinstance(binding, dict) and binding.get("video_id") == video_id
                            and binding.get("sha256") == source_hash(source))
            else:
                # A legacy job can bind the existing file from its own previously saved source.
                job = json.loads((folder / "job.json").read_text())
                reusable = (isinstance(job, dict) and job.get("youtube_url") == url
                            and job.get("source") == source.name and bool(job.get("source_info")))
        except (ValueError, OSError):
            reusable = False
    else:
        reusable = False
    if reusable:
        try:
            if progress:
                progress({"stage": "probe", "message": "Проверяем сохранённый исходник…"})
            _validate_source_mp4(source)
            if not marker.exists():
                write_json(marker, dict(video_id=video_id, sha256=source_hash(source), origin="legacy_job"))
            return source
        except SourceError:
            pass
    stage = folder / (".youtube-" + url.rsplit("=", 1)[1])
    try:
        stage.mkdir(exist_ok=True, mode=0o700)
        file = _fetch_youtube_file(url, source, stage, quality, progress)
        write_json(marker, dict(video_id=video_id, sha256=source_hash(file), origin="download"))
        return file
    except OSError as error:
        if error.errno in {errno.ENOSPC, errno.EDQUOT}:
            raise _youtube_failure("no space left on device", None) from None
        raise SourceError("source_write", "download", "Не удалось сохранить исходник на диске.",
                          "Проверьте доступ на запись в папку задачи и повторите этап.") from None


def _fetch_youtube_file(url: str, source: Path, stage: Path, quality: str | None, progress) -> Path:
    staged = stage / source.name
    if not staged.is_file() and shutil.disk_usage(stage).free < SOURCE_DISK_RESERVE:
        raise SourceError("source_disk", "download", "Свободного места меньше 1 ГиБ.",
                          "Освободите место на диске и повторите этап.")
    try:
        result = _run_source_download(_youtube_command(url, staged, quality=quality), stage, progress)
    except FileNotFoundError:
        raise SourceError("ytdlp_missing", "dependencies", "Не удалось запустить yt-dlp в окружении Studio.",
                          "Переустановите зависимости Studio и повторите этап.") from None
    if result.returncode:
        raise _youtube_failure(result.stderr, result.returncode)
    if not staged.is_file():
        raise SourceError("source_missing", "download", "yt-dlp не сохранил итоговый MP4.",
                          "Проверьте доступность формата и размер записи. Studio принимает файлы до 20 ГиБ.",
                          exit_code=0)
    try:
        if progress:
            progress({"stage": "probe", "message": "Проверяем исходное видео и звук…"})
        if staged.stat().st_size > MAX_UPLOAD:
            raise SourceError("source_too_large", "probe", "Размер видео превышает 20 ГиБ.",
                              "Подготовьте локальную копию меньшего размера.")
        _validate_source_mp4(staged)
    except SourceError:
        staged.unlink()
        raise
    if source.exists():
        # Keep the previous bytes available for diagnosis even if this retry repaired them.
        (stage / f"replaced-{uuid4().hex[:12]}.mp4").hardlink_to(source)
    staged.replace(source)
    return source


def fetch_source(folder: Path, *, youtube: str = "", vod: str = "", quality=YOUTUBE_QUALITY_DEFAULT, progress=None) -> Path:
    if youtube:
        return fetch_youtube(youtube, folder, quality=quality, progress=progress)
    if progress:
        return fetch_vod(vod, folder, progress=progress)
    return fetch_vod(vod, folder)


def twitch_id(url: str) -> str:
    try:
        parsed = urlsplit(url.strip())
        match = re.fullmatch(r"/videos/([0-9]{1,20})/?", parsed.path)
        if (parsed.scheme == "https" and parsed.netloc.lower() in {"twitch.tv", "www.twitch.tv"}
                and match):
            return match.group(1)
    except ValueError:
        pass
    raise EditError("Нужна ссылка на запись Twitch вида https://www.twitch.tv/videos/123456.")


def fetch_vod(video_id: str, folder: Path, *, progress=None) -> Path:
    source = folder / "source.mp4"
    marker = folder / "download.complete"
    if source.is_file() and marker.is_file():
        return source
    url = f"https://www.twitch.tv/videos/{video_id}"
    command = [
        sys.executable, "-m", "yt_dlp", "--ignore-config", "--no-playlist", "--continue",
        *SOURCE_DOWNLOAD_PROGRESS, "--retries", "3", "--fragment-retries", "4",
        "--abort-on-unavailable-fragments", "--socket-timeout", "25",
        "-f", "b[ext=mp4][height<=1080]/b[height<=1080]/b",
        "--max-filesize", "20G", "--remux-video", "mp4", "--ffmpeg-location", executable("ffmpeg"),
    ]
    if shutil.disk_usage(folder).free < SOURCE_DISK_RESERVE:
        raise SourceError("source_disk", "download", "Свободного места меньше 1 ГиБ.",
                          "Освободите место на диске и повторите этап.")
    fallback = folder / ".twitch-ffmpeg"
    if not fallback.exists():
        result = _run_source_download([*command, "--check-formats", "-o", str(folder / "source.%(ext)s"), "--", url],
                                      folder, progress)
        if result.returncode and "initialization fragment found after media fragments" in result.stderr.lower():
            fallback.mkdir(mode=0o700, exist_ok=True)
        elif result.returncode:
            raise _twitch_failure(result)
    if fallback.exists():
        staged = fallback / source.name
        result = _run_source_download([*command, "--no-check-formats", "--downloader", "m3u8:ffmpeg",
                                       "--downloader-args", "ffmpeg_i:-rw_timeout 25000000",
                                       "--downloader-args", "ffmpeg_o:-progress pipe:1 -nostats",
                                       "-o", str(fallback / "source.%(ext)s"), "--", url], fallback, progress)
        if result.returncode or not staged.is_file():
            raise _twitch_failure(result)
        _validate_source_mp4(staged, provider="Twitch")
        if source.exists():
            source.replace(fallback / f"previous-{uuid4().hex[:12]}.mp4")
        staged.replace(source)
    if not source.is_file():
        raise SourceError("source_missing", "download", "Twitch не вернул видео.",
                          "Проверьте доступ к записи или выберите разрешённый локальный файл.")
    if not fallback.exists():
        _validate_source_mp4(source, provider="Twitch")
    marker.touch()
    return source


def _twitch_failure(result: subprocess.CompletedProcess) -> SourceError:
    error = _youtube_failure(result.stderr, result.returncode)
    if error.code in {"source_disk", "source_network", "source_merge"}:
        return error
    return SourceError("twitch_download_failed", error.stage, "Не удалось скачать запись Twitch.",
                       "Проверьте доступ к VOD или выберите разрешённый локальный файл.",
                       exit_code=result.returncode)


def cloud_window(source: Path, start: float, end: float, path: Path, *, dense: bool = False) -> None:
    height = 720 if dense else 540
    ffmpeg("-ss", str(start), "-i", str(source), "-t", str(end - start),
           "-map", "0:v:0", "-map", "0:a:0?", "-vf", f"scale=-2:'min(ih,{height})',setsar=1",
           "-c:v", "libx264", "-threads", "3", "-preset", "ultrafast", "-crf", "25",
           "-maxrate", "3500k", "-bufsize", "7000k", "-pix_fmt", "yuv420p",
           "-c:a", "aac", "-ac", "2", "-b:a", "96k", "-movflags", "+faststart", str(path))


def has_visual_change(source: Path, start: float, end: float) -> bool:
    """Detect frozen, silent candidates without decoding the rest of the VOD."""
    import numpy as np
    raw = subprocess.run([executable("ffmpeg"), "-nostdin", "-v", "error", "-ss", str(start),
                          "-i", str(source), "-t", str(end-start), "-an",
                          "-vf", "fps=2,scale=96:54,format=gray", "-f", "rawvideo", "-"],
                         capture_output=True, timeout=60, check=True).stdout
    frames = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 96*54).astype(np.int16)
    return len(frames) > 1 and np.abs(np.diff(frames, axis=0)).mean(axis=1).max() >= .5


def compare_video_samples(reference: Path, source: Path, duration: float) -> bool | None:
    """Compare three corresponding frames when a copy with the original hash exists."""
    def sample(path, at):
        return subprocess.run([executable("ffmpeg"), "-nostdin", "-v", "error", "-ss", str(at),
                               "-i", str(path), "-map", "0:v:0", "-frames:v", "1",
                               "-vf", "scale=48:27,format=gray", "-f", "rawvideo", "-"],
                              capture_output=True, timeout=15, check=True).stdout

    try:
        pairs = [(sample(reference, duration*fraction), sample(source, duration*fraction))
                 for fraction in (.08, .50, .89)]
    except (OSError, subprocess.SubprocessError):
        return None
    if any(len(first) != 48*27 or len(second) != 48*27 for first, second in pairs):
        return None
    return all(sum(abs(a-b) for a, b in zip(first, second)) / len(first) < 12
               for first, second in pairs)


def still(source: Path, at: float, target: Path) -> None:
    ffmpeg("-ss", str(at), "-i", str(source), "-frames:v", "1",
           "-vf", "scale='min(1280,iw)':-2,setsar=1", "-update", "1", str(target))
    if at and not target.is_file():
        still(source, 0, target)
    if not target.is_file():
        raise EditError("Исходный видеокадр не читается.")


def wav(source: Path, target: Path, start: float = 0, end: float | None = None) -> None:
    length = ["-t", str(end - start)] if end is not None else []
    ffmpeg("-ss", str(start), "-i", str(source), *length, "-vn",
           "-af", ASR_AUDIO_FILTER,
           "-ar", str(ASR_SAMPLE_RATE), "-ac", "1", "-c:a", "pcm_s16le", str(target))


def frames(seconds: float) -> int:
    return round(seconds * FPS)


def camera_box(box: list[float]) -> list[float]:
    if (len(box) != 4 or any(not math.isfinite(x) for x in box)
            or min(box) < 0 or min(box[2:]) < 0.025
            or box[0] + box[2] > 1.000001 or box[1] + box[3] > 1.000001):
        raise EditError("Выделите прямоугольник вебки внутри кадра.")
    return [round(n, 5) for n in box]


def camera_layout(clip: dict, total: int) -> list[tuple[int, int, list[float] | None]]:
    if clip.get("camera_mode") == "manual":
        return [(0, total, camera_box(clip["camera_box"]))]
    if clip.get("camera_mode") == "off":
        return [(0, total, None)]
    parts = []
    cursor = 0
    for region in sorted(clip.get("cameras", []), key=lambda span: span["start"]):
        lo = min(total, max(cursor, frames(region["start"] - clip["start"])))
        hi = min(total, frames(region["end"] - clip["start"]))
        if hi <= lo:
            continue
        if lo > cursor:
            parts.append((cursor, lo, None))
        parts.append((lo, hi, camera_box(region["box"])))
        cursor = hi
    if cursor < total:
        parts.append((cursor, total, None))
    return parts


def choose_ad_point(clip: dict) -> float | None:
    length = clip["end"] - clip["start"]
    turns = clip.get("turns", [])
    gaps = []
    occupied_until = 0.0
    for turn in turns:
        if turn["start"] - occupied_until >= 0.16:
            gaps.append((occupied_until, turn["start"]))
        occupied_until = max(occupied_until, turn["end"])
    if length - occupied_until >= 0.16:
        gaps.append((occupied_until, length))
    peak = clip["peak"] - clip["start"]
    safe = []
    for start, end in gaps:
        middle = frames((start + end) / 2)
        for lo, hi in ((3.0, peak - 1.2), (peak + 1.2, length - 2.0)):
            first = math.ceil(max(start + .07, lo, 3.0) * FPS)
            last = math.floor(min(end - .07, hi, length - 2.0) * FPS)
            if first <= last:
                safe.append(max(first, min(last, middle)))
    return min(safe, key=lambda point: abs(point / FPS - length * .55)) / FPS if safe else None


def _ass_escape(text: str) -> str:
    return text.replace("\\", "＼").replace("{", "｛").replace("}", "｝").replace("\n", r"\N")


def caption_groups(words, limit, split):
    groups = []
    count = 0
    for word in words:
        weight = len(word["text"].split()) if "text" in word else 1
        if (not groups or count + weight > limit or word["start"] - groups[-1][-1]["end"] > .5
                or split is not None and groups[-1][0]["start"] < split <= word["start"]):
            groups.append([])
            count = 0
        groups[-1].append(word)
        count += weight
    return groups


def corrected_caption_words(words, corrections, duration, *, strict=False):
    """Apply clip-local display edits against the recorded word evidence."""
    result = list(words)
    changed = set()
    for edit in corrections or ():
        index = edit["index"]
        base = edit["base"]
        if index in changed or not 0 <= index < len(words) or any(
                base[key] != words[index][key] for key in ("text", "start", "end")):
            if strict:
                raise EditError("Сохранённые метки речи изменились. Откройте клип заново.")
            continue
        changed.add(index)
        result[index] = {key: edit[key] for key in ("text", "start", "end")}
    for index in changed:
        word = result[index]
        minimum = result[index-1]["end"] if index else 0
        maximum = result[index+1]["start"] if index+1 < len(result) else duration
        # Existing measurements may overlap slightly. A text-only correction
        # keeps their timing; an interval edit may not introduce overlap.
        old = words[index]
        timing_changed = (word["start"],word["end"]) != (old["start"],old["end"])
        if not word["text"].strip() or timing_changed and not minimum <= word["start"] < word["end"] <= maximum:
            if strict:
                raise EditError("Интервал слова должен помещаться между соседними словами клипа.")
            return list(words)
    return result


def caption_layout(tokens, style, safe):
    left, right, top, bottom = safe
    width = right - left
    size, rows = title_lines(" ".join(tokens), {**style, "width":width, "uppercase":True,
                                              "rows":style.get("lines", 2)}, group_numbers=False)
    font = measuring_font(style["font"], size)
    outline = style["border"]
    span = min(width, max(font.getlength(row) for row in rows) + 2*outline + 12)
    x = round(max(left+span/2, min(right-span/2, style.get("x", 490))))
    step = size * 1.16
    y = max(top, min(bottom-round(len(rows)*step), style["y"]-round(len(rows)*step/2)))
    return size, rows, x, y, step


def write_ass(path: Path, cues: list[dict], split: float | None = None, ad_length: float = 0, *,
              positions: list[tuple[float, float, int]] | None = None, title="", title_settings=None,
              duration=float("inf"), appearance=None, title_positions=(), timed_words=()) -> None:
    title = normalize_caption_display_text(title or "")
    if LOCAL_CAPTION_FONT.is_file():
        font, size, scale_x, scale_y, angle, outline = "Obelix Pro", 64, 100, 89, 0, 5
    else:
        font, size, scale_x, scale_y, angle, outline = "Dela Gothic One", 79, 88, 100, 1.5, 7
    captions = appearance["captions"] if appearance else None
    styled_captions = bool(captions and captions.get("enabled"))
    safe = safe_area(appearance) if appearance else None
    if captions:
        font, size, scale_x, scale_y, angle, outline = captions["font"], captions["size"], 100, 100, 0, captions["border"]
    primary = ass_color(captions["color"]) if captions else "&H001ADCFF"
    border = ass_color(captions["border_color"]) if captions else "&H00000000"
    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920
WrapStyle: 0
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name,Fontname,Fontsize,PrimaryColour,SecondaryColour,OutlineColour,BackColour,Bold,Italic,Underline,StrikeOut,ScaleX,ScaleY,Spacing,Angle,BorderStyle,Outline,Shadow,Alignment,MarginL,MarginR,MarginV,Encoding
{title_style(title_settings, "Dela Gothic One")}
Style: Subtitle,{font},{size},{primary},{primary},{border},&H99000000,0,0,0,0,{scale_x},{scale_y},0,{angle},1,{outline},2,5,110,110,0,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    lines = [header]
    if appearance:
        lines.extend(_styled_title_events(title, appearance["title"], duration+ad_length, title_positions,
                                          split, ad_length, safe))
    else:
        event = title_event(title, split if split is not None else duration, format_ass_time, title_settings)
        if event:
            lines.append(event)
    if captions and timed_words:
        cues = []
        for group in caption_groups(timed_words, captions["words"], split):
            display = [(i, text) for i, word in enumerate(group)
                       if (text := normalize_caption_display_text(word["text"]).upper())]
            for active, (i, _) in enumerate(display):
                word = group[i]
                end = group[i+1]["start"] if i+1 < len(group) else word["end"]
                if styled_captions:
                    tokens = [text.replace(" ", "\u00a0") for _, text in display]
                    cues.append(dict(start=word["start"], end=min(end,word["end"]), tokens=tokens, active=active))
                    continue
                rendered = [_ass_escape(text) for _, text in display]
                rendered[active] = rf"{{\c{ass_color(captions['active'])}&}}" + rendered[active] + rf"{{\c{primary}&}}"
                cues.append(dict(start=word["start"], end=end, formatted=" ".join(rendered)))
    layouts = {}
    for cue in cues:
        text = normalize_caption_display_text(cue.get("text", "")).upper()
        if styled_captions:
            tokens = tuple(cue.get("tokens") or text.split())
            if not tokens:
                continue
            if tokens not in layouts:
                layouts[tokens] = caption_layout(tokens,captions,safe)
            size, rows, x, caption_top, step = layouts[tokens]
            # libass sizes against the font's ascent + descent; Canvas sizes against the em.
            font_ratio = sum(measuring_font(captions["font"],1000).getmetrics()) / 1000
            ass_size = round(size*font_ratio,2)
            formatted = []
            index = 0
            for row in rows:
                rendered = []
                for word in row.split(" "):
                    escaped = _ass_escape(word)
                    if cue.get("active") == index:
                        escaped = rf"{{\c{ass_color(captions['active'])}&}}{escaped}{{\c{primary}&}}"
                    rendered.append(escaped)
                    index += 1
                formatted.append(" ".join(rendered))
        else:
            text = cue.get("formatted") or _ass_escape(text)
            if not text:
                continue
        for begin, finish, y in positions or [(0, float("inf"), 1490)]:
            start, end = max(begin, cue["start"]), min(finish, cue["end"])
            chunks = [(start, end)]
            if split is not None:
                chunks = [(start, min(end, split)), (max(start, split) + ad_length, end + ad_length)]
            for lo, hi in chunks:
                if hi > lo and hi - lo >= 0.009:
                    if styled_captions:
                        fade = r"\fad(45,45)" if captions["animated"] else ""
                        for n, row in enumerate(formatted):
                            tags = rf"{{\an8\q2\pos({x},{round(caption_top+n*step)})\fs{ass_size}\shad0{fade}}}"
                            lines.append(f"Dialogue: 0,{format_ass_time(lo)},{format_ass_time(hi)},Subtitle,,0,0,0,,{tags}{row}")
                        continue
                    y_out = max(safe[2], min(safe[3], captions["y"])) if captions else y
                    fade = r"{\fad(45,45)}" if captions and captions["animated"] and "formatted" not in cue else ""
                    if captions and captions["animated"] and "formatted" in cue:
                        fade = r"{\t(0,70,\fscx104\fscy104)}"
                    x = 490 if captions else 540
                    lines.append(f"Dialogue: 0,{format_ass_time(lo)},{format_ass_time(hi)},"
                                 rf"Subtitle,,0,0,0,,{{\pos({x},{y_out})}}{fade}{text}")
    path.write_text("\n".join(lines), encoding="utf-8")


def verify_overlay_script(path, expect_title, expect_captions):
    styles = [line.split(",", 4)[3] for line in path.read_text(encoding="utf-8").splitlines()
              if line.startswith("Dialogue: ")]
    title_events = styles.count("HookTitle")
    caption_events = styles.count("Subtitle")
    if bool(title_events) != expect_title or bool(caption_events) != expect_captions:
        raise EditError("Слои заголовка и субтитров в рендере не совпадают с настройками.")
    return dict(title_events=title_events, caption_events=caption_events)


def require_caption_data(cues, words, duration, *, speech):
    valid = any(row.get("text","").strip() and 0 <= row["start"] < row["end"] <= duration+.04
                for row in (*cues,*words))
    if speech and not valid:
        raise EditError("Нет проверенных меток русских субтитров для клипа с речью.")


def verify_caption_pixels(target, work):
    """Read back the rendered text against the ASS mask at decoded timestamps."""
    from PIL import Image
    import numpy as np
    from tempfile import TemporaryDirectory

    ass = work/"captions.ass"
    lines = ass.read_text().splitlines()
    events = [line.split(",",4) for line in lines if line.startswith("Dialogue: ")]
    def seconds(value):
        h,m,s = value.split(":")
        return int(h)*3600+int(m)*60+float(s)
    times = sorted({frame/FPS for _,start,end,style,_ in events if style == "Subtitle"
                    for frame in [round((seconds(start)+seconds(end))*FPS/2)]
                    if seconds(start) <= frame/FPS < seconds(end)})
    if not times:
        raise EditError("В ASS нет кадров с видимыми субтитрами.")
    results = []
    with TemporaryDirectory(dir=work,prefix="subtitle-qa-") as directory:
        folder = Path(directory)
        script = folder/"mask.ass"
        script.write_text("\n".join(line for line in lines if not line.startswith("Dialogue: ")
                                    or ",Subtitle," in line),encoding="utf-8")
        for at in (times[len(times)//5],times[len(times)//2],times[len(times)*4//5]):
            mask,actual = folder/"mask.png",folder/"actual.png"
            graph = ";".join(
                f"color={color}:s=540x960:r=30,trim=end_frame=1,setpts=PTS+{at}/TB,"
                f"ass={script.name}:fontsdir=../caption-fonts[{label}]"
                for color,label in (("black","a"),("white","b"))) + ";[a][b]hstack"
            ffmpeg("-filter_complex_threads","1","-filter_complex",graph,"-frames:v","1",
                   "-update","1",str(mask),cwd=folder)
            ffmpeg("-ss",str(at),"-i",str(target),"-vf","scale=540:960","-frames:v","1",
                   "-update","1",str(actual))
            with Image.open(mask) as im, Image.open(actual) as frame:
                black,white = np.split(np.asarray(im.convert("RGB"),dtype=np.int16),2,axis=1)
                pixels = np.asarray(frame.convert("RGB"),dtype=np.int16)
            opaque = (white-black).max(axis=2) < 18
            core = np.logical_and.reduce([opaque,np.roll(opaque,1,0),np.roll(opaque,-1,0),
                                          np.roll(opaque,1,1),np.roll(opaque,-1,1)])
            if np.count_nonzero(core) < 18:
                continue
            matches = float((np.abs(pixels[core]-black[core]).max(axis=1)<75).mean())
            results.append({"output_s":at,"matched":round(matches,3)})
        if not results or sum(row["matched"]>=.55 for row in results) < min(2,len(results)):
            raise EditError("Субтитры в итоговом MP4 не совпали с контрольными кадрами.")
    return results


def _styled_title_events(title, style, duration, positions, split, ad_length, safe):
    if not title or style["timing"] == "hidden":
        return []
    start = style["start"] if style["timing"] == "range" else 0
    end = duration if style["timing"] == "full" else min(style["end"], duration)
    left, right, top, bottom = safe
    width = min(right-left, style["width"])
    size, rows = title_lines(title, {**style, "width": width})
    step = size * style["line_spacing"]
    align_width = width
    if style["placement"] == "manual" and style.get("free_x"):
        font = measuring_font(style["font"], size)
        align_width = min(width, max(font.getlength(row) for row in rows) + 2*style["border"] + 20)
    x = round(max(left + align_width/2, min(right - align_width/2, style["x"])))
    chunks = []
    for lo, hi, seam in positions or [(0, duration-ad_length, None)]:
        if split is None or hi <= split:
            chunks.append((lo, hi, seam))
        elif lo >= split:
            chunks.append((lo+ad_length, hi+ad_length, seam))
        else:
            chunks.extend([(lo, split, seam), (split+ad_length, hi+ad_length, seam)])
    if split is not None:
        chunks.append((split, split+ad_length, None))
    events = []
    for lo, hi, seam in chunks:
        lo, hi = max(lo, start), min(hi, end)
        if hi <= lo:
            continue
        y = round(seam - len(rows)*step/2) if seam is not None and style["placement"] == "seam" else style["y"]
        y = max(top, min(y, round(bottom - len(rows)*step)))
        fade = r"\fad(120,120)" if style["animated"] and hi-lo >= .35 else ""
        for i, row in enumerate(rows):
            tags = (rf"{{\an8\q2\pos({x},{round(y+i*step)})\fn{style['font']}\fs{size}"
                    rf"\bord{style['border']}\c{ass_color(style['color'])}&\3c{ass_color(style['border_color'])}&{fade}}}")
            events.append(f"Dialogue: 1,{format_ass_time(lo)},{format_ass_time(hi)},HookTitle,,0,0,0,,"
                          + tags + _ass_escape(row))
    return events


def voice_track(parts: list[dict], total: float, target: Path) -> None:
    """Build a mono voice bed with exact offsets at 48 kHz."""
    import wave

    count = max(round(total * RATE), frames(total) * SAMPLES_PER_FRAME)
    timeline = bytearray(count * 2)
    previous_end = 0
    for part in parts:
        start = round(part["start"] * RATE)
        stop = min(count, round(part["end"] * RATE))
        if start < previous_end or stop <= start:
            raise EditError("Русские реплики накладываются. Проверьте их границы в предпросмотре.")
        with wave.open(str(part["path"]), "rb") as track:
            if (track.getframerate(), track.getnchannels(), track.getsampwidth()) != (RATE, 1, 2):
                raise EditError("Озвучка имеет неожиданный аудиоформат.")
            audio = track.readframes(track.getnframes())
        audio_samples = len(audio) // 2
        slot_samples = stop - start
        if audio_samples > slot_samples:
            raise EditError("Русская реплика целиком не помещается в выделенный интервал.")
        timeline[start * 2:start * 2 + len(audio)] = audio
        previous_end = stop
    with wave.open(str(target), "wb") as output:
        output.setparams((1, 2, RATE, count, "NONE", "not compressed"))
        output.writeframes(timeline)


def dialogue_bed(intervals, duration):
    """Extend gain envelopes only. Preserve all original ASR, caption and voice times."""
    merged = []
    for start, end in sorted(intervals):
        if merged and start - merged[-1][1] <= 1.15:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start,end))
    return [(max(0., start-.2), min(duration, end+.65)) for start,end in merged]


def build_ducking_volume_expr(intervals: list[tuple[float, float]], base_vol: float = 0.78,
                              duck_vol: float = 0.16, fade: float = 0.10) -> str:
    """Build an FFmpeg volume expression that smoothly ducks audio during active intervals."""
    if not intervals:
        return f"{base_vol:.2f}"

    merged: list[list[float]] = []
    for s, e in sorted(intervals):
        if not merged:
            merged.append([float(s), float(e)])
        elif s <= merged[-1][1] + (fade * 2.0):
            merged[-1][1] = max(merged[-1][1], float(e))
        else:
            merged.append([float(s), float(e)])

    diff = base_vol - duck_vol
    baseline = f"{base_vol:.2f}"

    def interval_expr(s, e):
        s_fade = max(0.0, s - fade)
        e_fade = e + fade
        ramp_up = f"({duck_vol:.2f}+{diff:.2f}*(t-{e:.3f})/{fade:.3f})"
        if s <= 0:
            return (f"if(lte(t,{e:.3f}),{duck_vol:.2f},"
                    f"if(lt(t,{e_fade:.3f}),{ramp_up},{baseline}))")
        ramp_down = f"({base_vol:.2f}-{diff:.2f}*(t-{s_fade:.3f})/{s-s_fade:.6f})"
        return (
            f"if(between(t,{s_fade:.3f},{s:.3f}),{ramp_down},"
            f"if(between(t,{s:.3f},{e:.3f}),{duck_vol:.2f},"
            f"if(between(t,{e:.3f},{e_fade:.3f}),{ramp_up},{baseline})))"
        )

    def partition(lo, hi):
        if hi-lo == 1:
            return interval_expr(*merged[lo])
        mid = (lo+hi)//2
        split = max(0., merged[mid][0]-fade)
        return f"if(lt(t,{split:.3f}),{partition(lo, mid)},{partition(mid, hi)})"

    # Ducking windows are disjoint after merging. A balanced tree keeps
    # FFmpeg's expression depth logarithmic even for long dialogue.
    return partition(0, len(merged))


def _fit_stream(graph: list[str], source: str, output: str, width: int, height: int, video, media: Media) -> None:
    small_w, small_h = max(2, width // 8 * 2), max(2, height // 8 * 2)
    sharp_w = max(2, round(width*video["zoom"]/2)*2)
    sharp_h = max(2, round(height*video["height"]/1920/2)*2)
    center = round(video["center_y"]*height/1920)
    explicit = video.get("framing", "layout") != "layout"
    if explicit:
        sw, sh, cw, ch, cx, cy, x, y = gameplay_geometry(video, media.width, media.height, width, height)
        foreground = f"scale={sw}:{sh},crop={cw}:{ch}:{cx}:{cy},setsar=1"
        origin = f"{x}:{y}"
    solid = video.get("fit") in {"clean", "preserve", "cover"}
    if explicit and solid:
        graph.append(f"[{source}]{foreground},pad={width}:{height}:{origin}:color=0x090a0e[{output}]")
        return
    if video.get("fit") == "cover":
        zoom = max(1., video["zoom"])
        scaled_w, scaled_h = round(width*zoom/2)*2, round(height*zoom/2)*2
        graph.append(f"[{source}]scale={scaled_w}:{scaled_h}:force_original_aspect_ratio=increase:"
                     f"force_divisible_by=2,crop={width}:{height}:(iw-ow)/2:"
                     f"'max(0,min(ih-oh,(ih-oh)/2+{height/2-center}))',setsar=1[{output}]")
        return
    if video.get("fit") in {"clean", "preserve"}:
        graph.append(f"[{source}]scale={min(sharp_w,width)}:{sharp_h}:force_original_aspect_ratio=decrease:"
                     f"force_divisible_by=2,pad={width}:{height}:(ow-iw)/2:"
                     f"'max(0,min(oh-ih,{center}-ih/2))':color=0x090a0e,setsar=1[{output}]")
        return
    # Keep the visible horizontal palette instead of cropping a narrow 9:16 strip.
    # Blur is specified at export resolution, including for half-size previews.
    radius = math.ceil(video["blur"] * width / 1080)
    blur = f",boxblur={radius}:2" if radius else ""
    background_zoom = video.get("background_zoom", 1)
    aspect = media.width / media.height
    span = max(1, min(video["zoom"], aspect * video["height"] / 1080))
    background_w = math.ceil(small_w * background_zoom * span / 2) * 2
    background_h = math.ceil(max(small_h * background_zoom, background_w / aspect) / 2) * 2
    offset_x = video.get("background_offset_x", 0) * small_w / 1080
    offset_y = video.get("background_offset_y", 0) * small_h / 1920
    background_crop = f"crop={small_w}:{small_h}"
    if offset_x or offset_y:
        background_crop += (f":'max(0,min(iw-ow,(iw-ow)/2-({offset_x})))'"
                            f":'max(0,min(ih-oh,(ih-oh)/2-({offset_y})))'")
    if not explicit:
        foreground = (f"scale={sharp_w}:{sharp_h}:force_original_aspect_ratio=decrease:"
                      "force_divisible_by=2,setsar=1")
        origin = f"(W-w)/2:'max(0,min(H-h,{center}-h/2))'"
    graph.extend([
        f"[{source}]split=2[{output}soft][{output}sharp]",
        f"[{output}soft]scale={background_w}:{background_h},"
        f"{background_crop}{blur},eq=brightness={video['background']},"
        f"scale={width}:{height},setsar=1[{output}background]",
        f"[{output}sharp]{foreground}[{output}foreground]",
        f"[{output}background][{output}foreground]overlay={origin}[{output}]",
    ])


def _camera_crop(source: Media, box: list[float]) -> tuple[int, int, int, int]:
    width, height = source.width // 2 * 2, source.height // 2 * 2
    x, y, w, h = box
    left, top = math.floor(x * width / 2) * 2, math.floor(y * height / 2) * 2
    right = min(width, math.ceil((x + w) * width / 2) * 2)
    bottom = min(height, math.ceil((y + h) * height / 2) * 2)
    return right - left, bottom - top, left, top


def _gameplay_crop(source: Media, camera: tuple[int, int, int, int],
                   aspect: float) -> tuple[int, int, int, int]:
    width, height = source.width // 2 * 2, source.height // 2 * 2
    cam_w, cam_h, left, top = camera
    right, bottom = left + cam_w, top + cam_h
    side = min(right, width - left)
    candidates = [(max(0, width - 2 * side), height, side, 0),
                  (left, height, 0, 0), (width - right, height, right, 0),
                  (width, top, 0, 0), (width, height - bottom, 0, bottom)]
    # Maximize the source pixels left after fitting the gameplay panel. Break ties
    # in favor of the symmetric crop so center-screen gameplay stays centered.
    return max(candidates, key=lambda region: min(region[0], region[1] * aspect))


def _layout(graph: list[str], clip: dict, total: int, width: int, height: int,
            source: Media, video, seam_height, *, sample_frame=None) -> tuple[list, list]:
    parts = camera_layout(clip, total)
    positions = []
    title_positions = []
    band = max(2, round(seam_height * height / 1920 / 2)*2)
    base = "[0:v]setpts=PTS-STARTPTS,fps=30:start_time=0,tpad=stop_mode=clone:stop=1"
    if sample_frame is not None:
        base += f",trim=start_frame={sample_frame}:end_frame={sample_frame+1},setpts=PTS-STARTPTS"
    if len(parts) > 1:
        graph.append(base + f",split={len(parts)}" + "".join(f"[p{i}]" for i in range(len(parts))))
    else:
        graph.append(base + "[p0]")
    for i, (lo, hi, box) in enumerate(parts):
        section = f"[p{i}]trim=start_frame={lo}:end_frame={hi},setpts=PTS-STARTPTS"
        if box is None:
            graph.append(section + f"[gameinput{i}]")
            _fit_stream(graph, f"gameinput{i}", f"v{i}", width, height, video, source)
            positions.append((lo / FPS, hi / FPS, 1490))
            title_positions.append((lo/FPS, hi/FPS, None))
            continue
        camera = _camera_crop(source, box)
        # Fit the webcam to the full width. Limit very tall cameras by cropping vertically.
        top = round((height-band)*video["webcam"]/100/2)*2
        bottom = height - top - band
        gameplay = _gameplay_crop(source, camera, width / bottom)
        if not gameplay[0] or not gameplay[1]:
            raise EditError("Выделите только область вебки, чтобы оставить место для игрового кадра.")
        camera_crop = ":".join(map(str, camera))
        game_crop = ":".join(map(str, gameplay))
        camera_top = video["webcam_position"] == "top"
        seam = round(((top if camera_top else bottom) + band/2)*1920/height)
        positions.append((lo / FPS, hi / FPS, seam))
        title_positions.append((lo/FPS, hi/FPS, seam))
        panels = f"[cam{i}][band{i}][game{i}]" if camera_top else f"[game{i}][band{i}][cam{i}]"
        graph.extend([
            section + f",split=2[cs{i}][gs{i}]",
            f"[cs{i}]crop={camera_crop},scale={width}:{top}:flags=lanczos:force_original_aspect_ratio=increase:"
            f"force_divisible_by=2,crop={width}:{top},setsar=1[cam{i}]",
            f"[gs{i}]crop={game_crop},split=2[clean{i}][soft{i}]",
            f"[clean{i}]scale={width}:{bottom}:flags=lanczos:force_original_aspect_ratio=increase:"
            f"force_divisible_by=2,crop={width}:{bottom},setsar=1[game{i}]",
            f"[soft{i}]scale=54:32,boxblur=7:1,eq=brightness=-0.08,"
            f"scale={width}:{band},setsar=1[band{i}]",
            f"{panels}vstack=inputs=3[v{i}]",
        ])
    if len(parts) == 1:
        graph.append("[v0]null[base]")
    else:
        graph.append("".join(f"[v{i}]" for i in range(len(parts))) +
                     f"concat=n={len(parts)}:v=1:a=0[base]")
    return positions, title_positions


def bridge_frames(runs, total):
    """Half-open clip-relative ranges. Reject edges, long blanks and crowded transitions."""
    spans = []
    for index, (start, end) in enumerate(runs):
        before = runs[index-1][1] if index else 0.
        after = runs[index+1][0] if index+1 < len(runs) else total/FPS
        if .5 <= end-start <= 1.25 and start-before >= .5 and after-end >= .5:
            spans.append([round(start*FPS), round(end*FPS)])
    return spans


def bridge_graph(graph, label, spans):
    for i, (lo, hi) in enumerate(spans):
        count = hi-lo
        graph.append(f"[{label}]split=3[main{i}][left{i}][right{i}]")
        for side, point in (("left", lo-10), ("right", hi+10)):
            graph.append(f"[{side}{i}]trim=start_frame={point}:end_frame={point+1},setpts=PTS-STARTPTS,"
                         f"tpad=stop_mode=clone:stop={count-1}[{side}hold{i}]")
        graph.append(f"[lefthold{i}][righthold{i}]blend=all_expr='A*(1-N/{count})+B*N/{count}',"
                     f"setpts=PTS+{lo}/{FPS}/TB[bridge{i}]")
        graph.append(f"[main{i}][bridge{i}]overlay=eof_action=pass:repeatlast=0[filled{i}]")
        label = f"filled{i}"
    return label


def render(source: Path, clip: dict, source_has_audio: bool, work: Path, target: Path,
           *, voice: Path | None = None, cues: list[dict] | None = None, ad: Path | None = None,
           ad_info: Media | None = None, preview: bool = False, title="", title_settings=None, preserve_frame=False,
           appearance=None, timed_words=(), frame_at=None, dialogue=None, overlay_qa=None, sample_seconds=None,
           audio_copy: Path | None = None, sample_start: float = 0) -> float:
    work.mkdir(parents=True, exist_ok=True)
    size = (540, 960) if preview else (1080, 1920)
    width, height = size
    total = frames(clip["end"] - clip["start"])
    seconds = total / FPS
    lead_hold = (min(total-1, clip.get("visual_lead_frames", 0))
                 if clip.get("visual_lead_start") == clip["start"] else 0)
    inputs = ["-ss", str(clip["start"]), "-threads", "2", "-i", str(source)]
    if audio_copy:
        if ad or frame_at is not None or sample_seconds is not None:
            raise EditError("Сохранённый микс доступен для полного клипа без вставки.")
        inputs.extend(["-i", str(audio_copy)])
    elif voice:
        inputs.extend(["-i", str(voice)])
    if ad:
        inputs.extend(["-threads", "2", "-i", str(ad)])
    ad_index = 2 if voice else 1
    split = frames(clip["ad_at"]) if ad else None
    ad_frames = max(1, frames(ad_info.duration)) if ad and ad_info else 0
    if ad and (split is None or not 0 < split < total or not ad_frames):
        raise EditError("Укажите точку рекламной паузы внутри клипа.")
    graph: list[str] = []
    video = (appearance or Appearance().model_dump())["video"]
    fit = video.get("fit", "auto")
    if fit == "preserve" or (preserve_frame and fit not in {"camera", "cover"}):
        # Explicit camera/cover presets opt into cropping. Legacy title-only
        # projects keep the entire original frame until the user chooses one.
        if video.get("framing", "layout") == "layout":
            video = {**video, "zoom": min(1., video["zoom"])}
        clip = {**clip, "camera_mode": "off"}
    if fit in {"classic", "clean", "cover"} or video.get("framing", "layout") != "layout":
        clip = {**clip, "camera_mode": "off"}
    if fit == "preserve" and not (appearance or {}).get("captions", {}).get("enabled"):
        cues, timed_words = (), ()
    styling = appearance["title"] if appearance else None
    seam_height = CAPTION_BAND
    if title and styling and styling["placement"] == "seam" and styling["timing"] != "hidden":
        font_size, rows = title_lines(title, styling)
        seam_height = round(len(rows)*font_size*styling["line_spacing"] + 24)
    positions, title_positions = _layout(graph, clip, total, width, height, probe(source), video, seam_height)

    def add_overlay(input_label):
        if not (cues or title or timed_words):
            if overlay_qa is not None:
                overlay_qa.update(title_events=0, caption_events=0)
            return input_label
        fonts = work / "caption-fonts"
        fonts.mkdir(exist_ok=True)
        shutil.copyfile(CAPTION_FONT, fonts / CAPTION_FONT.name)
        if LOCAL_CAPTION_FONT.is_file():
            shutil.copyfile(LOCAL_CAPTION_FONT, fonts / LOCAL_CAPTION_FONT.name)
        if appearance:
            for family in {appearance["title"]["font"], appearance["captions"]["font"]}:
                name = FONT_FILES.get(family)
                if name and (CAPTION_FONT.parent/name).is_file():
                    shutil.copyfile(CAPTION_FONT.parent/name, fonts/name)
        write_ass(work / "captions.ass", cues or [], split / FPS if split is not None else None, ad_frames / FPS,
                  positions=positions, title=title, title_settings=title_settings, duration=seconds,
                  appearance=appearance, title_positions=title_positions, timed_words=timed_words)
        if overlay_qa is not None:
            expect_title = bool(title) and (not styling or styling["timing"] != "hidden")
            visible_rows = timed_words if appearance and timed_words else cues or ()
            visible_captions = any(normalize_caption_display_text(row["text"]) for row in visible_rows)
            overlay_qa.update(verify_overlay_script(work / "captions.ass", expect_title, visible_captions))
        graph.append(f"[{input_label}]ass=captions.ass:fontsdir=caption-fonts[out]")
        return "out"

    bridges = (clip.get("visual_bridges", []) if clip.get("visual_bounds") ==
               [clip["start"], clip["end"]] else [])
    if frame_at is not None and split is None and not bridges:
        point = min(total-1, max(0, frames(frame_at)))
        source_point = max(point, lead_hold)
        camera = next(box for lo, hi, box in camera_layout(clip, total) if lo <= source_point < hi)
        graph.clear()
        one_clip = dict(clip, camera_mode="manual" if camera else "off", camera_box=camera)
        _layout(graph, one_clip, 1, width, height, probe(source), video, seam_height, sample_frame=source_point)
        graph.append(f"[base]setpts=PTS+{point}/{FPS}/TB[clock]")
        rendered = add_overlay("clock")
        ffmpeg(*inputs, "-filter_complex_threads", "2", "-filter_complex", ";".join(graph),
               "-map", f"[{rendered}]", "-frames:v", "1", "-update", "1", str(target), cwd=work)
        return seconds

    sound = "aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo"
    span = total * SAMPLES_PER_FRAME
    if not audio_copy:
        source_audio = "[0:a]asetpts=PTS-STARTPTS," if source_has_audio else "anullsrc=r=48000:cl=stereo,"
        stem = None
        if voice and source_has_audio and (dialogue or {}).get("mix_policy") == "protected_dialogue_v2":
            from .source_acoustics import background_stem
            try:
                stem = background_stem(source, work, clip["start"], clip["end"])
            except (EditError, OSError, RuntimeError, ValueError, ImportError) as error:
                dialogue["separation_error"] = type(error).__name__
            if stem:
                inputs.extend(["-i", str(stem[0])])
                source_audio = f"[{3 if ad else 2}:a]asetpts=PTS-STARTPTS,"
                dialogue["background_stem"] = stem[1]
            else:
                dialogue.pop("background_stem", None)
        graph.append(f"{source_audio}{sound},apad,atrim=end_sample={span}[original]")
        if voice:
            turns = clip.get("turns") or []
            turn_intervals = (dialogue["source_speech"] if dialogue is not None else
                              [(t["start"], t["end"]) for t in turns if t.get("russian")])
            if stem:
                duck_expr = build_ducking_volume_expr(dialogue_bed(turn_intervals, seconds),
                                                      base_vol=.65, duck_vol=.12, fade=.15)
            elif (dialogue or {}).get("mix_policy") in {"protected_dialogue_v1","protected_dialogue_v2"}:
                duck_expr = build_ducking_volume_expr(dialogue_bed(turn_intervals, seconds),
                                                      base_vol=.78, duck_vol=.04, fade=.15)
            else:
                duck_expr = build_ducking_volume_expr(turn_intervals, base_vol=.78, duck_vol=.16, fade=.10)
            tails = (dialogue or {}).get("verified_source_tails", [])
            if tails:
                tail_expr = build_ducking_volume_expr([(r["start"], r["end"]) for r in tails],
                                                       base_vol=1., duck_vol=.22, fade=.08)
                duck_expr = f"({duck_expr})*({tail_expr})"
            graph.extend([
                f"[1:a]{sound},asplit=2[key][dub]",
                f"[original]volume=eval=frame:volume='{duck_expr}'[quiet]",
                "[quiet][key]sidechaincompress=threshold=0.015:ratio=16:attack=15:release=320[duck]",
                "[duck][dub]amix=inputs=2:duration=longest:normalize=0,alimiter=limit=0.93:level=0:latency=1[mix]",
            ])
        else:
            graph.append("[original]anull[mix]")
    v, a = "base", "mix"
    if bridges:
        v = bridge_graph(graph, v, bridges)
    if lead_hold:
        graph.append(f"[{v}]trim=start_frame={lead_hold},setpts=PTS-STARTPTS,"
                     f"tpad=start={lead_hold}:start_mode=clone[lead]")
        v = "lead"
    if split is not None:
        at = split * SAMPLES_PER_FRAME
        ad_audio = (f"[{ad_index}:a]asetpts=PTS-STARTPTS,loudnorm=I=-16:TP=-1.5:LRA=9,"
                    if ad_info.audio else "anullsrc=r=48000:cl=stereo,")
        max_w, max_h = int(width * 0.78) // 2 * 2, int(height * 0.62) // 2 * 2
        graph.extend([
            f"[{v}]split=3[before][freeze][after]",
            f"[before]trim=end_frame={split},setpts=PTS-STARTPTS[v0]",
            f"[freeze]trim=start_frame={split-1}:end_frame={split},setpts=PTS-STARTPTS,"
            f"tpad=stop_mode=clone:stop={ad_frames-1}[hold]",
            f"[{ad_index}:v]setpts=PTS-STARTPTS,fps=30:start_time=0,"
            f"scale={max_w}:{max_h}:force_original_aspect_ratio=decrease:force_divisible_by=2,setsar=1,"
            f"tpad=stop_mode=clone:stop=1,trim=end_frame={ad_frames}[advert]",
            "[hold][advert]overlay=(W-w)/2:(H-h)/2[v1]",
            f"[after]trim=start_frame={split}:end_frame={total},setpts=PTS-STARTPTS[v2]",
            "[mix]asplit=2[pre][post]",
            f"[pre]atrim=end_sample={at},asetpts=PTS-STARTPTS[a0]",
            f"[post]atrim=start_sample={at}:end_sample={span},asetpts=PTS-STARTPTS[a2]",
            f"{ad_audio}{sound},apad,atrim=end_sample={ad_frames*SAMPLES_PER_FRAME}[a1]",
            "[v0][v1][v2]concat=n=3:v=1:a=0[edit]",
            "[a0][a1][a2]concat=n=3:v=0:a=1[aedit]",
        ])
        v, a = "edit", "aedit"
    v = add_overlay(v)
    # Rebase concatenated audio on its sample clock after ad resampling.
    audio_clock = ",asetpts=N/SR/TB" if split is not None else ""
    if not audio_copy:
        graph.append(f"[{a}]apad,atrim=end_sample={(total+ad_frames)*SAMPLES_PER_FRAME}{audio_clock}[outaudio]")
    duration = seconds + ad_frames / FPS
    if frame_at is not None:
        point = min(total+ad_frames-1, max(0, frames(frame_at)))
        graph.extend([f"[{v}]trim=start_frame={point},setpts=PTS-STARTPTS[still]", "[outaudio]anullsink"])
        ffmpeg(*inputs, "-filter_complex_threads", "2", "-filter_complex", ";".join(graph),
               "-map", "[still]", "-frames:v", "1", "-update", "1", str(target), cwd=work)
        return duration
    tmp = target.with_name(target.stem + ".partial.mp4")
    target.parent.mkdir(parents=True, exist_ok=True)
    limit = []
    if sample_seconds is not None:
        # Trim after composition, overlays and audio mix so the sample uses
        # the exact output clock, including any inserted advertising.
        begin = min(total+ad_frames-1, max(0, frames(sample_start)))
        count = min(total+ad_frames-begin, max(1, frames(sample_seconds)))
        graph.extend([
            f"[{v}]trim=start_frame={begin}:end_frame={begin+count},setpts=PTS-STARTPTS[samplevideo]",
            f"[outaudio]atrim=start_sample={begin*SAMPLES_PER_FRAME}:"
            f"end_sample={(begin+count)*SAMPLES_PER_FRAME},asetpts=PTS-STARTPTS[sampleaudio]",
        ])
        v, a = "samplevideo", "sampleaudio"
        duration = count / FPS
        limit = ["-t", str(duration)]
    else:
        a = "outaudio"
    audio_options = (["-map", "1:a:0", "-c:a", "copy"] if audio_copy else
                    ["-map", f"[{a}]", "-c:a", "aac", "-b:a", "160k", "-ar", str(RATE), "-ac", "2"])
    try:
        # The graph already limits both streams. An output frame quota can end
        # encoding while the audio encoder still has speech to consume.
        ffmpeg(*inputs, "-filter_complex_threads", "2", "-filter_complex", ";".join(graph),
               "-map", f"[{v}]", *audio_options, "-map_chapters", "-1", "-r", str(FPS),
               "-c:v", "libx264", "-threads", "3",
               "-preset", "veryfast" if preview else "fast", "-crf", "24" if preview else "17", "-pix_fmt", "yuv420p",
               "-movflags", "+faststart", *limit, str(tmp), timeout=max(420, duration * 4), cwd=work)
        verify_export(tmp, size, duration)
        tmp.replace(target)
    finally:
        tmp.unlink(missing_ok=True)
    return duration


def verify_export(path: Path, size: tuple[int, int], duration: float) -> None:
    rendered = probe(path)
    if ((rendered.width, rendered.height) != size or rendered.video_codec != "h264"
            or rendered.audio_codec != "aac" or abs(rendered.duration - duration) > 0.075
            or rendered.audio_duration is None or abs(rendered.audio_duration - duration) > 0.075):
        raise EditError("Часть видео или звука не прошла проверку длительности и формата.")
    ffmpeg("-xerror", "-i", str(path), "-map", "0:v:0", "-map", "0:a:0", "-f", "null", "-",
           timeout=max(180, duration * 2))


def black_frame_runs(path: Path, duration: float, *, source_start=None):
    inputs = ["-i", str(path)]
    if source_start is not None:
        inputs = ["-ss", str(source_start), *inputs, "-t", str(duration)]
    report = ffmpeg("-xerror", *inputs, "-map", "0:v:0", "-an", "-vf",
                    "blackdetect=d=0:pic_th=0.97:pix_th=0.07,metadata=mode=print:file=-",
                    "-f", "null", "-", timeout=max(180, duration * 2))
    runs = []
    start = None
    for edge, stamp in re.findall(r"lavfi\.black_(start|end)=([0-9.]+)", report):
        at = float(stamp)
        if edge == "start":
            start = at
        elif start is not None:
            runs.append((start, at))
            start = None
    if start is not None:
        runs.append((start, duration))
    if source_start is not None:
        # Preserve ambiguous runs for the existing blackout policy. Never bridge a
        # visible object merely because it occupies <3% of a source frame.
        return [run for run in runs if run[1]-run[0] < .5
                or not _dark_subject(path, source_start, *run)]
    return runs


def _dark_subject(source, offset, start, end, output=None, *, zoom=1.):
    """Only credit a bright structured subject in a matching central fit panel."""
    import io
    import numpy as np
    from PIL import Image

    def frame(path, at):
        width = round(160 * zoom) * 2 if path == source and output else 320
        scale = f"scale={width}:-2,crop=320:ih" if width > 320 else "scale=320:-2"
        raw = subprocess.check_output([executable("ffmpeg"), "-nostdin", "-v", "error",
                                       "-ss", str(at), "-i", str(path), "-frames:v", "1",
                                       "-vf", scale, "-f", "image2pipe", "-c:v", "png", "-"],
                                      timeout=20)
        return np.asarray(Image.open(io.BytesIO(raw)).convert("L"), dtype=float)

    count = max(3, math.ceil((end-start)*6))
    scores = []
    unlit = longest = 0
    for i in range(count):
        at = start + (end-start)*(i+.5)/count
        try:
            ref = frame(source, offset+at)
            # A fade may be part of a dark scene. Check every visible frame
            # against its own source contrast and bound the unlit run separately.
            # In zoomed gameplay compare the action area, excluding HUD and captions.
            # Require stronger structural agreement when relying on dim midtones.
            inset = output is not None and zoom > 1
            height = len(ref)
            if inset:
                ref = ref[height//10:height*8//10]
            threshold = min(12. if inset else 90., .7*ref.max())
            mask = ref > threshold
            ys, xs = np.nonzero(mask)
            if ((ref.std() < 3 or threshold < 12 if inset else threshold < 24) or len(xs) < ref.size*.002 or np.ptp(xs) < 8 or np.ptp(ys) < 8
                    or not mask[len(ref)//5:4*len(ref)//5, 32:-32].any()
                    or (mask[1:] & mask[:-1] & np.roll(mask[1:], 1, axis=1)).sum() < len(xs)*.4):
                unlit += 1
                longest = max(longest, unlit)
                if (unlit+1)*(end-start)/count >= .5:
                    return None
                continue
            unlit = 0
            if output is None:
                continue
            actual = frame(output, at)
            top = (len(actual)-height)//2 + (height//10 if inset else 0)
            if top < 0:
                return None
            panel = actual[top:top+len(ref)]
            score = np.corrcoef(ref.ravel(), panel.ravel())[0, 1] if panel.std() else 0.
            if (not score >= (.95 if inset else .90)
                    or (panel[mask] > .72*threshold).mean() < (.95 if inset else .85)):
                return None
            scores.append(round(float(score), 4))
        except (OSError, subprocess.SubprocessError):
            return None
    return dict(start=start, end=end, frames_checked=count, longest_unlit_samples=longest,
                minimum_correlation=min(scores, default=None))


def verify_visual_export(path: Path, duration: float, *, source=None, source_start=0., zoom=1.) -> dict:
    matched = []
    for start, end in black_frame_runs(path, duration):
        if end - start >= .5:
            proof = source and _dark_subject(source, source_start, start, end, path, zoom=zoom)
            if not proof:
                raise EditError(f"В MP4 обнаружены чёрные кадры на {start:.2f}–{end:.2f} с.")
            matched.append(proof)
    return {"version": 2, "minimum_black_run_seconds": .5, "matched_dark_scenes": matched}


def measure_dub_sync(mp4: Path, voice: Path, timeline: list[dict], *, verify_endings=False) -> list[dict]:
    """Locate the approved voice waveform in the *decoded mix*, including post-ad offsets."""
    import numpy as np
    hz = 8000

    def decode(path):
        result = subprocess.run([executable("ffmpeg"), "-nostdin", "-v", "error", "-xerror", "-i", str(path),
                                 "-map", "0:a:0", "-ac", "1", "-ar", str(hz), "-f", "f32le", "-"],
                                check=True, capture_output=True, timeout=120)
        return np.frombuffer(result.stdout, dtype="<f4")

    reference, output = decode(voice), decode(mp4)
    measurements = []
    for turn in timeline:
        delay = turn["output_slot_start"] - turn["start"]
        errors, correlations, gains = [], [], []
        ending_evidence = {}
        # Check every recognized word, including the first and last. Choose the
        # loudest 80 ms within each word to avoid measuring a silent boundary.
        words = turn["heard_words"]
        probes = [(word, False) for word in words]
        if verify_endings and words:
            probes.append((words[-1], True))
        for word, ending in probes:
            at = round((turn["start"] + word["start"]) * hz)
            stop = round((turn["start"] + word["end"]) * hz)
            sound = reference[at:stop]
            width = min(len(sound), round((.045 if ending else .08)*hz))
            if width < 8:
                raise EditError("Слишком короткая метка слова для проверки конечного MP4.")
            energy = np.convolve(sound**2, np.ones(width, dtype=np.float32), mode="valid")
            peak = int(np.argmax(energy))
            if ending and energy[peak] >= 1e-8:
                # Use the last sustained audible portion of the aligned word,
                # including low-energy endings relative to its loudest region.
                peak = int(np.flatnonzero(energy >= max(1e-8, energy[peak] * .10))[-1])
            snippet = sound[peak:peak+width]
            expected = at + peak + round(delay * hz)
            lo, hi = max(0, expected - hz//7), min(len(output), expected + hz//7 + width)
            window = output[lo:hi]
            if len(window) < width or energy[peak] < 1e-8:
                raise EditError("Слово не слышно в контрольной дорожке дубляжа.")
            power = np.convolve(window**2, np.ones(width, dtype=np.float32), mode="valid")
            scores = np.correlate(window, snippet, mode="valid") / np.sqrt(np.maximum(power * energy[peak], 1e-16))
            score = float(np.max(scores))
            nearby = np.flatnonzero(scores >= score - .002)
            index = min(nearby, key=lambda i: abs(lo + i - expected))
            error = (lo + int(index) - expected) / hz
            amplitude = np.dot(window[index:index+width], snippet) / energy[peak]
            gain_db = float(20 * np.log10(max(float(amplitude), 1e-12)))
            if score < .55 or abs(error) > .075 or gain_db < -20:
                raise EditError(f"Проверьте звук MP4 на {expected/hz:.2f} с: совпадение {score:.2f}, сдвиг {error:.3f} с, уровень {gain_db:.1f} дБ.")
            if ending:
                ending_evidence = {"ending": {"error_s": error, "correlation": round(score, 4),
                                              "gain_db": round(gain_db, 2)}}
            else:
                errors.append(error)
                correlations.append(round(score, 4))
                gains.append(round(gain_db, 2))
        measurements.append({"english": turn["english"], "russian": turn["russian"],
                             "output_start": turn["output_slot_start"], "word_errors_s": errors,
                             "correlations": correlations, "gain_db": gains,
                             **ending_evidence})
    return measurements


VISUAL_FPS = 12


def visual_bursts(source: Path, start: float, end: float) -> list[float]:
    """Localize isolated motion/cuts by their strongest 8×8 region, even in a quiet scene."""
    import numpy as np
    result = subprocess.run([executable("ffmpeg"), "-nostdin", "-v", "error", "-ss", str(start),
                             "-i", str(source), "-t", str(end-start), "-an", "-vf",
                             f"fps={VISUAL_FPS}:start_time=0,scale=64:32,format=gray",
                             "-threads", "1", "-f", "rawvideo", "-"], capture_output=True,
                            check=True, timeout=max(90, end-start))
    frames = np.frombuffer(result.stdout, np.uint8).reshape(-1, 32, 64).astype(np.int16)
    if len(frames) < 3:
        return []
    changes = abs(np.diff(frames, axis=0)).reshape(-1, 4, 8, 8, 8).mean(axis=(2, 4)).max(axis=(1, 2))
    background = np.median(np.lib.stride_tricks.sliding_window_view(
        np.pad(changes, (6, 6), mode="edge"), 13), axis=1)
    hits = np.flatnonzero(changes > np.maximum(24, background * 2.5))
    return [round(start + (int(index)+1)/VISUAL_FPS, 3) for index in hits]
