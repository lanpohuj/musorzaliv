"""Run the Twitch workflow in a browser on the local machine."""

from __future__ import annotations

import argparse
import asyncio
from collections import OrderedDict
from contextlib import asynccontextmanager
from dataclasses import asdict
from hashlib import sha256
import logging
import math
import mimetypes
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import BoundedSemaphore
import secrets
import shutil
import subprocess
import sys
import webbrowser

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, FiniteFloat, UUID4
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.background import BackgroundTask
from typing import Literal

from .overlay import DEFAULT_MODE, OverlayMode, clean_title, layers
from . import asr_review, translation_coverage as coverage, analysis_plan, full_story, full_story_run, manual_annotations, narrative
from . import editorial_preferences as pref
from . import narration
from .speech_integrity import source_hash
from .story_analysis import MAX_STORY_SECONDS, library_from_trace
from . import twitch_editor as editor
from . import twitch_media as media
from .twitch_workflow import BUSY, CLIP_ID, Jobs, ROOT
from .studio_appearance import (
    Appearance, FONT_FILES, FONT_ROOT, PRESETS, SAFE_AREAS, appearance_data, effective, measuring_font, render_mode,
)

STATIC = ROOT / "web_twitch"
FILENAME = {
    "reference": ("reference.mp4", "video/mp4"),
    "preview": ("preview.mp4", "video/mp4"),
}


class TitleSettings(BaseModel):
    font_family: Literal["Dela Gothic One", "DejaVu Sans", "Arial", "Helvetica"] = "Dela Gothic One"
    font_size: int = Field(default=62, ge=26, le=76)
    top_margin: int = Field(default=210, ge=140, le=450)
    outline_width: FiniteFloat = Field(default=7, ge=0, le=12)
    font_color: str = Field(default="&H00FFFFFF", pattern=r"^&H[0-9A-Fa-f]{8}$")
    outline_color: str = Field(default="&H00000000", pattern=r"^&H[0-9A-Fa-f]{8}$")
    duration: FiniteFloat = Field(default=4, ge=.1, le=15)
    animation: bool = True


class NewJob(BaseModel):
    request_id: UUID4 | None = None
    youtube_quality: Literal["720", "1080", "best"] = media.YOUTUBE_QUALITY_DEFAULT
    review_before_preparation: bool = False
    automatic_mode: Literal["stories", "highlights", "manual"] | None = None
    start_when_ready: bool = False
    budget_usd: FiniteFloat | None = Field(default=None, ge=0)
    preset: str | None = Field(default=None, max_length=70)
    overlay_mode: OverlayMode = DEFAULT_MODE
    dubbing: bool = False
    url: str = Field(default="", max_length=600)
    label: str = Field(default="Локальное видео", max_length=180)


class Voices(BaseModel):
    streamer: str
    guest: str

    def checked(self) -> dict:
        voices = self.model_dump()
        if any(not editor.VOICE_ID.fullmatch(value) for value in voices.values()):
            raise media.EditError("Выберите два голоса Fish Audio или укажите их ID.")
        return voices


class TurnEdit(BaseModel):
    start: FiniteFloat
    end: FiniteFloat
    role: Literal["streamer", "guest", "unknown"]
    russian: str = Field(min_length=1, max_length=400)


class TranslationEdit(BaseModel):
    id: str = Field(pattern=r"^[0-9a-f]{20}$")
    text: str = Field(max_length=400)
    start: FiniteFloat
    end: FiniteFloat
    speaker: coverage.Speaker
    confirmed: bool = False


class ClipEdit(BaseModel):
    overlay_title: str | None = Field(default=None, max_length=90)
    regenerate_title: bool = False
    id: str
    selected: bool
    start: FiniteFloat
    end: FiniteFloat
    camera_mode: Literal["auto", "manual", "off"] = "auto"
    camera_box: list[FiniteFloat] | None = Field(default=None, max_length=4)
    ad_enabled: bool = True
    ad_at: FiniteFloat | None = None
    speech_reviewed: bool = False
    turns: list[TurnEdit] | None = None
    translation: list[TranslationEdit] | None = None


class Action(BaseModel):
    analysis_quality: analysis_plan.Quality | None = None
    analysis_mode: full_story.Mode | None = None
    narrative_genre: narrative.Genre = "auto"
    story_visual: bool = False
    editorial_genre: pref.Genre | None = None
    overlay_mode: OverlayMode | None = None
    title_settings: TitleSettings | None = None
    dubbing: bool | None = None
    budget_usd: FiniteFloat | None = Field(default=None, ge=0)
    action: Literal["automatic", "prepare", "assemble", "scenes", "load", "analyze", "script", "preview", "export", "retry", "back", "more", "pause", "manual-asr", "restyle", "rebuild", "story-local", "asr-retry"]
    voices: Voices | None = None
    confirm_manual_cost: bool = False
    river_confirmation: str | None = Field(default=None, pattern=r"^[a-f0-9]{32}$")
    clips: list[ClipEdit] | None = None
    speech_clip: str | None = Field(default=None, pattern=r"^[0-9a-f]{20}$")
    speech_index: int = Field(default=0, ge=0)
    speech_offset: int = Field(default=0, ge=0)
    translation_clip: str | None = Field(default=None, pattern=r"^[0-9a-f]{20}$")
    preview_clip: str | None = Field(default=None, pattern=r"^[0-9a-f]{20}$")
    restyle_clip: str | None = Field(default=None, pattern=r"^[0-9a-f]{20}$")
    prepare_clip_ids: list[str] | None = Field(default=None, max_length=512)
    recover_chapters: bool = False
    retry_failed: bool = False
    defer_export: bool = False
    local_recovery_only: bool = False
    allow_mixed_preview: bool = False
    restyle_clip_ids: list[str] | None = Field(None, min_length=1, max_length=512)


class CaptionWord(BaseModel):
    text: str = Field(min_length=1, max_length=160)
    start: FiniteFloat = Field(ge=0)
    end: FiniteFloat = Field(gt=0)


class CaptionEdit(CaptionWord):
    index: int = Field(ge=0)
    base: CaptionWord


class AppearanceEdit(BaseModel):
    appearance: Appearance | None = None
    clip_id: str | None = Field(None, pattern=r"^[0-9a-f]{20}$")
    title: str | None = Field(None, max_length=90)
    all_clips: bool = False
    scope: Literal["selected"] | None = None
    clip_ids: list[str] | None = Field(None, max_length=512)
    appearance_fields: list[str] | None = Field(None, min_length=1, max_length=50)
    caption_edits: list[CaptionEdit] | None = Field(None, max_length=1000)
    overwrite: bool = False
    restore: bool = False
    restore_version: int | None = Field(None, ge=1)
    preset: str | None = Field(None, max_length=70)


class SelectionEdit(BaseModel):
    clip_id: str = Field(pattern=r"^[a-f0-9]{20}$")
    selected: bool


class SelectionBatch(BaseModel):
    action: Literal["suitable", "clear"]


class AppearanceFrame(BaseModel):
    appearance: Appearance
    title: str | None = Field(None, max_length=90)
    position: FiniteFloat = Field(0, ge=0, le=100)
    sample_length: FiniteFloat = Field(6, ge=1, le=10)
    full: bool = False
    caption_edits: list[CaptionEdit] | None = Field(None, max_length=1000)


class SavedAppearance(BaseModel):
    name: str = Field(min_length=1, max_length=70)
    appearance: Appearance


class Curation(BaseModel):
    action: Literal["save", "restore", "add", "merge", "split"]
    clips: list[ClipEdit]
    ids: list[str] = Field(default_factory=list, max_length=2)
    start: FiniteFloat | None = None
    end: FiniteFloat | None = None
    title: str = Field(default="", max_length=110)


class StoryCuration(BaseModel):
    action: Literal["approve", "reject", "bounds", "split", "merge", "merge_previous", "extend", "recover", "queue"]
    revision: int = Field(ge=0)
    story_id: str | None = Field(None, pattern=r"^[a-f0-9]{20}$")
    start: FiniteFloat | None = None
    end: FiniteFloat | None = None
    at: FiniteFloat | None = None
    confirm_unverified: bool = False


class FeedbackEdit(BaseModel):
    vote: pref.Vote | None = None
    reasons: list[pref.Reason] | None = Field(default=None, max_length=9)
    saved: bool | None = None
    corrected_title: str | None = Field(default=None, max_length=120)


class GenreEdit(BaseModel):
    genre: pref.Genre


def record_feedback_changes(profile, job, state, clips):
    source, changes_to_save = None, []
    before = {row["id"]: row for row in state["clips"]}
    for clip in clips:
        old = before.get(clip["id"])
        if old is None:
            if clip.get("manual_origin"):
                source = source or source_hash(job.source)
                changes_to_save.append((pref.capture(source, state, clip),
                                        dict(edited_bounds=(clip["start"], clip["end"]))))
            continue
        changes = {}
        if (clip["start"], clip["end"]) != (old["start"], old["end"]):
            changes["edited_bounds"] = (clip["start"], clip["end"])
        title = clip.get("overlay_title") or {}
        if title.get("origin") == "manual" and title != old.get("overlay_title"):
            changes["corrected_title"] = title["text"]
        if changes:
            source = source or source_hash(job.source)
            changes_to_save.append((pref.capture(source, state, old), changes))
    profile.merge_all(changes_to_save)


def curated_clip(state, start, end, title, proposal=None):
    maximum = state["source_info"]["duration"]
    limit = maximum if state.get("analysis_mode") == "stories" else MAX_STORY_SECONDS
    if start is None or end is None or not 0 <= start < end <= maximum + .001 or not 1 <= end-start <= limit:
        raise media.EditError(f"Выберите фрагмент исходника длительностью от 1 до {limit:g} с.")
    start, end = round(start, 3), round(min(end, maximum), 3)
    clip = dict(proposal or {})
    clip.update(id=secrets.token_hex(10), start=start, end=end, title=title.strip()[:110] or "Ручной фрагмент",
                curated=True, manual_origin=proposal is None,
                peak=clip.get("peak", (start+end)/2), kind=clip.get("kind", "story"),
                score=clip.get("score"), reason=clip.get("reason", "Границы выбраны редактором."),
                evidence=clip.get("evidence", ""), selected=True, camera_mode="auto", camera_box=None,
                cameras=[], reference_start=0, reference_end=maximum, turns=[], scripted=False, ad_at=None)
    return clip


def edited_clips(state: dict, edits: list[ClipEdit], action: str, *, preview_clip=None) -> list[dict]:
    originals = state["clips"]
    by_id = {edit.id: edit for edit in edits}
    if len(edits) != len(originals) or set(by_id) != {clip["id"] for clip in originals}:
        raise media.EditError("Список клипов изменился. Обновите задачу.")
    result = []
    for original in originals:
        edit = by_id[original["id"]]
        preserve_bounds = original.get("annotation_event_id") or original.get("story_id")
        lo, hi = (edit.start, edit.end) if preserve_bounds else (round(edit.start, 3), round(edit.end, 3))
        source_end = state.get("source_info", {}).get("duration")
        minimum = 0 if source_end is not None else original["reference_start"]
        maximum = source_end if source_end is not None else original["reference_end"]
        limit = maximum if state.get("analysis_mode") == "stories" else MAX_STORY_SECONDS
        if not (minimum <= lo < hi <= maximum + .001 and 1 <= hi-lo <= limit):
            raise media.EditError(f"Границы клипа «{original['title']}» должны быть внутри исходника. "
                                  f"Допустимая длительность: 1–{limit:g} с.")
        hi = min(hi, maximum)
        changed = (lo, hi) != (original["start"], original["end"])
        box = media.camera_box(edit.camera_box or []) if edit.camera_mode == "manual" else None
        clip = {**original, "selected": edit.selected, "start": lo, "end": hi,
                "camera_box": box, "camera_mode": edit.camera_mode, "ad_at": edit.ad_at,
                "ad_enabled": edit.ad_enabled, "speech_reviewed": edit.speech_reviewed and not changed}
        if not changed and edit.ad_at is not None and not 0 < media.frames(edit.ad_at) < media.frames(hi - lo):
            raise media.EditError(f"Рекламная пауза должна быть внутри клипа «{clip['title']}».")
        if changed:
            peak = original.get("peak", lo)
            clip.pop("asr_review", None)
            for key in ("translation_blocks", "translation_status", "translation_missing", "translation_pending", "translation_suspicions"):
                clip.pop(key, None)
            clip.update(turns=[], scripted=False, spoken=[], preview_key=None, ad_at=None,
                        peak=peak if lo <= peak < hi else round((lo+hi)/2, 3),
                        hook_time=lo, cameras=[])
        elif original.get("translation_blocks") and edit.translation is not None:
            coverage.apply_edits(clip, edit.translation)
        elif edit.turns is not None and not original.get("translation_blocks"):
            if len(edit.turns) != len(original["turns"]):
                raise media.EditError("Число реплик изменилось. Обновите предпросмотр.")
            updated = []
            for turn, update in zip(original["turns"], edit.turns):
                start, end = round(update.start, 3), round(update.end, 3)
                if (not 0 <= start < end <= hi - lo + .001 or end - start < 0.17
                        or (action == "preview" and edit.selected and updated and start < updated[-1]["end"])
                        or not update.russian.strip()):
                    raise media.EditError(f"Проверьте текст и границы реплик клипа «{clip['title']}».")
                text = update.russian.strip()
                if "[" in text or "]" in text:
                    raise media.EditError("Используйте обычный текст реплики, без ремарок в квадратных скобках.")
                updated.append({**turn, "start": start, "end": min(end, hi - lo),
                                "role": update.role, "russian": text})
            clip["turns"] = updated
        if changed:
            clip.pop("overlay_title", None)
            for field in ("manual_content", "manual_content_key", "local_asr", "manual_stage", "manual_error"):
                clip.pop(field, None)
        if edit.overlay_title is not None:
            text = clean_title(edit.overlay_title)
            previous = original.get("overlay_title") or {}
            if text and (changed or text != previous.get("text")):
                clip["overlay_title"] = {**previous, "text": text, "bounds": [lo, hi], "origin": "manual",
                                         "reason": "Выбрано редактором"}
            elif not text:
                clip.pop("overlay_title", None)
        if edit.regenerate_title:
            clip["regenerate_title"] = True
        elif edit.overlay_title is not None:
            clip.pop("regenerate_title", None)
        if changed or edit.selected != original.get("selected") or clip.get("overlay_title") != original.get("overlay_title"):
            clip["curated"] = True
        result.append(clip)
    selected = [clip for clip in result if (clip["id"] == preview_clip if preview_clip else clip["selected"])]
    if preview_clip and not selected:
        raise media.EditError("Клип для пересборки не найден.")
    if not selected and action != "save":
        raise media.EditError("Выберите хотя бы один клип.")
    if action == "preview" and state.get("dubbing", True) and not any(c.get("scripted") for c in selected):
        raise media.EditError("Сначала подготовьте перевод для выбранных клипов и новых границ.")
    return result


def stored_library(job, state):
    if "candidate_library" in state:
        return state["candidate_library"]
    name = state.get("highlight_trace")
    if not name or Path(name).name != name:
        return []
    path = job.folder / name
    return library_from_trace(path, state["clips"]) if path.is_file() else []


def fish_price():
    from .automation import FISH_RATES as rates
    model = os.environ.get("TWITCH_FISH_MODEL", editor.FISH_MODEL)
    return {"model": model, "usd_per_million_utf8_bytes": rates.get(model)}


def create_app(jobs: Jobs | None = None) -> FastAPI:
    backend_hash = sha256()
    for module in sorted((ROOT / "pipeline").glob("*.py")):
        backend_hash.update(module.name.encode() + b"\0" + sha256(module.read_bytes()).digest())
    backend_sha256 = backend_hash.hexdigest()
    from .twitch_live import LiveSessions, channel_name
    manager = jobs or Jobs(isolate_analysis=True)
    profile = pref.Preferences(pref.profile_path(manager.root))
    live = LiveSessions(manager)
    token = secrets.token_urlsafe(24)
    frame_slots = asyncio.Semaphore(1)
    sample_slots = asyncio.Semaphore(1)
    frame_cache = OrderedDict()
    thumbnail_slots = BoundedSemaphore(2)
    preset_file = manager.root / "appearance-presets.json"

    def default_preset():
        saved = editor.read_json(preset_file) or {}
        return next((name for name in saved if name.casefold() == "гташка"), "TikTok Yellow Bold")

    @asynccontextmanager
    async def lifespan(_):
        async def resume_pending():
            while True:
                await asyncio.to_thread(manager.resume_due)
                await asyncio.sleep(2.)

        manager.recover()
        retries = asyncio.create_task(resume_pending())
        try:
            yield
        finally:
            from contextlib import suppress

            retries.cancel()
            with suppress(asyncio.CancelledError):
                await retries
            live.close()
            manager.close()

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "[::1]"])
    app.mount("/ui", StaticFiles(directory=STATIC), name="ui")

    @app.exception_handler(media.EditError)
    async def edit_error(_: Request, error: media.EditError):
        details = {"detail": str(error)}
        if isinstance(error, media.SourceError):
            details["source_error"] = error.public()
            logging.getLogger(__name__).warning("source %s stage=%s code=%s", error.diagnostic_id,
                                                error.stage, error.code)
        return JSONResponse(details, status_code=400)

    def authorized(request: Request):
        if not secrets.compare_digest(token, request.headers.get("x-twitch-token", "")):
            raise HTTPException(403, "Обновите страницу, чтобы продолжить.",
                                headers={"X-Studio-Error": "stale-token"})

    write = [Depends(authorized)]

    @app.get("/api/editorial/preferences", dependencies=write)
    def editorial_summary():
        return JSONResponse(profile.summary(), headers={"Cache-Control": "no-store"})

    @app.put("/api/editorial/preferences", dependencies=write)
    def configure_editorial(settings: pref.Settings):
        profile.configure(settings)
        return profile.summary()

    @app.get("/api/editorial/narration", dependencies=write)
    def narration_preferences():
        return profile.narration_style()

    @app.put("/api/editorial/narration", dependencies=write)
    def configure_narration(style: narration.Style):
        profile.configure_narration(style)
        return style

    @app.get("/api/editorial/export", dependencies=write)
    def export_editorial():
        return JSONResponse(profile.export_data().model_dump(mode="json"),
                            headers={"Cache-Control": "no-store", "Content-Disposition": "attachment; filename=editorial-feedback.json"})

    @app.post("/api/editorial/import", dependencies=write)
    async def import_editorial(request: Request):
        from pydantic import ValidationError
        body = bytearray()
        async for chunk in request.stream():
            if len(body)+len(chunk) > 16*1024*1024:
                raise HTTPException(413, "Файл обратной связи превышает 16 МБ.")
            body.extend(chunk)
        try:
            archive = pref.Archive.model_validate_json(body)
        except ValidationError as exc:
            raise media.EditError("Файл обратной связи имеет неверный формат.") from exc
        return {"imported": await run_in_threadpool(profile.import_data, archive)}

    @app.put("/api/jobs/{job_id}/editorial-genre", dependencies=write)
    def set_editorial_genre(job_id: str, options: GenreEdit):
        with manager.lock:
            job = manager.get(job_id)
            state = job.read()
            if state["status"] in BUSY.values() or state["status"] == "watching":
                raise media.EditError("Жанр можно изменить после остановки текущего этапа.")
            if state.get("source_info"):
                profile.set_genre(source_hash(job.source), options.genre)
            return {"genre": job.update(editorial_genre=options.genre)["editorial_genre"]}

    def feedback_item(job, state, key):
        item = next((row for row in stored_library(job, state) if pref.episode_key(row) == key), None)
        if item is None:
            item = next((row for row in state["clips"] if pref.episode_key(row) == key), None)
        if item is None:
            raise HTTPException(404, "Эпизод недоступен.")
        return item

    @app.put("/api/jobs/{job_id}/feedback/{episode_id}", dependencies=write)
    def write_feedback(job_id: str, episode_id: str, options: FeedbackEdit):
        from pydantic import ValidationError
        with manager.lock:
            job = manager.get(job_id)
            state = job.read()
            item = feedback_item(job, state, episode_id)
            changes = options.model_dump(exclude_unset=True)
            if "vote" in changes:
                changes["reasons"] = changes.get("reasons") or []
            if changes.get("saved", True) is None:
                changes.pop("saved", None)
            if changes.get("corrected_title"):
                changes["corrected_title"] = clean_title(changes["corrected_title"])
            try:
                saved = profile.merge(pref.capture(source_hash(job.source), state, item), changes)
            except ValidationError as exc:
                raise media.EditError("Причины оценки и параметры эпизода должны быть корректны.") from exc
            if saved.corrected_title and "corrected_title" in changes and state["status"] not in BUSY.values():
                clips = state["clips"]
                for clip in clips:
                    if pref.episode_key(clip) == episode_id:
                        clip.update(overlay_title=dict(text=saved.corrected_title, origin="manual",
                                                       bounds=[clip["start"], clip["end"]], reason="Выбрано редактором"),
                                    curated=True, preview_key=None)
                        job.update(clips=clips, status="scripted" if state["status"] in {"preview", "done"} else state["status"])
                        break
            return saved

    @app.post("/api/jobs/{job_id}/editorial-title/{episode_id}", dependencies=write)
    def regenerate_editorial_title(job_id: str, episode_id: str):
        from tempfile import TemporaryDirectory
        job = manager.get(job_id)
        with manager.lock:
            data = job.read()
            if data["status"] in BUSY.values():
                raise media.EditError("Дождитесь завершения текущего этапа.")
            item = feedback_item(job, data, episode_id)
            previous = data.get("editorial_titles", {}).get(episode_id)
        if not editor.analysis_config()[2]:
            raise media.EditError("Для нового заголовка настройте провайдера анализа.")
        model = job.create_editor()
        try:
            with TemporaryDirectory(prefix="editorial-title-", dir=job.folder) as directory:
                reply = job._overlay_title({**item, "id": episode_id, "regenerate_title": True,
                                            "overlay_title": previous or {}},
                                           model, [], Path(directory), set())
        finally:
            model.close()
        with manager.lock:
            titles = dict(job.read().get("editorial_titles", {}))
            titles[episode_id] = reply
            job.update(editorial_titles=titles)
        return reply

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-cache"})

    @app.get("/api/health")
    def health():
        with manager.lock:
            busy = bool(live.sessions) or bool(manager.uploading) or any(job["status"] in BUSY.values() for job in manager.all())
        return JSONResponse({
            "workspace": sha256(os.fsencode(ROOT.resolve())).hexdigest(),
            "backend_sha256": backend_sha256,
            "busy": busy,
        }, headers={"Cache-Control": "no-store"})

    @app.get("/api/status")
    def status():
        provider, model, ready = editor.analysis_config()
        from .dub_acoustics import installation_status
        from .twitch_river import configuration_error
        error = configuration_error() if provider == "River" else None
        return JSONResponse({
            "token": token, "analysis": {"provider": provider, "model": model, "ready": ready,
                                         **({"error": error} if error else {})},
            "source_request_version": 1, "default_preset": default_preset(),
            "fish": bool(os.environ.get("FISH_API_KEY")),
            "fish_price": fish_price(),
            "dub_acoustics": installation_status(),
            "jobs": manager.all(),
        }, headers={"Cache-Control": "no-store"})

    @app.post("/api/fish/credit", dependencies=write)
    def fish_credit():
        return JSONResponse({"credit": editor.FishVoices.credit_balance()},
                            headers={"Cache-Control": "no-store"})

    @app.post("/api/jobs", dependencies=write)
    def new_job(options: NewJob):
        youtube = media.youtube_url(options.url)
        url = youtube or options.url.strip()
        channel = channel_name(url)
        preset_name = options.preset if options.preset is not None else default_preset()
        style = {}
        mode = options.overlay_mode
        if options.automatic_mode or options.preset is not None or preset_name != "TikTok Yellow Bold":
            appearance = appearance_presets().get(preset_name)
            if not appearance:
                raise media.EditError("Пресет оформления недоступен.")
            if "overlay_mode" not in options.model_fields_set:
                mode = appearance.get("overlay_mode") or mode
            elif appearance.get("overlay_mode") and mode != appearance["overlay_mode"]:
                appearance = dict(appearance, overlay_mode=mode)
            style = dict(appearance=appearance, appearance_preset=preset_name)
        if channel:
            if not editor.analysis_config()[2]:
                raise media.EditError("Для анализа эфира настройте провайдера.")
            return live.start(channel, overlay_mode=mode, dubbing=options.dubbing, **style)
        with manager.lock:
            source_options = {"youtube_quality": options.youtube_quality} if youtube else {}
            job_id = None
            if options.request_id and url:
                request_id = str(options.request_id)
                job_id = sha256(options.request_id.bytes).hexdigest()[:12]
                signature = editor.stable_id(options.model_dump(mode="json") | {"url": url})
                existing = editor.read_json(manager.root / job_id / "job.json")
                if existing:
                    if (existing.get("source_request_id"), existing.get("source_request_signature")) != (request_id, signature):
                        raise HTTPException(409, "Этот запрос уже связан с другой задачей.")
                    if existing["status"] == "created":
                        return manager.start(manager.get(job_id), "load")
                    return existing
                source_options.update(source_request_id=request_id, source_request_signature=signature)
            source_options.update(style)
            if options.automatic_mode:
                source_options.update(automatic_mode=options.automatic_mode,
                                      start_when_ready=options.start_when_ready,
                                      review_before_preparation=options.review_before_preparation, budget_usd=options.budget_usd,
                                      analysis_mode="stories" if options.automatic_mode == "manual" else options.automatic_mode)
            label = f"YouTube {youtube.rsplit('=', 1)[1]}" if youtube and options.label == "Локальное видео" else options.label
            job = manager.create(url, Path(label).name, overlay_mode=mode,
                                 dubbing=options.dubbing, job_id=job_id, source_options=source_options)
            return manager.start(job, "load") if url else job.read()

    @app.post("/api/jobs/{job_id}/rescan", dependencies=write)
    def rescan(job_id: str, mode: full_story.Mode | None = None, genre: narrative.Genre | None = None,
               automatic: bool = False):
        if not automatic and mode != "stories" and not editor.analysis_config()[2]:
            raise media.EditError("Для анализа настройте провайдера.")
        return manager.rescan(manager.get(job_id), mode=mode, narrative_genre=genre, automatic=automatic)

    @app.post("/api/jobs/{job_id}/stop-live", dependencies=write)
    def stop_live(job_id: str):
        live.stop(job_id)
        return manager.get(job_id).read()

    def export_rows(job, state):
        manifest = editor.read_json(job.output / "manifest.json") or {}
        rows = {}
        for clip_id, current in manifest.get("clips", {}).items():
            for entry in [*manifest.get("versions", {}).get(clip_id, []), current]:
                filename = entry["file"]
                rows[filename] = dict(entry, clip_id=clip_id, current=entry is current)
        for reel in state.get("tip_reels", []):
            if all(rows.get(part, {}).get("current") for part in reel["parts"]):
                rows[reel["file"]] = dict(reel, current=True)
        clips = {clip["id"]: clip for clip in state["clips"]}
        result = []
        for name, row in {**dict.fromkeys(state.get("files") or [], {}), **rows}.items():
            if Path(name).name != name or not (job.output / name).is_file():
                continue
            clip = clips.get(row.get("clip_id")) or {}
            title = row.get("title") or clip.get("overlay_title") or {}
            display = title.get("text") if isinstance(title, dict) else title
            sync = editor.read_json(job.output / Path(name).with_suffix(".sync.json")) or {}
            result.append(dict(row, file=name, title=display or clip.get("title") or Path(name).stem,
                               version=row.get("version", 1), duration=row.get("duration"),
                               created_at=row.get("created_at") or (job.output / name).stat().st_mtime,
                               key=row.get("render_identity") or sync.get("key"),
                               qa_status=row.get("qa_status") or ("passed" if sync.get("mp4_sha256") else "legacy")))
        return result

    @app.get("/api/jobs/{job_id}")
    def read_job(job_id: str):
        job = manager.get(job_id)
        state = job.read()
        state["exports"] = export_rows(job, state)
        verified = {row.get("clip_id") for row in state["exports"] if row.get("current")}
        drafts = editor.read_json(job.output / "preliminary" / "manifest.json") or {}
        state["preliminary_exports"] = [
            dict(item, clip_id=clip["id"], title=clip["title"])
            for clip in state["clips"] if clip["selected"] and clip["id"] not in verified
            and (item := drafts.get(clip["id"], {})).get("status") == "preliminary"
            and (job.output / "preliminary" / item["file"]).is_file()]
        state["files"] = [row["file"] for row in state["exports"]]
        if state.get("source") and job.source.is_file():
            current = {row.get("clip_id"): row.get("key") for row in state["exports"] if row.get("current")}
            settled = set()
            for clip in state["clips"]:
                prepared = bool(job.prepared_media(state, clip))
                clip["restyle_ready"] = prepared and not clip.get("dub_gaps")
                clip["can_prepare"] = not prepared and not clip.get("dub_gaps") and clip["id"] not in current
                clip["preview_current"] = job.matches_preview_identity(state, clip, clip.get("preview_key"))
                clip["appearance_current"] = job.matches_preview_identity(state, clip, current.get(clip["id"]))
                clip["audio_ready"] = clip["restyle_ready"]
                clip["video_ready"] = clip["preview_current"]
                clip["export_ready"] = clip["appearance_current"]
                if (clip["preview_current"] and clip["restyle_ready"] and not clip.get("manual_error")
                        and current.get(clip["id"]) == clip["preview_key"]):
                    settled.add(clip["id"])
            if state.get("auto_issues") and settled:
                state["auto_issues"] = [issue for issue in state["auto_issues"] if issue["id"] not in settled]
                if (state.get("error") or "").startswith("Требуют внимания:"):
                    total = len(state["auto_issues"])
                    state["error"] = f"Требуют внимания: {total}" if total else None
        for clip in state["clips"]:
            coverage.refresh_review_counts(clip)
        if state["status"] == "preview" and any(effective(state, c) for c in state["clips"]):
            state["appearance_stale"] = not job.ready_to_export(state)
        if state["status"] in {"review", "scripted", "preview", "done"}:
            state["candidate_library"] = stored_library(job, state)
        if state["status"] == "source_ready":
            state["estimate"] = editor.estimate(state["source_info"]["duration"], twitch_vod=bool(state["vod"]))
        if state.get("source_info"):
            provider, model, _ = editor.analysis_config()
            duration = state["source_info"]["duration"]
            state["analysis_estimates"] = {
                name: analysis_plan.analysis_estimate(duration, name, provider, model, len(editor.window_ranges(duration)))
                for name in analysis_plan.PROFILES
            }
            state.setdefault("analysis_mode", full_story.default_mode(state))
            from .twitch_river import BOARD_COLUMNS, BOARD_ROWS, RIVER_RATES, river_cost
            from .river_analysis_state import positive_env
            priced_river = provider == "River" and model in RIVER_RATES
            state["story_visual_available"] = priced_river and editor.analysis_config()[2]
            boards = math.ceil(179 / (BOARD_COLUMNS*BOARD_ROWS))
            state["story_budget"] = dict(
                reviews={name: full_story.review_limit(duration, name) for name in analysis_plan.PROFILES},
                usd=state.get("budget_usd") if state.get("budget_usd") is not None else
                positive_env("TWITCH_RIVER_JOB_BUDGET_USD", None),
                estimated_per_review=river_cost(dict(input_tokens=boards*1600+6000, output_tokens=8192), model)
                if priced_river else None)
        state["pause_requested"] = state["status"] in {"analyzing", "automating"} and job.pause_marker.exists()
        state["fish_price"] = fish_price()
        if state.get("source_info") and state.get("source") and job.source.is_file() and (state.get("candidate_library") or state.get("clips") or state.get("story_map")):
            source = state.get("editorial_source") or source_hash(job.source)
            settings = profile.settings()
            genre = pref.genre_for(state)
            model = pref.PreferenceModel(profile.rows(), excluded_source=source, enabled=settings.enabled)
            state["feedback"] = {row.episode_id: row.model_dump() for row in profile.rows(source)}
            personalized = [pref.episode_key(row) for row in model.rank(
                state["clips"], genre, state.get("editorial_ai_order", ()) if settings.ai_examples else ())]
            library = state.get("candidate_library", [])
            candidates = [pref.episode_key(row) for row in model.rank(library, genre)]
            state["personalization"] = dict(active=model.active, enabled=settings.enabled,
                                            order=personalized, genre=genre, candidate_order=candidates,
                                            changed=(personalized != [pref.episode_key(row) for row in state["clips"]]
                                                     or candidates != [pref.episode_key(row) for row in library]),
                                            evidence_sources=len({r.source_id for r, _ in model.rated}))
            if state.get("story_map"):
                recommended = [dict(row, candidate_id=row["story_id"], kind="story",
                                    evidence=row["payoff"], reason=row["recommendation_reason"])
                               for row in state["story_map"]["parts"] if row["category"] == "recommended"]
                recommended.sort(key=lambda row: (-row["score"], row["start"]))
                state["story_personal_order"] = [row["story_id"] for row in model.rank(recommended, genre)]
                state["story_boundary_preference"] = model.context_padding(genre, "story") if settings.enabled else (0, 0)
        return JSONResponse(state, headers={"Cache-Control": "no-store"})

    @app.get("/api/jobs/{job_id}/highlights")
    def highlight_log(job_id: str, batch: str | None = None):
        job = manager.get(job_id)
        state = job.read()
        name = (state.get("batches_stats", {}).get(batch, {}).get("highlight_trace")
                if batch is not None else state.get("highlight_trace"))
        if not name or Path(name).name != name or not (job.folder / name).is_file():
            raise HTTPException(404)
        return FileResponse(job.folder / name, media_type="application/x-ndjson", filename=name)

    @app.put("/api/jobs/{job_id}/asset/{kind}", dependencies=write)
    async def upload(job_id: str, kind: Literal["source", "ad"], request: Request, name: str = Query(max_length=200)):
        job = manager.get(job_id)
        extension = Path(name).suffix.lower()
        if extension not in media.VIDEO_EXTENSIONS:
            raise media.EditError("Загрузите видео MP4, MOV, MKV или WebM.")
        maximum = media.MAX_UPLOAD if kind == "source" else media.MAX_AD_UPLOAD
        raw_size = request.headers.get("content-length", "0")
        try:
            expected = int(raw_size)
        except ValueError:
            raise media.EditError("Размер файла указан некорректно.") from None
        if expected < 0 or expected > maximum:
            raise media.EditError("Файл превышает максимальный размер.")
        if expected and shutil.disk_usage(job.folder).free < expected + 128 * 1024**2:
            raise media.EditError("Для загрузки файла нужно освободить место на диске.")
        with manager.lock:
            state = job.read()
            if job_id in manager.uploading or state["status"] in BUSY.values() or state["status"] == "done":
                raise media.EditError("Задача занята обработкой.")
            if kind == "source" and (state["status"] != "created" or state["vod"]):
                raise media.EditError("Для замены исходника создайте новую задачу.")
            if kind == "ad" and state.get("operation") == "export" and state["status"] == "failed":
                raise media.EditError("Завершите прерванный экспорт перед заменой рекламы.")
            manager.uploading.add(job_id)

        temporary = job.folder / f"{kind}.upload{extension}"
        try:
            size = 0
            with temporary.open("wb") as out:
                async for chunk in request.stream():
                    size += len(chunk)
                    if size > maximum:
                        raise media.EditError("Файл превышает максимальный размер.")
                    out.write(chunk)
            info = await run_in_threadpool(media.probe, temporary)
            with manager.lock:
                if kind == "source":
                    dest = job.folder / f"source{extension}"
                    temporary.replace(dest)
                    current = job.update(source=dest.name, label=Path(name).name)
                else:
                    if not info.audio:
                        raise media.EditError("У рекламного видео должна быть собственная звуковая дорожка.")
                    if info.duration < 1 / media.FPS:
                        raise media.EditError("В рекламном ролике нет целого видеокадра.")
                    dest = job.folder / f"ad-{secrets.token_hex(5)}{extension}"
                    temporary.replace(dest)
                    old = state.get("ad")
                    patch = {"ad": {"file": dest.name, "label": Path(name).name, "info": asdict(info)}}
                    if state["status"] == "preview":
                        patch.update(status="scripted")
                    current = job.update(**patch)
                    if old:
                        (job.folder / old["file"]).unlink(missing_ok=True)
        finally:
            temporary.unlink(missing_ok=True)
            with manager.lock:
                manager.uploading.discard(job_id)
        return manager.start(job, "load") if kind == "source" else current

    @app.post("/api/jobs/{job_id}/manual-annotations", dependencies=write)
    def import_manual_annotations(job_id: str, request: manual_annotations.Import):
        with manager.lock:
            source_job = manager.get(job_id)
            state = source_job.read()
            if (state["status"] not in {"source_ready", "review", "scripted", "preview", "done"}
                    or job_id in manager.uploading or not state.get("source_info") or not source_job.source.is_file()):
                raise media.EditError("Сначала подготовьте исходное видео и дождитесь текущего этапа.")
            digest = source_hash(source_job.source)
            duration = state["source_info"]["duration"]
            annotation = request.annotation
            raw = annotation.model_dump() if annotation else None
            key = editor.stable_id([digest, raw])
            if state.get("manual_import_key") == key:
                return state
            existing = state.get("manual_imports", {}).get(key)
            if existing and (manager.root / existing / "job.json").is_file():
                return manager.get(existing).read()
            if annotation:
                if abs(annotation.duration-duration) > .5 or any(e.end > duration for e in annotation.events):
                    raise media.EditError("Длительность или границы разметки не совпадают с видео.")
                if annotation.source_id != digest:
                    match = None
                    for other in manager.all():
                        if other["id"] == job_id:
                            continue
                        original_job = manager.get(other["id"])
                        info = original_job.read().get("source_info")
                        if not info or abs(info["duration"]-duration) > .5:
                            continue
                        reference = original_job.source
                        try:
                            if source_hash(reference) == annotation.source_id:
                                match = media.compare_video_samples(reference, source_job.source, duration)
                                break
                        except OSError:
                            continue
                    if match is False:
                        raise media.EditError("Кадры выбранного видео отличаются от исходника разметки. Выберите оригинал.")
                    if request.confirmed_source_id != digest:
                        message = ("Хеш отличается. Контрольные кадры совпали. Подтвердите привязку." if match else
                                   "Хеш отличается. Совпадение кадров не подтверждено. Сверьте видео перед привязкой.")
                        return JSONResponse({"detail": message, "source_id": digest,
                                             "annotation_source_id": annotation.source_id, "reference_match": match,
                                             "duration": duration, "annotation_duration": annotation.duration}, status_code=409)
            clips = []
            positive = []
            for index, event in enumerate(annotation.events if annotation else [], 1):
                clip = dict(id=editor.stable_id([digest, event.id]), annotation_event_id=event.id,
                            manual_origin=True, curated=True, kind="story",
                            start=event.start, end=event.end, peak=round((event.start+event.end)/2, 3),
                            reference_start=0, reference_end=duration, selected=True, score=None,
                            title=event.hook[:110] or f"Эпизод {index:02d}", reason=event.hook,
                            evidence=event.payoff, scripted=False, turns=[], cameras=[], camera_mode="off",
                            camera_box=None, ad_at=None, manual_stage={}, annotation=event.model_dump())
                clips.append(clip)
                if event.strength in {"good", "great"} and event.independent_story:
                    entry = pref.capture(digest, {**state, "editorial_algorithm": "manual-annotation-v1"},
                                         {**clip, "candidate_id": event.id})
                    positive.append((entry, dict(vote="like", reasons=["story"], edited_bounds=(event.start, event.end))))
            # Reuse the selected source without changing a previous analysis or export.
            job = source_job
            if state["status"] != "source_ready":
                job = manager.create("", state["label"] + " · Мои метки", overlay_mode="title_only", dubbing=True)
                for path in (source_job.source, source_job.folder / "source.jpg"):
                    if path.is_file():
                        try:
                            (job.folder / path.name).hardlink_to(path)
                        except OSError:
                            shutil.copy2(path, job.folder / path.name)
            if raw:
                editor.write_json(job.folder / "manual-annotations.json", raw)
            profile.merge_all(positive)
            updated = job.update(status="review", source=source_job.source.name, source_info=state["source_info"],
                                 source_url=state.get("youtube_url") or state.get("source_url"),
                                 editorial_source=digest, editorial_genre=state.get("editorial_genre") or "other",
                                 editorial_algorithm="manual-annotation-v1", manual_import_key=key, manual_mode=True,
                                 annotation_file="manual-annotations.json" if raw else None,
                                 overlay_mode=state["overlay_mode"] if state.get("automatic_mode") else "title_only",
                                 appearance=state.get("appearance"), appearance_preset=state.get("appearance_preset"),
                                 dubbing=state["dubbing"] if state.get("automatic_mode") else True, clips=clips, voices=state.get("voices"),
                                 title_settings=state.get("title_settings"), error=None, progress=None)
            if job.id != source_job.id:
                source_job.update(manual_imports={**state.get("manual_imports", {}), key: job.id})
            if clips and state.get("start_when_ready") and not state.get("review_before_preparation") and job.id == source_job.id:
                return manager.start_automatic(job, budget_usd=state.get("budget_usd"))
            return updated

    @app.get("/api/jobs/{job_id}/manual-annotations", dependencies=write)
    def saved_manual_annotations(job_id: str):
        job = manager.get(job_id)
        path = job.folder / "manual-annotations.json"
        if not path.is_file():
            raise HTTPException(404)
        return FileResponse(path, media_type="application/json", filename="human-highlights.json")

    @app.get("/api/jobs/{job_id}/annotation-source")
    def annotation_source(job_id: str):
        job = manager.get(job_id)
        state = job.read()
        if not state.get("source_info") or not state.get("source") or not job.source.is_file():
            raise HTTPException(404)
        return {"source_id": source_hash(job.source), "duration": state["source_info"]["duration"]}

    @app.get("/api/jobs/{job_id}/source")
    def source_video(job_id: str):
        job = manager.get(job_id)
        state = job.read()
        if not state.get("source_info") or not job.source.is_file():
            raise HTTPException(404)
        mime = mimetypes.guess_type(job.source.name)[0] or "application/octet-stream"
        return FileResponse(job.source, media_type=mime, headers={"Cache-Control": "no-cache"})

    @app.get("/api/jobs/{job_id}/source-window")
    def source_window(job_id: str, index: int = Query(ge=0)):
        job = manager.get(job_id)
        state = job.read()
        duration = state.get("source_info", {}).get("duration", 0)
        start = index * 120
        if start >= duration or not job.source.is_file():
            raise HTTPException(404)
        end = min(duration, start+120)
        folder = job.folder / f"source-window-{index}"
        folder.mkdir(exist_ok=True)
        # The marker makes repeated seeks into the same fallback window cheap.
        if not (folder / "reference.mp4").is_file():
            import fcntl
            with (folder / "build.lock").open("a") as handle:
                fcntl.flock(handle, fcntl.LOCK_EX)
                job._reference(folder, job.source, start, end)
        return FileResponse(folder / "reference.mp4", media_type="video/mp4")

    @app.post("/api/jobs/{job_id}/curation", dependencies=write)
    def curate(job_id: str, request: Curation):
        job = manager.get(job_id)
        with manager.lock:
            state = job.read()
            interrupted = (state["status"] in {"failed", "paused"} and
                           ((state.get("operation") == "analyze" and state.get("candidate_library"))
                            or state.get("manual_mode")))
            if (not interrupted and state["status"] not in {"review", "scripted", "preview", "done"}) or job_id in manager.uploading:
                raise media.EditError("Редактирование доступно после завершения или остановки анализа.")
            clips = edited_clips(state, request.clips, "save")
            by_id = {clip["id"]: clip for clip in clips}
            replacing = []
            if request.action == "restore":
                if len(request.ids) != 1:
                    raise media.EditError("Выберите кандидата.")
                proposal = next((row for row in stored_library(job, state)
                                 if row["candidate_id"] == request.ids[0]), None)
                if proposal is None or any(row.get("candidate_id") == request.ids[0] for row in clips):
                    raise media.EditError("Кандидат недоступен или уже находится в клипах.")
                restored = curated_clip(state, proposal["start"], proposal["end"], proposal["title"], proposal)
                chosen = next((r.corrected_title for r in profile.rows(source_hash(job.source))
                               if r.episode_id == request.ids[0]), None)
                if chosen:
                    restored["overlay_title"] = dict(text=chosen, origin="manual",
                                                     bounds=[restored["start"], restored["end"]], reason="Выбрано редактором")
                clips.append(restored)
            elif request.action == "add":
                clips.append(curated_clip(state, request.start, request.end, request.title))
            elif request.action in {"merge", "split"}:
                if any(key not in by_id for key in request.ids) or len(set(request.ids)) != len(request.ids):
                    raise media.EditError("Выберите клипы из текущей подборки.")
                replacing = sorted((by_id[key] for key in request.ids), key=lambda row: row["start"])
                if request.action == "merge":
                    ordered_ids = [row["id"] for row in sorted(clips, key=lambda row: row["start"])]
                    if len(replacing) != 2 or abs(ordered_ids.index(request.ids[0]) - ordered_ids.index(request.ids[1])) != 1:
                        raise media.EditError("Для объединения выберите два соседних клипа.")
                    first, second = replacing
                    merged = curated_clip(state, first["start"], max(first["end"], second["end"]),
                                          request.title or first["title"])
                    clips = [row for row in clips if row["id"] not in request.ids] + [merged]
                else:
                    if len(replacing) != 1 or request.start is None:
                        raise media.EditError("Укажите точку разделения одного клипа.")
                    original = replacing[0]
                    halves = [curated_clip(state, start, end, original["title"] + f" · {part}")
                              for part, (start, end) in enumerate(((original["start"], request.start),
                                                                 (request.start, original["end"])), 1)]
                    clips = [row for row in clips if row["id"] != original["id"]] + halves
            if request.action != "save":
                clips.sort(key=lambda row: row["start"])
            suppressed = set(state.get("curated_replacements", []))
            suppressed.update(row["candidate_id"] for row in replacing if row.get("candidate_id"))
            if request.action == "restore":
                suppressed.discard(request.ids[0])
            status = state["status"] if interrupted or clips == state["clips"] else "review"
            if clips != state["clips"]:
                record_feedback_changes(profile, job, state, clips)
            return job.update(clips=clips, status=status, curated_replacements=sorted(suppressed),
                              error=state.get("error") if interrupted else None)

    @app.post("/api/jobs/{job_id}/story-map", dependencies=write)
    def edit_story_map(job_id: str, request: StoryCuration):
        from .full_story_run import evidence_path

        job = manager.get(job_id)
        with manager.lock:
            state = job.read()
            current = state.get("story_map")
            if (not current or state["status"] not in {"review", "scripted", "preview", "done"}
                    or state.get("manual_mode") or job_id in manager.uploading):
                raise media.EditError("Карта доступна для правки после анализа.")
            if current["revision"] != request.revision:
                raise media.EditError("Другие правки уже сохранены. Обновите карту.")
            evidence = editor.read_json(evidence_path(job.folder, current))
            if evidence is None:
                raise media.EditError("Локальные данные карты недоступны.")
            parts = {row["story_id"]: row for row in current["parts"]}
            clips = list(state["clips"])

            def as_clip(row):
                from .automation import story_clip
                return story_clip(state, row)

            if request.action == "queue":
                row = parts.get(request.story_id)
                if row is None:
                    raise media.EditError("Часть уже изменилась. Обновите карту.")
                if row.get("decision") == "rejected":
                    raise media.EditError("История отклонена. Одобрите её, чтобы вернуть в подборку.")
                if (row.get("narrative", {}).get("status") == "NEEDS_REVIEW" and row.get("decision") != "approved"
                        and not request.confirm_unverified):
                    raise media.EditError("История требует проверки. Одобрите границы или подтвердите добавление черновика.")
                if not any(clip.get("story_id") == request.story_id for clip in clips):
                    clips.append(as_clip(row))
                    return job.update(clips=clips, status="review")
                return state
            operation, sid = request.action, request.story_id
            start, end, at = request.start, request.end, request.at
            if operation == "merge_previous":
                keys = list(parts)
                if sid not in parts or keys.index(sid) == 0:
                    raise media.EditError("Нет предыдущей части для объединения.")
                operation, sid = "merge", keys[keys.index(sid)-1]
            elif operation == "extend":
                row = parts.get(sid)
                extension = (row or {}).get("narrative", {}).get("extend_to")
                if extension is None or extension <= row["end"]:
                    raise media.EditError("Для этой части нет подтверждённого времени продолжения.")
                operation, start, end = "recover", row["start"], extension
                # Consume a nearly empty remainder as part of the same editor-approved move.
                following = next((part for part in parts.values() if part["start"] < end < part["end"]), None)
                if following and following["end"]-end < full_story.MIN_PART:
                    end = following["end"]
            updated = full_story.edit(current, evidence, operation, sid, start=start, end=end, at=at)
            updated = narrative.update_edited(updated, current, evidence)
            new_parts = {row["story_id"]: row for row in updated["parts"]}
            events = []
            for sid, before in parts.items():
                after = new_parts.get(sid)
                if after is None:
                    if operation in {"merge", "recover"}:
                        merged = next((r for r in updated["parts"] if r["start"] <= before["start"]
                                       and before["end"] <= r["end"]), None)
                        if merged:
                            events.append((pref.capture(current["source_id"], state, as_clip(before)),
                                           {"edited_bounds": (merged["start"], merged["end"])}))
                    continue
                changes = {}
                if after["decision"] and before["decision"] != after["decision"]:
                    changes["vote"] = "like" if after["decision"] == "approved" else "dislike"
                    changes["reasons"] = []
                if (before["start"], before["end"]) != (after["start"], after["end"]):
                    changes["edited_bounds"] = (after["start"], after["end"])
                if changes:
                    events.append((pref.capture(current["source_id"], state, as_clip(before)), changes))
            for index, clip in enumerate(clips):
                sid = clip.get("story_id")
                if not sid:
                    continue
                part = new_parts.get(sid)
                if part is None:
                    clips[index] = {**clip, "story_id": None, "selected": False}
                elif (parts[sid]["start"], parts[sid]["end"]) != (part["start"], part["end"]):
                    clips[index] = {**as_clip(part), "id": clip["id"], "selected": clip["selected"]}
                elif request.action == "reject" and request.story_id == sid:
                    clips[index] = {**clip, "selected": False}
                elif request.action == "approve" and request.story_id == sid:
                    clips[index] = {**clip, "selected": True}
            if request.action == "approve" and not any(
                    clip.get("story_id") == request.story_id for clip in clips):
                clips.append(as_clip(new_parts[request.story_id]))
            profile.merge_all(events)
            return job.update(story_map=updated, clips=clips, status="review" if clips != state["clips"] else state["status"])

    def asr_issue(state, clip_id, index):
        clip = next((c for c in state["clips"] if c["id"] == clip_id), None)
        if clip_id and clip is None:
            raise HTTPException(404)
        report = (clip.get("asr_review") or {}) if clip else {}
        intervals = (report.get("intervals", []) if clip else
                     (state.get("story_map") or {}).get("asr_intervals", []))
        if index >= len(intervals):
            raise HTTPException(404)
        return clip, report, intervals[index]

    @app.get("/api/jobs/{job_id}/asr-context")
    def asr_context(job_id: str, index: int = Query(ge=0), clip_id: str | None = None):
        job = manager.get(job_id)
        state = job.read()
        clip, report, issue = asr_issue(state, clip_id, index)
        if clip:
            path = job.folder / clip["id"] / report["cache_name"]
            saved = asr_review.read_cache(path)
            offset = clip["start"]
        else:
            evidence = full_story_run.evidence_path(job.folder, state["story_map"])
            saved = (editor.read_json(evidence) or {}).get("speech", [])
            offset = 0
        lo, hi = issue["source_start"], issue["source_end"]
        rows = [dict(text=r["text"], start=round(offset+r["start"],3), end=round(offset+r["end"],3))
                for r in saved or [] if offset+r["start"] < hi+3 and offset+r["end"] > lo-3][:80]
        return {"rows": rows}

    @app.post("/api/jobs/{job_id}/retry-clip/{clip_id}", dependencies=write)
    def retry_clip(job_id: str, clip_id: str):
        job = manager.get(job_id)
        with manager.lock:
            state = job.read()
            if (state["status"] != "review" or state.get("auto_stage") != "finished"
                    or not any(issue["id"] == clip_id for issue in state.get("auto_issues") or [])):
                raise media.EditError("Повтор этого клипа сейчас недоступен.")
            clip = next((item for item in state["clips"] if item["selected"] and item["id"] == clip_id), None)
            if clip is None:
                raise media.EditError("Клип недоступен.")
            clip.update(preview_key=None, manual_error=None)
            return manager.start(job, "automatic", changes=dict(
                clips=state["clips"], auto_retry_clip=clip_id, prepare_focus_ids=None,
                auto_stage="script" if state.get("dubbing") else "preview"))

    def project_overlay(state, mode, clips):
        for clip in clips:
            style = dict(effective(state,clip) or appearance_data(Appearance()))
            style["overlay_mode"] = mode
            if mode != "title_only":
                style["captions"] = {**style["captions"],"enabled":True}
            clip["appearance"] = style
        return dict(overlay_mode=mode,clips=state["clips"])

    @app.put("/api/jobs/{job_id}/overlay-mode/{mode}", dependencies=write)
    def save_project_overlay(job_id: str, mode: OverlayMode):
        with manager.lock:
            job = manager.get(job_id)
            state = job.read()
            if state["status"] in set(BUSY.values()) | {"watching"}:
                raise media.EditError("Дождитесь завершения текущего этапа.")
            job.update(**project_overlay(state, mode, [c for c in state["clips"] if c["selected"]]))
            return job.read()

    @app.post("/api/jobs/{job_id}/action", dependencies=write)
    def act(job_id: str, options: Action):
        job = manager.get(job_id)
        with manager.lock:
            state = job.read()
            action = options.action
            if state["status"] == "analyzing" and action in {"analyze", "retry", "more"}:
                return dict(state, pause_requested=job.pause_marker.exists())
            if action == "automatic":
                limit = options.budget_usd if "budget_usd" in options.model_fields_set else state.get("budget_usd")
                return manager.start_automatic(job, dubbing=options.dubbing, budget_usd=limit,
                                               river_confirmation=options.river_confirmation)
            if action == "scenes":
                if state["status"] not in {"done", "review"} or state.get("river_uncertain"):
                    raise media.EditError("Перемонтаж доступен после завершения текущей обработки.")
                selected = [c["id"] for c in state["clips"] if c["selected"] and (c.get("block_audio") or c.get("spoken") or c.get("tts_issues"))
                            and (options.prepare_clip_ids is None or c["id"] in options.prepare_clip_ids)]
                if not selected or not state.get("source") or not job.source.is_file():
                    raise media.EditError("Нет сохранённых дублей для перемонтажа.")
                return manager.start(job, "assemble", changes=dict(
                    prepare_focus_ids=selected, studio_finalize=True, auto_stage="scenes",
                    recovery_cache_only=True, reuse_translations_only=True))
            if action == "assemble":

                if not state.get("source") or not job.source.is_file() or not state.get("source_info"):
                    raise media.EditError("Исходное видео недоступно.")
                selected = {c["id"]: c for c in state["clips"] if c["selected"]}
                requested = set(options.prepare_clip_ids) if options.prepare_clip_ids is not None else set(selected)
                if options.recover_chapters:
                    if (options.local_recovery_only or state.get("river_uncertain") or not state.get("candidate_library")
                            or state.get("manual_mode") or not state.get("youtube_url")):
                        raise media.EditError("Повторная проверка глав сейчас недоступна.")
                    requested = set()
                elif not requested or requested - selected.keys():
                    raise media.EditError("Подборка изменилась. Выберите клипы и повторите сборку.")
                clips = [c for cid, c in selected.items() if cid in requested]
                layer_changes = project_overlay(state, options.overlay_mode, clips) if options.overlay_mode else {}
                return manager.start(job, action, river_confirmation=options.river_confirmation, changes=dict(
                    prepare_focus_ids=[c["id"] for c in clips], prepare_budget_limit=None, prepare_defer_export=False,
                    studio_finalize=True, repair_delivery=True, auto_stage="chapters" if options.recover_chapters else "script", auto_retry_clip=None,
                    batch_editorial_titles=not state.get("manual_mode") or state.get("dubbing",True),
                    translation_focus=None, preview_focus=None,
                    allow_mixed_preview=options.allow_mixed_preview,
                    reuse_translations_only=options.local_recovery_only, recovery_cache_only=options.local_recovery_only,
                    river_deferred=None, river_deferred_until=None,
                    voices=(state.get("voices") or manager.reusable_voices(state)) if state.get("dubbing") else state.get("voices"),
                    **layer_changes,
                ))
            if action == "prepare":
                if not state.get("source") or not job.source.is_file() or not state.get("source_info"):
                    raise media.EditError("Исходное видео недоступно.")
                selected = {clip["id"]: clip for clip in state["clips"] if clip["selected"]}
                requested = set(options.prepare_clip_ids) if options.prepare_clip_ids is not None else set(selected)
                if requested - selected.keys():
                    raise media.EditError("Сначала добавьте эти клипы в подборку.")
                published = {row.get("clip_id") for row in export_rows(job, state)}
                ids = [cid for cid, clip in selected.items() if cid in requested and cid not in published
                       and not clip.get("dub_gaps") and not job.prepared_media(state, clip)]
                if not ids:
                    raise media.EditError("У выбранных клипов есть дорожки. Для них доступна пересборка оформления.")
                if options.retry_failed and len(ids) != 1:
                    raise media.EditError("Выберите один клип для повторной подготовки.")
                return manager.start(job, action, river_confirmation=options.river_confirmation,
                                     changes=dict(prepare_focus_ids=ids, prepare_budget_limit=None,
                                                  prepare_defer_export=options.defer_export, studio_finalize=True,
                                                  repair_delivery=True, reuse_translations_only=False, river_deferred=None, river_deferred_until=None,
                                                  voices=(state.get("voices") or manager.reusable_voices(state))
                                                  if state.get("dubbing") else state.get("voices"),
                                                  auto_stage="script", auto_retry_clip=ids[0] if options.retry_failed else None,
                                                  translation_focus=None, preview_focus=None))
            if action == "pause":
                return manager.pause_analysis(job)
            if action == "asr-retry":
                _, _, issue = asr_issue(state, options.speech_clip, options.speech_index)
                lo = issue["source_start"]+options.speech_offset*asr_review.MAX_RETRY_SECONDS
                hi = issue["source_end"]
                if not 0 <= lo < hi <= state["source_info"]["duration"]+.001:
                    raise media.EditError("Интервал распознавания выходит за пределы исходника.")
                return manager.start(job, action, changes={"asr_retry_interval": [lo, hi],
                                                           "asr_retry_clip": options.speech_clip})
            if action == "story-local":
                if state["status"] not in {"paused", "failed"} or state.get("operation") != "analyze" or not state.get("story_map"):
                    raise media.EditError("Сохранённая сюжетная карта пока недоступна.")
                story = dict(state["story_map"], notice="Карта сохранена без завершения визуальной проверки.")
                return job.update(status="review", story_visual=False, story_map=story, progress=None, error=None)
            if action == "back":
                if (state["status"] != "failed" or (state.get("operation") == "export" and not state.get("manual_mode"))
                        or job_id in manager.uploading):
                    raise media.EditError("Вернуться с этого этапа сейчас нельзя.")
                return job.update(status=state["previous"], error=None)
            changes = {}
            if action in {"restyle", "rebuild"}:
                if options.restyle_clip_ids is not None and options.restyle_clip:
                    raise media.EditError("Укажите один способ выбора клипов.")
                focus = options.restyle_clip_ids or ([options.restyle_clip] if options.restyle_clip else None)
                if focus and set(focus) - {c["id"] for c in state["clips"] if c["selected"]}:
                    raise media.EditError("Сначала добавьте клипы в подборку.")
                changes["restyle_focus_ids"] = focus
            if action == "analyze":
                mode = options.analysis_mode or state.get("analysis_mode") or full_story.default_mode(state)
                changes.update(analysis_mode=mode, story_visual=mode == "stories" and options.story_visual)
                if mode == "stories":
                    changes["narrative_genre"] = options.narrative_genre
                if options.analysis_quality:
                    changes["analysis_quality"] = options.analysis_quality
                if options.editorial_genre:
                    changes["editorial_genre"] = options.editorial_genre
            if action in {"analyze", "script", "preview"}:
                if options.overlay_mode:
                    changes["overlay_mode"] = options.overlay_mode
                if options.title_settings:
                    changes["title_settings"] = options.title_settings.model_dump()
                if options.dubbing is not None:
                    changes["dubbing"] = options.dubbing
            if action == "script" and options.dubbing is None:
                changes["dubbing"] = True
            if options.voices and any(options.voices.model_dump().values()):
                if action in {"analyze", "script"}:
                    if all(editor.VOICE_ID.fullmatch(value) for value in options.voices.model_dump().values()):
                        changes["voices"] = options.voices.model_dump()

            if action in {"analyze", "more"} or (
                    action == "retry" and state.get("operation") == "analyze"):
                provider, model, ready = editor.analysis_config()
                mode = changes.get("analysis_mode", state.get("analysis_mode", "highlights"))
                visual = changes.get("story_visual", state.get("story_visual", False))
                if mode == "stories" and visual:
                    from .twitch_river import RIVER_RATES
                    if not (ready and provider == "River" and model in RIVER_RATES):
                        raise media.EditError("Выберите локальную карту или настройте River с известным тарифом.")
                    if action == "analyze" and not options.confirm_manual_cost:
                        raise media.EditError("Подтвердите смету визуальной проверки River.")
                if mode != "stories" and not ready:
                    key = "RIVER_API_KEY" if provider == "River" else "GEMINI_API_KEY"
                    raise media.EditError(f"Задайте {key} и перезапустите приложение.")
            dubbing = changes.get("dubbing", state.get("dubbing", True))
            target_action = state.get("operation") if action == "retry" else action
            if state.get("manual_mode") and target_action in {"script", "preview"}:
                if not options.confirm_manual_cost:
                    raise media.EditError("Подтвердите смету для выбранного этапа.")
                if target_action == "script" and not editor.analysis_config()[2]:
                    raise media.EditError("Для перевода и описания эпизодов настройте River или Gemini.")
            if action == "script" and not dubbing:
                raise media.EditError("Включите русский дубляж, чтобы подготовить перевод.")
            if action in {"script", "preview"}:
                if options.clips is None:
                    raise media.EditError("Выберите клипы в списке.")
                changes["clips"] = edited_clips({**state, **changes}, options.clips, action,
                                               preview_clip=options.preview_clip if action == "preview" else None)
                if action == "script":
                    if options.translation_clip and not any(
                            c["id"] == options.translation_clip for c in changes["clips"]):
                        raise media.EditError("Клип для проверки перевода не найден.")
                    changes["translation_focus"] = options.translation_clip
                    for c in changes["clips"]:
                        if c["id"] == options.translation_clip:
                            c["translation_retry"] = c.get("translation_retry", 0)+1
                            for block in c.get("translation_blocks", []):
                                if block["coverage_status"] in {"missing", "suspected", coverage.PENDING_REVIEW}:
                                    block.pop("missing_repair_attempted", None)
                                    block.pop("repair_attempted", None)
                if action == "preview":
                    changes["preview_focus"] = options.preview_clip
                needs_voice = action == "preview" and dubbing and any(
                    (clip["id"] == options.preview_clip or not options.preview_clip and clip["selected"])
                    and clip["turns"] and not clip.get("dub_original")
                    and clip.get("translation_status") != coverage.NEEDS_REVIEW for clip in changes["clips"])
                if needs_voice:
                    if options.voices and any(options.voices.model_dump().values()):
                        changes["voices"] = options.voices.checked()
                    if not (changes.get("voices") or state.get("voices")):
                        raise media.EditError("Выберите голоса для стримера и собеседников.")
            result = manager.start(job, action, changes=changes, river_confirmation=options.river_confirmation)
            if "clips" in changes and changes["clips"] != state["clips"]:
                record_feedback_changes(profile, job, state, changes["clips"])
            return result

    @app.get("/api/voices")
    def voices(q: str = Query(default="", max_length=80), page: int = Query(default=1, ge=1, le=100)):
        fish = editor.FishVoices()
        try:
            return fish.voices(q.strip(), page)
        finally:
            fish.close()

    @app.post("/api/voice-sample/{voice_id}", dependencies=write)
    def voice_sample(voice_id: str, styled: bool = False):
        if not editor.VOICE_ID.fullmatch(voice_id):
            raise media.EditError("Введите корректный ID голоса.")
        samples = manager.root / "_voice_samples"
        samples.mkdir(parents=True, exist_ok=True)
        fish = editor.FishVoices()
        line = "Подожди, ты это видел? У меня один патрон. Ладно, погнали!"
        example = {"english":"Wait, did you see that? I've got one round. Okay, let's go!",
                   "russian":line,"emotion":"surprised"}
        tone = narration.delivery(example,profile.narration_style(),fish.model) if styled else "excited"
        sample_id = editor.stable_id([narration.VERSION,fish.model,voice_id,line,tone]) if styled else voice_id
        target = samples / f"{sample_id}.wav"
        if not target.is_file():
            temporary = target.with_name(f"{sample_id}-{secrets.token_hex(5)}.partial.wav")
            dispatch = target.with_suffix(".request")
            try:
                try:
                    dispatch.touch(exist_ok=False)
                except FileExistsError:
                    raise media.EditError("Этот образец уже запрошен. Проверьте результат перед повтором.") from None
                if target.is_file():
                    dispatch.unlink()
                    return FileResponse(target,media_type="audio/wav")
                try:
                    temporary.write_bytes(fish.synthesize(voice_id,line,tone))
                except editor.FishSynthesisUncertain:
                    raise
                except media.EditError:
                    dispatch.unlink()
                    raise
                media.probe(temporary, require_video=False)
                temporary.replace(target)
                dispatch.unlink()
            finally:
                fish.close()
                temporary.unlink(missing_ok=True)
        return FileResponse(target, media_type="audio/wav")

    @app.get("/api/appearance/presets")
    def appearance_presets():
        return {**PRESETS, **(editor.read_json(preset_file) or {})}

    @app.put("/api/appearance/presets", dependencies=write)
    def save_appearance_preset(options: SavedAppearance):
        name = options.name.strip()
        if not name or name in {*PRESETS, "Custom"}:
            raise media.EditError("Укажите другое имя для своего пресета.")
        with manager.lock:
            manager.root.mkdir(parents=True, exist_ok=True)
            presets = editor.read_json(preset_file) or {}
            presets[name] = appearance_data(options.appearance)
            editor.write_json(preset_file, presets)
        return {**PRESETS, **presets}

    @app.post("/api/jobs/{job_id}/public-title/{clip_id}", dependencies=write)
    def public_title_variants(job_id: str, clip_id: str):
        from .automation import Budget, active_budget

        job = manager.get(job_id)
        with manager.lock:
            state = job.read()
            if state["status"] in set(BUSY.values()) | {"watching"}:
                raise media.EditError("Дождитесь завершения текущего этапа.")
            clip = next((row for row in state["clips"] if row["id"] == clip_id), None)
            if clip is None:
                raise HTTPException(404)
            previous = (state.get("public_title_variants") or {}).get(clip_id)
        if not editor.analysis_config()[2]:
            raise media.EditError("Для вариантов заголовка настройте провайдера анализа.")
        used = {(row.get("overlay_title") or {}).get("text","").casefold()
                for row in state["clips"] if row["id"] != clip_id}
        model = job.create_editor()
        scope = active_budget.set(Budget(job.folder, state.get("budget_usd")))
        try:
            reply = job.prepare_public_title({**clip,"overlay_title":previous or clip.get("overlay_title")},
                                             model,used,regenerate=True)
        finally:
            active_budget.reset(scope)
            model.close()
        with manager.lock:
            data = job.read()
            current = next((row for row in data["clips"] if row["id"] == clip_id),None)
            if current is None or [current["start"],current["end"]] != reply["bounds"]:
                raise media.EditError("Границы клипа изменились. Обновите варианты.")
            job.update(public_title_variants={**(data.get("public_title_variants") or {}),clip_id:reply})
        return reply

    @app.put("/api/jobs/{job_id}/appearance", dependencies=write)
    def save_appearance(job_id: str, options: AppearanceEdit):
        with manager.lock:
            job = manager.get(job_id)
            state = job.read()
            if not state.get("source_info") or state["status"] in set(BUSY.values()) | {"watching"}:
                raise media.EditError("Дождитесь завершения текущего этапа.")
            clips = state["clips"]
            target = next((c for c in clips if c["id"] == options.clip_id), None)
            if options.clip_id and target is None:
                raise HTTPException(404)
            if options.title is not None and target is None:
                raise media.EditError("Редактирование текста доступно для отдельного клипа.")
            version = None
            if options.restore_version is not None:
                if target is None:
                    raise media.EditError("Выберите клип для восстановления.")
                version = next((row for row in export_rows(job, state) if row.get("clip_id") == target["id"]
                                and row["version"] == options.restore_version and row.get("appearance")), None)
                if version is None:
                    raise media.EditError("Оформление этой версии недоступно.")
            if options.restore and (target is None or not target.get("previous_style")):
                raise media.EditError("У этого клипа нет предыдущего стиля.")
            if options.caption_edits is not None:
                if target is None:
                    raise media.EditError("Правка субтитров доступна только для одного клипа.")
                edits = [edit.model_dump() for edit in options.caption_edits]
                cached = job.prepared_media(state, target)
                words = job.prepared_caption_words(target,cached[0]) if cached else []
                media.corrected_caption_words(words,edits,target["end"]-target["start"],strict=True)
                if edits:
                    target["caption_edits"] = edits
                else:
                    target.pop("caption_edits",None)
            original = {**state, "clips": [dict(clip) for clip in clips]} if options.title is not None else None
            values = appearance_data(options.appearance) if options.appearance else None
            selection = [c for c in clips if c["selected"]] if options.scope == "selected" else []
            selected_values = []
            if options.scope == "selected":
                if target is not None or not selection or values is None:
                    raise media.EditError("Сначала выберите клипы и стиль.")
                if options.clip_ids is not None and set(options.clip_ids) != {c["id"] for c in selection}:
                    raise HTTPException(409, "Подборка изменилась. Обновите проект и повторите применение стиля.")
                if options.appearance_fields:
                    supplied = options.appearance.model_dump()
                    for path in options.appearance_fields:
                        group, _, field = path.partition(".")
                        if path != "overlay_mode" and (group not in {"video", "title", "captions"}
                                                       or field not in supplied[group]):
                            raise media.EditError("Неизвестная настройка оформления.")
                    for clip in selection:
                        merged = Appearance.model_validate(effective(state, clip) or {}).model_dump()
                        for path in options.appearance_fields:
                            group, _, field = path.partition(".")
                            if field:
                                merged[group][field] = supplied[group][field]
                            else:
                                merged[group] = supplied[group]
                        try:
                            selected_values.append(appearance_data(Appearance.model_validate(merged)))
                        except ValueError as exc:
                            raise media.EditError("Изменения несовместимы с настройками одного из клипов.") from exc
                else:
                    selected_values = [values] * len(selection)
                if not options.overwrite and any(c.get("appearance") and c["appearance"] != style
                                                 for c, style in zip(selection, selected_values)):
                    raise media.EditError("Подтвердите замену индивидуального оформления выбранных клипов.")
            # Certify old prepared media before changing the legacy title identity.
            if state.get("source") and job.source.is_file():
                for clip in [target] if target else selection or clips:
                    job.prepared_media(state, clip, migrate=True)

            def snapshot(clip):
                return {field: clip.get(field) for field in ("appearance", "appearance_preset", "overlay_title")}

            if selection:
                for clip, style in zip(selection, selected_values):
                    if (clip.get("appearance"), clip.get("appearance_preset")) != (style, options.preset):
                        clip["previous_style"] = snapshot(clip)
                        clip.update(appearance=style, appearance_preset=options.preset)
            elif target is not None:
                old = snapshot(target)
                target["appearance"] = values
                target["appearance_preset"] = options.preset
                if options.restore:
                    target.update(target["previous_style"])
                if version is not None:
                    style = dict(version["appearance"])
                    old_mode = version.get("overlay_mode")
                    if old_mode:
                        style["overlay_mode"] = old_mode
                    target.update(appearance=style, appearance_preset=version.get("appearance_preset"))
                    old_title = version.get("title")
                    if isinstance(old_title, str) and old_title:
                        target["overlay_title"] = {**(target.get("overlay_title") or {}),
                                                   "text":old_title, "origin":"manual",
                                                   "bounds":[target["start"],target["end"]]}
                if options.title is not None:
                    previous = target.get("overlay_title") or {}
                    title = clean_title(options.title)
                    if title != previous.get("text", ""):
                        target["overlay_title"] = {**previous, "text": title, "origin": "manual",
                                                   "bounds": [target["start"], target["end"]]}
                        target.pop("regenerate_title", None)
                if old != snapshot(target):
                    target["previous_style"] = old
            else:
                state["appearance"] = values
                if options.all_clips:
                    for clip in clips:
                        clip.pop("appearance", None)
            if original:
                record_feedback_changes(profile, job, original, clips)
            return job.update(clips=clips, appearance=state.get("appearance"))

    @app.put("/api/jobs/{job_id}/selection", dependencies=write)
    def set_clip_selection(job_id: str, options: SelectionEdit):
        with manager.lock:
            job = manager.get(job_id)
            state = job.read()
            clip = next((c for c in state["clips"] if c["id"] == options.clip_id), None)
            if clip is None:
                raise HTTPException(404)
            if state["status"] in set(BUSY.values()) | {"watching"}:
                raise media.EditError("Дождитесь завершения текущего этапа.")
            if clip.get("story_id"):
                raise media.EditError("Измените решение в сюжетной подборке.")
            clip["selected"] = options.selected
            return job.update(clips=state["clips"])

    @app.post("/api/jobs/{job_id}/selection/batch", dependencies=write)
    def set_batch_selection(job_id: str, options: SelectionBatch):
        from .automation import story_clip
        with manager.lock:
            job = manager.get(job_id)
            state = job.read()
            if state["status"] not in {"review", "scripted", "preview", "done"} or job_id in manager.uploading:
                raise media.EditError("Дождитесь завершения обработки.")
            clips = state["clips"]
            parts = {row["story_id"]: row for row in (state.get("story_map") or {}).get("parts", [])}

            def suitable(row):
                return row.get("decision") == "approved" or (row.get("decision") != "rejected"
                    and row.get("category") == "recommended" and row.get("narrative", {}).get("status") == "VERIFIED")

            if options.action == "clear":
                for clip in clips:
                    clip["selected"] = False
            else:
                for clip in clips:
                    if not clip.get("story_id") or suitable(parts.get(clip["story_id"], {})):
                        clip["selected"] = True
                known = {clip.get("story_id") for clip in clips}
                clips.extend(story_clip(state, row) for sid, row in parts.items() if sid not in known and suitable(row))
            return job.update(clips=clips)

    def draft_inputs(job_id, clip_id, title, appearance, corrected=None):
        job = manager.get(job_id)
        state = job.read()
        clip = next((c for c in state["clips"] if c["id"] == clip_id and CLIP_ID.fullmatch(clip_id)), None)
        if clip is None:
            raise HTTPException(404)
        if not state.get("source_info") or not state.get("source") or not job.source.is_file():
            raise media.EditError("Исходное видео недоступно.")
        mode = render_mode(state, clip, appearance)
        captions, title_enabled = layers(mode)
        ready = job.prepared_media(state, clip)
        prepared, voice = ready if ready and not clip.get("dub_gaps") else ({}, None)
        ad, info = job._ad(state, clip)
        total = media.frames(clip["end"] - clip["start"])
        duration = (total + (media.frames(info.duration) if info else 0)) / media.FPS
        text = title if title is not None else (clip.get("overlay_title") or {}).get("text", "")
        words = job.prepared_caption_words(clip,prepared) if prepared else []
        edits = clip.get("caption_edits") if corrected is None else [edit.model_dump() for edit in corrected]
        words = media.corrected_caption_words(words,edits,clip["end"]-clip["start"],strict=corrected is not None)
        config = dict(ad=ad, ad_info=info, cues=prepared.get("cues", []) if captions else [],
                      title=clean_title(text) if title_enabled else "", preserve_frame=mode == "title_only",
                      appearance=appearance, timed_words=words if captions else [])
        return job, state, clip, config, duration, prepared, voice

    @app.get("/api/appearance/fonts/{family}")
    def appearance_font(family: str):
        name = FONT_FILES.get(family)
        if not name or not (FONT_ROOT / name).is_file():
            raise HTTPException(404)
        return FileResponse(FONT_ROOT / name, media_type="font/ttf", headers={"Cache-Control": "public, max-age=86400"})

    @app.get("/api/jobs/{job_id}/appearance/{clip_id}/draft")
    def appearance_draft(job_id: str, clip_id: str):
        job, state, clip, config, duration, prepared, voice = draft_inputs(job_id, clip_id, None, None)
        total = media.frames(clip["end"] - clip["start"])
        source = media.probe(job.source)
        camera = [[lo / media.FPS, hi / media.FPS, box] for lo, hi, box in media.camera_layout(clip, total) if box]
        words = job.prepared_caption_words(clip, prepared) if prepared else []
        cues = prepared.get("cues", [])
        source_preview = False
        transcript = clip.get("transcript_file")
        transcript_bounds = (clip.get("asr_review") or {}).get("bounds")
        if (not words and not cues and transcript and Path(transcript).name == transcript
                and transcript_bounds == [clip["start"],clip["end"]]
                and clip.get("source_sha256") == source_hash(job.source)):
            cached = editor.read_json(job.folder / clip_id / transcript) or []
            words = [word for word in job.caption_words([], cached)
                     if 0 <= word["start"] < word["end"] <= clip["end"]-clip["start"]]
            source_preview = bool(words)
        return dict(size=[source.width, source.height], cameras=camera, safe_areas=SAFE_AREAS,
                    font_ratios={family:sum(measuring_font(family,1000).getmetrics())/1000 for family in FONT_FILES},
                    duration=duration, ad_at=clip.get("ad_at") if config["ad"] else None,
                    voice=bool(voice), overlay_mode=render_mode(state, clip),
                    project_overlay_mode=state.get("overlay_mode", "subtitles_only"),
                    captions=words, cues=cues, caption_source_preview=source_preview,
                    caption_edits=clip.get("caption_edits", []),
                    lead=(clip.get("visual_lead_frames", 0) / media.FPS
                          if clip.get("visual_lead_start") == clip["start"] else 0))

    @app.get("/api/jobs/{job_id}/appearance/{clip_id}/voice")
    def appearance_voice(job_id: str, clip_id: str):
        *_, voice = draft_inputs(job_id, clip_id, None, None)
        if not voice:
            raise HTTPException(404)
        return FileResponse(voice, media_type="audio/wav", headers={"Cache-Control": "no-store"})

    @app.post("/api/jobs/{job_id}/appearance/{clip_id}/frame", dependencies=write)
    async def appearance_frame(job_id: str, clip_id: str, options: AppearanceFrame, request: Request):
        def frame_input():
            args = draft_inputs(job_id, clip_id, options.title, options.appearance.model_dump(),options.caption_edits)
            job, state, clip, config, duration, prepared, _ = args
            source_stat = job.source.stat()
            ad_stat = config["ad"].stat() if config["ad"] else None
            at = min(media.frames(duration) - 1, media.frames(duration * options.position / 100))
            key = repr((job_id, clip, config["appearance"], config["title"], config["preserve_frame"],
                        source_stat.st_mtime_ns, source_stat.st_size, prepared.get("key"),
                        config["timed_words"], config["cues"], (ad_stat.st_mtime_ns, ad_stat.st_size) if ad_stat else None, at))
            return args, at, sha256(key.encode()).digest()

        def make_frame():
            job, state, clip, config, *_ = args
            with TemporaryDirectory(dir=job.folder, prefix="appearance-") as directory:
                work = Path(directory)
                frame = work / "frame.png"
                media.render(job.source, clip, state["source_info"]["audio"], work, frame,
                             preview=True, frame_at=at / media.FPS, **config)
                return frame.read_bytes()

        args, at, key = await run_in_threadpool(frame_input)
        async with frame_slots:
            if await request.is_disconnected():
                return Response(status_code=204)
            if key not in frame_cache:
                image = await run_in_threadpool(make_frame)
                frame_cache[key] = image
                if len(frame_cache) > 16:
                    frame_cache.popitem(last=False)
            image = frame_cache[key]
            frame_cache.move_to_end(key)
        return Response(image, media_type="image/png", headers={"Cache-Control": "no-store"})

    @app.post("/api/jobs/{job_id}/appearance/{clip_id}/sample", dependencies=write)
    async def appearance_sample(job_id: str, clip_id: str, options: AppearanceFrame, request: Request):
        def make_sample():
            job, state, clip, config, duration, prepared, voice = draft_inputs(
                job_id, clip_id, options.title, options.appearance.model_dump(),options.caption_edits)
            start = 0 if options.full else max(0, min(duration - options.sample_length,
                                                      duration * options.position / 100 - options.sample_length / 2))
            start = media.frames(start) / media.FPS
            folder = TemporaryDirectory(dir=job.folder, prefix="style-sample-")
            try:
                work = Path(folder.name)
                target = work / "sample.mp4"
                media.render(job.source, clip, state["source_info"]["audio"], work, target, preview=True,
                             voice=voice, dialogue=prepared.get("dialogue"),
                             sample_seconds=None if options.full else options.sample_length, sample_start=start, **config)
                audio = "dub" if voice else "source" if state["source_info"]["audio"] else "silent"
                return FileResponse(target, media_type="video/mp4", background=BackgroundTask(folder.cleanup),
                                    headers={"Cache-Control": "no-store", "X-Studio-Audio": audio,
                                             "X-Studio-Start": str(start)})
            except BaseException:
                folder.cleanup()
                raise

        async with sample_slots:
            if await request.is_disconnected():
                return Response(status_code=204)
            return await run_in_threadpool(make_sample)

    @app.get("/api/jobs/{job_id}/source.jpg")
    def source_image(job_id: str):
        path = manager.get(job_id).folder / "source.jpg"
        if not path.is_file():
            raise HTTPException(404)
        return FileResponse(path, media_type="image/jpeg")

    @app.get("/api/jobs/{job_id}/thumbnail/{item_id}")
    def clip_thumbnail(job_id: str, item_id: str):
        job = manager.get(job_id)
        state = job.read()
        items = [*state["clips"], *(state.get("story_map") or {}).get("parts", [])]
        item = next((row for row in items if (row.get("id") or row.get("story_id")) == item_id), None)
        if not CLIP_ID.fullmatch(item_id) or item is None or not state.get("source") or not job.source.is_file():
            raise HTTPException(404)
        identity = editor.stable_id([source_hash(job.source), item["start"], item["end"]])
        target = job.folder / f"thumb-{identity}.jpg"
        with thumbnail_slots:
            if not target.is_file():
                with TemporaryDirectory(dir=job.folder, prefix="thumbnail-") as directory:
                    draft = Path(directory) / "frame.jpg"
                    at = item["start"] + min(4, (item["end"] - item["start"]) / 2)
                    media.still(job.source, at, draft)
                    draft.replace(target)
        return FileResponse(target, media_type="image/jpeg")

    @app.get("/api/jobs/{job_id}/media/{clip_id}/{kind}")
    def clip_media(job_id: str, clip_id: str, kind: Literal["reference", "preview"], v: str | None = None):
        if not CLIP_ID.fullmatch(clip_id):
            raise HTTPException(404)
        name, mime = FILENAME[kind]
        job = manager.get(job_id)
        path = job.folder / clip_id / name
        state = job.read()
        clip = next((entry for entry in state["clips"] if entry["id"] == clip_id), None)
        if not path.is_file() or clip is None:
            raise HTTPException(404)
        if kind == "preview" and ((state["status"] not in {"preview", "done", "review"} and
                                   not (state.get("manual_mode") and state["status"] in {"scripted", "failed"}))
                                  or (state.get("dubbing", True) and clip.get("translation_status") == coverage.NEEDS_REVIEW)
                                  or not job.matches_preview_identity(state, clip, clip.get("preview_key"))
                                  or (v is not None and v != clip.get("preview_key"))):
            raise HTTPException(404)
        return FileResponse(path, media_type=mime, headers={"Cache-Control": "no-cache"})

    def exported_file(job, name):
        if Path(name).name != name or not any(row["file"] == name for row in export_rows(job, job.read())):
            raise HTTPException(404)
        path = job.output / name
        if not path.is_file():
            raise HTTPException(404)
        return path

    @app.get("/api/jobs/{job_id}/exports/{name}")
    def export_playback(job_id: str, name: str):
        return FileResponse(exported_file(manager.get(job_id), name), media_type="video/mp4",
                            headers={"Cache-Control": "no-cache"})

    @app.get("/api/jobs/{job_id}/preliminary/{name}")
    def preliminary_playback(job_id: str, name: str):
        job = manager.get(job_id)
        root = job.output / "preliminary"
        rows = editor.read_json(root / "manifest.json") or {}
        if (Path(name).name != name or not (root / name).is_file()
                or not any(row.get("status") == "preliminary" and row.get("file") == name for row in rows.values())):
            raise HTTPException(404)
        return FileResponse(root / name, media_type="video/mp4", headers={"Cache-Control": "no-cache"})

    @app.post("/api/jobs/{job_id}/open", dependencies=write)
    def open_folder(job_id: str, file: str | None = None):
        job = manager.get(job_id)
        state = job.read()
        if not job.output.is_dir() or not export_rows(job, state):
            raise media.EditError("Папка экспорта ещё недоступна.")
        path = exported_file(job, file) if file else job.output
        if sys.platform == "darwin":
            subprocess.Popen(["open", str(path)])
        elif sys.platform.startswith("win"):
            os.startfile(str(path))
        else:
            subprocess.Popen(["xdg-open", str(path)])
        return {"path": str(path)}

    return app


def main():
    import uvicorn
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env", interpolate=False)
    parser = argparse.ArgumentParser(description="Локальная студия Twitch-нарезок MUSORZALIV")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--open", action="store_true", help="Открыть интерфейс в браузере")
    args = parser.parse_args()
    if args.open:
        from threading import Timer
        Timer(1, lambda: webbrowser.open(f"http://127.0.0.1:{args.port}")).start()
    uvicorn.run(create_app(), host="127.0.0.1", port=args.port, proxy_headers=False)


if __name__ == "__main__":
    main()
