"""Persistent spending reservations for an automatic Studio job."""
from contextvars import ContextVar
import math
from pathlib import Path
from threading import Lock
from time import time
from uuid import uuid4

from .river_analysis_state import RiverAnalysisStop, RiverUncertain, RiverUnavailable
from .speech_integrity import source_hash, write_json
from .twitch_editor import read_json

active_budget = ContextVar("studio_job_budget", default=None)
ledger_lock = Lock()
LEGACY_BUDGET_MESSAGE = "Достигнут общий лимит River и Fish Audio."
FISH_RATES = {"s3-pro": 15., "s3-pro-free": 0., "s2.1-pro": 15., "s2.1-pro-free": 0., "s2-pro": 15.}


def production_forecast(limit, entries, reviewed, remaining, seconds, rate):
    """Predict the two outstanding stages. This does not reserve or settle any money."""
    paid = sum(row["usd"] for row in entries)
    reviews = sum(row["usd"] for row in entries if row.get("operation") in {"StoryEdit", "OpeningReview"})
    analysis = reviews * remaining / reviewed if reviewed else 0.
    delivery = seconds * rate
    return dict(defer=limit is not None and delivery > 0 and analysis > 0 and paid+delivery+analysis > limit,
                analysis_usd=analysis, delivery_usd=delivery, spent_or_reserved_usd=paid, limit_usd=limit)


def historical_delivery_rate(folder, state):
    """Use matching audio jobs for planning only. Never import their ASR or receipts."""
    total = seconds = other_total = other_seconds = 0.
    for path in folder.parent.glob("*/automation-spend.json"):
        if path.parent == folder:
            continue
        try:
            old = read_json(path.parent/"job.json") or {}
            if (old.get("status") != "done" or not old.get("youtube_url")
                    or old.get("voices") != state.get("voices") or not old.get("dubbing")):
                continue
            duration = sum(c["end"]-c["start"] for c in old["clips"] if c.get("selected") and c.get("preview_key"))
            if duration > 0:
                charges = list(read_json(path).values())
                cost = sum(row["usd"] for row in charges
                           if row.get("operation") not in {"StoryEdit", "OpeningReview", "Scan", "Nominations"})
                if old["youtube_url"] == state["youtube_url"]:
                    total += cost
                    seconds += duration
                elif any(row.get("provider") == "Fish Audio" and row.get("operation") == "tts" for row in charges):
                    other_total += cost
                    other_seconds += duration
        except (OSError, ValueError, AttributeError, TypeError, KeyError):
            continue
    if seconds:
        return total/seconds
    return other_total/other_seconds if other_seconds else 0.


class BudgetExceeded(RiverAnalysisStop):
    pass


class ProviderBalanceExhausted(BudgetExceeded):
    # Keep compatibility for callers which used BudgetExceeded to stop dispatch.
    def __init__(self, message, *, provider=None):
        self.provider = provider
        super().__init__(message)


class FishUnavailable(RiverAnalysisStop):
    def __init__(self, status, retry_at):
        self.status = status
        self.retry_at = retry_at
        reason = "ограничил частоту запросов" if status == 429 else "временно недоступен"
        super().__init__(f"Fish Audio {reason}. Проверенные результаты и очередь сохранены.")


class Budget:
    def __init__(self, folder, limit):
        self.path = folder / "automation-spend.json"
        self.limit = limit
        self.provider_stops = {}
        self.fish_backoff = folder / "fish-backoff.json"
        retry = read_json(self.fish_backoff) or {}
        if retry.get("retry_at", 0) > time():
            self.provider_stops["Fish Audio"] = FishUnavailable(retry["status"], retry["retry_at"])

    def stop_provider(self, provider, error):
        self.provider_stops[provider] = error
        if isinstance(error, FishUnavailable):
            write_json(self.fish_backoff, dict(status=error.status, retry_at=error.retry_at))

    def entries(self):
        if not self.path.exists():
            return {}
        entries = read_json(self.path)
        if not isinstance(entries, dict):
            raise BudgetExceeded("Не удалось прочитать журнал расходов.")
        return entries

    def reserve(self, provider, amount, *, model=None, operation=None, reason=None):
        if provider in self.provider_stops:
            raise self.provider_stops[provider]
        if amount is None or not math.isfinite(amount) or amount < 0:
            raise BudgetExceeded(f"Неизвестен тариф {provider}.")
        with ledger_lock:
            entries = self.entries()
            spent = sum(row["usd"] for row in entries.values())
            if self.limit is not None and round(spent + amount, 9) > self.limit:
                from .twitch_editor import record_remote
                record_remote("budget_reservation", "blocked", provider=provider, projected_usd=amount,
                              reserved_and_estimated_usd=spent, user_budget_usd=self.limit)
                raise BudgetExceeded(
                    f"Достигнут установленный пользователем бюджет проекта (${self.limit:g}). "
                    f"Учтено ${spent:.6f} с резервами. Следующий запрос {provider} оценивается "
                    f"в ${amount:.6f} и не был отправлен."
                )
            key = uuid4().hex
            entries[key] = dict(provider=provider, usd=amount, status="reserved")
            entries[key].update({name: value for name, value in
                                 (("model", model), ("operation", operation), ("reason", reason)) if value})
            write_json(self.path, entries)
            return key

    def settle(self, key, amount):
        with ledger_lock:
            entries = self.entries()
            entries[key].update(usd=amount, status="estimated")
            write_json(self.path, entries)


    def release(self, key):
        with ledger_lock:
            entries = self.entries()
            if entries.get(key, {}).get("status") == "reserved":
                del entries[key]
                write_json(self.path, entries)


def story_clip(state, row):
    from .twitch_web import curated_clip
    proposal = dict(row, candidate_id=row["story_id"], peak=row.get("payoff_time") or (row["start"]+row["end"])/2,
                    kind="story", reason=row["recommendation_reason"], evidence=row["payoff"])
    clip = curated_clip(state, row["start"], row["end"], row["title"], proposal)
    clip.update(start=row["start"], end=row["end"])
    point = row["recommended_ad_point"]
    if point is None:
        clip["ad_enabled"] = False
    else:
        clip["ad_at"] = round(point-row["start"], 6)
    return clip


def retryable_audio_review(block):
    from .dub_timing import TIMING_REVIEW
    return block.get("coverage_status") in {"equivalent", "human_verified"} and block.get("timing_status") in {
        "tts_review", TIMING_REVIEW}


def reopen_audio_checks(clips, focus):
    from . import translation_coverage as coverage

    for clip in clips:
        if not clip.get("selected") or (focus is not None and clip["id"] not in focus):
            continue
        blocks = clip.get("translation_blocks", [])
        for block in blocks:
            if retryable_audio_review(block):
                block["timing_status"] = "rechecking_audio"
        if blocks and (not clip.get("scripted") or any(
                block["timing_status"] == "rechecking_audio" for block in blocks)):
            coverage.publish(clip, blocks, audio_pending=True)


def preview_selected(worker, *, only=None):
    from .twitch_media import EditError

    state = worker.read()
    blocked = None
    pending = [
        clip for clip in state["clips"]
        if (state.get("prepare_focus_ids") is None or clip["id"] in state["prepare_focus_ids"])
        and (only is None or clip["id"] in only)
        and (not state.get("auto_retry_clip") or clip["id"] == state["auto_retry_clip"])
        and clip["selected"] and (not state.get("dubbing") or clip.get("scripted")
             or state.get("studio_finalize") and clip.get("translation_blocks")
             and (clip.get("asr_review") or {}).get("intervals"))
        and (not worker.exportable_preview(state, clip)
             or state.get("studio_finalize") and (clip.get("dub_gaps") or clip.get("manual_error")
                 or state.get("youtube_url") and not state.get("manual_mode") and not state.get("files")
                 and clip.get("visual_bounds") != [clip["start"], clip["end"]]))
    ]
    for index, clip in enumerate(pending):
        changes = {"preview_focus":clip["id"]}
        if state.get("studio_finalize"):
            changes["prepare_progress"] = [index,len(pending)]
            changes["batch_active_clip"] = clip["id"]
        worker.update(**changes)
        try:
            worker.preview()
        except (ProviderBalanceExhausted, FishUnavailable) as error:
            if not state.get("studio_finalize"):
                return error
            blocked = error
            current = worker.read()
            item = next(c for c in current["clips"] if c["id"] == clip["id"])
            item.update(manual_error=str(error), preview_key=None)
            worker.update(clips=current["clips"])
        except BudgetExceeded as error:
            blocked = error
        except (RiverUncertain, RiverUnavailable) as error:
            if not state.get("studio_finalize"):
                if not state.get("batch_editorial_titles"):
                    raise
                return error
            current = worker.read()
            if isinstance(error, RiverUncertain):
                if not current.get("river_uncertain"):
                    worker.update(river_uncertain=error.pending)
            else:
                worker.defer_river_dependency(error)
            item = next(c for c in current["clips"] if c["id"] == clip["id"])
            item.update(manual_error=str(error), preview_key=None)
            worker.update(clips=current["clips"])
        except RiverAnalysisStop as error:
            if not state.get("batch_editorial_titles"):
                raise
            return error
        except EditError as error:
            current = worker.read()["clips"]
            item = next(c for c in current if c["id"] == clip["id"])
            item.update(manual_error=str(error), preview_key=None)
            worker.update(clips=current)
    return blocked


def publish_ready(worker):
    from .twitch_media import EditError

    state = worker.read()
    focus = state.get("prepare_focus_ids")
    manifest = (read_json(worker.output / "manifest.json") or {}).get("clips", {})
    ready_ids = [c["id"] for c in state["clips"] if c["selected"] and worker.exportable_preview(state, c)
                 and (focus is None or c["id"] in focus)
                 and not c.get("dub_gaps") and not c.get("manual_error")
                 and (not state.get("studio_finalize") or not current_batch_export(
                     worker, state, c, manifest.get(c["id"])))]
    if not ready_ids:
        return state, {}
    worker.update(export_focus_ids=ready_ids)
    try:
        if state.get("studio_finalize"):
            worker.export(focus=ready_ids, appearance_only=True)
        else:
            worker.export()
    except RiverAnalysisStop:
        raise
    except EditError:
        if not any(c.get("manual_error") for c in worker.read()["clips"] if c["id"] in ready_ids):
            raise
    state = worker.read()
    manifest = (read_json(worker.output / "manifest.json") or {}).get("clips", {})
    exported = {}
    for clip_id in ready_ids:
        clip = next(c for c in state["clips"] if c["id"] == clip_id)
        entry = manifest.get(clip_id) or {}
        filename = entry.get("file")
        if not filename or clip.get("manual_error"):
            continue
        if not state.get("batch_editorial_titles") or current_batch_export(worker,state,clip,entry):
            exported[clip_id] = filename
    return state, exported


def current_batch_export(worker, state, clip, entry):
    filename = (entry or {}).get("file")
    if (not filename or Path(filename).name != filename or entry.get("qa_status") != "passed"
            or not worker.matches_preview_identity(state, clip, entry.get("render_identity"))):
        return False
    output = worker.output / filename
    proof = read_json(output.with_suffix(".sync.json")) or {}
    if proof.get("key") != entry.get("render_identity") or not proof.get("mp4_sha256"):
        return False
    try:
        return output.is_file() and source_hash(output) == proof["mp4_sha256"]
    except OSError:
        return False


def chapter_title(clip, title):
    """Keep a complete source label when AI appends an extra promise."""
    import re
    label, colon, suffix = title.get("text", "").partition(":")
    if (title.get("origin") == "ai" and colon and len(label.split()) >= 3
            and label.strip().casefold() == (clip.get("title") or "").strip().casefold()
            and re.search(r"\b(?:без|всегда|никогда|гарантированно)\b", suffix, re.I)
            and title.get("bounds") == [clip["start"], clip["end"]]):
        return dict(title, text=label.strip(), origin="extract", reason="Название исходного эпизода")
    return title


def needs_local_title(state, clip):
    """Revisit automatic chapter labels with no Russian or no supporting words."""
    import re
    from .overlay import layers
    from .studio_appearance import render_mode

    title = clip.get("overlay_title") or {}
    if (state.get("youtube_url") and not state.get("manual_mode") and layers(render_mode(state, clip))[1]
            and chapter_title(clip, title) != title):
        return True
    if (not state.get("youtube_url") or not state.get("dubbing", True)
            or state.get("manual_mode") or state.get("recovery_cache_only")
            or state.get("reuse_translations_only") or title.get("origin") not in (None, "fallback")
            or not layers(render_mode(state, clip))[1]):
        return False
    label = (title.get("text") or clip.get("title") or "").lower()
    words = re.findall("[а-яё]{5,}", label)
    speech = " ".join(t.get("russian") or "" for t in clip.get("turns", [])).lower().strip()
    supported = sum(w[:6] in speech for w in words)
    return not re.search("[а-яё]", label) or bool(words and speech and supported * 2 <= len(words))


def run(job):
    """Each checkpoint advances only after the preceding operation persisted its artifacts."""
    from .twitch_workflow import Job
    from .twitch_editor import assemble_dub_verification

    class Worker(Job):
        defer_paid_dub_repairs = False
        executed_recovery = {}

        def update(self, **changes):
            if "status" in changes:
                changes["stage_status"] = changes.pop("status")
            return super().update(**changes)

    worker = Worker(job.folder, job.output.parent)
    state = job.read()
    focus = state.get("prepare_focus_ids")
    if state.get("studio_finalize") and focus is not None and state.get("auto_stage") != "scenes":
        manifest = (read_json(worker.output / "manifest.json") or {}).get("clips", {})
        focus = [c["id"] for c in state["clips"] if c["id"] in focus
                 and (needs_local_title(state, c) or not current_batch_export(worker, state, c, manifest.get(c["id"])))]
        state = worker.update(prepare_focus_ids=focus)
    verification = assemble_dub_verification.set(bool(state.get("studio_finalize")))
    budget = Budget(job.folder, state.get("budget_usd"))
    scope = active_budget.set(budget)
    blocked = None
    local_pending = state.get("river_uncertain")
    try:
        if state["auto_stage"] == "chapters":
            from .tip_reels import recover_chapters
            additions, reviews = recover_chapters(worker, state)
            if not additions:
                job.update(status="review", auto_stage="blocked", studio_finalize=False, progress=None,
                           production_status="partial_result", prepare_focus_ids=None,
                           chapter_reviews=reviews, error="Новых законченных эпизодов не подтверждено.")
                return
            focus = [c["id"] for c in additions]
            state = worker.update(clips=state["clips"]+additions, prepare_focus_ids=focus,
                                  chapter_reviews=reviews, auto_stage="script")
        if state["auto_stage"] == "scenes":
            from .scene_edit import publish
            results = publish(worker, focus or [])
            if state.get("youtube_url"):
                from .tip_reels import finalize
                updates = finalize(worker)
                if updates:
                    worker.update(**updates)
            count = sum(r["status"] == "exported" for r in results)
            failures = sum(r["status"] == "failed" for r in results)
            notice = f"Новых монтажей: {count}. Исходные клипы сохранены."
            if failures:
                notice += f" Не прошли проверку: {failures}."
            done = state.get("previous") == "done" and not state.get("auto_issues") and not failures
            job.update(status="done" if done else "review", auto_stage="finished" if done else "blocked",
                       production_status="completed" if done else "partial_result" if job.read().get("files") else "unresolved",
                       error=notice if failures or not done else None, progress=None,
                       prepare_focus_ids=None, studio_finalize=False, batch_active_clip=None,
                       reuse_translations_only=False, recovery_cache_only=False)
            return
        if state.get("batch_editorial_titles") and focus is not None and state["auto_stage"] == "script":
            from . import twitch_editor as editor
            from .overlay import layers
            from .studio_appearance import render_mode
            from .twitch_media import EditError
            queue = [clip for clip in state["clips"] if clip["id"] in focus and layers(render_mode(state,clip))[1]]
            used = {(c.get("overlay_title") or {}).get("text","").casefold()
                    for c in state["clips"] if c not in queue}
            model = None
            try:
                for i, clip in enumerate(queue):
                    worker.update(batch_active_clip=clip["id"])
                    worker.progress("Подготавливаю заголовки",i,len(queue))
                    try:
                        def title_model():
                            nonlocal model
                            if model is None and editor.analysis_config()[2]:
                                model = job.create_editor()
                            return model
                        existing = clip.get("overlay_title") or {}
                        if not (state.get("recovery_cache_only") and existing.get("text")
                                and existing.get("bounds") == [clip["start"], clip["end"]]):
                            clip["overlay_title"] = worker.prepare_public_title(clip,title_model,used)
                        if state.get("youtube_url") and not state.get("manual_mode"):
                            clip["overlay_title"] = chapter_title(clip, clip["overlay_title"])
                        used.add(clip["overlay_title"]["text"].casefold())
                        clip.pop("title_error",None)
                    except BudgetExceeded as error:
                        blocked = error
                        clip["title_error"] = f"Заголовок ещё не подготовлен. {error}"
                    except (RiverUncertain, RiverUnavailable) as error:
                        clip["title_error"] = str(error)
                        if isinstance(error, RiverUncertain):
                            if not worker.read().get("river_uncertain"):
                                worker.update(river_uncertain=error.pending)
                        else:
                            worker.defer_river_dependency(error)
                    except RiverAnalysisStop as error:
                        blocked = error
                        break
                    except EditError as error:
                        clip["title_error"] = str(error)
                    worker.update(clips=state["clips"])
            finally:
                if model:
                    model.close()
        if state["auto_stage"] == "analysis":
            if not state.get("manual_mode"):
                worker.analyze()
            state = job.read()
            if state.get("analysis_mode") == "stories" and not state.get("manual_mode"):
                parts = state["story_map"]["parts"]
                saved = {clip["story_id"]: clip for clip in state["clips"] if clip.get("story_id")}
                clips = []
                from .twitch_editor import stable_id
                for row in parts:
                    decision = row.get("decision")
                    if decision == "rejected" or (decision != "approved" and not (
                            row["category"] == "recommended" and row.get("narrative", {}).get("status") == "VERIFIED")):
                        continue
                    old = saved.get(row["story_id"])
                    if old and (old["start"], old["end"]) == (row["start"], row["end"]):
                        clips.append(dict(old, selected=True) if decision == "approved" else old)
                    else:
                        clip = story_clip(state, row)
                        clip["id"] = stable_id(["automatic-story", clip["story_id"], clip["start"], clip["end"]])
                        clips.append(clip)
                worker.update(clips=clips)
            if state.get("review_before_preparation"):
                job.update(status="review", auto_stage="review", progress=None, error=None,
                           production_status="awaiting_selection", provider_retry=None)
                return
            state = worker.update(auto_stage="script")
        if state.get("studio_finalize"):
            reopen_audio_checks(state["clips"], focus)
            worker.update(clips=state["clips"])
        if (blocked is None or state.get("studio_finalize")) and job.read()["auto_stage"] == "script":
            try:
                if state.get("dubbing") and any(c["selected"] for c in job.read()["clips"]):
                    if state.get("auto_retry_clip"):
                        worker.update(translation_focus=state["auto_retry_clip"])
                    worker.script()
            except BudgetExceeded as error:
                blocked = error
            except RiverAnalysisStop as error:
                if not state.get("batch_editorial_titles") and not state.get("studio_finalize"):
                    raise
                blocked = error
            if blocked is None:
                worker.update(auto_stage="preview")
        if ((blocked is None or type(blocked) is BudgetExceeded or state.get("studio_finalize"))
                and job.read()["auto_stage"] in {"script", "preview"}):
            worker.defer_paid_dub_repairs = bool(state.get("studio_finalize"))
            try:
                blocked = preview_selected(worker) or blocked
            finally:
                worker.defer_paid_dub_repairs = False
            if blocked is None:
                worker.update(auto_stage="recovery" if state.get("studio_finalize") else "export")
        if state.get("studio_finalize") and not state.get("prepare_defer_export"):
            current, ready_files = publish_ready(worker)
            if ready_files:
                worker.update(files=list(dict.fromkeys([*(current.get("files") or []), *ready_files.values()])))
        if (blocked is None and job.read()["auto_stage"] == "recovery"
                or blocked is not None and state.get("studio_finalize")
                and job.read()["auto_stage"] in {"script", "preview", "recovery"}):
            current = job.read()
            retry = {clip["id"] for clip in current["clips"]
                     if (focus is None or clip["id"] in focus) and clip["selected"]
                     and clip.get("tts_issues") and not worker.exportable_preview(current, clip)}
            if retry:
                worker.progress("Автоматически исправляем проблемные реплики", 0, len(retry))
                reopen_audio_checks(current["clips"], retry)
                worker.update(clips=current["clips"])
                blocked = preview_selected(worker, only=retry) or blocked
            if blocked is None:
                worker.update(auto_stage="export")
        provider_retry = None
        fish_retry = budget.provider_stops.get("Fish Audio")
        if type(blocked) is not BudgetExceeded and isinstance(fish_retry, FishUnavailable):
            provider_retry = ("fish", str(fish_retry), fish_retry.retry_at)
        elif isinstance(blocked, ProviderBalanceExhausted) and blocked.provider:
            kind = "fish" if blocked.provider == "Fish Audio" else "river"
            provider_retry = (kind, str(blocked), time() + 300)
        if focus is not None and state.get("prepare_defer_export"):
            current = job.read()
            ready = {c["id"] for c in current["clips"] if c["id"] in focus and c["selected"]
                     and not c.get("dub_gaps") and not c.get("manual_error")
                     and worker.exportable_preview(current, c)}
            deferred = current.get("river_deferred")
            if blocked is not None or deferred:
                if provider_retry:
                    kind, reason, retry_at = provider_retry
                    job.defer_retry(kind, reason, not_before=retry_at, auto_stage="script")
                    return
                safe_retry = (job.read().get("river_deferred_until") or worker.river_state.safe_retry_at()
                              if deferred or isinstance(blocked, RiverUnavailable) else None)
                if safe_retry is not None and not isinstance(blocked, BudgetExceeded):
                    job.defer_retry("river", deferred or str(blocked), not_before=safe_retry, auto_stage="script")
                else:
                    job.update(status="paused", error=deferred or str(blocked), progress=None,
                               production_status="waiting_for_resources" if type(blocked) is BudgetExceeded else "unresolved")
                return
            issues = [row for row in current.get("auto_issues", []) if row["id"] not in focus]
            issues.extend(dict(id=c["id"], title=c["title"], status="NEEDS_ATTENTION",
                               reason=c.get("manual_error") or "Звук требует проверки.")
                          for c in current["clips"] if c["id"] in focus and c["id"] not in ready)
            job.update(status="preview" if ready else "review", auto_stage="finished",
                       production_status="prepared" if ready and not issues else "partial_result" if ready else "unresolved",
                       studio_finalize=False, repair_delivery=False, provider_retry=None,
                       auto_issues=issues, progress=None, prepare_focus_ids=None, auto_retry_clip=None,
                       export_focus_ids=None, error=f"Требуют внимания: {len(issues)}" if issues else None)
            return
        pending = job.read().get("river_uncertain")
        if pending and blocked is None:
            # Old ledger entries can remain ambiguous after a different validated path
            # supplied the result. Surface only an active dependency as a blocker.
            uncertainty = RiverUncertain(pending, pending.get("error_type"))
            relevant = not pending.get("request_id") or any(
                c.get("selected") and str(c.get("manual_error", "")).startswith(str(uncertainty))
                for c in job.read()["clips"])
            if relevant:
                blocked = uncertainty
            else:
                worker.update(river_uncertain=None)
                pending = None
        deferred = job.read().get("river_deferred")
        if deferred and blocked is None:
            blocked = RiverAnalysisStop(deferred)
        if (state.get("studio_finalize") and (isinstance(blocked, ProviderBalanceExhausted)
                or isinstance(blocked, RiverUncertain) and local_pending is None)):
            # A dispatch can remain unresolved while other clips finish using
            # existing translations and takes. Keep the confirmation intact.
            current = worker.read()
            reopen_audio_checks(current["clips"], set(focus or []))
            worker.update(reuse_translations_only=True, clips=current["clips"])
            try:
                worker.progress("Проверяем сохранённую озвучку", 0, len(focus or []))
                preview_selected(worker)
            finally:
                worker.update(reuse_translations_only=state.get("reuse_translations_only", False))
        state, exported = publish_ready(worker)
        already_exported = set()
        if state.get("studio_finalize"):
            manifest = (read_json(worker.output / "manifest.json") or {}).get("clips", {})
            selected = [clip for clip in state["clips"] if clip["selected"]]
            already_exported = {clip["id"] for clip in selected
                                if current_batch_export(worker, state, clip, manifest.get(clip["id"]))}
            if selected and len(already_exported) == len(selected):
                blocked = None
        files = (list(dict.fromkeys([*(state.get("files") or []), *exported.values()]))
                 if focus is not None or already_exported else list(exported.values()))
        issues = ([row for row in state.get("auto_issues", [])
                   if row["id"] not in focus and row["id"] not in already_exported] if focus is not None else
                  [dict(id=row["story_id"], title=row["title"], status="NEEDS_ATTENTION", reason=row["review_error"])
                   for row in state.get("story_map", {}).get("parts", []) if row.get("review_error")])
        if focus is None:
            issues.extend(state.get("analysis_failures", []))
        for clip in state["clips"]:
            if (not clip["selected"] or clip["id"] in exported or clip["id"] in already_exported
                    or (focus is not None and clip["id"] not in focus)):
                continue
            gaps = clip.get("dub_gaps")
            reason = clip.get("manual_error") or (f"Разрыв озвучки в интервалах {gaps}" if gaps
                                                  else "Клип не прошёл подготовку к экспорту.")
            status = "FAILED_QA" if gaps or clip["id"] in (state.get("export_focus_ids") or []) else "NEEDS_ATTENTION"
            issues.append(dict(id=clip["id"], title=clip["title"], status=status, reason=reason))
        if blocked is not None:
            if files and state.get("studio_finalize") and state.get("youtube_url"):
                from .tip_reels import finalize
                updates = finalize(worker)
                if updates:
                    worker.update(**updates)
            if (not provider_retry and isinstance(blocked, RiverUncertain)
                    and RiverUncertain.can_recover(blocked.pending) and state.get("source")):
                provider_retry = ("river", str(blocked), time())
            if provider_retry:
                kind, reason, retry_at = provider_retry
                job.defer_retry(kind, reason, not_before=retry_at,
                                auto_stage="script", files=files, auto_issues=issues, export_focus_ids=None,
                                reuse_translations_only=False, river_resume_stage=None)
                return
            safe_retry = (job.read().get("river_deferred_until") or worker.river_state.safe_retry_at()
                              if deferred or isinstance(blocked, RiverUnavailable) else None)
            if safe_retry is not None and not isinstance(blocked, BudgetExceeded):
                job.defer_retry("river", deferred or str(blocked), not_before=safe_retry,
                                auto_stage="script", files=files, auto_issues=issues, export_focus_ids=None,
                                reuse_translations_only=False, river_resume_stage=None)
                return
            reason = (str(RiverUncertain(pending, pending.get("error_type")))
                      if pending and not isinstance(blocked, BudgetExceeded)
                      else state.get("river_deferred") or str(blocked))
            job.update(status="paused", files=files, export_focus_ids=None,
                       production_status=("waiting_for_resources" if type(blocked) is BudgetExceeded
                                          else "partial_result" if files else "unresolved"),
                       error=reason, progress=None,
                       **({"auto_issues": issues} if state.get("studio_finalize") and focus is not None else {}),
                       **({"auto_stage": state.get("river_resume_stage") or "script",
                           "reuse_translations_only": False, "river_resume_stage": None} if local_pending else {}),
                       **({"river_uncertain": blocked.pending} if isinstance(blocked, RiverUncertain) else {}))
            return
        notice = f"Требуют внимания: {len(issues)}" if issues else None
        partial_result = False
        if state.get("studio_finalize") or state.get("batch_editorial_titles"):
            manifest = (read_json(worker.output / "manifest.json") or {}).get("clips", {})
            selected = [clip for clip in state["clips"] if clip["selected"]]
            ready = sum(bool(current_batch_export(worker,state,clip,manifest.get(clip["id"]))) for clip in selected)
            if ready < len(selected):
                partial_result = True
                notice = f"Готово {ready} из {len(selected)}. Требуют исправления: {len(selected)-ready}"
        if not files and not issues:
            notice = "Не найдено эпизодов, прошедших редакционную проверку."
        incomplete = bool(issues) or partial_result
        if incomplete:
            production_status = "partial_result" if files else "unresolved"
        else:
            production_status = "completed" if files else "no_candidates"
        queue_changes = {}
        queued = None
        if state.get("studio_finalize") and state.get("source") and job.source.is_file():
            from . import production_operations
            rows = production_operations.reconcile(dict(state, executed_recovery=worker.executed_recovery), issues, already_exported | exported.keys(), now=time())
            queued = production_operations.next_scheduled(rows)
            if issues and not queued:
                from .scene_edit import publish
                edits = publish(worker, {r["id"] for r in issues if focus is None or r["id"] in focus})
                if edits:
                    state = worker.read()
                    files = list(dict.fromkeys([*files, *state.get("files", [])]))
                    count = sum(r["status"] == "exported" for r in edits)
                    if count:
                        production_status = "partial_result"
                        notice = f"Отдельных монтажей: {count}. Исходные клипы сохранены."
                production_operations.save_previews(worker, state, issues)
            queue_changes = dict(production_operations=rows, recovery_operations=[], recovery_strategy=None)
        if not queued and files and state.get("studio_finalize") and state.get("youtube_url"):
            from .tip_reels import finalize
            queue_changes.update(finalize(worker))
            if queue_changes.get("tip_reel_errors"):
                production_status, incomplete = "partial_result", True
                notice = (notice or "") + " Не удалось объединить часть советов. Отдельные ролики сохранены."
        stopped = bool(queued and job.pause_marker.exists())
        job.update(status="paused" if queued else "review" if incomplete else "done",
                   production_status="paused" if stopped else "recovery_queued" if queued else production_status, provider_retry=None,
                   auto_stage="recovery" if queued else "blocked" if incomplete and queue_changes else "finished",
                   export_focus_ids=None, auto_retry_clip=None,
                   auto_issues=issues, files=files, error=notice, progress=None, prepare_focus_ids=None,
                   **queue_changes,
                   **({"studio_finalize":False, "repair_delivery":False, "reuse_translations_only":False,
                       "studio_finalized":True, "prepare_progress":None} if state.get("studio_finalize") else {}))
    except BudgetExceeded as error:
        job.update(status="paused", error=str(error), progress=None, production_status=(
            "waiting_for_resources" if type(error) is BudgetExceeded else "unresolved"))
    finally:
        active_budget.reset(scope)
        assemble_dub_verification.reset(verification)
