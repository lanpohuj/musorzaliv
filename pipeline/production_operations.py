"""Persistent recovery records for the native Studio worker."""

from .twitch_editor import stable_id


STRATEGIES = {
    "source_speech": "corroborate_timed_source_evidence",
    "translation": "audit_existing_translation_with_context",
    "dub": "verify_semantic_parts_and_cached_dub",
    "render": "retry_local_render_from_verified_inputs",
}
SOURCE_STRATEGIES = (
    "corroborate_timed_source_evidence",
    "check_stereo_channels",
    "denoise_speech_band",
    "enhance_center_dialogue",
    "separate_vocals_and_effects",
    "corroborate_with_zipformer",
    "align_source_captions_to_processed_speech",
    "fuse_timed_words_v1",
    "align_timed_decoder_hypotheses_v1",
)
SOURCE_HANDLER_REVISIONS = {"fuse_timed_words_v1": 2, "align_timed_decoder_hypotheses_v1": 2}


def current_attempt(attempt):
    revision = SOURCE_HANDLER_REVISIONS.get(attempt["strategy"])
    if revision is None or attempt["result"] not in {"retryable_failure", "unresolved", "not_applicable"}:
        return True
    # Legacy successes have no known revision. Only invalidate known stale measurements.
    return attempt.get("handler_revision", None if attempt["result"] == "retryable_failure" else revision) == revision


def executed(state, clip_id, stage, *, source_s=None):
    """Called only by a handler that processed this clip or specific turn."""
    records = state.get("production_operations", {})
    return {key: records[key]["next_action"] for key in state.get("recovery_operations", [])
            if key in records and records[key]["clip_id"] == clip_id and records[key]["stage"] == stage
            and (source_s is None or (records[key]["evidence"].get("segment")
                 or records[key]["evidence"].get("source_bounds") or [None])[0] == source_s)}


def source_dependency(issue, lo, hi):
    """A truncated hypothesis can change the meaning of the following turn."""
    end = issue["source_end"]
    context = issue.get("context_alternative", "").rstrip()
    recovered = issue.get("recovered_continuation")
    covered = recovered and end == lo == recovered[0] and hi >= recovered[1]
    if not covered and (context.endswith(("-", "–", "—", "…", "...")) or "*" in context.split(" ")[-1]):
        end += .12
    return any(a < hi and (end if b == issue["source_end"] else b) > lo
               for a, b in issue.get("residual_spans") or [(issue["source_start"], issue["source_end"])])


PARTIAL_HANDLER = "independent-dub-v3"


def independent_blocks(records, state, clip, intervals, *, now):
    """Route ready blocks to the regular script/preview worker, even under source review."""
    from .automation import FISH_RATES
    from .twitch_editor import FISH_MODEL
    from .translation_coverage import dependent_fragment
    audio = clip.get("block_audio") or {}
    turns = {turn.get("translation_id"): turn for turn in clip.get("turns", [])}
    local = bool(state.get("recovery_cache_only"))
    keys = []
    for block in clip.get("translation_blocks", []):
        bid = block["id"]
        lo, hi = (round(clip["start"] + block[k], 3) for k in ("start", "end"))
        deps = [key for key, issue in zip(intervals, clip["asr_review"]["intervals"], strict=True)
                if source_dependency(issue, lo, hi)]
        translated = block["coverage_status"] in {"equivalent", "human_verified"}
        receipt = audio.get(bid, {})
        turn = turns.get(bid, {})
        for stage in ("translation", "dub"):
            dub = stage == "dub"
            key = stable_id([clip["id"], "block", bid, stage])
            previous = records.get(key, {})
            identity = stable_id([clip.get("source_sha256"), lo, hi, block.get("source_text"),
                                  block.get("adapted_text"), state.get("voices") if dub else None,
                                  state.get("dub_style"), PARTIAL_HANDLER, local, block.get("timing_status"),
                                  block.get("verified_source_text")])
            done = translated and (not dub or receipt.get("status") == "verified")
            waiting = any(records[k]["status"] != "complete" for k in deps)
            action = "prepare_confirmed_audio" if dub else "audit_existing_translation_with_context"
            attempts = list(receipt.get("attempts") or []) if dub else list(previous.get("attempts") or [])
            if not dub and (state.get("executed_recovery") or {}).get(key) == action:
                attempts.append(dict(strategy=action, completed_at=now, executed=True, input_revision=identity,
                                     result="verified" if done else "unresolved"))
            reason = None
            unreached = None
            if not done and not waiting:
                if previous.get("input_identity") == identity:
                    unreached = previous.get("unreached_reason")
                    if key in (state.get("recovery_operations") or []) and not (
                            (state.get("executed_recovery") or {}).get(key) == action
                            or dub and receipt.get("status") in {"unavailable", "uncertain_charge"}
                            or dub and receipt.get("handler") == PARTIAL_HANDLER and (
                                local or receipt.get("paid_review_complete"))):
                        unreached = clip.get("manual_error") or "no_eligible_input"
                if unreached:
                    reason = unreached
                elif not dub:
                    if local:
                        reason = "local_recovery_only"
                    elif block.get("manual_text"):
                        reason = "manual_translation_review"
                    elif any(row.get("input_revision") == identity for row in attempts):
                        reason = block.get("reason") or "translation_audit_exhausted"
                elif dependent_fragment(block):
                    reason = "needs_phrase_context"
                elif receipt.get("status") == "uncertain_charge":
                    reason = "uncertain_charge"
                elif not (state.get("voices") or {}).get(turn.get("role")):
                    reason = "voice_or_turn_missing"
                elif block.get("timing_status") not in {"ready", "tts_review", "rechecking_audio"}:
                    reason = block.get("timing_status") or "source_timing"
                elif receipt.get("handler") == PARTIAL_HANDLER and (
                        local or receipt.get("paid_review_complete") or receipt.get("status") == "unavailable"):
                    reason = receipt.get("reason") or "verification_exhausted"
            status = "waiting_dependency" if waiting else "complete" if done else "blocked" if reason else "queued"
            lifecycle = ({"queued":"TTS_QUEUED", "complete":"TTS_VERIFIED", "blocked":"TTS_BLOCKED_WITH_REASON"}
                         .get(status, "waiting_dependency") if dub else "TRANSLATION_READY" if done else status)
            estimate = None
            if dub and turn and not done:
                prefix = f"[{turn['emotion']}] " if turn.get("emotion", "neutral") != "neutral" else ""
                estimate = 0. if local else len((prefix + turn["russian"]).encode())*FISH_RATES[FISH_MODEL]/1e6
            records[key] = dict(operation_id=key, stage=stage, clip_id=clip["id"], segment_id=bid,
                input_identity=identity, dependencies=deps, next_action=action if status == "queued" else None,
                next_retry_at=now if status == "queued" else None, attempts=attempts, lifecycle=lifecycle,
                status=status, handler=action, handler_revision=PARTIAL_HANDLER, unreached_reason=unreached,
                artifact_identity=receipt.get("sha256") if dub else identity if translated else None,
                evidence=dict(source_bounds=[lo, hi], time_reference="source_video_s",
                              input_revision=receipt.get("input_revision") if dub else identity),
                provider="Fish Audio" if dub else "River", estimated_cost=estimate,
                requests=receipt.get("requests", []) if dub else [], terminal_reason=reason)
            deps = [key]
        keys.append(key)
    return keys


def source_operation(state, clip_id):
    records = state.get("production_operations") or {}
    return next((records[key] for key in state.get("recovery_operations") or ()
                 if key in records and records[key]["clip_id"] == clip_id
                 and records[key]["stage"] == "source_speech"), None)


def record_source_result(job, operation, strategy, result, evidence, *, now, clip_changes=None):
    """Commit evidence only for the interval whose handler returned."""
    state = job.read()
    rows = state["production_operations"]
    key = operation["operation_id"]
    row = rows[key]
    if key not in (state.get("recovery_operations") or ()) or strategy != row["next_action"]:
        return
    if any(item["strategy"] == strategy and current_attempt(item) for item in row.get("attempts", [])):
        return
    attempt = dict(strategy=strategy, result=result, completed_at=now, evidence=evidence,
                   handler_revision=SOURCE_HANDLER_REVISIONS.get(strategy, 1),
                   executed=result not in {"waiting_resource", "waiting_provider", "not_applicable"})
    if result in {"waiting_resource", "waiting_provider"}:
        unavailable = {**row.get("unavailable_strategies", {}), strategy: attempt}
        rows[key] = dict(row, unavailable_strategies=unavailable)
    elif result == "retryable_failure" and row.get("retryable_failures", {}).get(strategy, 0) < 2:
        failures = dict(row.get("retryable_failures", {}))
        failures[strategy] = failures.get(strategy, 0) + 1
        rows[key] = dict(row, retryable_failures=failures, last_failure=attempt,
                         next_retry_at=now+15*failures[strategy])
    else:
        rows[key] = dict(row, attempts=[*row.get("attempts", []), attempt],
                         artifact_identity=evidence.get("artifact_identity"))
    changes = {"production_operations": rows}
    if clip_changes:
        changes["clips"] = [{**clip, **clip_changes} if clip["id"] == row["clip_id"] else clip
                            for clip in state["clips"]]
    job.update(**changes)


def reconcile(state, issues, ready, *, now):
    """Keep completed evidence and schedule only distinct, unfinished recovery work."""
    previous_records = state.get("production_operations") or {}
    records = dict(previous_records)
    selected = {clip["id"]: clip for clip in state["clips"] if clip["selected"]}
    active = set(state.get("recovery_operations") or ())
    if state.get("recovery_operation"):
        active.add(state["recovery_operation"])
    tracked = {issue["id"]: issue for issue in issues if issue["id"] in selected}
    scope = state.get("prepare_focus_ids")
    current = set(selected) if scope is None else set(scope)
    for key, row in records.items():
        if row["clip_id"] in ready:
            records[key] = dict(row, status="complete", next_action=None, next_retry_at=None, terminal_reason=None)
        elif row["clip_id"] not in selected:
            records[key] = dict(row, status="cancelled", next_action=None, next_retry_at=None,
                                terminal_reason="clip_deselected")
        elif row["clip_id"] in current:
            records[key] = dict(row, status="superseded", next_action=None, next_retry_at=None,
                                terminal_reason="stage_or_evidence_changed")
    for clip_id, issue in tracked.items():
        if clip_id in ready or clip_id not in current:
            continue
        clip = selected[clip_id]
        source = (clip.get("asr_review") or {}).get("intervals", [])
        dub = clip.get("tts_issues") or []
        if source:
            stage, segments = "source_speech", source
        elif dub:
            stage, segments = "dub", dub
        elif state.get("dubbing") and not clip.get("scripted"):
            stage, segments = "translation", [None]
        else:
            stage, segments = "render", [None]
        strategy = STRATEGIES[stage]
        dependencies = []
        for segment in segments:
            segment_identity = ([segment.get("source_start", segment.get("source_s")),
                                 segment.get("source_end"), segment.get("semantic_ids")]
                                if segment else None)
            segment_id = stable_id(segment_identity) if segment_identity else None
            if stage == "source_speech":
                segment_id = segment.get("event_id") or segment_id
            identity = stable_id([state.get("editorial_source") or clip.get("source_sha256"),
                                  clip["start"], clip["end"], stage, segment_id,
                                  segment.get("expected") if segment else None,
                                  state.get("voices") if stage == "dub" else None])
            key = stable_id([clip_id, stage, identity])
            dependencies.append(key)
            previous = previous_records.get(key, {})
            attempts = list(previous.get("attempts", []))
            if stage == "source_speech":
                # Look up children by their full original identity. Never carry evidence
                # between sources, edits or model scopes merely because bounds match.
                imported = {a.get("imported_from") for a in attempts}
                for child in dict.fromkeys(segment.get("prior_event_ids", [])):
                    child_identity = stable_id([state.get("editorial_source") or clip.get("source_sha256"),
                                                clip["start"], clip["end"], stage, child, None, None])
                    child_key = stable_id([clip_id, stage, child_identity])
                    if child_key == key or child_key in imported:
                        continue
                    attempts.extend(dict(a, imported_from=child_key)
                                    for a in previous_records.get(child_key, {}).get("attempts", [])
                                    if not a.get("imported_from"))
            attempted = list(dict.fromkeys(item["strategy"] for item in attempts if current_attempt(item)))
            retryable_failures = dict(previous.get("retryable_failures", {}))
            last_failure = previous.get("last_failure") or {}
            for name in retryable_failures.copy():
                prior = next((item for item in reversed(attempts) if item["strategy"] == name), None)
                latest = last_failure if last_failure.get("strategy") == name else prior
                if latest and not current_attempt(latest):
                    retryable_failures.pop(name)
            active_strategy = state.get("recovery_strategy") or strategy
            ran = (state.get("executed_recovery") or {}).get(key) == active_strategy
            if stage != "source_speech" and key in active and ran and active_strategy not in attempted:
                attempts.append(dict(strategy=active_strategy, result="unresolved", executed=True, completed_at=now))
                attempted.append(active_strategy)
            strategies = list(SOURCE_STRATEGIES) if stage == "source_speech" else [strategy]
            if (stage == "source_speech" and segment.get("reason") == "vad_without_asr"
                    and segment["source_end"] - segment["source_start"] <= .7
                    and (clip.get("asr_review") or {}).get("language") == "en"):
                strategies.insert(0, "verify_cached_word_tail")
            if stage == "source_speech" and segment.get("origin") == "gap_second_read":
                # Already decoded in isolation. Compare against independent contextual evidence.
                strategies = ["fuse_timed_words_v1", "align_timed_decoder_hypotheses_v1"]
            if stage == "dub" and segment and len((segment.get("expected") or "").split()) >= 20:
                strategies.append("audit_and_synthesize_atomic_claims")
                from .dub_recovery import split_coordinated_negative
                if split_coordinated_negative(segment["expected"]):
                    strategies.append("split_identical_negative_predicate")
            if stage == "dub" and segment and "«" in (segment.get("expected") or ""):
                strategies.insert(0, "recheck_source_anchored_acoustics_v3")
                strategies.append("attest_name_against_verified_wav")
                strategies.append("verify_source_bound_pronunciation_v2")
                strategies.append("audit_contextual_entity_rephrase")
            unavailable = previous.get("unavailable_strategies", {})
            # An explicit resume can recheck capabilities without resetting performed attempts.
            if stage == "source_speech" and not active:
                unavailable = {}
            remaining = [name for name in strategies if name not in attempted and name not in unavailable]
            exhausted = not remaining
            records[key] = dict(operation_id=key, clip_id=clip_id, segment_id=segment_id, stage=stage,
                                input_identity=identity, artifact_identity=previous.get("artifact_identity"),
                                status=("waiting_resource" if unavailable else "blocked") if exhausted else "queued",
                                severity="requires_verification",
                                error_code=(segment or {}).get("reason") or stage,
                                attempts=attempts, attempted_strategies=attempted,
                                unavailable_strategies=unavailable,
                                retryable_failures=retryable_failures,
                                last_failure=previous.get("last_failure"),
                                remaining_strategies=remaining,
                                next_action=remaining[0] if remaining else None,
                                next_retry_at=None if exhausted else (
                                    previous["next_retry_at"] if previous.get("next_action") == remaining[0]
                                    and previous.get("next_retry_at") is not None else now),
                                provider=None, model=None, estimated_cost=None, actual_or_reserved_cost=None,
                                dependencies=[], evidence=dict(reason=issue["reason"], segment=segment_identity),
                                terminal_reason=("capability_unavailable" if unavailable
                                                 else "strategy_exhausted_without_verified_result") if exhausted else None)
            if stage != "source_speech" and key in active and not ran:
                records[key].update(status="blocked", terminal_reason="handler_not_reached",
                                    next_action=None, next_retry_at=None)
        block_keys = independent_blocks(records, state, clip, dependencies, now=now) if source else []
        stages = ("translation", "dub", "render", "publish")
        first = stages.index(stage)+1 if stage in stages else 0
        for dependent in stages[first:]:
            if dependent == "render":
                dependencies = [*dependencies, *block_keys]
            key = stable_id([clip_id, "dependency", dependent])
            records[key] = dict(operation_id=key, clip_id=clip_id, segment_id=None, stage=dependent,
                                status="waiting_dependency", dependencies=dependencies,
                                next_action=None, next_retry_at=None, terminal_reason=None)
            dependencies = [key]
    return records


def next_due(records, now):
    queued = next_scheduled(records)
    return queued if queued is not None and queued["next_retry_at"] <= now else None


def next_scheduled(records):
    return min((row for row in records.values()
                if row["status"] == "queued" and row["next_retry_at"] is not None),
               key=lambda row: row["next_retry_at"], default=None)


def stopped_operations(state):
    """Describe interrupted recovery without leaving a stale running operation."""
    rows = state.get("production_operations") or {}
    active = state.get("recovery_operations") or ()
    if not active or state["status"] not in {"paused", "failed"}:
        return {}
    retry = (state.get("provider_retry") or {}).get("next_retry_at")
    manually_paused = state.get("production_status") == "paused"
    status = "waiting_provider" if retry is not None else "paused" if manually_paused else "blocked"
    for key in active:
        row = rows.get(key)
        if row is not None:
            if row.get("handler") == "prepare_confirmed_audio":
                row = dict(row, lifecycle="TTS_WAITING_PROVIDER" if retry is not None else
                           "TTS_BLOCKED_WITH_REASON" if status == "blocked" else "paused")
            rows[key] = dict(row, status=status, next_retry_at=retry,
                             terminal_reason=(state.get("error") or "recovery_interrupted") if status == "blocked" else None)
    return {"production_operations": rows}


def limited_parts(state, clip, folder):
    """Use only intact verified takes, leaving all disputed spans in the source bed."""
    import wave
    from pathlib import Path
    from .speech_integrity import source_hash

    gaps = (clip.get("asr_review") or {}).get("intervals")
    if not state.get("allow_mixed_preview") or not gaps:
        return []
    parts = []
    for receipt in (clip.get("block_audio") or {}).values():
        name = receipt.get("wav", "")
        if receipt.get("status") != "verified" or not name.endswith(".wav") or Path(name).name != name:
            continue
        path = folder / name
        try:
            if path.is_symlink() or source_hash(path) != receipt.get("sha256"):
                continue
            with wave.open(str(path), "rb") as wav:
                duration = wav.getnframes()/wav.getframerate()
        except (OSError, EOFError, wave.Error, ZeroDivisionError):
            continue
        lo, hi = receipt["source_bounds"]
        lo = clip["start"] + receipt.get("clip_audio_start", lo-clip["start"])
        end = max(lo+duration, hi)
        if (lo < clip["start"] or end > clip["end"] or duration <= 0
                or any(source_dependency(row, lo, end) for row in gaps)):
            continue
        start = round(lo-clip["start"], 6)
        parts.append(dict(start=start, end=start+duration, path=path, sha256=receipt["sha256"]))
    parts.sort(key=lambda item: item["start"])
    if any(a["end"] > b["start"] for a, b in zip(parts, parts[1:])):
        return []
    return parts


def save_previews(worker, state, issues):
    """Save technically checked reference versions outside the final export folder."""
    from pathlib import Path
    from tempfile import TemporaryDirectory

    from . import twitch_media as media
    from .speech_integrity import source_hash, write_json
    from .studio_appearance import Appearance, effective
    from .twitch_editor import read_json

    if not state.get("dubbing") or not (state.get("source_info") or {}).get("audio"):
        return
    root = worker.output / "preliminary"
    selected = {clip["id"]: clip for clip in state["clips"] if clip["selected"]}
    candidates = [selected[issue["id"]] for issue in issues if issue["id"] in selected]
    if not candidates:
        return
    root.mkdir(parents=True, exist_ok=True)
    registry_path = root / "manifest.json"
    registry = read_json(registry_path) or {}
    fingerprint = source_hash(worker.source)
    for clip in candidates:
        appearance = effective(state, clip) or Appearance().model_dump()
        appearance = dict(appearance, title=dict(appearance["title"], timing="full"))
        key = stable_id([fingerprint, clip["id"], clip["start"], clip["end"], appearance, "source-audio-draft-v1"])
        parts = limited_parts(state, clip, worker.folder / clip["id"])
        spans = [(part["start"], part["end"]) for part in parts]
        if parts:
            key = stable_id([key, "mixed-preview-v1", spans, [part["sha256"] for part in parts]])
        name = f"{clip['id']}-{key}-preliminary.mp4"
        target = root / name
        if target.is_file() and registry.get(clip["id"], {}).get("sha256") == source_hash(target):
            continue
        try:
            with TemporaryDirectory(prefix="render-", dir=root) as temporary:
                work = Path(temporary)
                output = work / name
                overlay_qa = {}
                options = {}
                title = "ЧЕРНОВИК · ОРИГИНАЛЬНЫЙ ЗВУК"
                if parts:
                    title = "ЧЕРНОВИК · ЧАСТИЧНЫЙ ДУБЛЯЖ"
                    voice = work / "verified.wav"
                    media.voice_track(parts, clip["end"]-clip["start"], voice)
                    options.update(voice=voice, dialogue=dict(source_speech=spans))
                duration = media.render(worker.source, clip, True, work, output, appearance=appearance,
                                        title=title, overlay_qa=overlay_qa, **options)
                media.verify_export(output, (1080, 1920), duration)
                checksum = source_hash(output)
                output.replace(target)
        except (media.EditError, OSError) as error:
            registry[clip["id"]] = dict(status="render_failed", reason=str(error))
        else:
            registry[clip["id"]] = dict(status="preliminary", file=name, audio="mixed" if parts else "source",
                                       dubbed_clip_intervals=spans, fully_verified=False,
                                       source_start=clip["start"], source_end=clip["end"], duration=duration,
                                       technical_qa="passed", overlay_qa=overlay_qa, sha256=checksum)
        write_json(registry_path, registry)
