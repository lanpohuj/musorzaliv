import unittest

from pipeline import dub_recovery, production_operations


class ProductionOperationsTests(unittest.TestCase):
    def test_only_dispatched_source_interval_consumes_a_strategy(self):
        from unittest.mock import Mock

        first = dict(source_start=2., source_end=3., reason="vad_without_asr")
        second = dict(source_start=4., source_end=5., reason="vad_without_asr")
        clip = dict(id="fixture", selected=True, start=1., end=8., asr_review=dict(intervals=[first, second]))
        state = dict(clips=[clip], dubbing=True)
        issues = [dict(id="fixture", reason="ASR")]
        rows = production_operations.reconcile(state, issues, set(), now=100)
        operations = [row for row in rows.values() if row["stage"] == "source_speech"]
        state.update(production_operations=rows, recovery_operations=[row["operation_id"] for row in operations],
                     recovery_strategy=operations[0]["next_action"])
        updated = production_operations.reconcile(state, issues, set(), now=101)
        self.assertEqual([updated[row["operation_id"]]["attempts"] for row in operations], [[], []])

        # Simulate the first handler returning and the second window never
        # being reached because a provider stopped the previous group.
        job = Mock()
        job.read.return_value = state
        job.update.side_effect = lambda **changes: state.update(changes)
        strategy = operations[0]["next_action"]
        production_operations.record_source_result(job, operations[0], strategy, "unresolved", {}, now=102)
        resumed = production_operations.reconcile(state, issues, set(), now=103)
        self.assertEqual(resumed[operations[0]["operation_id"]]["next_action"], "check_stereo_channels")
        self.assertEqual(resumed[operations[1]["operation_id"]]["next_action"], strategy)
        self.assertEqual(resumed[operations[1]["operation_id"]]["attempts"], [])

    def test_source_strategy_unavailable_is_distinct_from_attempted(self):
        from unittest.mock import Mock

        clip = dict(id="fixture", selected=True, start=1., end=8., asr_review=dict(
            intervals=[dict(source_start=2., source_end=3., reason="vad_without_asr")]))
        state = dict(clips=[clip], dubbing=True)
        issues = [dict(id="fixture", reason="ASR")]
        state["production_operations"] = production_operations.reconcile(state, issues, set(), now=100)
        row = production_operations.next_due(state["production_operations"], 100)
        state["recovery_operations"] = [row["operation_id"]]
        job = Mock()
        job.read.return_value = state
        job.update.side_effect = lambda **changes: state.update(changes)
        production_operations.record_source_result(job, row, row["next_action"], "waiting_resource",
                                                   dict(reason="missing_model"), now=101)
        persisted = production_operations.reconcile(state, issues, set(), now=102)[row["operation_id"]]
        self.assertEqual(persisted["attempts"], [])
        self.assertFalse(persisted["unavailable_strategies"][row["next_action"]]["executed"])
        self.assertEqual(persisted["next_action"], "check_stereo_channels")

    def test_consumed_source_attempt_and_revised_transcript_are_committed_together(self):
        from unittest.mock import Mock

        clip = dict(id="fixture", selected=True, start=1., end=8., asr_review=dict(
            intervals=[dict(source_start=2., source_end=3., reason="vad_without_asr")]))
        state = dict(clips=[clip], dubbing=True)
        state["production_operations"] = production_operations.reconcile(
            state, [dict(id="fixture", reason="ASR")], set(), now=100)
        row = production_operations.next_due(state["production_operations"], 100)
        state["recovery_operations"] = [row["operation_id"]]
        job = Mock()
        job.read.return_value = state
        patch = dict(transcript_file="speech-verified.json", asr_review=dict(intervals=[]), scripted=False)
        production_operations.record_source_result(job, row, row["next_action"], "verified",
                                                   {}, now=101, clip_changes=patch)
        job.update.assert_called_once()
        update = job.update.call_args.kwargs
        self.assertEqual(update["clips"], [{**clip, **patch}])
        self.assertEqual(update["production_operations"][row["operation_id"]]["attempts"][0]["result"], "verified")

    def test_updated_handler_reopens_failed_strategy_without_resetting_other_attempts(self):
        interval = dict(source_start=2., source_end=3., reason="vad_without_asr")
        clip = dict(id="fixture", selected=True, start=1., end=8., asr_review=dict(intervals=[interval]))
        state = dict(clips=[clip], dubbing=True)
        issues = [dict(id="fixture", reason="ASR")]
        state["production_operations"] = production_operations.reconcile(state, issues, set(), now=100)
        row = production_operations.next_due(state["production_operations"], 100)
        failed = "fuse_timed_words_v1"
        row["attempts"] = [dict(strategy=kind, result="retryable_failure" if kind == failed else "unresolved")
                           for kind in production_operations.SOURCE_STRATEGIES]
        row["retryable_failures"] = {failed: 2}
        updated = production_operations.reconcile(state, issues, set(), now=110)[row["operation_id"]]
        self.assertEqual(updated["remaining_strategies"], [failed])
        self.assertEqual(updated["attempts"], row["attempts"])
        self.assertNotIn(failed, updated["retryable_failures"])

    def test_future_source_operation_remains_scheduled(self):
        rows = {
            "later": dict(status="queued", next_retry_at=110),
            "first": dict(status="queued", next_retry_at=105),
            "blocked": dict(status="blocked", next_retry_at=None),
        }
        self.assertIsNone(production_operations.next_due(rows, 100))
        self.assertEqual(production_operations.next_scheduled(rows), rows["first"])

        interval = dict(source_start=2., source_end=3., reason="vad_without_asr")
        clip = dict(id="fixture", selected=True, start=1., end=8., asr_review=dict(intervals=[interval]))
        state = dict(clips=[clip], dubbing=True)
        issues = [dict(id="fixture", reason="ASR")]
        state["production_operations"] = production_operations.reconcile(state, issues, set(), now=100)
        due = production_operations.next_due(state["production_operations"], 100)
        due["next_retry_at"] = 115
        updated = production_operations.reconcile(state, issues, set(), now=102)
        self.assertIsNone(production_operations.next_due(updated, 102))
        self.assertEqual(production_operations.next_scheduled(updated)["next_retry_at"], 115)

    def test_processed_audio_variants_have_distinct_samples_and_cache_identity(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from pipeline import source_acoustics as acoustic, twitch_media as media
        from pipeline.speech_integrity import source_hash

        with TemporaryDirectory() as directory:
            folder = Path(directory)
            track = folder / "stereo.wav"
            media.ffmpeg("-f", "lavfi", "-i", "aevalsrc=0.2*sin(2*PI*440*t)|0.1*sin(2*PI*670*t):d=2",
                         "-c:a", "pcm_s16le", str(track))
            fingerprint = source_hash(track)
            left, right, mid, side = acoustic.VARIANTS["check_stereo_channels"]
            artifacts = [acoustic.audio_variant(track, folder, fingerprint, .15, 1.55, variant)
                         for variant in (left, right, mid, side)]
            self.assertEqual(len({path for path, _ in artifacts}), 4)
            self.assertEqual(len({proof["audio_sha256"] for _, proof in artifacts}), 4)
            self.assertTrue(all(proof["bounds"] == [.15, 1.55] for _, proof in artifacts))

    def test_recovered_subset_keeps_existing_words_and_unaccounted_spans(self):
        from pipeline import asr_review as asr

        prior = dict(start=.1, end=.7, text="Prior words")
        issue = dict(source_start=11., source_end=13., reason="vad_without_asr")
        review = dict(intervals=[issue], status="uncertain")
        original = asr.SpeechRows([prior], review)
        word_rows = [dict(words=[dict(word="Go", start=1.3, end=1.5, probability=.96),
                               dict(word="now", start=1.5, end=1.85, probability=.97)])]
        primary = asr.SpeechRows(word_rows, dict(vad_spans=[[11.2, 12.1]]))
        alternate = asr.SpeechRows(word_rows, dict(vad_spans=[[11.2, 12.1]]))
        result = asr.corroborated_timed_subset(original, primary, alternate, 10., 10., 11., 13.)
        self.assertEqual(result[0], prior)
        self.assertEqual(result[1]["text"], "Go now")
        self.assertEqual([(x["source_start"], x["source_end"]) for x in result.review["intervals"]],
                         [(11., 11.3), (11.85, 13.)])
        self.assertEqual(original.review["intervals"], [issue])
        captions = [dict(word="Go", source_video_s=11.31), dict(word="now", source_video_s=11.52)]
        no_read = asr.SpeechRows([], dict(vad_spans=[]))
        self.assertIsNotNone(asr.corroborated_timed_subset(
            original, no_read, alternate, 10., 10., 11., 13., source_captions=captions))
        captions[1]["source_video_s"] = 12.5
        self.assertIsNone(asr.corroborated_timed_subset(
            original, no_read, alternate, 10., 10., 11., 13., source_captions=captions))

    def test_source_pronunciation_requires_same_entity_in_local_and_caption_context(self):
        source = "I will visit Zorivan to buy tools."
        translated = "Я зайду в «Зориван» за инструментами."
        evidence = dub_recovery.source_bound_entity(source, translated, [source, source], source,
                                                    ["Я зайду в Zorivan за инструментами."])
        self.assertEqual(evidence["source_spelling"], "Zorivan")
        self.assertIsNone(dub_recovery.source_bound_entity(
            source, translated, [source, source.replace("Zorivan", "Gorivan")], source, [source]))

    def test_zipformer_correspondence_requires_same_timed_phrase(self):
        from pipeline.source_acoustics import corroborating_zip_timing

        expected = [dict(words=[dict(word="Close", start=1.1, probability=.9),
                                dict(word="the", start=1.43, probability=.9),
                                dict(word="door", start=1.66, probability=.9)])]
        aligned = dict(words=[dict(word="close", start=.1), dict(word="the", start=.43),
                              dict(word="door", start=.66)])
        self.assertTrue(corroborating_zip_timing(aligned, expected, 1., 1., 2.))
        self.assertFalse(corroborating_zip_timing(aligned, expected, 1.8, 1., 2.))
        aligned["words"][-1]["word"] = "window"
        self.assertFalse(corroborating_zip_timing(aligned, expected, 1., 1., 2.))

    def test_distinct_recovery_is_queued_and_then_exhausted(self):
        clip = {"id": "fixture", "selected": True, "start": 1., "end": 8., "scripted": True,
                "manual_error": "Акустическая проверка"}
        issue = {"id": "fixture", "reason": clip["manual_error"]}
        state = {"clips": [clip], "dubbing": True}
        rows = production_operations.reconcile(state, [issue], set(), now=100)
        due = production_operations.next_due(rows, 100)
        self.assertEqual(due["stage"], "render")
        self.assertEqual(due["status"], "queued")
        state.update(production_operations=rows, recovery_operation=due["operation_id"],
                     executed_recovery={due["operation_id"]: due["next_action"]})
        exhausted = production_operations.reconcile(state, [issue], set(), now=101)
        self.assertIsNone(production_operations.next_due(exhausted, 101))
        self.assertTrue(next(iter(exhausted.values()))["terminal_reason"])

    def test_audio_partitions_preserve_every_token(self):
        text = "Нельзя регистрировать ни самолёты, ни лодки. Но доступны два самолёта. Первый принадлежит Питу."
        parts = dub_recovery.semantic_delivery_parts(text)
        self.assertEqual(len(parts), 3)
        self.assertEqual(" ".join(parts), text)

    def test_source_review_creates_dependencies_for_each_interval(self):
        clip = {"id": "fixture", "selected": True, "start": 1., "end": 8.,
                "asr_review": {"intervals": [{"source_start": 2., "source_end": 3., "reason": "unconfirmed_retry"},
                                            {"source_start": 4., "source_end": 5., "reason": "vad_without_asr"}]}}
        rows = production_operations.reconcile({"clips": [clip]}, [{"id": "fixture", "reason": "ASR"}], set(), now=100)
        self.assertEqual(sum(r["stage"] == "source_speech" and r["segment_id"] is not None for r in rows.values()), 2)
        translation = next(r for r in rows.values() if r["stage"] == "translation")
        self.assertEqual(translation["status"], "waiting_dependency")

    def test_caption_evidence_requires_contiguous_words_and_keeps_rest_of_gap(self):
        from pipeline import asr_review as asr

        issue = dict(source_start=11., source_end=12.6, reason="vad_without_asr")
        original = asr.SpeechRows([], dict(status="uncertain", intervals=[issue], attempts=1))
        primary = asr.SpeechRows([], dict(intervals=[dict(issue, alternatives=["Go now"])]))
        alternate = asr.SpeechRows([], dict(intervals=[]))
        cloud = [dict(text="Go", start=1.02, end=1.28), dict(text="now", start=1.30, end=1.91)]
        captions = [dict(word="Go", source_video_s=11.05), dict(word="now", source_video_s=11.38)]
        recovered = asr.cross_checked_cloud_words(original, primary, alternate, cloud, 10., 10., 11., 12.6,
                                                  source_captions=captions)
        self.assertEqual(recovered[0]["text"], "Go now")
        self.assertEqual(recovered.review["intervals"][0]["source_start"], 11.91)
        captions[1]["source_video_s"] = 15
        self.assertIsNone(asr.cross_checked_cloud_words(original, primary, alternate, cloud, 10., 10., 11., 12.6,
                                                        source_captions=captions))

    def test_local_render_failure_resumes_after_restart_to_one_valid_mp4(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch

        from pipeline import twitch_media as media
        from pipeline.twitch_web import curated_clip
        from pipeline.twitch_workflow import Jobs

        with TemporaryDirectory() as directory:
            root = Path(directory)
            manager = Jobs(root / "jobs", root / "out")
            job = manager.create("", "Fixture", dubbing=False, overlay_mode="title_only")
            source = job.folder / "source.mp4"
            media.ffmpeg("-f", "lavfi", "-i", "testsrc2=size=256x144:rate=30", "-t", "2",
                         "-c:v", "libx264", str(source))
            job.update(source=source.name)
            job.prepare_source()
            clip = curated_clip(job.read(), 0., 2., "Конкретный сюжет")
            clip.update(camera_mode="off", selected=True, overlay_title=dict(
                bounds=[0., 2.], origin="manual", text="Конкретный сюжет"))
            job.update(clips=[clip], status="review")
            original = media.render
            failures = []

            def render(*args, **kwargs):
                if not kwargs.get("preview") and not failures:
                    failures.append("render")
                    raise media.EditError("Temporary local renderer failure")
                return original(*args, **kwargs)

            with patch.object(media, "render", side_effect=render):
                manager.start(job, "assemble", changes=dict(
                    studio_finalize=True, repair_delivery=True, prepare_focus_ids=[clip["id"]], auto_stage="script"))
                manager.worker.shutdown(wait=True)
                self.assertEqual(job.read()["production_status"], "recovery_queued")
                manager.close()
                restarted = Jobs(root / "jobs", root / "out")
                self.addCleanup(restarted.close)
                restarted.recover()
                restarted.resume_due()
                restarted.resume_due()
                restarted.worker.shutdown(wait=True)
            self.assertEqual(job.read()["status"], "done")
            (output,) = tuple(job.output.glob("*.mp4"))
            media.verify_export(output, (1080, 1920), 2.)
            self.assertTrue(all(row["status"] == "complete"
                                for row in job.read()["production_operations"].values()))

    def test_preliminary_render_for_legacy_appearance_does_not_publish_as_final(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from pipeline import twitch_media as media
        from pipeline.twitch_editor import read_json
        from pipeline.twitch_web import curated_clip
        from pipeline.twitch_workflow import Jobs

        with TemporaryDirectory() as directory:
            root = Path(directory)
            manager = Jobs(root / "jobs", root / "out")
            self.addCleanup(manager.close)
            job = manager.create("", "Fixture", dubbing=True)
            source = job.folder / "source.mp4"
            media.ffmpeg("-f", "lavfi", "-i", "testsrc2=size=256x144:rate=30", "-f", "lavfi", "-i",
                         "sine=frequency=440:sample_rate=48000", "-t", "2", "-c:v", "libx264", str(source))
            job.update(source=source.name)
            job.prepare_source()
            clip = curated_clip(job.read(), 0., 2., "Конкретный сюжет")
            clip.update(camera_mode="off", selected=True)
            state = job.update(clips=[clip])
            production_operations.save_previews(job, state, [{"id": clip["id"], "reason": "Dub not verified"}])
            preview = job.output / "preliminary"
            row = read_json(preview / "manifest.json")[clip["id"]]
            self.assertEqual(row["audio"], "source")
            self.assertEqual(row["technical_qa"], "passed")
            self.assertGreater(row["overlay_qa"]["title_events"], 0)
            self.assertFalse(list(job.output.glob("*.mp4")))
            media.verify_export(preview / row["file"], (1080, 1920), 2.)

    def test_interrupted_operation_is_waiting_or_blocked_with_reason(self):
        base = {"status": "paused", "production_operations": {"op": {"status": "running"}},
                "recovery_operations": ["op"]}
        deferred = dict(base, provider_retry={"next_retry_at": 42})
        waiting = production_operations.stopped_operations(deferred)["production_operations"]["op"]
        self.assertEqual((waiting["status"], waiting["next_retry_at"]), ("waiting_provider", 42))
        failed = dict(base, status="failed", error="Corrupt cached audio")
        blocked = production_operations.stopped_operations(failed)["production_operations"]["op"]
        self.assertEqual((blocked["status"], blocked["terminal_reason"]), ("blocked", failed["error"]))

    def test_atomic_claims_keep_numeric_facts_and_require_explicit_negation(self):
        original = "В GTA 6 нельзя зарегистрировать ни лодку, ни самолёт. Доступны два."
        self.assertTrue(dub_recovery.same_atomic_facts(
            original, "В GTA 6 лодку не зарегистрировать. Самолёт тоже нельзя зарегистрировать. Доступны два."))
        self.assertFalse(dub_recovery.same_atomic_facts(
            original, "В GTA 6 лодку можно зарегистрировать. Самолёт тоже можно зарегистрировать. Доступны два."))
        self.assertFalse(dub_recovery.same_atomic_facts(
            original, "В GTA 6 лодку не зарегистрировать. Самолёт тоже нельзя зарегистрировать. Доступны три."))

    def test_coordinated_negative_can_be_split_without_losing_its_scope(self):
        original = "Одна из проблем GTA 6: нельзя зарегистрировать ни самолёты, ни лодки. Наверное, доступны два самолёта."
        revised = dub_recovery.split_coordinated_negative(original)
        self.assertEqual(revised, "Одна из проблем GTA 6: нельзя зарегистрировать самолёты. Лодки тоже нельзя зарегистрировать. Наверное, доступны два самолёта.")
        self.assertTrue(dub_recovery.same_atomic_facts(original, revised))
        self.assertIsNone(dub_recovery.split_coordinated_negative("Ни одна из них не готова."))

    def test_verified_pronunciation_is_reused_only_for_same_source_name(self):
        source = "Jason's gonado is still available."
        current = "«Гонадо» Джейсона ещё доступна."
        prior = [("Go downtown in Jason's gonado.", "Поезжай в центр на «Ганадо» Джейсона.")]
        self.assertEqual(dub_recovery.shared_verified_name(source, current, prior), "«Ганадо» Джейсона ещё доступна.")
        self.assertIsNone(dub_recovery.shared_verified_name("Jason's other car is still available.", current, prior))
