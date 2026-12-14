import tempfile
import unittest
from pathlib import Path

from pipeline import automation


class BudgetTests(unittest.TestCase):
    def test_restart_counts_pending_river_against_fish(self):
        with tempfile.TemporaryDirectory() as folder:
            budget = automation.Budget(Path(folder), .10)
            request = budget.reserve("River", .08)
            resumed = automation.Budget(Path(folder), .10)
            with self.assertRaises(automation.BudgetExceeded):
                resumed.reserve("Fish Audio", .03)
            budget.settle(request, .04)
            resumed.reserve("Fish Audio", .06)
            with self.assertRaises(automation.BudgetExceeded):
                budget.reserve("River", .01)


    def test_release_confirmed_rejections_but_keep_completed_charges(self):
        with tempfile.TemporaryDirectory() as folder:
            budget = automation.Budget(Path(folder), .10)
            rejected = budget.reserve("River", .07)
            budget.release(rejected)
            completed = budget.reserve("River", .10)
            budget.settle(completed, .08)
            with self.assertRaises(automation.BudgetExceeded):
                budget.reserve("Fish Audio", .03)
            budget.release(completed)
            self.assertEqual(budget.entries()[completed]["usd"], .08)


class StoryReviewTests(unittest.TestCase):
    def test_existing_take_review_is_retried_without_reopening_translation(self):
        from pipeline import translation_coverage as coverage
        block = {"coverage_status":"equivalent","timing_status":"tts_review"}
        self.assertTrue(automation.retryable_audio_review(block))
        self.assertFalse(automation.retryable_audio_review({**block,"coverage_status":"suspected"}))
        self.assertFalse(automation.retryable_audio_review({**block,"timing_status":"overlap"}))

    def test_studio_waits_for_explicit_preparation_after_analysis(self):
        from unittest.mock import patch
        from pipeline.twitch_workflow import Jobs, Job
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            jobs = Jobs(root/"jobs", root/"exports")
            self.addCleanup(jobs.close)
            job = jobs.create("", "Studio")
            job.update(status="automating", auto_stage="analysis", analysis_mode="highlights",
                       review_before_preparation=True)
            clips = [dict(id="1"*20, selected=True)]
            with (patch.object(Job, "analyze", lambda self: self.update(clips=clips)),
                  patch.object(Job, "script", side_effect=AssertionError("Paid preparation started")),
                  patch.object(automation, "preview_selected", side_effect=AssertionError("Preview started")),
                  patch.object(automation, "publish_ready", side_effect=AssertionError("Export started"))):
                automation.run(job)
            self.assertEqual(job.read()["status"], "review")
            self.assertEqual(job.read()["auto_stage"], "review")
            self.assertEqual(job.read()["clips"], clips)

    def test_studio_preparation_defers_export(self):
        from unittest.mock import patch
        from pipeline.twitch_workflow import Jobs, Job
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            jobs = Jobs(root/"jobs", root/"exports")
            self.addCleanup(jobs.close)
            job = jobs.create("", "Studio")
            clip = dict(id="1"*20, selected=True)
            job.update(status="automating", auto_stage="script", prepare_focus_ids=[clip["id"]],
                       clips=[clip], prepare_defer_export=True, dubbing=False)
            with (patch.object(automation, "preview_selected", return_value=None),
                  patch.object(Job, "exportable_preview", return_value=True),
                  patch.object(automation, "publish_ready", side_effect=AssertionError("Export started"))):
                automation.run(job)
            self.assertEqual(job.read()["status"], "preview")
            self.assertEqual(job.read().get("files", []), [])

    def test_bad_river_reply_stays_on_the_story_card(self):
        from unittest.mock import Mock, patch

        from pipeline import full_story, full_story_run
        from pipeline.twitch_river import InvalidRiverResponse, RIVER_MODEL

        evidence = dict(speech=[], scenes=[], markers=[])
        story = full_story.build("test", 50, evidence)
        job = Mock()
        job._cloud_cache.side_effect = InvalidRiverResponse("Invalid structured response")
        with (patch("pipeline.twitch_editor.analysis_config", return_value=("River", RIVER_MODEL, True)),
              patch("pipeline.twitch_editor.create_editor")):
            full_story_run._visual(job, {"auto_stage": "analysis"}, ["test"], story, evidence, Mock(), Mock())
        self.assertEqual(len(story["parts"]), 1)
        self.assertEqual(story["parts"][0]["category"], "uncertain")
        self.assertEqual(story["parts"][0]["review_error"], "Invalid structured response")

    def test_unresolved_story_review_is_reported_when_there_are_no_mp4s(self):
        from unittest.mock import patch
        from pipeline.twitch_workflow import Jobs, Job

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            jobs = Jobs(root / "jobs", root / "outputs")
            self.addCleanup(jobs.close)
            job = jobs.create("", "fixture")
            job.update(auto_stage="analysis", analysis_mode="stories", budget_usd=None, dubbing=False,
                       status="automating")
            parts = [dict(story_id="story", title="Test", category="uncertain", review_error="Invalid response")]
            with patch.object(Job, "analyze", lambda self: self.update(story_map={"parts": parts})):
                automation.run(job)
            result = job.read()
            self.assertEqual(result["status"], "review")
            self.assertEqual(result["files"], [])
            self.assertEqual(result["auto_issues"][0]["reason"], "Invalid response")


class MediaQATests(unittest.TestCase):
    def test_held_source_opening_removes_black_without_shortening_mp4(self):
        from pipeline import twitch_media as media

        with tempfile.TemporaryDirectory() as folder:
            work = Path(folder)
            source, target = work/"source.mp4", work/"preview.mp4"
            media.ffmpeg("-f", "lavfi", "-i", "color=black:s=160x90:r=30:d=1", "-f", "lavfi", "-i",
                         "testsrc2=s=160x90:r=30:d=2", "-f", "lavfi", "-i", "sine=440:r=48000:d=3",
                         "-filter_complex", "[0:v][1:v]concat=n=2:v=1:a=0[v]", "-map", "[v]", "-map", "2:a",
                         "-c:v", "libx264", "-c:a", "aac", str(source))
            self.assertEqual(media.black_frame_runs(source, 3., source_start=0.), [(0., 1.)])
            with self.assertRaisesRegex(media.EditError, "чёрные кадры"):
                media.verify_visual_export(source, 3.)
            clip = dict(start=0., end=3., camera_mode="off", visual_lead_start=0., visual_lead_frames=31)
            media.render(source, clip, True, work, target, preview=True)
            self.assertEqual(media.black_frame_runs(target, 3.), [])
            self.assertAlmostEqual(media.probe(target).duration, 3.)

    def test_black_video_fails_visual_qa_even_with_valid_streams(self):
        from pipeline import twitch_media as media

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "black.mp4"
            media.ffmpeg("-f", "lavfi", "-i", "color=black:size=160x284:rate=30",
                         "-f", "lavfi", "-i", "sine=1000:sample_rate=48000",
                         "-t", "2", "-c:v", "libx264", "-c:a", "aac", str(path))
            media.verify_export(path, (160, 284), 2)
            with self.assertRaisesRegex(media.EditError, "чёрные кадры"):
                media.verify_visual_export(path, 2)


class CompactDubbingTests(unittest.TestCase):
    def test_unchanged_pronunciation_repair_tries_independent_wording_and_audit(self):
        from pipeline import translation_coverage as coverage

        original = "Обязательно потратьте каждый цент до конца миссии."
        revised = "До конца миссии нужно потратить все деньги до последнего цента."
        block = dict(id="line", source_text="Make sure you spend every penny before the mission ends.",
                     translated_text=original, adapted_text=original)
        stages = []

        def request(stage, rows, context, schema):
            stages.append(stage)
            if stage == "pronunciation-dub":
                return schema(lines=[dict(id="line", text=original)])
            if stage == "rephrase-dub":
                self.assertIn({"expected": "потратьте", "heard": "потратите"}, context["wording_mismatches"])
                return schema(lines=[dict(id="line", text=revised)])
            return schema(lines=[dict(id="line", status="equivalent", source_quote="", reason="")])

        self.assertEqual(list(coverage.pronunciation_candidates(
            block, request, "Обязательно потратите каждый цент.")), [revised])
        self.assertEqual(stages, ["pronunciation-dub", "rephrase-dub", "audit-rephrase-dub"])

    def test_second_pronunciation_candidate_has_distinct_wording_and_separate_audit(self):
        from pipeline import translation_coverage as coverage

        original = "Ты получишь задание «Как я выгляжу?»."
        first = "Ты получишь миссию «Как я выгляжу?»."
        second = "Тебе станет доступна миссия под названием «Как я выгляжу?»."
        block = dict(id="line", source_text="You get the mission How do I look?",
                     translated_text=original, adapted_text=original)
        stages = []

        def request(stage, rows, context, schema):
            stages.append(stage)
            if stage.startswith("audit-"):
                return schema(lines=[dict(id="line", status="equivalent", source_quote="", reason="")])
            if stage == "rephrase-dub":
                self.assertEqual(context["rejected_wording"], first)
                self.assertNotIn("full", rows[0])
                self.assertNotIn("russian", rows[0])
            return schema(lines=[dict(id="line", text=first if stage == "pronunciation-dub" else second)])

        candidates = coverage.pronunciation_candidates(block, request, "Ты получишь задания.")
        self.assertEqual(next(candidates), first)
        self.assertEqual(stages, ["pronunciation-dub", "audit-pronunciation-dub"])
        self.assertEqual(list(candidates), [second])
        self.assertEqual(stages[-2:], ["rephrase-dub", "audit-rephrase-dub"])

    def test_shorter_translation_requires_independent_equivalence(self):
        from pipeline import translation_coverage as coverage

        source = "I cannot leave this game."
        block = dict(id="line", source_text=source, translated_text="Я не могу выйти из этой игры.",
                     adapted_text="У меня нет возможности выйти из этой игры.")

        def candidate(text, verdict):
            def call(stage, rows, context, schema):
                if stage == "compact-dub":
                    return schema(lines=[dict(id="line", text=text)])
                return schema(lines=[dict(id="line", status=verdict, source_quote="cannot", reason="")])
            return call

        self.assertIsNone(coverage.compact_dub(block, candidate("Я могу выйти из игры.", "changed"),
                                               available_seconds=2))
        self.assertEqual(coverage.compact_dub(block, candidate("Я не могу выйти из игры.", "equivalent"),
                                              available_seconds=2), "Я не могу выйти из игры.")


class SourceSpeechRepairTests(unittest.TestCase):
    def test_contextual_retry_keeps_existing_words_and_adopts_only_the_gap(self):
        from pipeline.asr_review import SpeechRows, merge_verified_retry

        issue = dict(source_start=101., source_end=102., reason="vad_without_asr")
        original = SpeechRows([dict(start=0., end=1., text="I know.", words=[])],
                              dict(status="uncertain", intervals=[issue], attempts=1))
        words = [dict(start=0.2, end=.8, word="know", probability=.24),
                 dict(start=1.04, end=1.44, word="Keep", probability=.96),
                 dict(start=1.45, end=1.95, word="going.", probability=.97)]
        retry = SpeechRows([dict(start=.2, end=1.95, text="know Keep going.", words=words)],
                           dict(status="uncertain", intervals=[dict(source_start=100., source_end=100.8)],
                                vad_spans=[(101., 102.)], attempts=1))
        merged = merge_verified_retry(original, retry, 100., 101., 102., retry_start=100.)
        self.assertEqual([row["text"] for row in merged], ["I know.", "Keep going."])
        self.assertEqual(merged.review["intervals"], [])
        self.assertAlmostEqual(merged[-1]["words"][0]["start"], 1.04)

    def test_overlay_qa_requires_title_and_rejects_accidental_captions(self):
        from pipeline import twitch_media as media

        with tempfile.TemporaryDirectory() as folder:
            script = Path(folder) / "captions.ass"
            media.write_ass(script, [], title="Конкретный заголовок", duration=4)
            self.assertEqual(media.verify_overlay_script(script, True, False)["title_events"], 1)
            media.write_ass(script, [dict(start=0., end=1., text="Лишняя строка")],
                            title="Конкретный заголовок", duration=4)
            with self.assertRaises(media.EditError):
                media.verify_overlay_script(script, True, False)


class ContradictoryStoryTests(unittest.TestCase):
    def test_only_plausible_self_conflicting_recommendations_get_targeted_recheck(self):
        from types import SimpleNamespace
        from pipeline.full_story_run import contradictory_review

        verdict = SimpleNamespace(category="recommended", standalone=True, missing_setup=False,
                                  continues_after=False, hook_at=0., payoff_at=39., final_at=40.,
                                  score=95, confidence=93, story_completeness="missing_evidence",
                                  standalone_clarity="unverified", boundary_confidence="verified")
        self.assertTrue(contradictory_review(verdict))
        verdict.standalone = False
        self.assertFalse(contradictory_review(verdict))

    def test_transition_label_conflicts_with_a_verified_substantive_story(self):
        from types import SimpleNamespace
        from pipeline.full_story_run import contradictory_review

        verdict = SimpleNamespace(category="transition", standalone=True, missing_setup=False,
                                  continues_after=False, hook_at=0., payoff_at=35., final_at=39.,
                                  score=75, confidence=85, story_completeness="verified",
                                  standalone_clarity="verified", boundary_confidence="verified")
        self.assertTrue(contradictory_review(verdict))
        verdict.score = 45
        self.assertFalse(contradictory_review(verdict))
        verdict.score = 0
        self.assertTrue(contradictory_review(verdict))
        verdict.standalone = False
        self.assertFalse(contradictory_review(verdict))


class RecoveryTests(unittest.TestCase):
    def test_restart_resumes_source_preparation_for_submitted_job(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        from pipeline.twitch_workflow import Job, Jobs

        with TemporaryDirectory() as folder:
            root = Path(folder)
            manager = Jobs(root/"jobs", root/"out")
            job = manager.create("", "Saved source")
            job.update(status="loading", start_when_ready=True, automatic_mode="highlights", budget_usd=.25)
            with (patch.object(Job, "prepare_source", lambda row: row.update(status="source_ready")),
                  patch.object(manager, "start_automatic") as start):
                manager.recover()
                manager.worker.shutdown(wait=True)
                self.assertEqual(start.call_count, 1)
                self.assertEqual(start.call_args.args[0].id, job.id)
                self.assertEqual(start.call_args.kwargs["budget_usd"], .25)

    def test_retry_only_prepares_failed_target(self):
        from unittest.mock import Mock
        from pipeline import automation

        worker = Mock()
        worker.read.return_value = {"auto_retry_clip": "failed", "clips": [
            {"id": "ready", "selected": True}, {"id": "other", "selected": True},
            {"id": "failed", "selected": True},
        ]}
        worker.exportable_preview.return_value = False
        self.assertIsNone(automation.preview_selected(worker))
        worker.update.assert_called_once_with(preview_focus="failed")
        worker.preview.assert_called_once_with()

    def test_restart_from_script_does_not_repeat_source_analysis(self):
        from unittest.mock import patch

        from pipeline.twitch_workflow import Job, Jobs

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            manager = Jobs(root / "jobs", root / "outputs")
            self.addCleanup(manager.close)
            job = manager.create("", "fixture", dubbing=False)
            job.update(status="automating", operation="automatic", auto_stage="script", budget_usd=0,
                       story_map={"parts": []})
            with patch.object(Job, "analyze", side_effect=AssertionError("analysis repeated")):
                manager.recover()
                manager.worker.shutdown(wait=True)
            self.assertEqual(job.read()["auto_stage"], "finished")

    def test_local_upload_runs_one_automatic_action_to_checked_export(self):
        import time
        from unittest.mock import patch

        from fastapi.testclient import TestClient

        from pipeline import twitch_media as media
        from pipeline.twitch_web import create_app, curated_clip
        from pipeline.twitch_workflow import Job, Jobs

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "fixture.mp4"
            media.ffmpeg("-f", "lavfi", "-i", "testsrc2=size=256x144:rate=30", "-t", "2",
                         "-c:v", "libx264", str(source))
            manager = Jobs(root / "jobs", root / "outputs")

            def discovered(job):
                clip = curated_clip(job.read(), 0., 2., "Конкретный сюжет")
                clip.update(camera_mode="off", overlay_title=dict(bounds=[0., 2.], origin="manual",
                                                                  text="Конкретный сюжет"))
                job.update(clips=[clip])

            with (patch.object(Job, "analyze", discovered),
                  patch("pipeline.twitch_editor.analysis_config", return_value=("River", "fixture", True)),
                  TestClient(create_app(manager), base_url="http://localhost") as client):
                headers = {"X-Twitch-Token": client.get("/api/status").json()["token"]}
                response = client.post("/api/jobs", headers=headers, json=dict(
                    label="fixture", automatic_mode="highlights", start_when_ready=True,
                    overlay_mode="title_only", dubbing=False))
                self.assertEqual(response.status_code, 200, response.text)
                path = "/api/jobs/" + response.json()["id"]
                uploaded = client.put(path + "/asset/source?name=fixture.mp4", content=source.read_bytes(),
                                      headers={**headers, "Content-Type": "application/octet-stream"})
                self.assertEqual(uploaded.status_code, 200, uploaded.text)

                for _ in range(250):
                    state = client.get(path).json()
                    if state["status"] in {"done", "failed", "paused"}:
                        break
                    if state["status"] == "source_ready" and not state.get("start_when_ready"):
                        self.fail("The submitted job stopped at source preparation.")
                    time.sleep(.05)
                self.assertEqual(state["status"], "done", state.get("error"))
                self.assertIsNone(state["budget_usd"])
                self.assertEqual(len(state["files"]), 1)
                result, = state["exports"]
                self.assertEqual((result["title"], result["duration"]), ("Конкретный сюжет", 2.))
                playable = client.get(path + "/exports/" + result["file"], headers={"Range": "bytes=0-63"})
                self.assertEqual(playable.status_code, 206)
                self.assertEqual(len(playable.content), 64)
                forbidden = client.post(path + "/open?file=../job.json", headers=headers)
                self.assertEqual(forbidden.status_code, 404)
                report_path = (Path(state["output"]) / state["files"][0]).with_suffix(".sync.json")
                report = __import__("json").loads(report_path.read_text())
                self.assertGreater(report["overlay_qa"]["title_events"], 0)
                self.assertEqual(report["overlay_qa"]["caption_events"], 0)
                self.assertEqual(report["visual_qa"]["version"], 2)
                self.assertEqual(report["visual_qa"]["minimum_black_run_seconds"], .5)
                self.assertEqual(report["visual_qa"]["matched_dark_scenes"], [])


class SpeechBoundaryAgreementTests(unittest.TestCase):
    def test_matching_boundary_words_can_resolve_jitter_without_inserting_text(self):
        from pipeline.asr_review import SpeechRows, confirm_boundary_agreement

        left = dict(word="Lucia?", start=1., end=1.4, probability=.97)
        right = dict(word="So", start=2., end=2.2, probability=.98)
        original = [dict(words=[left, right])]
        retry = SpeechRows([dict(words=[dict(left, end=1.6), dict(right, start=1.9)])],
                           dict(status="success", vad_spans=[[101.1, 102.2]], intervals=[]))
        self.assertTrue(confirm_boundary_agreement(original, retry, 100., 101.4, 102., 100.))
        retry[0]["words"].insert(1, dict(word="No!", start=1.65, end=1.8, probability=.98))
        self.assertFalse(confirm_boundary_agreement(original, retry, 100., 101.4, 102., 100.))

    def test_automatic_dub_distinguishes_low_confidence_from_uncovered_speech(self):
        from pipeline.asr_review import blocks_dubbing

        clip = dict(asr_review={"intervals": []}, speech_warnings=["Low confidence word"])
        self.assertFalse(blocks_dubbing(clip, automatic=True))
        self.assertTrue(blocks_dubbing(clip, automatic=False))
        clip["asr_review"]["intervals"] = [{"reason": "vad_without_asr"}]
        self.assertTrue(blocks_dubbing(clip, automatic=True))


class DiarizationTests(unittest.TestCase):
    def test_acoustic_clusters_map_to_profiles_and_leave_overlap_unresolved(self):
        from pipeline.speaker_diarization import assign_rows

        rows = [dict(start=0., end=5., text="Narrator."), dict(start=6., end=8., text="Another voice."),
                dict(start=9., end=10., text="Overlapping speech.")]
        spans = [dict(start=0., end=5., cluster=4), dict(start=6., end=8., cluster=11),
                 dict(start=9., end=10., cluster=4), dict(start=9., end=10., cluster=11)]
        assigned = assign_rows(rows, spans)
        self.assertEqual([row["speaker"] for row in assigned], ["unknown", "unknown", "unknown"])
        self.assertEqual([row["speaker_cluster"] for row in assigned], [4, 11, None])
        self.assertTrue(all(row["editorial_relevance"] == "unknown" for row in assigned))
        self.assertEqual([row["text"] for row in assigned], [row["text"] for row in rows])
        self.assertEqual(assigned[2]["speaker_evidence"], "ambiguous")


class DialoguePlacementTests(unittest.TestCase):
    def test_manual_same_voice_can_use_short_pause_without_overlapping_pcm(self):
        from pipeline.dub_timing import bounded_advance

        previous = dict(start=14.06, end=18.151, heard_words=[dict(start=0., end=4.06)])
        current = dict(start=20.4, end=27.865, heard_words=[dict(start=0., end=.2)])
        advance = bounded_advance(previous, current, [[14.06, 20.08], [20.4, 32.68]], manual_same_voice=True)
        self.assertAlmostEqual(current["start"]-advance-previous["start"]-4.06, 1.50)
        self.assertGreater(current["start"]-advance, previous["end"])
        self.assertEqual(bounded_advance(previous, current, [[14.06, 19.8], [20.4, 32.68]],
                                         manual_same_voice=True), 0.)

    def test_manual_continuous_dialogue_uses_available_room_without_losing_words(self):
        from pipeline.dub_timing import bounded_advance, uncovered_speech

        previous = {"start": 25.44, "end": 38.024, "heard_words": [{"start": 0, "end": 12.46}]}
        current = {"start": 40.04, "end": 44.916, "heard_words": [{"start": 0, "end": 4.6}]}
        source = [[33.86, 43.9]]
        advance = bounded_advance(previous, current, source, manual_same_voice=True)
        current.update(start=current["start"]-advance, end=current["end"]-advance)
        self.assertGreaterEqual(current["start"], previous["end"]+.025)
        self.assertEqual(uncovered_speech(source, [previous, current]), [])

    def test_manual_dialogue_closes_gap_at_quantized_short_source_pause(self):
        from pipeline.dub_timing import bounded_advance, uncovered_speech

        previous = {"start": 65.36, "end": 70.316, "heard_words": [{"start": 0, "end": 4.78}]}
        current = {"start": 72.54, "end": 76.02, "heard_words": [{"start": 0, "end": 3.4}]}
        source = [[65.36, 72.18], [72.54, 75.]]
        advance = bounded_advance(previous, current, source, manual_same_voice=True)
        current.update(start=current["start"]-advance, end=current["end"]-advance)
        self.assertGreaterEqual(current["start"], previous["end"]+.025)
        self.assertLess(advance, 1.)
        self.assertEqual(uncovered_speech(source, [previous, current]), [])

    def test_small_advance_closes_gap_and_preserves_nonoverlap(self):
        from pipeline.dub_timing import bounded_advance

        previous = dict(start=40.56, end=45.232, heard_words=[dict(start=4.32, end=4.64)])
        current = dict(start=46.78, end=53.99, heard_words=[dict(start=0., end=.16)])
        advance = bounded_advance(previous, current, [[40., 54.]])
        self.assertGreater(advance, 0)
        self.assertLessEqual(advance, .25)
        self.assertGreater(current["start"]-advance, previous["end"])
        self.assertEqual(bounded_advance(previous, current, [[40.,45.22],[46.78,54.]]), 0.)

    def test_gta_series_roman_numeral_spelling_requires_the_same_game_and_number(self):
        from pipeline.speech_integrity import same_unsubtitled_speech
        self.assertTrue(same_unsubtitled_speech("Прохождение GTA VI.", "Прохождение ГТА шесть."))
        self.assertFalse(same_unsubtitled_speech("Прохождение GTA VI.", "Прохождение ГТА пять."))


class AutomaticBudgetPauseTests(unittest.TestCase):
    def test_assemble_without_pending_token_allows_independent_recovery(self):
        from unittest.mock import patch
        from pipeline.twitch_workflow import Job, Jobs

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            manager = Jobs(root / "jobs", root / "outputs")
            self.addCleanup(manager.close)
            job = manager.create("", "fixture", dubbing=True)
            pending = {"token": "pending", "window": None}
            job.update(status="paused", operation="assemble", auto_stage="script", river_uncertain=pending,
                       clips=[dict(id="clip", title="clip", selected=True, scripted=True),
                              dict(id="partial", title="partial", selected=True, scripted=True)],
                       auto_issues=[dict(id="clip", reason="outdated"), dict(id="partial", reason="two lines")])

            def preview(worker):
                self.assertFalse(worker.read().get("reuse_translations_only"))
                self.assertEqual(worker.read()["river_uncertain"], pending)
                clips = worker.read()["clips"]
                clips[1]["manual_error"] = "one line"
                worker.update(clips=clips)

            with (patch.object(Job, "script", side_effect=AssertionError("Paid script started")),
                  patch.object(automation, "preview_selected", side_effect=preview),
                  patch.object(automation, "publish_ready", side_effect=lambda worker: (
                      worker.read(), {"clip": "verified.mp4"}))):
                started = manager.start(job, "assemble", changes={
                    "prepare_focus_ids": ["clip", "partial"], "studio_finalize": True, "auto_stage": "script",
                })
                manager.worker.shutdown(wait=True)
            self.assertEqual(started["auto_stage"], "preview")
            state = job.read()
            self.assertEqual((state["status"], state["auto_stage"], state["files"]),
                             ("paused", "script", ["verified.mp4"]))
            self.assertEqual(state["river_uncertain"], pending)
            self.assertFalse(state["reuse_translations_only"])
            self.assertEqual([(row["id"], row["reason"]) for row in state["auto_issues"]],
                             [("partial", "one line")])

    def test_uncertain_river_dispatch_allows_cache_only_preview_before_publish(self):
        from unittest.mock import patch
        from pipeline.river_analysis_state import RiverUncertain
        from pipeline.twitch_workflow import Jobs

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            manager = Jobs(root / "jobs", root / "outputs")
            self.addCleanup(manager.close)
            job = manager.create("", "fixture", dubbing=True)
            job.update(status="automating", operation="assemble", auto_stage="preview", studio_finalize=True,
                       prepare_focus_ids=["clip"],
                       clips=[dict(id="clip", selected=True, scripted=True, title="clip")])
            pending = {"token": "pending", "window": None}
            passes = []

            def preview(worker):
                mode = worker.read().get("reuse_translations_only", False)
                passes.append(mode)
                if not mode:
                    return RiverUncertain(pending)
                return None

            with (patch.object(automation, "preview_selected", side_effect=preview),
                  patch.object(automation, "publish_ready", side_effect=lambda worker: (
                      worker.read(), {"clip": "verified.mp4"}))):
                automation.run(job)
            state = job.read()
            self.assertEqual(passes, [False, True])
            self.assertEqual(state["status"], "paused")
            self.assertEqual(state["river_uncertain"], pending)
            self.assertFalse(state["reuse_translations_only"])
            self.assertEqual(state["files"], ["verified.mp4"])

    def test_insufficient_provider_balance_preserves_checked_exports_and_stops_requests(self):
        from unittest.mock import patch
        from pipeline.speech_integrity import write_json
        from pipeline.twitch_workflow import Job, Jobs

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            manager = Jobs(root / "jobs", root / "outputs")
            self.addCleanup(manager.close)
            job = manager.create("", "fixture", dubbing=True)
            clips = [dict(id=key, selected=True, scripted=True, title=key)
                     for key in ("ready", "needs-synthesis", "later")]
            job.update(status="automating", operation="automatic", auto_stage="preview", budget_usd=None, clips=clips)

            def export(worker):
                self.assertEqual(worker.read()["export_focus_ids"], ["ready"])
                worker.output.mkdir(parents=True, exist_ok=True)
                write_json(worker.output / "manifest.json", {"clips": {"ready": {"file": "ready.mp4"}}})

            with (patch.object(Job, "preview", side_effect=automation.ProviderBalanceExhausted("Баланс Fish")) as preview,
                  patch.object(Job, "export", export),
                  patch.object(Job, "exportable_preview", lambda _, state, clip: clip["id"] == "ready")):
                automation.run(job)
            self.assertEqual(preview.call_count, 1)
            state = job.read()
            self.assertEqual(state["status"], "paused")
            self.assertEqual(state["auto_stage"], "preview")
            self.assertEqual(state["files"], ["ready.mp4"])
            self.assertEqual(state["error"], "Баланс Fish")

    def test_ready_clip_exports_when_another_clip_exceeds_remaining_budget(self):
        from unittest.mock import patch
        from pipeline.twitch_workflow import Job, Jobs
        from pipeline.speech_integrity import write_json

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            manager = Jobs(root / "jobs", root / "outputs")
            self.addCleanup(manager.close)
            job = manager.create("", "fixture", dubbing=True)
            clips = [dict(id="needs-synthesis", selected=True, scripted=True, title="missing"),
                     dict(id="cached-tts", selected=True, scripted=True, title="ready")]
            job.update(status="automating", operation="automatic", auto_stage="preview", budget_usd=0, clips=clips)

            def preview(worker):
                state = worker.read()
                if state["preview_focus"] == "needs-synthesis":
                    automation.active_budget.get().reserve("Fish Audio", .01)
                else:
                    state["clips"][1]["prepared"] = True
                    worker.update(clips=state["clips"])

            def export(worker):
                worker.output.mkdir(parents=True, exist_ok=True)
                ids = worker.read()["export_focus_ids"]
                self.assertEqual(ids, ["cached-tts"])
                write_json(worker.output / "manifest.json", {"clips": {"cached-tts": {"file": "ready.mp4"}}})

            with (patch.object(Job, "preview", preview), patch.object(Job, "export", export),
                  patch.object(Job, "exportable_preview", lambda _, state, clip: clip.get("prepared", False))):
                automation.run(job)
            state = job.read()
            self.assertEqual(state["status"], "paused")
            self.assertEqual(state["auto_stage"], "preview")
            self.assertEqual(state["files"], ["ready.mp4"])


class FinalSpeechQATests(unittest.TestCase):
    def test_two_word_cardinal_keeps_exact_frame_rate_in_audio_checks(self):
        from pipeline.speech_integrity import same_unsubtitled_speech

        self.assertTrue(same_unsubtitled_speech("До двадцати четырёх кадров", "До 24 кадров"))
        self.assertFalse(same_unsubtitled_speech("До двадцати четырёх кадров", "До 25 кадров"))
        self.assertFalse(same_unsubtitled_speech("Счёт двадцать, четыре", "Счёт 24"))

    def test_final_audio_samples_beginning_middle_end_on_output_clock(self):
        from pipeline.dub_timing import final_speech_windows

        turns = [dict(output_slot_start=5.+index*2, output_audio_end=6.+index*2, russian=str(index),
                      heard_words=[dict(word=str(index), start=.1, end=.9)]) for index in range(9)]
        windows = final_speech_windows(turns)
        self.assertEqual([item["expected"] for item in windows], [str(i) for i in range(9)])
        self.assertAlmostEqual(windows[0]["start"], 5.0)
        self.assertAlmostEqual(windows[-1]["end"], 22.0)

    def test_one_shared_boundary_connector_does_not_mask_changed_meaning(self):
        from pipeline.speech_integrity import same_unsubtitled_speech
        self.assertTrue(same_unsubtitled_speech("Я не могу передать.", "И я не могу передать."))
        self.assertFalse(same_unsubtitled_speech("Я не могу передать.", "И я могу передать."))
        self.assertFalse(same_unsubtitled_speech("Иди сюда.", "И не иди сюда."))
        self.assertTrue(same_unsubtitled_speech("И так это одна из причин.", "Итак, это одна из причин."))
        self.assertFalse(same_unsubtitled_speech("Я и так согласен.", "Я, итак, согласен."))
        self.assertTrue(same_unsubtitled_speech("Он говорил. Я ему верю.", "Он говорил. И я ему верю."))
        self.assertFalse(same_unsubtitled_speech("Он говорил. Я ему верю.", "Он говорил. И я ему не верю."))

    def test_whole_clip_recheck_requires_matching_words_on_both_sides(self):
        from pipeline.asr_review import SpeechRows, confirm_contextual_coverage

        words = [dict(word=text, start=start, end=end, probability=.96)
                 for text, start, end in [("up", .0, .2), ("for", .2, .4), ("Lucia.", .4, 1.),
                                          ("So", 1.7, 1.8), ("much", 1.8, 2.), ("of", 2., 2.2)]]
        original = [dict(words=words)]
        alternate = SpeechRows([dict(words=words.copy())], dict(status="success", intervals=[]))
        self.assertTrue(confirm_contextual_coverage(original, alternate, 100., 101., 101.65))
        alternate.review.update(status="uncertain", intervals=[{"source_start": 130., "source_end": 131.}])
        self.assertTrue(confirm_contextual_coverage(original, alternate, 100., 101., 101.65))
        alternate.review["intervals"].append({"source_start": 101.3, "source_end": 101.6})
        self.assertFalse(confirm_contextual_coverage(original, alternate, 100., 101., 101.65))
        alternate.review["intervals"].pop()
        alternate[0]["words"].insert(3, dict(word="No", start=1.2, end=1.25, probability=.96))
        self.assertFalse(confirm_contextual_coverage(original, alternate, 100., 101., 101.65))

    def test_duration_compound_and_numeric_asr_are_equivalent_without_hiding_unit_or_value(self):
        from pipeline.speech_integrity import same_unsubtitled_speech

        self.assertTrue(same_unsubtitled_speech("в двадцатиминутной погоне", "в 20 -минутной погоне"))
        self.assertTrue(same_unsubtitled_speech("в двадцатиминутной погоне", "в 20 -ти минутной погоне"))
        self.assertFalse(same_unsubtitled_speech("в двадцатиминутной погоне", "в 25 -минутной погоне"))
        self.assertFalse(same_unsubtitled_speech("в двадцатиминутной погоне", "в 25-ти минутной погоне"))
        self.assertFalse(same_unsubtitled_speech("в двадцатиминутной погоне", "в 20 -секундной погоне"))

    def test_introductory_itak_accepts_split_asr_spelling_only_in_attested_context(self):
        from pipeline.speech_integrity import same_unsubtitled_speech

        self.assertTrue(same_unsubtitled_speech("И так, когда я захожу на Metacritic", "Итак, когда я захожу на Metacritic"))
        self.assertFalse(same_unsubtitled_speech("Мне и так понятно", "Мне итак понятно"))

    def test_delivery_groups_short_turn_without_losing_semantic_ids(self):
        from pipeline.dub_timing import delivery_turns

        left = dict(start=10., end=10.5, english="But guess what?", russian="А теперь угадайте, что?",
                    role="streamer", emotion="neutral", translation_id="a")
        right = dict(start=10.57, end=14., english="The gun is free.", russian="Оружие бесплатное.",
                     role="streamer", emotion="neutral", translation_id="b")
        result = delivery_turns([left, right])
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["semantic_ids"], ["a", "b"])
        self.assertEqual(result[0]["russian"], "А теперь угадайте, что? Оружие бесплатное.")
        self.assertEqual(result[0]["end"], 14.)
        self.assertEqual(delivery_turns([left, right], 10.55), [left, right])
        self.assertEqual(delivery_turns([left, dict(right, role="guest")]), [left, dict(right, role="guest")])

    def test_fish_input_uses_spoken_game_acronyms_and_preserves_exact_number(self):
        from pipeline.speech_integrity import russian_fish_text
        self.assertEqual(russian_fish_text("GTA VI и RPG. GTA V."), "ГТА шесть и РПГ. ГТА пять.")
        self.assertEqual(russian_fish_text("GTA 4 и RPGs"), "ГТА четыре и RPGs")
        self.assertEqual(russian_fish_text("GTA III"), "ГТА три")
        from pipeline.speech_integrity import same_unsubtitled_speech
        self.assertTrue(same_unsubtitled_speech("GTA III сразу бросает", "ГТА3 сразу бросает"))
        self.assertFalse(same_unsubtitled_speech("GTA III сразу бросает", "ГТА2 сразу бросает"))

    def test_asr_may_split_locally_attested_name_without_consuming_a_real_conjunction(self):
        from pipeline.speech_integrity import same_unsubtitled_speech

        self.assertTrue(same_unsubtitled_speech("Ты покупаешь Люции продукты.", "Ты покупаешь Люци и продукты."))
        self.assertFalse(same_unsubtitled_speech("Ты покупаешь Люции продукты.", "Ты покупаешь Люци и не продукты."))
        self.assertFalse(same_unsubtitled_speech("Люци и Джейсон ушли.", "Люции Джейсон ушли."))

class StoryEndingRepairTests(unittest.TestCase):
    def test_black_lead_with_only_numbered_transition_can_start_at_real_hook(self):
        from pipeline.dub_timing import editorial_intro_start

        rows = [dict(start=0., end=1.54, text="All right, moving on to point number three,"),
                dict(start=1.94, end=5.48, text="GTA VI is honestly just really boring.")]
        self.assertEqual(editorial_intro_start(rows, 1.73), 1.94)
        self.assertIsNone(editorial_intro_start(rows, .30))
        self.assertIsNone(editorial_intro_start(rows, 2.05))
        rows[0]["text"] = "Point number three, the characters are badly written."
        self.assertIsNone(editorial_intro_start(rows, 1.73))

    def test_verified_ending_keeps_payoff_and_discards_only_cut_off_transition(self):
        from pipeline.dub_timing import unfinished_transition_end
        clip = dict(start=182.7, end=238.94, category="recommended",
                    narrative=dict(status="VERIFIED", conclusion={"end": 238.06}))
        rows = [dict(start=48.26, end=55.36, text="You can find it right here on the map."),
                dict(start=55.36, end=56.22, text="And now that you got your -")]
        self.assertAlmostEqual(unfinished_transition_end(clip, rows), 238.06)
        rows[1]["text"] = "But it does not -"
        self.assertIsNone(unfinished_transition_end(clip, rows))
        rows[1]["text"] = "And now that you got your -"
        clip["narrative"]["conclusion"]["end"] = 238.6
        self.assertIsNone(unfinished_transition_end(clip, rows))

    def test_fps_in_cyrillic_is_exact_acronym_readback(self):
        from pipeline.speech_integrity import same_unsubtitled_speech
        self.assertTrue(same_unsubtitled_speech('Низкий FPS в этой игре.', 'Низкий ФПС в этой игре.'))
        self.assertFalse(same_unsubtitled_speech('Низкий FPS в этой игре.', 'Высокий ФПС в этой игре.'))
        self.assertTrue(same_unsubtitled_speech("На моём Xbox 24 кадра.", "На моём Иксбокс 24 кадра."))
        self.assertFalse(same_unsubtitled_speech("На моём Xbox 24 кадра.", "На моём Иксбокс 60 кадров."))

    def test_unsubtitled_anchor_gives_zero_length_preposition_its_confirmed_neighbor(self):
        from pipeline import twitch_editor as editor

        words = [dict(word="ФПС,", start=.44, end=.94),
                 dict(word="с", start=1.08, end=1.08),
                 dict(word="которыми", start=1.08, end=1.36),
                 dict(word="столкнулся.", start=1.36, end=2.2)]
        audio_only = editor._audio_only_anchors([dict(words=words)])
        self.assertEqual(audio_only[0]["words"][1]["word"], "с которыми")
        self.assertTrue(audio_only[0]["words"][1]["shared_boundary"])
        editor.captions_for_turn(dict(russian="ФПС, с которыми столкнулся."), audio_only, 2.3, build=False)
        with self.assertRaises(editor.DubVerificationError):
            editor.captions_for_turn(dict(russian="ФПС, с которыми не столкнулся."), audio_only, 2.3, build=False)


class LocalModelReuseTests(unittest.TestCase):
    def test_job_reuses_preloaded_local_model_across_clip_stages(self):
        from unittest.mock import patch
        from pipeline.twitch_workflow import Job

        job = Job(Path("/test-job"), Path("/test-outputs"))
        with patch("pipeline.twitch_editor.LocalSpeech") as constructor:
            self.assertIs(job.local_speech, job.local_speech)
            constructor.assert_called_once_with()

    def test_exact_mission_name_accepts_cyrillic_spelling_without_changing_chapter(self):
        from pipeline.speech_integrity import same_unsubtitled_speech
        self.assertTrue(same_unsubtitled_speech("Миссия Tourist Trap, глава один.", "Миссия Турист Трэп, глава 1."))
        self.assertFalse(same_unsubtitled_speech("Миссия Tourist Trap, глава один.", "Миссия Турист Трэп, глава 2."))

    def test_known_creator_name_uses_verified_spoken_spelling(self):
        from pipeline.speech_integrity import russian_fish_text, same_unsubtitled_speech

        self.assertEqual(russian_fish_text("Окей, Vexys."), "Окей, Вексис.")
        self.assertTrue(same_unsubtitled_speech("Окей, Vexys.", "Окей, Вексис."))
        self.assertFalse(same_unsubtitled_speech("Окей, Vexys.", "Окей, в Эксесс."))


class ScopedPreparationTests(unittest.TestCase):
    def test_pending_selection_does_not_preview_prepared_neighbors(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        from pipeline import automation

        state = {"clips":[{"id":"ready", "selected":True}, {"id":"new", "selected":True}],
                 "prepare_focus_ids":["new"], "dubbing":False}
        worker = SimpleNamespace(read=lambda: state, exportable_preview=Mock(return_value=False),
                                 update=Mock(), preview=Mock())
        automation.preview_selected(worker)
        worker.update.assert_called_once_with(preview_focus="new")
        worker.preview.assert_called_once()


class PublishedArtifactTests(unittest.TestCase):
    def test_existing_export_is_current_only_if_its_bytes_match_qa(self):
        from types import SimpleNamespace

        from pipeline.speech_integrity import source_hash, write_json

        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)
            worker = SimpleNamespace(output=output, matches_preview_identity=lambda *_: True)
            path = output / "clip.mp4"
            path.write_bytes(b"checked content")
            entry = {"file": path.name, "qa_status": "passed", "render_identity": "current"}
            write_json(path.with_suffix(".sync.json"), {"key": "current", "mp4_sha256": source_hash(path)})
            self.assertTrue(automation.current_batch_export(worker, {}, {}, entry))
            path.write_bytes(b"changed content")
            self.assertFalse(automation.current_batch_export(worker, {}, {}, entry))


class LegacyProductionBudgetTests(unittest.TestCase):
    def test_restart_resumes_only_legacy_system_budget_pause(self):
        from unittest.mock import patch
        from pipeline.twitch_workflow import Jobs

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            manager = Jobs(root / "jobs", root / "outputs")
            self.addCleanup(manager.close)
            resumed = []
            for budget in (None, .20, .60):
                job = manager.create("", "fixture")
                if budget is not None:
                    job.update(budget_usd=budget)
                job.update(status="paused", operation="assemble", auto_stage="export",
                           studio_finalize=True, production_status="waiting_for_resources",
                           error="Достигнут общий лимит River и Fish Audio.",
                           prepare_budget_limit=.30, prepare_focus_ids=["selected"])
                ledger = automation.Budget(job.folder, None)
                ledger.reserve("River", .29)
                if budget == .20:
                    capped = job
                else:
                    resumed.append(job)
            with patch.object(manager, "submit_job") as submit:
                manager.recover()
            self.assertEqual({(args[0].id, args[1]) for args, _ in submit.call_args_list},
                             {(job.id, "assemble") for job in resumed})
            for job, budget in zip(resumed, (None, .60), strict=True):
                self.assertEqual(job.read()["auto_stage"], "script")
                self.assertEqual(job.read()["prepare_focus_ids"], ["selected"])
                self.assertIsNone(job.read()["prepare_budget_limit"])
                self.assertEqual(job.read().get("budget_usd"), budget)
                self.assertEqual(sum(row["usd"] for row in automation.Budget(job.folder, None).entries().values()), .29)
            self.assertEqual(capped.read()["budget_usd"], .20)
            self.assertEqual(capped.read()["status"], "paused")

    def test_normal_batch_uses_user_policy_even_with_saved_legacy_allocation(self):
        from unittest.mock import patch
        from pipeline.twitch_workflow import Job, Jobs

        for count in (1, 9, 20):
            for limit in (None, .15):
                with self.subTest(count=count, limit=limit), tempfile.TemporaryDirectory() as folder:
                    root = Path(folder)
                    manager = Jobs(root / "jobs", root / "outputs")
                    self.addCleanup(manager.close)
                    job = manager.create("", "fixture")
                    job.update(budget_usd=limit, dubbing=True)
                    clips = [dict(id=str(i), selected=True, title=str(i)) for i in range(count)]
                    job.update(status="automating", operation="assemble", auto_stage="script",
                               prepare_focus_ids=[c["id"] for c in clips], clips=clips,
                               prepare_budget_limit=.30, source_info={"duration": 7200})
                    completed = []

                    def script(worker):
                        budget = automation.active_budget.get()
                        for clip in clips:
                            key = budget.reserve("River", .31)
                            budget.settle(key, .31)
                            completed.append(clip["id"])

                    with (patch.object(Job, "script", script),
                          patch.object(automation, "preview_selected", return_value=None),
                          patch.object(automation, "publish_ready", side_effect=lambda worker: (worker.read(), {}))):
                        automation.run(job)
                    self.assertEqual(len(completed), count if limit is None else 0)
                    if limit is not None:
                        self.assertIn("бюджет проекта", job.read()["error"])


class ContextualSourceRecoveryTests(unittest.TestCase):
    def test_independent_sentence_tail_rejects_new_word_or_sustained_vad(self):
        from pipeline import asr_review

        words = [dict(word=text, start=start, end=end, probability=.98)
                 for text, start, end in [("we", .2, .35), ("know", .37, .66), ("that.", .66, 1.)]]
        original = [dict(words=words)]
        primary = asr_review.SpeechRows([dict(words=words.copy())],
                                       dict(intervals=[], vad_spans=[[100.1, 101.31]]))
        alternate = asr_review.SpeechRows([dict(words=words.copy())],
                                         dict(intervals=[], vad_spans=[[100.1, 101.31]]))
        args = (original, primary, alternate, 100., 100., 101., 101.47)
        self.assertTrue(asr_review.confirm_contextual_tail(*args))
        alternate[0]["words"].append(dict(word="now", start=1.15, end=1.29, probability=.85))
        self.assertFalse(asr_review.confirm_contextual_tail(*args))
        alternate[0]["words"].pop()
        alternate.review["vad_spans"] = [[100.1, 101.55]]
        self.assertFalse(asr_review.confirm_contextual_tail(*args))

    def test_contextual_words_require_independent_corroboration(self):
        from pipeline import asr_review as ar

        issue = dict(source_start=101., source_end=101.8, reason="unconfirmed_retry")
        original = ar.SpeechRows([], dict(intervals=[issue], attempts=1))
        words = [dict(word="Look", start=1.02, end=1.4, probability=.95),
                 dict(word="out!", start=1.4, end=1.76, probability=.96)]
        alternate = ar.SpeechRows([dict(text="Look out!", words=words)],
                                   dict(status="success", vad_spans=[[101., 101.8]], attempts=1))
        primary = ar.SpeechRows([], dict(intervals=[dict(issue, alternatives=["Look out!"])]))
        merged = ar.corroborated_context_words(original, primary, alternate, 100., 100., 101., 101.8)
        self.assertEqual([row["text"] for row in merged], ["Look out!"])
        self.assertEqual(merged.review["intervals"], [])
        primary.review["intervals"][0]["alternatives"] = ["No doubt."]
        self.assertIsNone(ar.corroborated_context_words(original, primary, alternate, 100., 100., 101., 101.8))
