import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import httpx

from pipeline import twitch_editor as editor, twitch_river as river
from pipeline.highlight_trace import SelectionTrace
from pipeline.river_analysis_state import RiverUncertain
from pipeline.twitch_workflow import Jobs


class StudioModelRecoveryTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(river, "RIVER_DATA", root))
        self.enterContext(patch.dict("os.environ", {"RIVER_API_KEY": "fixture"}))
        self.jobs = Jobs(root / "jobs", root / "out")
        self.addCleanup(self.jobs.close)
        self.job = self.jobs.create("", "Recovery fixture")
        self.job.update(source="source.mp4")
        self.job.source.touch()
        self.trace = SelectionTrace(self.job.folder, "fixture", 10, "studio")
        self.models = []

    def connect(self, replies):
        model = river.RiverEditor()
        model.close()

        def answer(request):
            if request.method == "GET":
                return httpx.Response(200, json={"data": [
                    {"id": river.RIVER_MODEL}, {"id": "deepseek-ai/DeepSeek-V4.1-Flash"},
                ]})
            requested = json.loads(request.content)["model"]
            self.models.append(requested)
            reply = next(replies)
            if isinstance(reply, Exception):
                raise reply
            if reply is not None:
                return reply
            return httpx.Response(200, json={"model": requested,
                "choices": [{"message": {"content": '{"events":[]}'}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 2}})

        model.client = httpx.Client(base_url=river.RIVER_URL, transport=httpx.MockTransport(answer))
        self.addCleanup(model.close)
        return model

    def cached(self, model, key):
        return self.job._cloud_cache(["scan", key], editor.Scan, lambda: model.query("fixture", editor.Scan),
                                     trace=self.trace)

    def test_lost_primary_is_recovered_once_after_restart(self):
        model = self.connect(iter([httpx.ReadTimeout("lost"), None]))
        with self.assertRaises(RiverUncertain):
            self.cached(model, 1)
        self.job = self.jobs.get(self.job.id)
        self.cached(model, 1)
        self.cached(model, 1)
        self.assertEqual(self.models, [river.RIVER_MODEL, "deepseek-ai/DeepSeek-V4.1-Flash"])
        book = self.job.river_state._read()
        self.assertEqual(len(book["uncertain_attempts"]), 1)
        self.assertEqual(book["pending"], {})

    def test_lost_reserve_cannot_dispatch_a_third_paid_request(self):
        model = self.connect(iter([httpx.ReadTimeout("primary"), httpx.ReadTimeout("reserve")]))
        for _ in range(3):
            self.job = self.jobs.get(self.job.id)
            with self.assertRaises(RiverUncertain):
                self.cached(model, 1)
        self.assertEqual(len(self.models), 2)
        self.assertEqual(len(self.job.river_state._read()["uncertain_attempts"]), 1)

    def test_model_not_found_switches_then_cooldown_expires(self):
        model = self.connect(iter([httpx.Response(404, json={"error": {"code": "model_not_found"}}), None, None, None]))
        clock = [1000]
        with patch.object(river, "time", side_effect=lambda: clock[0]):
            self.cached(model, 1)
            self.cached(model, 2)
            clock[0] += 600
            self.cached(model, 3)
        self.assertEqual(self.models, [river.RIVER_MODEL, "deepseek-ai/DeepSeek-V4.1-Flash",
                                       "deepseek-ai/DeepSeek-V4.1-Flash", river.RIVER_MODEL])

    def test_fish_tries_only_the_rejected_turn_with_a_reserve_model(self):
        from pipeline import dub_recovery

        calls = []
        turn = {"russian": "Два самолёта недоступны."}

        def synthesis(line, *, tts_model=None, cache_only=False, alternate_take=False):
            self.assertEqual(line, turn)
            calls.append((tts_model, cache_only, alternate_take))
            if cache_only:
                raise dub_recovery.CachedTakeUnavailable("missing")
            if tts_model != "s2.1-pro":
                raise editor.DubVerificationError("distorted number", "Три самолёта недоступны.")
            return "verified take"

        result = dub_recovery.recover_take(turn, "Two planes are unavailable", synthesis, {}, lambda **_: None,
                                           fallback_models=("s2.1-pro", "s2-pro"))
        self.assertEqual(result, "verified take")
        self.assertEqual([model for model, cached, _ in calls if not cached], [None, "s2.1-pro"])

    def test_cloud_asr_requires_agreement_and_keeps_local_word_timing(self):
        from pipeline import asr_review as asr

        issue = {"source_start": 11., "source_end": 12., "reason": "vad_without_asr"}
        original = asr.SpeechRows([], dict(status="uncertain", intervals=[issue], attempts=1))
        words = [{"word": "do", "start": 1., "end": 1.3, "probability": .94},
                 {"word": "not", "start": 1.3, "end": 1.95, "probability": .96}]
        local = asr.SpeechRows([dict(start=1., end=1.95, text="do not", words=words)],
                               dict(status="success", attempts=1, intervals=[], vad_spans=[(11., 12.)]))
        for text, accepted in (("do not", True), ("do now", False), ("do not move", False), ("[Music]", False)):
            with self.subTest(text=text):
                result = asr.corroborate_cloud_segment(
                    original, local, [{"start": .99, "end": 1.99, "text": text}], 10., 10., 11., 12.)
                self.assertEqual(result is not None, accepted)
                if result:
                    self.assertEqual(result[0]["words"], words)

    def test_cloud_word_segments_can_corroborate_local_words(self):
        from pipeline import asr_review as asr

        issue = {"source_start": 11., "source_end": 12., "reason": "vad_without_asr"}
        original = asr.SpeechRows([], dict(status="uncertain", intervals=[issue], attempts=1))
        words = [{"word": "stay", "start": 1., "end": 1.35, "probability": .94},
                 {"word": "down", "start": 1.4, "end": 1.95, "probability": .96}]
        local = asr.SpeechRows([dict(start=1., end=1.95, text="stay down", words=words)],
                               dict(status="success", attempts=1, intervals=[], vad_spans=[(11., 12.)]))
        cloud = [{"start": .99, "end": 1.3, "text": "Stay"}, {"start": 1.35, "end": 1.93, "text": "down"}]
        self.assertIsNotNone(asr.corroborate_cloud_segment(original, local, cloud, 10., 10., 11., 12.))

    def test_supplies_cloud_timings_only_for_a_phrase_heard_by_both_local_models(self):
        from pipeline import asr_review as asr

        issue = {"source_start": 11., "source_end": 12.5, "reason": "vad_without_asr"}
        original = asr.SpeechRows([], dict(status="uncertain", intervals=[issue], attempts=1))
        left = asr.SpeechRows([], {"intervals": [dict(issue, alternatives=["Run away"])]})
        right = asr.SpeechRows([], {"intervals": [dict(issue, alternatives=["Run away!"])]})
        cloud = [{"start": 1.02, "end": 1.38, "text": "Run"}, {"start": 1.41, "end": 1.92, "text": "away"}]
        self.assertIsNone(asr.cross_checked_cloud_words(original, left, left, cloud, 10., 10., 11., 12.5))
        found = asr.cross_checked_cloud_words(original, left, right, cloud, 10., 10., 11., 12.5)
        self.assertEqual(found[0]["text"], "Run away")
        self.assertEqual(found.review["intervals"][0]["source_start"], 11.92)

    def test_short_nonlexical_gap_requires_anchored_independent_source_evidence(self):
        from pipeline import asr_review as asr

        anchor = [{"start": .1, "end": .3, "word": "tap", "probability": .97},
                  {"start": .3, "end": .6, "word": "square", "probability": .97},
                  {"start": .6, "end": .92, "word": "repeatedly", "probability": .97}]
        primary = asr.SpeechRows([{"words": anchor}], {"intervals": []})
        alternate = asr.SpeechRows([{"words": anchor}], {"intervals": []})
        cloud = dict(segments=[dict(start=w["start"], end=w["end"], text=w["word"]) for w in anchor],
                     text="Tap square repeatedly. [sound of fighting]")
        issue = {"source_start": 11., "source_end": 11.4, "reason": "vad_without_asr"}
        self.assertTrue(asr.corroborate_short_nonlexical_gap(primary, alternate, cloud, 10., issue))
        alternate.review["intervals"] = [dict(issue, alternatives=["Not yet."])]
        self.assertFalse(asr.corroborate_short_nonlexical_gap(primary, alternate, cloud, 10., issue))

    def test_an_authorization_failure_with_a_request_id_blocks_failover(self):
        model = self.connect(iter([httpx.Response(403, headers={"x-river-request-id": "auth-403"})]))
        for _ in range(2):
            with self.assertRaises(RiverUncertain):
                self.cached(model, 1)
        self.assertEqual(self.models, [river.RIVER_MODEL])
        self.assertEqual(len(self.job.river_state._read()["pending"]), 1)

    def test_recovering_a_lost_response_respects_the_combined_budget(self):
        from pipeline.automation import Budget, BudgetExceeded, active_budget

        model = self.connect(iter([httpx.ReadTimeout("lost")]))
        scope = active_budget.set(Budget(self.job.folder, .005))
        try:
            with self.assertRaises(RiverUncertain):
                self.cached(model, 1)
            with self.assertRaises(BudgetExceeded):
                self.cached(model, 1)
            self.assertEqual(self.models, [river.RIVER_MODEL])
            self.assertEqual(len(active_budget.get().entries()), 1)
            self.assertEqual(len(self.job.river_state._read()["pending"]), 1)
        finally:
            active_budget.reset(scope)

    def test_invalid_json_uses_compatible_reserve_and_validates_result(self):
        malformed = httpx.Response(200, json={"choices": [{"message": {"content": '{"events":'}}],
                                             "usage": {"prompt_tokens": 10, "completion_tokens": 2}})
        model = self.connect(iter([malformed, None]))
        self.cached(model, 1)
        self.assertEqual(self.models, [river.RIVER_MODEL, "deepseek-ai/DeepSeek-V4.1-Flash"])

    def test_disputed_source_identity_requires_stable_lexical_anchors(self):
        from pipeline import translation_coverage as coverage

        source = "I wish they'd let us meet Ralson at the show last year."
        alternatives = ["They'd let us meet Ralson at the show last year.",
                        "I wish they'd let us meet Ralston at the show last year."]
        self.assertEqual(coverage.disputed_source_identity(source, alternatives), "Ralson")
        self.assertIsNone(coverage.disputed_source_identity(source, [
            "They'd let us meet Ralson at the show last year.",
            "They'd never let us meet Ralson at all."]))

    def test_independent_russian_asr_does_not_accept_lost_negation_or_wrong_number(self):
        expected = dict(start=0., russian="Два самолёта не готовы.", english="Two planes are not ready.")
        local = editor.DubVerificationError("local readers disagree")
        local.readings = ["Два самолёта не готовы.", "Два самолёта готовы."]

        def segments(sentence):
            return [dict(text=word, start=i*.3, end=(i+1)*.3) for i, word in enumerate(sentence.split())]

        sound = segments(expected["russian"])
        heard, captions = editor.cloud_dub_anchors(expected, 2., local, sound, True)
        self.assertEqual(len(heard[0]["words"]), 4)
        self.assertTrue(captions)
        for bad in ("Два самолёта готовы.", "Три самолёта не готовы."):
            with self.subTest(bad=bad), self.assertRaises(editor.DubVerificationError):
                editor.cloud_dub_anchors(expected, 2., local, segments(bad), True)

    def test_analysis_estimate_uses_the_output_rate_for_uncached_requests(self):
        self.assertEqual(editor.estimate(400)["usd"], .019)

    def test_configured_independent_provider_recovers_an_ambiguous_503(self):
        from pipeline.automation import Budget, active_budget

        model = self.connect(iter([httpx.Response(503, headers={"x-river-request-id": "delayed"})]))
        requests = []

        def independent(request):
            requests.append(request)
            sent = json.loads(request.content)
            self.assertTrue(sent["provider"]["require_parameters"])
            self.assertEqual(sent["provider"]["max_price"]["completion"], .48)
            return httpx.Response(200, json={"id": "gen-test", "model": sent["model"],
                "choices": [{"message": {"content": '{"events":[]}'}}],
                "usage": {"prompt_tokens": 12, "completion_tokens": 2, "cost": .000002}})

        scope = active_budget.set(Budget(self.job.folder, .02))
        try:
            with self.assertRaises(RiverUncertain):
                self.cached(model, 1)
            with (patch.dict("os.environ", {"TWITCH_OPENROUTER_RECOVERY_KEY": "fixture-reserve"}),
                  httpx.Client(base_url="https://openrouter.ai/api/v1/", transport=httpx.MockTransport(independent)) as client):
                model.independent = client
                self.cached(model, 1)
            self.assertEqual(len(requests), 1)
            self.assertEqual(self.models, [river.RIVER_MODEL])
            self.assertEqual({r["provider"]: r["status"] for r in active_budget.get().entries().values()},
                             {"River": "reserved", "OpenRouter": "estimated"})
        finally:
            active_budget.reset(scope)

    def test_source_subtitles_correct_only_one_corroborated_identity(self):
        from pipeline import translation_coverage as coverage

        source = "Now I wish this is something Roxas that gave us earlier."
        locals_ = ["I wish this is something Rockstar gave us earlier.",
                   "I wish this is something rocks that gave us earlier."]
        caption = "is something Rockstar gave us earlier"
        self.assertEqual(coverage.subtitle_identity(source, locals_, caption),
                         "Now I wish this is something Rockstar gave us earlier.")
        self.assertIsNone(coverage.subtitle_identity(source, locals_, "is something Rockland gave us earlier"))
        self.assertIsNone(coverage.subtitle_identity(source, locals_, "is something Rockstar did not give us earlier"))

    def test_assembly_includes_disputed_name_after_audio_checks_reopen(self):
        from pipeline.twitch_workflow import Job

        state = {"studio_finalize": True, "source_url": "https://www.youtube.com/watch?v=abcdefghijk"}
        block = {"first_translation": "Ранний перевод.", "timing_status": "rechecking_audio"}
        self.assertTrue(Job._needs_source_identity_review(state, {"translation_blocks": [block]}))
        block["verified_source_text"] = "The corrected source."
        self.assertFalse(Job._needs_source_identity_review(state, {"translation_blocks": [block]}))
