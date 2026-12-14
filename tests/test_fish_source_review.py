import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

import httpx
import ormsgpack
from fishaudio import FishAudio

from pipeline import automation, fish_source_review as review, twitch_editor as editor
from pipeline.speech_integrity import source_hash


class FishSourceReviewTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = self.root / "speech.wav"
        with wave.open(str(self.source), "wb") as audio:
            audio.setparams((1, 2, 16000, 0, "NONE", ""))
            audio.writeframes(b"\x00\x00" * 48000)
        self.fingerprint = source_hash(self.source)
        self.budget = automation.Budget(self.root, None)
        token = automation.active_budget.set(self.budget)
        self.addCleanup(automation.active_budget.reset, token)
        self.calls = []
        self.result = dict(text="Go!", segments=[dict(start=.2, end=.6, text="Go!")], duration=2.,
                           speaker_turns=[dict(start=.2, end=.6, text="Go!", speaker="speaker:0")],
                           request_id="one")

        def handle(request):
            self.calls.append(request)
            if isinstance(self.result, Exception):
                raise self.result
            if isinstance(self.result, int):
                return httpx.Response(self.result, headers={"Retry-After": "10"}, json={"message": "test"})
            return httpx.Response(200, json=self.result)

        self.fish = editor.FishVoices()
        self.fish._client = FishAudio(api_key="mock", httpx_client=httpx.Client(
            base_url="https://api.fish.audio", transport=httpx.MockTransport(handle)))
        self.addCleanup(self.fish.close)

    def run_window(self, **options):
        return review.transcribe(self.source, self.root, self.fingerprint, 1., 3., variant="context",
                                 fish=self.fish, **options)

    def test_wire_model_timestamps_and_cache(self):
        self.assertIsNone(self.run_window(cache_only=True))
        first = self.run_window()
        self.assertFalse(first["cache_hit"])
        self.assertEqual(first["speaker_turns"][0]["speaker"], "speaker:0")
        self.assertEqual(first["segments"][0]["start"], .2)
        self.assertEqual(self.run_window(cache_only=True)["segments"], first["segments"])
        self.assertTrue(self.run_window()["cache_hit"])
        req, = self.calls
        self.assertEqual(req.headers["model"], "transcribe-2-pro")
        payload = ormsgpack.unpackb(req.content)
        self.assertFalse(payload["ignore_timestamps"])
        self.assertEqual(payload["language"], "en")
        self.assertEqual(payload["audio"][:4], b"RIFF")
        entry, = self.budget.entries().values()
        self.assertEqual(entry["status"], "estimated")
        self.assertEqual(entry["usd"], first["estimated_usd"])
        self.assertFalse(list(self.root.glob("*.request")))

    def test_timeout_not_replayed_on_restart(self):
        self.result = httpx.ReadTimeout("test")
        for _ in range(2):
            with self.assertRaises(editor.FishSynthesisUncertain):
                self.run_window()
            automation.active_budget.set(automation.Budget(self.root, None))
        self.assertEqual(len(self.calls), 1)
        entry, = self.budget.entries().values()
        self.assertEqual(entry["status"], "reserved")

    def test_throttle_removes_reservation_and_defers(self):
        self.result = 429
        for _ in range(2):
            with self.assertRaises(automation.FishUnavailable):
                self.run_window()
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(self.budget.entries(), {})

    def test_reject_loop_without_rebilling(self):
        self.result.update(text="Go " * 25, segments=[
            dict(start=i*.06, end=i*.06+.05, text="Go") for i in range(25)])
        for _ in range(2):
            with self.assertRaises(editor.EditError):
                self.run_window()
        self.assertEqual(len(self.calls), 1)
        entry, = self.budget.entries().values()
        self.assertEqual(entry["status"], "estimated")

    def test_budget_and_missing_key_never_dispatch(self):
        self.budget.limit = 0
        with self.assertRaises(automation.BudgetExceeded):
            self.run_window()
        self.budget.limit = None
        with patch.dict("os.environ", FISH_API_KEY=""):
            with self.assertRaises(editor.EditError):
                review.transcribe(self.source, self.root, self.fingerprint, 1., 3., variant="context")
        self.assertFalse(self.calls)
        self.assertFalse(self.budget.entries())

    def test_jitter_or_variant_cannot_evade_a_pending_charge(self):
        self.result = httpx.ReadTimeout("lost")
        with self.assertRaises(editor.FishSynthesisUncertain):
            self.run_window()
        for variant in ("context", "mix"):
            with self.assertRaises(editor.FishSynthesisUncertain):
                review.transcribe(self.source, self.root, self.fingerprint, 1.01, 2.99,
                                  variant=variant, fish=self.fish)
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(len(self.budget.entries()), 1)

    def test_malformed_paid_evidence_is_quarantined_not_repeated(self):
        self.result["segments"][0]["end"] = 10.
        for _ in range(2):
            with self.assertRaises(editor.EditError):
                self.run_window()
        self.assertEqual(len(self.calls), 1)
        self.assertFalse(list(self.root.glob("fish-asr-*.json")))
        self.assertEqual(len(list(self.root.glob("fish-asr-*.rejected"))), 1)

    def test_legacy_cache_hit_before_any_request(self):
        from pipeline import twitch_media as media
        proof = [editor.FISH_ASR_MODEL, self.fingerprint, "en", 1., 3., media.ASR_AUDIO_FILTER]
        path = self.root / f"fish-asr-{editor.stable_id(proof)}.json"
        editor.write_json(path, dict(self.result, provenance=proof))
        result = review.transcribe(self.source, self.root, self.fingerprint, 1., 3., fish=self.fish)
        self.assertTrue(result["cache_hit"])
        self.assertFalse(self.calls)
        self.assertFalse(self.budget.entries())

    def test_untimed_transcript_loop_cannot_be_used_as_evidence(self):
        self.result.update(text="Go now. " * 12, segments=[])
        with self.assertRaises(editor.EditError):
            self.run_window()

    def test_credit_rejection_is_not_an_uncertain_charge(self):
        self.result = 402
        with self.assertRaises(automation.ProviderBalanceExhausted):
            self.run_window()
        self.assertEqual(self.budget.entries(), {})
        self.assertFalse(list(self.root.glob("*.request")))
