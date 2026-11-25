import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import patch

from pipeline import twitch_editor as editor, twitch_media as media
from pipeline.twitch_workflow import Jobs


class StudioAnalysisPlanTests(unittest.TestCase):
    def test_standard_budget_and_nearby_independent_payoffs(self):
        from pipeline.analysis_plan import budgets, unique_candidates
        duration = 981.147
        seeds = [
            dict(candidate_id=str(i), start=i*3, peak=i*3+2, end=i*3+5, title=f"event {i}", evidence=f"payoff {i}")
            for i in range(235)
        ]
        duplicate = {**seeds[0], "candidate_id": "duplicate"}
        adjacent = dict(candidate_id="adjacent", start=1, peak=2.1, end=5, title="different action", evidence="a reversal")
        kept, grouped = unique_candidates([*seeds, duplicate, adjacent])
        self.assertEqual(len(kept), 236)
        self.assertEqual(grouped[0][0]["candidate_id"], "duplicate")
        standard = budgets(duration, "standard", len(kept))
        self.assertLess(standard["reviews"], 50)
        self.assertGreater(budgets(duration, "deep", len(kept))["reviews"], standard["reviews"])
        self.assertGreater(budgets(3600, "standard", 235)["reviews"], standard["reviews"])
        self.assertEqual(budgets(10, "standard", 2)["reviews"], 2)

    def test_pause_persists_and_resume_reuses_first_scan(self):
        with TemporaryDirectory() as tmp:
            paths = Path(tmp)
            manager = Jobs(paths/"jobs", paths/"out")
            job = manager.create("", "fixture")
            job.update(source="sample.mp4", source_info={"duration": 240., "audio": False},
                       status="analyzing", operation="analyze")
            job.source.touch()
            scans = []

            class Provider:
                model = "fixture"

                def scan(self, video, duration, **kwargs):
                    scans.append(duration)
                    if len(scans) == 1:
                        manager.pause_analysis(job)
                    return editor.Scan(events=[]), {"input": 0, "output": 0}

                def close(self):
                    pass

            with (patch.object(editor, "create_editor", return_value=Provider()),
                  patch.object(media, "visual_bursts", return_value=[]),
                  patch.object(media, "cloud_window", side_effect=lambda src, lo, hi, dest, **kw: dest.touch())):
                manager._run(job, "analyze")
                self.assertEqual(job.read()["status"], "paused")
                reopened = Jobs(paths/"jobs", paths/"out")
                reopened.start(reopened.get(job.id), "retry")
                reopened.worker.shutdown()
                self.assertEqual(job.read()["status"], "review")
            self.assertEqual(len(scans), len(editor.window_ranges(240)))

    def test_original_russian_bypasses_translation_and_tts_planning(self):
        from unittest.mock import Mock
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            job = Jobs(root/"jobs", root/"out").create("", "Russian")
            job.update(source="sample.mp4")
            job.source.touch()
            clip = dict(id="fixture", start=0, end=10, peak=5)
            model = Mock()
            speech = Mock(detected_language="ru")
            speech.provenance.return_value = {"model": "fixture"}
            speech.from_video.return_value = [{"start": 1, "end": 3, "text": "Это оригинальная речь."}]
            job._script_clip(clip, model, speech, True)
            self.assertTrue(clip["dub_original"])
            self.assertEqual(clip["turns"], [])
            model.adapt.assert_not_called()
            import json
            clip.update(selected=True, title="Русская речь", camera_mode="off")
            job.update(dubbing=True, overlay_mode="subtitles_only", source_info={"audio": True}, clips=[clip])
            with (patch.object(editor, "LocalSpeech", return_value=speech),
                  patch.object(editor, "FishVoices", side_effect=AssertionError("TTS called")),
                  patch.object(media, "render", return_value=10.)):
                job.preview()
            prepared = json.loads((job.folder/clip["id"]/"prepared.json").read_text())
            self.assertFalse(prepared["voice"])
            self.assertEqual(prepared["cues"][0]["text"], "Это оригинальная речь.")

    def test_overlapping_different_verified_payoffs_both_survive(self):
        first = dict(start=10, peak=15, end=28, score=90, evidence="The door drops", title="Door")
        other = dict(start=10, peak=15.1, end=28, score=89, evidence="The cat startles the dog", title="Cat")
        self.assertEqual(editor.deduplicate([first, other]), [first, other])

    def test_reserve_adds_another_pass_without_repeat_refinements(self):
        import json
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            manager = Jobs(root/"jobs", root/"out")
            job = manager.create("", "reserve")
            job.update(source="sample.mp4", source_info={"duration": 1190., "audio": False},
                       analysis_quality="fast", status="source_ready")
            job.source.touch()
            calls = []

            class Provider:
                model = "fixture"

                def scan(self, video, duration, **kwargs):
                    lo = int(video.read_text())
                    return editor.Scan(events=[editor.Event(
                        start=i, peak=i+1, end=i+2, title=f"Scene {lo+i}", kind="play", hook=80,
                        payoff=80, standalone=80, energy=80, reason="setup", evidence=f"Payoff {lo+i}"
                    ) for i in range(10, int(duration)-2, 20)]), {"input": 0, "output": 0}

                def refine(self, video, seed, *args, **kwargs):
                    calls.append(seed["candidate_id"])
                    return editor.Refinement(event=None, cameras=[]), {"input": 0, "output": 0}

                def close(self):
                    pass

            with (patch.object(editor, "create_editor", return_value=Provider()),
                  patch.object(media, "visual_bursts", return_value=[]),
                  patch.object(media, "cloud_window", side_effect=lambda src, lo, hi, dest, **kw: dest.write_text(str(int(lo))))):
                job.analyze()
                before = len(calls)
                self.assertTrue(job.read()["analysis_remaining"]["candidates"])
                manager.start(job, "more")
                manager.worker.shutdown()
            self.assertEqual(job.read()["analysis_pass"], 2)
            self.assertGreater(len(calls), before)
            self.assertEqual(len(calls), len(set(calls)))
            self.assertGreater(len(json.loads((job.folder/"analysis-reserve.json").read_text())["candidates"]), 0)

    def test_river_analysis_does_not_rebill_after_read_timeout(self):
        import httpx
        from unittest.mock import Mock
        from pipeline.twitch_river import RiverEditor, RIVER_MODEL
        model = RiverEditor.__new__(RiverEditor)
        model.model = RIVER_MODEL
        model.limit_analysis_requests = True
        model.client = Mock()
        model.client.post.side_effect = httpx.ReadTimeout("potentially charged")
        with self.assertRaisesRegex(media.EditError, "ReadTimeout"):
            model.query("fixture", editor.Scan)
        self.assertEqual(model.client.post.call_count, 1)

    def test_api_blocks_translation_when_dubbing_is_off(self):
        from fastapi.testclient import TestClient
        from pipeline.twitch_web import create_app
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            manager = Jobs(root/"jobs", root/"out")
            job = manager.create("https://www.youtube.com/watch?v=r3oAEokOT5w", "YouTube")
            self.assertFalse(job.read()["dubbing"])
            job.update(status="review")
            with (TestClient(create_app(manager), base_url="http://localhost") as client,
                  patch.object(editor, "FishVoices", side_effect=AssertionError("Fish called")),
                  patch.object(editor, "create_editor", side_effect=AssertionError("translation called"))):
                headers = {"x-twitch-token": client.get("/api/status").json()["token"]}
                response = client.post(f"/api/jobs/{job.id}/action", headers=headers,
                                       json={"action": "script", "dubbing": False, "clips": []})
                self.assertEqual(response.status_code, 400)
                self.assertIn("Включите русский дубляж", response.json()["detail"])
                self.assertEqual(job.read()["status"], "review")

    def test_cached_asr_joins_windows_without_repeating_overlap_words(self):
        from pipeline.analysis_plan import cached_dialogue
        windows = [(0, 150), (110, 260)]
        rows = {0: [{"start": 127., "end": 132., "text": "left shared", "words": [
                    {"word": "left", "start": 127., "end": 128.},
                    {"word": "shared", "start": 130.1, "end": 131.}]}],
                110: [{"start": 17.1, "end": 24., "text": "left shared right", "words": [
                    {"word": "left", "start": 17.1, "end": 18.},
                    {"word": "shared", "start": 20.1, "end": 21.},
                    {"word": "right", "start": 23., "end": 24.}]}]}
        result = cached_dialogue(windows, lambda start, _: rows.get(start), 120., 170.)
        self.assertEqual(" ".join(r["text"] for r in result), "left shared right")
        self.assertAlmostEqual(result[-1]["words"][-1]["end"], 14)
        self.assertIsNone(cached_dialogue(windows, lambda start, _: rows.get(start) if start == 0 else None, 120., 170.))
