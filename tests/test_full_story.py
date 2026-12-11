import unittest

from pipeline import full_story


def dialogue(start, end, theme):
    return [dict(start=at, end=at+3, text=f"{theme} details build the explanation.")
            for at in range(start, end, 4)]


class FullStoryTests(unittest.TestCase):
    def test_story_map_serializes_in_memory_numpy_asr_times_with_scene_evidence(self):
        import json
        import numpy as np
        from pipeline import narrative

        speech = [dict(start=np.float64(0.1), end=np.float64(12.0), text="We finished the first plan."),
                  dict(start=np.float64(14.0), end=np.float64(24.0), text="Now let's talk about the next job.")]
        story = narrative.build("fixture", 30., dict(speech=speech, scenes=[14.]))
        self.assertIs(story["boundary_candidates"][0]["visual_cut"], True)
        json.dumps(story, allow_nan=False)

    def test_complete_partition_keeps_long_story_and_interlude(self):
        speech = dialogue(0, 76, "engine cylinder spark") + dialogue(90, 250, "lake kayak rowing")
        evidence = dict(speech=speech, markers=[{"at": 76, "text": "Interlude"}, {"at": 90, "text": "Kayak"}],
                        scenes=[76, 90, 140])
        result = full_story.build("fixture", 250.3, evidence)
        rows = result["parts"]
        self.assertEqual(rows[0]["start"], 0)
        self.assertEqual(rows[-1]["end"], 250.3)
        self.assertTrue(all(a["end"] == b["start"] for a, b in zip(rows, rows[1:])))
        self.assertTrue(any(row["duration"] > 120 and row["duration_explanation"] for row in rows))
        self.assertNotIn("recommended", [r["category"] for r in rows])
        self.assertTrue(any(r["category"] in {"transition", "uncertain"} for r in rows))

    def test_never_proposes_an_ad_without_speech_pause(self):
        speech = [dict(start=0., end=70., text="Unbroken sentence.")]
        self.assertIsNone(full_story.ad_point(0., 70., speech, [], None))
        speech = [dict(start=0., end=27., text="Setup."), dict(start=29., end=70., text="The outcome.")]
        self.assertEqual(full_story.ad_point(0., 70., speech, [27.9], 60), 28.)
        self.assertIsNone(full_story.ad_point(0., 70., speech, [], 28.))
        speech[0]["text"] = "Here's an example."
        self.assertIsNone(full_story.ad_point(0., 70., speech, [27.9], 60))

    def test_no_cut_inside_speech_and_no_five_clip_limit(self):
        speech = sum([dialogue(at, at+48, f"موضوع{i} specific{i}") for i, at in enumerate(range(0, 420, 60))], [])
        markers = [dict(at=at+1, text=f"Section {at}") for at in range(60, 420, 60)]
        rows = full_story.build("fixture", 420., dict(speech=speech, markers=markers, scenes=[]))["parts"]
        self.assertGreater(len(rows), 5)
        self.assertTrue(all(not (r["start"]+.10 < s["end"] and r["start"]-.10 > s["start"])
                            for s in speech for r in rows[1:]))

    def test_boundaries_edit_merge_split_and_recover(self):
        evidence = dict(speech=[], markers=[], scenes=[])
        original = full_story.build("x", 130, evidence)
        first = original["parts"][0]["story_id"]
        split = full_story.edit(original, evidence, "split", first, at=55)
        self.assertEqual([(r["start"], r["end"]) for r in split["parts"]], [(0, 55), (55, 130)])
        edited = full_story.edit(split, evidence, "bounds", split["parts"][0]["story_id"], start=0, end=60)
        self.assertEqual(edited["parts"][1]["start"], 60)
        merged = full_story.edit(edited, evidence, "merge", edited["parts"][0]["story_id"])
        recovered = full_story.edit(merged, evidence, "recover", None, start=10, end=80)
        self.assertEqual([(r["start"], r["end"]) for r in recovered["parts"]], [(0, 10), (10, 80), (80, 130)])
        self.assertEqual(len(recovered["edits"]), 4)
        self.assertEqual(original["parts"][0]["end"], 130)

    def test_default_and_bounded_remote_work(self):
        self.assertEqual(full_story.default_mode(dict(youtube_url="url", source_info={"duration": 954})), "stories")
        self.assertEqual(full_story.default_mode(dict(source_info={"duration": 954})), "highlights")
        self.assertLessEqual(full_story.review_limit(954, "standard"), 8)

    def test_pause_and_scene_do_not_split_an_unfinished_sentence(self):
        self.assertTrue(full_story.dependent_boundary("Did I deserve it? Of course,", "I did."))
        self.assertTrue(full_story.dependent_boundary("They filmed a long", "scene outside."))
        self.assertTrue(full_story.dependent_boundary("Was it worth the price?", "No, I returned it."))
        self.assertTrue(full_story.dependent_boundary("So it was designed for you.", "Yes, we made it for ourselves."))
        self.assertTrue(full_story.dependent_boundary("You've received an award.", "You kidding me, right?"))
        self.assertTrue(full_story.dependent_boundary("Here's an example.", "Hello, it's been years."))
        self.assertFalse(full_story.dependent_boundary("That was the explanation.", "Alright, moving on to point three."))


class FullStoryIntegrationTests(unittest.TestCase):
    def test_real_media_and_studio_http_curation_with_no_provider(self):
        from pathlib import Path
        import tempfile
        from time import sleep
        from unittest.mock import patch
        from fastapi.testclient import TestClient
        from pipeline import twitch_media as media
        from pipeline.twitch_web import create_app
        from pipeline.twitch_workflow import Jobs

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            jobs = Jobs(root / "jobs", root / "outputs")
            job = jobs.create("", "Whole source", overlay_mode="title_only", dubbing=False)
            source = job.folder / "source.mp4"
            media.ffmpeg("-f", "lavfi", "-i", "testsrc2=s=160x120:r=30:d=4", "-an", "-c:v", "libx264", str(source))
            job.update(source=source.name)
            job.prepare_source()
            with (TestClient(create_app(jobs), base_url="http://127.0.0.1") as client,
                  patch("pipeline.twitch_editor.create_editor", side_effect=AssertionError("Paid editor called")),
                  patch("pipeline.twitch_editor.FishVoices", side_effect=AssertionError("Fish called")),
                  patch("pipeline.twitch_editor.analysis_config", return_value=("River", "unset", False))):
                prefix = f"/api/jobs/{job.id}"
                headers = {"x-twitch-token": client.get("/api/status").json()["token"]}
                remote = client.post(prefix+"/action", headers=headers,
                                     json=dict(action="analyze", analysis_mode="stories", story_visual=True))
                self.assertEqual(remote.status_code, 400)
                launched = client.post(prefix+"/action", headers=headers, json=dict(action="analyze", analysis_mode="stories"))
                self.assertEqual(launched.json()["status"], "analyzing")
                from time import monotonic

                deadline = monotonic() + 30
                while True:
                    job_state = client.get(prefix).json()
                    if job_state["status"] != "analyzing" or monotonic() >= deadline:
                        break
                    sleep(.05)
                self.assertEqual(job_state["status"], "review", job_state)
                story = job_state["story_map"]
                self.assertEqual(story["statistics"]["river_requests"], 0)
                self.assertEqual(story["duration"], 4)
                self.assertEqual(len(story["parts"]), 1)
                sid = story["parts"][0]["story_id"]
                def submit(**payload):
                    response = client.post(prefix+"/story-map", headers=headers, json=payload)
                    self.assertEqual(response.status_code, 200, response.text)
                    return response.json()
                split = submit(action="split", revision=0, story_id=sid, at=2)
                sid = split["story_map"]["parts"][0]["story_id"]
                approve = submit(action="approve", revision=1, story_id=sid)
                queued = submit(action="queue", revision=2, story_id=sid)
                self.assertEqual(approve["story_map"]["parts"][0]["decision"], "approved")
                self.assertEqual(len(approve["clips"]), 1)
                clip = approve["clips"][0]
                self.assertEqual((clip["start"], clip["end"], clip["selected"]), (0, 2, True))
                self.assertEqual(queued["clips"][0]["id"], clip["id"])
                self.assertEqual(len(queued["clips"]), 1)
                self.assertFalse(queued["clips"][0]["ad_enabled"])
                self.assertEqual(client.get(prefix).json()["feedback"][sid]["vote"], "like")
                self.assertEqual(jobs.get(job.id).read()["story_map"]["revision"], 2)
                stale = client.post(prefix+"/story-map", headers=headers, json=dict(action="reject", revision=1, story_id=sid))
                self.assertEqual(stale.status_code, 400)
                rejected = submit(action="reject", revision=2, story_id=sid)
                self.assertFalse(rejected["clips"][0]["selected"])
                self.assertEqual(rejected["story_map"]["parts"][0]["decision"], "rejected")
                blocked = client.post(prefix+"/story-map", headers=headers,
                    json=dict(action="queue", revision=3, story_id=sid, confirm_unverified=True))
                self.assertEqual(blocked.status_code, 400)
                reapproved = submit(action="approve", revision=3, story_id=sid)
                self.assertEqual(reapproved["clips"][0]["id"], clip["id"])
                self.assertTrue(reapproved["clips"][0]["selected"])
                self.assertEqual(client.get(prefix+"/source-window?index=0").status_code, 200)

    def test_weak_visual_response_cannot_become_a_recommendation(self):
        row = full_story.build("fixture", 50., dict(speech=[], scenes=[], markers=[]))["parts"][0]
        proposal = full_story.PartReview(category="recommended", score=8, confidence=99, standalone=True,
                                         hook_at=1, payoff_at=40, title="Story", setup="Setup", development="Development",
                                         payoff="Payoff", ending="Ending", story_summary="Summary", reason="Reason")
        handled = full_story.annotate(row, proposal, [], [])
        self.assertEqual(handled["category"], "uncertain")
        self.assertIsNone(handled["recommended_ad_point"])

    def test_optional_river_checks_reuse_completed_requests_on_resume(self):
        from pathlib import Path
        import tempfile
        from unittest.mock import Mock, patch

        from pipeline import full_story_run
        from pipeline.highlight_trace import SelectionTrace
        from pipeline.twitch_river import RIVER_MODEL
        from pipeline.twitch_workflow import Jobs

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            jobs = Jobs(root / "jobs", root / "outputs")
            self.addCleanup(jobs.close)
            job = jobs.create("", "Story")
            job.update(source="source.mp4")
            evidence = dict(speech=[], scenes=[], markers=[])
            model = Mock()
            model.query.return_value = (full_story.PartReview(
                category="filler", score=8, confidence=90, standalone=False, hook_at=None, payoff_at=None,
                title="No story", setup="", development="", payoff="", ending="", story_summary="", reason="Empty test scene"),
                {"input": 5, "output": 5})
            with (patch("pipeline.twitch_editor.analysis_config", return_value=("River", RIVER_MODEL, True)),
                  patch("pipeline.twitch_editor.create_editor", return_value=model),
                  patch("pipeline.twitch_media.cloud_window") as prepare):
                for _ in range(2):
                    trace = SelectionTrace(job.folder, "fixture", 50, "test")
                    result = full_story.build("fixture", 50., evidence)
                    full_story_run._visual(job, job.read(), ["fingerprint"], result, evidence, trace, lambda *_: None)
                    self.assertEqual(result["parts"][0]["category"], "filler")
                self.assertEqual(model.query.call_count, 1)
                self.assertEqual(prepare.call_count, 1)
                self.assertEqual(trace.request_totals()["cache_hit"], 1)

    def test_title_only_story_with_manual_title_exports_original_sound_without_new_asr(self):
        from pathlib import Path
        import tempfile
        from unittest.mock import patch

        from pipeline import twitch_media as media
        from pipeline.twitch_web import curated_clip
        from pipeline.twitch_workflow import Jobs

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            jobs = Jobs(root / "jobs", root / "outputs")
            self.addCleanup(jobs.close)
            job = jobs.create("", "Story", overlay_mode="title_only", dubbing=False)
            source = job.folder / "source.mp4"
            media.ffmpeg("-f", "lavfi", "-i", "testsrc2=s=160x120:r=30:d=2",
                         "-f", "lavfi", "-i", "sine=d=2", "-c:v", "libx264", "-c:a", "aac", str(source))
            job.update(source=source.name)
            job.prepare_source()
            state = job.update(analysis_mode="stories")
            clip = curated_clip(state, 0., 2., "Story", dict(story_id="story", camera_mode="off"))
            clip.update(overlay_title=dict(text="My own title", origin="manual", bounds=[0.,2.]), camera_mode="off")
            job.update(clips=[clip])
            with (patch("pipeline.twitch_editor.LocalSpeech.from_video", side_effect=AssertionError("Extra ASR")),
                  patch("pipeline.twitch_editor.create_editor", side_effect=AssertionError("River")),
                  patch("pipeline.twitch_editor.FishVoices", side_effect=AssertionError("Fish"))):
                job.preview()
                job.export()
            exported = job.output / job.read()["files"][0]
            info = media.probe(exported)
            self.assertEqual((info.width, info.height, info.duration, info.audio), (1080, 1920, 2, True))
