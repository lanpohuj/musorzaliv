from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
import unittest
from unittest.mock import patch

from pipeline import twitch_editor as editor


def row(lo, hi, text, *, timed=True):
    return dict(start=lo, end=hi, text=text, words=[
        dict(start=lo, end=hi, word=text, probability=.95)
    ] if timed else [])


class SpeechReviewTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)
        self.source = self.folder / "source.wav"
        from pipeline import twitch_media as media
        media.ffmpeg("-f", "lavfi", "-i", "sine=d=12", str(self.source))
        self.speech = editor.LocalSpeech()

    def test_real_failure_shape_does_not_turn_pause_into_missing_speech(self):
        from pipeline.asr_review import detect
        import numpy as np
        from faster_whisper.vad import VadOptions
        options = []
        def vad(samples, config):
            options.append(config)
            return [dict(start=0, end=4000), dict(start=14000, end=16000)]
        with patch("faster_whisper.vad.get_speech_timestamps", side_effect=vad):
            self.assertEqual(detect(np.zeros(16000)), [(0., .25), (.875, 1.)])
        self.assertLess(options[0].min_silence_duration_ms, VadOptions().min_silence_duration_ms)

    def test_segment_text_without_word_times_is_preserved(self):
        with patch("pipeline.asr_review.detect", return_value=[(1., 2.)]), \
                patch.object(self.speech, "read", return_value=[row(1, 2, "hello", timed=False)]) as read:
            result = self.speech.from_video(self.source, self.folder, True, vad_filter=False)
        self.assertEqual(result[0]["words"], [])
        self.assertEqual(result.review["status"], "success")
        self.assertEqual(result.review["segment_only"], 1)
        read.assert_called_once()

    def test_empty_asr_is_explicit_and_retry_is_local_auto_without_vad(self):
        with patch("pipeline.asr_review.detect", return_value=[(4., 5.)]), \
                patch.object(self.speech, "read", return_value=[]) as read:
            result = self.speech.from_video(self.source, self.folder, True, start=6, end=12, assess=True)
        self.assertEqual(result, [])
        self.assertEqual(result.review["status"], "uncertain")
        self.assertEqual(result.review["intervals"][0]["source_start"], 10)
        self.assertEqual(result.review["intervals"][0]["source_end"], 11)
        self.assertEqual(read.call_args_list[-1].args[1], None)
        self.assertFalse(read.call_args_list[-1].kwargs["vad_filter"])
        self.assertEqual(result.review["attempts"], 2)

    def test_concurrent_extracts_have_independent_paths_and_lifetime(self):
        barrier = Barrier(2)
        paths = []
        def extract(source, target, start, end):
            target.write_text(str(start))
            paths.append(target)
            barrier.wait(timeout=3)
        def read(path, *args, **kwargs):
            return [row(0, 1, path.read_text())]
        with patch("pipeline.twitch_editor.wav", side_effect=extract), patch.object(editor.LocalSpeech, "read", side_effect=read):
            with ThreadPoolExecutor(2) as worker:
                calls = [worker.submit(editor.LocalSpeech().from_video, self.source, self.folder, True,
                                       start=i, end=i+1, assess=False) for i in (0, 1)]
                self.assertEqual([f.result()[0]["text"] for f in calls], ["0", "1"])
        self.assertEqual(len(set(paths)), 2)
        self.assertFalse(any(p.exists() for p in paths))

    def test_invalid_window_offset_is_reported_and_does_not_publish_the_text(self):
        with patch("pipeline.asr_review.detect", return_value=[]), \
                patch.object(self.speech, "read", return_value=[row(31, 32, "outside")]):
            result = self.speech.from_video(self.source, self.folder, True, start=6, end=12, vad_filter=False)
        self.assertEqual(result, [])
        self.assertEqual(result.review["intervals"], [
            dict(source_start=6, source_end=12, status="NEEDS_ASR_REVIEW", reason="invalid_asr_timing")
        ])

    def test_point_word_anchor_does_not_erase_segment_text(self):
        phrase = dict(start=1, end=2, text="a test")
        phrase["words"] = [dict(word="a", start=1, end=1), dict(word="test", start=1, end=2)]
        with patch("pipeline.asr_review.detect", return_value=[(1, 2)]), \
                patch.object(self.speech, "read", return_value=[phrase]):
            result = self.speech.from_video(self.source, self.folder, True, vad_filter=False)
        self.assertEqual(result.review["status"], "success")
        self.assertEqual(result[0]["words"], phrase["words"])

    def test_non_speech_fixture_does_not_require_a_retry(self):
        from pipeline import twitch_media as media
        for label, expression in (
            ("tones", "aevalsrc=.09*sin(2*PI*262*t)+.07*sin(2*PI*330*t)+.05*sin(2*PI*392*t):d=3"),
            ("effects", "aevalsrc=.1*random(0)*lt(mod(t\\,1)\\,.2):d=3"),
        ):
            with self.subTest(label=label):
                media.ffmpeg("-f", "lavfi", "-i", expression, str(self.source))
                with patch.object(self.speech, "read", return_value=[]) as read:
                    result = self.speech.from_video(self.source, self.folder, True, vad_filter=False)
                self.assertEqual(result.review["status"], "no_speech_confirmed")
                read.assert_called_once()

    def test_cache_status_and_revision_controls(self):
        from pipeline import asr_review as audit
        path = self.folder/"cache.json"
        counts = []
        def failed():
            counts.append(False)
            return audit.failure(10, 12, "recognizer_error")
        def okay():
            counts.append(True)
            return [row(0, 1, "hello")]
        self.assertEqual(audit.cached(path, 10, 12, failed).review["status"], "retryable_failure")
        self.assertEqual(audit.cached(path, 10, 12, okay)[0]["text"], "hello")
        self.assertEqual(audit.cached(path, 10, 12, failed)[0]["text"], "hello")
        self.assertEqual(counts, [False, True])
        same = dict(model="small", language="en", vad_filter=True, audio="normal")
        expected = audit.cache_identity(same, "digest", 10, 12)
        for key, value in dict(model="turbo", language=None, vad_filter=False, audio="raw").items():
            self.assertNotEqual(expected, audit.cache_identity({**same, key: value}, "digest", 10, 12))
        self.assertNotEqual(expected, audit.cache_identity(same, "other", 10, 12))
        self.assertNotEqual(expected, audit.cache_identity(same, "digest", 11, 12))

    def test_one_failed_window_does_not_erase_nine_or_block_studio_map(self):
        from pipeline import asr_review as audit, full_story_run as story
        from pipeline.twitch_workflow import Jobs
        jobs = Jobs(self.folder / "jobs", self.folder / "outputs")
        job = jobs.create("", "fixture", dubbing=False)
        (job.folder/"source.wav").write_bytes(self.source.read_bytes())
        job.update(source="source.wav", source_info={"duration": 200, "audio": True}, story_visual=False)
        windows = [(float(i), float(i+20)) for i in range(0, 200, 20)]
        def local(*args, start, end, **kwargs):
            if start == 80:
                return audit.failure(start, end, "recognizer_error", attempts=1)
            return [row(1, 2, f"text {start}")]
        with (patch.object(editor, "window_ranges", return_value=windows),
              patch.object(editor.LocalSpeech, "provenance", return_value={"fixture": 1}),
              patch.object(editor.LocalSpeech, "from_video", side_effect=local) as read,
              patch.object(story.story_analysis, "chapters", return_value=[]),
              patch.object(story.story_analysis, "scene_changes", return_value=[90]),
              patch.object(story.story_analysis, "screen_headings", return_value=([], {})),
              patch.object(editor, "create_editor", side_effect=AssertionError("Cloud called"))):
            story.run(job)
            state = job.read()
            self.assertEqual(state["status"], "review")
            self.assertEqual(state["story_map"]["asr_summary"]["needs_review"], 1)
            self.assertEqual(state["story_map"]["asr_intervals"][0]["source_start"], 80)
            self.assertEqual(state["story_map"]["asr_intervals"][0]["source_end"], 100)
            self.assertEqual(len(list(job.folder.glob("asr-review-*.json"))), 10)
            self.assertEqual(len(editor.read_json(story.evidence_path(job.folder, state["story_map"]))["speech"]), 9)
            self.assertEqual(state["story_map"]["parts"][-1]["end"], 200)
            self.assertEqual(read.call_count, 10)
            story.run(job)
            self.assertEqual(read.call_count, 10)

    def test_unresolved_source_blocks_translation_and_tts_before_cloud(self):
        from pipeline import asr_review as audit
        from pipeline.twitch_workflow import Jobs
        jobs = Jobs(self.folder / "jobs", self.folder / "outputs")
        job = jobs.create("", "fixture", dubbing=True)
        (job.folder/"source.wav").write_bytes(self.source.read_bytes())
        job.update(source="source.wav", source_info={"duration": 12, "audio": True},
                   clips=[dict(id="clip", title="clip", selected=True, start=0., end=12., turns=[])])
        result = audit.failure(2, 3, "recognizer_error")
        with (patch.object(editor.LocalSpeech, "from_video", return_value=result),
              patch.object(editor.LocalSpeech, "provenance", return_value={}),
              patch.object(editor, "create_editor") as river,
              patch.object(editor, "FishVoices") as fish):
            job.script()
            self.assertEqual(job.read()["status"], "review")
            self.assertFalse(job.read()["clips"][0]["scripted"])
            job.preview()
            self.assertEqual(job.read()["status"], "review")
            self.assertEqual(job.read()["clips"][0]["asr_review"]["intervals"][0]["source_start"], 2)
            river.assert_not_called()
            fish.assert_not_called()

    def test_unsupported_asr_text_is_visible_only_as_a_review_candidate(self):
        with patch("pipeline.asr_review.detect", return_value=[]), \
                patch.object(self.speech, "read", return_value=[row(0, 1, "You")]):
            result = self.speech.from_video(self.source, self.folder, True, vad_filter=False)
        self.assertFalse(result)
        self.assertEqual(result.review["status"], "uncertain")
        self.assertEqual(result.review["intervals"][0]["alternatives"], ["You"])

    def test_http_reads_and_retries_only_a_saved_interval(self):
        from fastapi.testclient import TestClient
        from time import sleep
        from pipeline import asr_review as audit
        from pipeline.twitch_web import create_app
        from pipeline.twitch_workflow import Jobs
        jobs = Jobs(self.folder / "jobs", self.folder / "outputs")
        job = jobs.create("", "ASR", dubbing=False)
        (job.folder/"source.wav").write_bytes(self.source.read_bytes())
        clip = dict(id="a"*20, title="clip", start=2., end=10., selected=True, turns=[])
        folder = job.folder / clip["id"]
        folder.mkdir()
        evidence = audit.failure(5, 6, "recognizer_error")
        provenance = {"fixture": 1}
        with patch.object(editor.LocalSpeech, "provenance", return_value=provenance):
            job.update(source="source.wav", source_info={"duration": 12., "audio": True}, status="review", clips=[clip])
            with patch.object(editor.LocalSpeech, "from_video", return_value=evidence):
                report = job._reviewed_speech(self.speech, folder, True, 2, 10, None, False)
                job._record_clip_speech(clip, report)
            job.update(clips=[clip])
            fixture = [row(0, 1, "new text")]
            with (patch.object(editor.LocalSpeech, "from_video", return_value=fixture) as local,
                  TestClient(create_app(jobs), base_url="http://127.0.0.1") as client):
                prefix = f"/api/jobs/{job.id}"
                headers = {"x-twitch-token": client.get("/api/status").json()["token"]}
                context = client.get(f"{prefix}/asr-context?clip_id={clip['id']}&index=0")
                self.assertEqual(context.json(), {"rows": []})
                launch = client.post(prefix+"/action", headers=headers, json={
                    "action":"asr-retry", "speech_clip":clip["id"], "speech_index":0
                })
                self.assertEqual(launch.json()["status"], "transcribing")
                for _ in range(50):
                    state = job.read()
                    if state["status"] != "transcribing":
                        break
                    sleep(.02)
                self.assertEqual(state["status"], "review")
                self.assertEqual(state["asr_retry_results"]["5.000:6.000"]["rows"][0]["start"], 5)
                self.assertEqual(local.call_args.kwargs["start"], 5)
                self.assertEqual(local.call_args.kwargs["end"], 6)
                self.assertEqual([state["clips"][0]["start"], state["clips"][0]["end"]], [2, 10])
