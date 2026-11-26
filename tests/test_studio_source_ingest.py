from pathlib import Path
import shutil
import subprocess
import tempfile
import time
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from pipeline import twitch_media as media
from pipeline.twitch_web import create_app
from pipeline.twitch_workflow import Jobs


VIDEO_ID = "IQZ7nDLWfWc"
URL = f"https://www.youtube.com/watch?v={VIDEO_ID}"


class SourceIngestTests(unittest.TestCase):
    def test_normalization(self):
        for url in (URL, f" ({URL},) ", f"https://youtu.be/{VIDEO_ID}?si=test",
                    f"https://youtube.com/shorts/{VIDEO_ID}", f"https://m.youtube.com/live/{VIDEO_ID}"):
            self.assertEqual(media.youtube_url(url), URL)
        self.assertEqual(media.youtube_url("https://youtu.be/ab-CD_ef012"), "https://www.youtube.com/watch?v=ab-CD_ef012")

    def test_invalid_id_rejected_before_job_creation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            jobs = Jobs(root / "jobs", root / "outputs")
            self.addCleanup(jobs.close)
            for url in ("https://youtu.be/short", URL + "%2C", URL + "&v=AAAAAAAAAAA",
                        "https://youtu.be/IQZ7n\tDLWfWc"):
                with self.assertRaises(media.SourceError):
                    jobs.create(url, "bad")
            self.assertFalse(jobs.root.exists())

    def test_youtube_exit_classification_does_not_disclose_stderr(self):
        cases = [
            ("WARNING: HTTP Error 429: Too Many Requests\nERROR: Sign in to confirm you’re not a bot", "youtube_rate_limited"),
            ("ERROR: This video is private", "youtube_unavailable"),
            ("ERROR: requested format is not available", "youtube_format"),
            ("ERROR: [Merger] Postprocessing: Error opening output", "source_merge"),
            ("ERROR: Connection reset by peer", "source_network"),
            ("ERROR: HTTP Error 403: Forbidden", "youtube_forbidden"),
            ("ERROR: unexpected downloader error", "source_download_failed"),
        ]
        for output, code in cases:
            with self.subTest(code=code), tempfile.TemporaryDirectory() as directory:
                with patch.object(media, "_youtube_command", return_value=["yt-dlp"]), \
                     patch.object(media.subprocess, "run", return_value=subprocess.CompletedProcess(
                         ["yt-dlp"], 1, "", output + "\nCookie: DONT_LOG_THIS")) as runner:
                    with self.assertRaises(media.SourceError) as caught:
                        media.fetch_youtube(URL, Path(directory))
                self.assertEqual(caught.exception.code, code)
                self.assertEqual(caught.exception.exit_code, 1)
                self.assertNotIn("DONT_LOG_THIS", str(caught.exception))
                self.assertEqual(runner.call_count, 1)

    def test_missing_dependencies(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            for patches, code in (({"module_available": False, "runtime": ""}, "ytdlp_missing"),
                                  ({"module_available": True, "runtime": ""}, "youtube_js_missing")):
                with self.subTest(code=code), patch.object(media, "find_spec", return_value=patches["module_available"]), \
                     patch("pipeline.downloader.find_js_runtime", return_value=patches["runtime"]):
                    with self.assertRaises(media.SourceError) as caught:
                        media.fetch_youtube(URL, folder)
                    self.assertEqual(caught.exception.code, code)

    def test_http_retry_preserves_partial_and_reuses_validated_source(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            fixture = base / "fixture.mp4"
            media.ffmpeg("-f", "lavfi", "-i", "testsrc2=s=160x120:r=30:d=2",
                         "-f", "lavfi", "-i", "sine=d=2", "-c:v", "libx264", "-c:a", "aac", str(fixture))
            jobs = Jobs(base / "jobs", base / "outputs")
            self.addCleanup(jobs.close)
            attempts = []
            def fake_fetch(cmd, **kwargs):
                path = Path(cmd[1])
                partial = path.with_suffix(".part")
                attempts.append(partial.exists())
                if not partial.exists():
                    partial.write_bytes(b"partial data")
                    return subprocess.CompletedProcess(cmd, 1, "", "Connection reset by peer")
                shutil.copyfile(fixture, path)
                return subprocess.CompletedProcess(cmd, 0, "", "")
            original = subprocess.run
            def run(cmd, **kwargs):
                return fake_fetch(cmd, **kwargs) if cmd[0] == "stub" else original(cmd, **kwargs)
            with TestClient(create_app(jobs), base_url="http://localhost") as client, \
                 patch.object(media, "_youtube_command", side_effect=lambda _url, staged: ["stub", str(staged)]), \
                 patch.object(media.subprocess, "run", side_effect=run), \
                 patch("pipeline.twitch_editor.create_editor", side_effect=AssertionError("paid AI")), \
                 patch("pipeline.twitch_editor.FishVoices", side_effect=AssertionError("Fish Audio")):
                headers = {"x-twitch-token": client.get("/api/status").json()["token"]}
                invalid = client.post("/api/jobs", json={"url": "https://youtu.be/bad"}, headers=headers)
                self.assertEqual(invalid.status_code, 400)
                self.assertEqual(invalid.json()["source_error"]["code"], "youtube_url")
                created = client.post("/api/jobs", json={"url": URL + ","}, headers=headers)
                self.assertEqual(created.status_code, 200, created.text)
                job_url = "/api/jobs/" + created.json()["id"]
                self.assertEqual(created.json()["status"], "loading")
                def wait(status):
                    for _ in range(120):
                        state = client.get(job_url).json()
                        if state["status"] == status:
                            return state
                        time.sleep(.02)
                    self.fail(state)
                state = wait("failed")
                self.assertEqual(state["source_error"]["code"], "source_network")
                self.assertTrue(state["source_error"]["diagnostic_id"])
                self.assertEqual(state["operation"], "load")
                with patch.object(media, "still", side_effect=media.EditError("thumbnail failure")):
                    retry = client.post(job_url + "/action", json={"action": "retry"}, headers=headers)
                    self.assertEqual(retry.json()["status"], "loading")
                    self.assertEqual(wait("failed")["source_error"]["stage"], "thumbnail")
                client.post(job_url + "/action", json={"action": "retry"}, headers=headers)
                state = wait("source_ready")
                self.assertTrue(state["source_info"]["audio"])
                self.assertEqual(state["youtube_url"], URL)
                self.assertEqual(attempts, [False, True])
                self.assertIsNone(state["source_error"])

    def test_corrupt_or_audio_less_output_is_not_published(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            for kind in ("corrupt", "silent"):
                with self.subTest(kind=kind):
                    def produce(_, staged):
                        if kind == "corrupt":
                            staged.write_bytes(b"incomplete")
                        else:
                            media.ffmpeg("-f", "lavfi", "-i", "color=s=160x120:d=1", "-an", str(staged))
                        return ["/usr/bin/true"]
                    with patch.object(media, "_youtube_command", side_effect=produce):
                        with self.assertRaises(media.SourceError) as caught:
                            media.fetch_youtube(URL, folder)
                    self.assertEqual(caught.exception.code, "source_invalid")
                    self.assertFalse((folder / "source.mp4").exists())

    def test_twitch_dispatch_keeps_existing_downloader(self):
        folder = Path("/unused")
        with patch.object(media, "fetch_vod", return_value=folder/"source.mp4") as fetch:
            self.assertEqual(media.fetch_source(folder, vod="123456"), folder/"source.mp4")
            fetch.assert_called_once_with("123456", folder)
