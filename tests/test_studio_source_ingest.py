from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json
import shutil
import subprocess
import sys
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
    def test_youtube_quality_selects_real_resolution_and_keeps_native_fps(self):
        from yt_dlp import YoutubeDL, parse_options

        def select(quality, heights):
            with patch("pipeline.downloader.find_js_runtime", return_value="node:/usr/bin/node"):
                command = media._youtube_command(URL, Path("/tmp/source.mp4"), quality=quality)
            options = parse_options(command[3:-2]).ydl_opts
            formats = [dict(format_id=str(height), url=f"https://fixture.invalid/{height}.mp4", ext="mp4",
                            vcodec="avc1", acodec="none", width=height * 16 // 9, height=height, fps=60)
                       for height in heights]
            formats.append(dict(format_id="audio", url="https://fixture.invalid/audio.m4a",
                                ext="m4a", acodec="mp4a.40.2", vcodec="none"))
            with YoutubeDL(dict(options, quiet=True, simulate=True)) as downloader:
                return downloader.process_video_result(
                    dict(id=VIDEO_ID, title="fixture", formats=formats, duration=10, webpage_url=URL), download=False)

        cases = [(None, (720, 1080, 2160), 720),
                 ("720", (720, 1080, 2160), 720), ("1080", (720, 1080, 2160), 1080),
                 ("best", (720, 1080, 2160), 2160), ("1080", (360, 720), 720)]
        for quality, available, expected in cases:
            with self.subTest(quality=quality, available=available):
                selected = select(quality, available)
                self.assertEqual((selected["height"], selected["fps"]), (expected, 60))

    def test_structured_progress_reads_both_pipes_and_preserves_diagnostics(self):
        code = """
import sys
print('studio:metadata', flush=True)
print('studio:download {"progress":{"status":"downloading","downloaded_bytes":10,"total_bytes":20},"info":{"vcodec":"h264","acodec":"none"}}',
      file=sys.stderr, flush=True)
print('studio:download {"progress":{"status":"downloading","downloaded_bytes":3},"info":{"vcodec":"none","acodec":"aac"}}', flush=True)
print('studio:merge', flush=True)
print('ERROR: [Merger] Postprocessing: failed', file=sys.stderr)
sys.exit(1)
"""
        with tempfile.TemporaryDirectory() as directory:
            events = []
            result = media._run_source_download([sys.executable, "-c", code], Path(directory), events.append)
        self.assertEqual([event["stage"] for event in events], ["metadata", "video", "audio", "merge"])
        self.assertEqual(events[1]["total_bytes"], 20)
        self.assertIsNone(events[2]["total_bytes"])
        self.assertEqual(media._youtube_failure(result.stderr, result.returncode).code, "source_merge")

    def test_create_replay_after_lost_response_and_server_restart(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            body = dict(url=URL, automatic_mode="stories", preset="Мой", dubbing=True,
                        overlay_mode="subtitles_and_title", start_when_ready=False,
                        request_id="dc60362f-6758-413e-a8bd-d5fac0db34aa")
            from pipeline.studio_appearance import PRESETS
            preset = PRESETS["TikTok Yellow Bold"]
            (root / "appearance-presets.json").write_text(json.dumps({"Мой": preset}))
            with patch("pipeline.twitch_workflow.Job.prepare_source", side_effect=media.EditError("test")) as load:
                with TestClient(create_app(Jobs(root, root / "outputs")), base_url="http://localhost") as client:
                    headers = {"x-twitch-token": client.get("/api/status").json()["token"]}
                    invalid = client.post("/api/jobs", json=dict(body, preset="Удалённый"), headers=headers)
                    self.assertEqual(invalid.status_code, 400)
                    self.assertEqual(list(root.glob("*/job.json")), [])
                    with ThreadPoolExecutor(max_workers=2) as threads:
                        first, second = threads.map(
                            lambda _: client.post("/api/jobs", json=body, headers=headers).json(), range(2))
                    self.assertEqual(second["id"], first["id"])
                    self.assertEqual(second["overlay_mode"], "subtitles_and_title")
                    self.assertTrue(second["dubbing"])
                    self.assertEqual(second["appearance"], preset)
                    # Test an API replay after the first attempt was committed.
                    # An interrupted loading worker is deliberately resumed on startup.
                    endpoint = "/api/jobs/" + first["id"]
                    deadline = time.monotonic() + 10
                    while (saved := client.get(endpoint).json())["status"] == "loading" and time.monotonic() < deadline:
                        time.sleep(.02)
                    self.assertEqual(saved["status"], "failed", saved.get("error"))
                with TestClient(create_app(Jobs(root, root / "outputs")), base_url="http://localhost") as client:
                    self.assertEqual(client.post("/api/jobs", json=body, headers=headers).status_code, 403)
                    headers = {"x-twitch-token": client.get("/api/status").json()["token"]}
                    replay = client.post("/api/jobs", json=body, headers=headers)
                    self.assertEqual(replay.json()["id"], first["id"])
                    conflict = client.post("/api/jobs", json=dict(body, dubbing=False), headers=headers)
                    self.assertEqual(conflict.status_code, 409)
                self.assertEqual(load.call_count, 1)
                self.assertEqual(len(list(root.glob("*/job.json"))), 1)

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
            ("WARNING: n challenge solving failed\nERROR: requested format is not available", "youtube_js_challenge"),
            ("ERROR: [Merger] Postprocessing: No space left on device", "source_disk"),
            ("ERROR: [Merger] Postprocessing: Error opening output", "source_merge"),
            ("ERROR: Connection reset by peer", "source_network"),
            ("ERROR: HTTP Error 403: Forbidden", "youtube_forbidden"),
            ("ERROR: unexpected downloader error", "source_download_failed"),
        ]
        for output, code in cases:
            with self.subTest(code=code), tempfile.TemporaryDirectory() as directory:
                with patch.object(media, "_youtube_command", return_value=["yt-dlp"]), \
                     patch.object(media, "_run_source_download", return_value=subprocess.CompletedProcess(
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
            cases = [([], "", "ytdlp_missing"), (["yt_dlp"], "", "youtube_js_missing"),
                     (["yt_dlp"], "node:/usr/local/bin/node", "youtube_ejs_missing")]
            for modules, runtime, code in cases:
                with self.subTest(code=code), patch.object(media, "find_spec", side_effect=modules.__contains__), \
                     patch("pipeline.downloader.find_js_runtime", return_value=runtime):
                    with self.assertRaises(media.SourceError) as caught:
                        media.fetch_youtube(URL, folder)
                    self.assertEqual(caught.exception.code, code)

    def test_insufficient_space_stops_before_starting_downloader(self):
        with tempfile.TemporaryDirectory() as directory, \
             patch.object(media.shutil, "disk_usage", return_value=type("Usage", (), {"free": 5})()), \
             patch.object(media, "_run_source_download") as download:
            with self.assertRaises(media.SourceError) as caught:
                media.fetch_youtube(URL, Path(directory))
            self.assertEqual(caught.exception.code, "source_disk")
            download.assert_not_called()

    def test_http_retry_preserves_partial_and_reuses_validated_source(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            fixture = base / "fixture.mp4"
            media.ffmpeg("-f", "lavfi", "-i", "testsrc2=s=160x120:r=30:d=2",
                         "-f", "lavfi", "-i", "sine=d=2", "-c:v", "libx264", "-c:a", "aac", str(fixture))
            jobs = Jobs(base / "jobs", base / "outputs")
            self.addCleanup(jobs.close)
            attempts = []
            def fake_fetch(cmd, stage, progress):
                path = Path(cmd[1])
                partial = path.with_suffix(".part")
                attempts.append(partial.exists())
                if not partial.exists():
                    partial.write_bytes(b"partial data")
                    return subprocess.CompletedProcess(cmd, 1, "", "Connection reset by peer")
                shutil.copyfile(fixture, path)
                return subprocess.CompletedProcess(cmd, 0, "", "")
            with TestClient(create_app(jobs), base_url="http://localhost") as client, \
                 patch.object(media, "_youtube_command", side_effect=lambda _url, staged, **options: ["stub", str(staged)]), \
                 patch.object(media, "_run_source_download", side_effect=fake_fetch), \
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
                state = wait("paused")
                self.assertEqual(state["source_error"]["code"], "source_network")
                self.assertTrue(state["source_error"]["diagnostic_id"])
                self.assertEqual(state["operation"], "load")
                retry_at = state["provider_retry"]["next_retry_at"]
                self.assertIsNotNone(retry_at)
                with patch.object(media, "still", side_effect=media.EditError("thumbnail failure")):
                    jobs.resume_due(now=retry_at)
                    failed = wait("failed")
                    self.assertEqual(failed["source_error"]["stage"], "thumbnail")
                    self.assertEqual(failed["provider_retry"]["attempts"], 1)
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
                    def produce(_, staged, **options):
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

    def test_twitch_hls_initialization_falls_back_without_rechecking_native_formats(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            calls = []

            def download(command, stage, progress):
                calls.append(command)
                if len(calls) == 1:
                    return subprocess.CompletedProcess(command, 1, "",
                        "ERROR: Initialization fragment found after media fragments, unable to download")
                (stage / "source.mp4").write_bytes(b"fake movie")
                return subprocess.CompletedProcess(command, 0, "", "")

            with patch.object(media, "_run_source_download", side_effect=download), \
                 patch.object(media, "_validate_source_mp4"):
                self.assertEqual(media.fetch_vod("123456", folder), folder / "source.mp4")
            self.assertIn("--check-formats", calls[0])
            self.assertIn("--no-check-formats", calls[1])
            self.assertIn("m3u8:ffmpeg", calls[1])
            self.assertTrue((folder / "download.complete").exists())
