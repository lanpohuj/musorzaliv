import json
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from pipeline import twitch_editor as editor
from pipeline.twitch_web import create_app
from pipeline.twitch_workflow import Jobs


class StudioStartupTests(unittest.TestCase):
    def test_saved_manual_job_exports_original_sound_in_place_without_providers(self):
        from dataclasses import asdict
        from pipeline import twitch_media as media

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manager = Jobs(root/"jobs", root/"out")
            job = self.fixture(manager, "Saved marks")
            media.ffmpeg("-f", "lavfi", "-i", "testsrc2=s=160x90:r=30:d=3",
                         "-f", "lavfi", "-i", "sine=f=441:r=48000:d=3",
                         "-c:v", "libx264", "-c:a", "aac", str(job.source))
            clips = [dict(id=str(i), title=f"Эпизод {i}", start=lo, end=hi,
                          selected=True, turns=[], camera_mode="off")
                     for i, (lo, hi) in enumerate([(0., 1.5), (1.4, 3.)], 1)]
            job.update(status="review", manual_mode=True, overlay_mode="title_only", dubbing=True,
                       source_info=asdict(media.probe(job.source)), clips=clips)
            with (patch.object(editor, "create_editor", side_effect=AssertionError("Cloud analysis forbidden")),
                  patch.object(editor, "FishVoices", side_effect=AssertionError("Fish forbidden")),
                  TestClient(create_app(manager), base_url="http://localhost") as client):
                headers = {"x-twitch-token": client.get("/api/status").json()["token"]}
                action = f"/api/jobs/{job.id}/action"
                options = dict(action="automatic", dubbing=False, confirm_manual_cost=True)
                job.update(editorial_source="a"*64)
                self.assertEqual(client.post(action, headers=headers, json=options).status_code, 400)
                job.update(editorial_source=editor.source_hash(job.source))
                response = client.post(action, headers=headers, json=options)
                self.assertEqual(response.status_code, 200, response.text)
                self.assertEqual(response.json()["id"], job.id)
                self.assertEqual(response.json()["auto_stage"], "preview")
                deadline = time.monotonic()+60
                while job.read()["status"] == "automating" and time.monotonic() < deadline:
                    time.sleep(.05)
            state = job.read()
            self.assertEqual(state["status"], "done", state.get("error"))
            self.assertEqual(len(state["files"]), 2)
            manifest = editor.read_json(job.output/"manifest.json")["clips"]
            for clip in clips:
                row = manifest[clip["id"]]
                self.assertEqual((row["source_start"], row["source_end"]), (clip["start"], clip["end"]))
                info = media.probe(job.output/row["file"])
                self.assertTrue(info.audio)
                self.assertEqual((info.width, info.height), (1080, 1920))

    def test_saved_source_can_start_an_automatic_copy_without_running_analysis(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manager = Jobs(root/"jobs", root/"out")
            original = self.fixture(manager, "Legacy")
            original.update(status="review", analysis_mode="stories", overlay_mode="title_only",
                            appearance={"video": {"zoom": 1.2}}, clips=[{"id": "old"}])
            original.source.write_bytes(b"saved-media")
            (original.folder/"asr-test.json").write_text("[]")
            previous = original.record.read_bytes()
            with (patch.object(manager, "start", side_effect=AssertionError("Paid stage started")),
                  TestClient(create_app(manager), base_url="http://localhost") as client):
                headers = {"x-twitch-token": client.get("/api/status").json()["token"]}
                result = client.post(f"/api/jobs/{original.id}/rescan?automatic=true", headers=headers)
                self.assertEqual(result.status_code, 200, result.text)
                state = result.json()
                self.assertNotEqual(state["id"], original.id)
                self.assertEqual(state["automatic_mode"], "stories")
                self.assertEqual(state["status"], "source_ready")
                self.assertEqual(state["clips"], [])
                self.assertEqual(state["overlay_mode"], "title_only")
                self.assertEqual(state["appearance"], {"video": {"zoom": 1.2}})
                copy = manager.get(state["id"])
                self.assertEqual(copy.source.read_bytes(), b"saved-media")
                self.assertEqual((copy.folder/"asr-test.json").read_text(), "[]")
                self.assertEqual(original.record.read_bytes(), previous)

    def fixture(self, manager, name):
        job = manager.create("", name, dubbing=False)
        job.update(status="source_ready", source="source.mp4",
                   source_info={"duration": 5, "audio": False})
        job.source.touch()
        return job

    def test_analysis_accepts_both_dubbing_choices_without_fish(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manager = Jobs(root/"jobs", root/"out")
            with (patch.object(editor, "analysis_config", return_value=("River", "fixture", True)),
                  patch.dict("os.environ", {}, clear=True),
                  patch.object(manager, "_run", side_effect=lambda job, _: job.update(status="review")),
                  TestClient(create_app(manager), base_url="http://localhost") as client):
                headers = {"x-twitch-token": client.get("/api/status").json()["token"]}
                for enabled in (False, True):
                    job = self.fixture(manager, str(enabled))
                    url = f"/api/jobs/{job.id}/action"
                    response = client.post(url, headers=headers, json={
                        "action": "analyze", "dubbing": enabled,
                        "voices": {"streamer": "partially typed", "guest": ""},
                    })
                    self.assertEqual(response.status_code, 200, response.text)
                    self.assertEqual(response.json()["status"], "analyzing")

    def test_native_friendly_confirmation_is_bound_to_the_page(self):
        root = Path(__file__).resolve().parents[1]
        script = (root/"web_twitch/studio.js").read_text()
        self.assertNotIn("window.confirm", script)
        self.assertIn('analysis-confirmation', script)

    def test_real_http_stop_resume_and_isolate_stuck_worker(self):
        import socket
        import os
        from dataclasses import asdict
        from threading import Thread

        import httpx
        import uvicorn

        from pipeline import twitch_media as media, twitch_analysis_process as processes

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manager = Jobs(root / "jobs", root / "out", isolate_analysis=True)
            source = root / "fixture.mp4"
            media.ffmpeg("-f", "lavfi", "-i", "testsrc2=size=320x180:rate=30:duration=6",
                         "-c:v", "libx264", str(source))
            jobs = []
            for enabled in (False, True):
                job = manager.create("", str(enabled), dubbing=enabled)
                (job.folder / "source.mp4").hardlink_to(source)
                job.update(status="source_ready", source="source.mp4", source_info=asdict(media.probe(source)))
                jobs.append(job)
            old, new = jobs
            stalled = old.folder / "fixture-block"
            stalled.touch()
            fixture = Path(__file__).parent / "fixtures" / "studio_analysis_worker.py"
            original = processes.supervise

            def supervisor(job):
                command = lambda j: [sys.executable, str(fixture), str(j.folder.resolve()),
                                     str(j.output.parent.resolve()), str(os.getpid())]
                return original(job, command=command, idle_timeout=30, stop_grace=.2)

            with (patch.object(processes, "supervise", side_effect=supervisor),
                  patch.object(editor, "analysis_config", return_value=("Fixture", "local-test", True)),
                  patch.dict("os.environ", {"RIVER_API_KEY": "", "FISH_API_KEY": "", "GEMINI_API_KEY": ""}),
                  socket.socket() as local):
                local.bind(("127.0.0.1", 0))
                server = uvicorn.Server(uvicorn.Config(create_app(manager), log_level="error"))
                thread = Thread(target=server.run, kwargs={"sockets": [local]}, daemon=True)
                thread.start()
                deadline = time.monotonic()+8
                while not server.started and time.monotonic() < deadline:
                    time.sleep(.02)
                self.assertTrue(server.started)

                def wait_for(client, url, predicate):
                    end = time.monotonic()+20
                    while time.monotonic() < end:
                        result = client.get(url).json()
                        if predicate(result):
                            return result
                        time.sleep(.06)
                    self.fail(str(result))

                try:
                    with httpx.Client(base_url=f"http://127.0.0.1:{local.getsockname()[1]}") as client:
                        head = {"x-twitch-token": client.get("/api/status").json()["token"]}
                        old_path, new_path = (f"/api/jobs/{j.id}" for j in jobs)
                        self.assertEqual(client.get(old_path).json()["status"], "source_ready")
                        self.assertEqual(client.post(old_path+"/action", json={"action":"analyze"}).status_code, 403)
                        bad = client.post(old_path+"/action", headers=head, json={"action":"more"})
                        self.assertEqual(bad.status_code, 400)
                        self.assertIn("отложенных", bad.json()["detail"])
                        self.assertEqual(client.post(old_path+"/action", headers=head, json={
                            "action":"analyze", "dubbing":False}).json()["status"], "analyzing")
                        wait_for(client, old_path, lambda _: (old.folder/"fixture-effort").exists())
                        self.assertEqual(client.post(old_path+"/action", headers=head, json={
                            "action":"analyze"}).json()["status"], "analyzing")

                        self.assertEqual(client.post(new_path+"/action", headers=head, json={
                            "action":"analyze", "dubbing":True}).json()["status"], "analyzing")
                        new_state = wait_for(client, new_path, lambda j: j["status"] in {"review", "failed"})
                        self.assertEqual(new_state["status"], "review", new_state)
                        self.assertEqual(client.get(old_path).json()["status"], "analyzing")

                        self.assertTrue(client.post(old_path+"/action", headers=head, json={
                            "action":"pause"}).json()["pause_requested"])
                        wait_for(client, old_path, lambda j: j["status"] == "paused")
                        stalled.unlink()
                        self.assertEqual(client.post(old_path+"/action", headers=head, json={
                            "action":"retry"}).json()["status"], "analyzing")
                        final = wait_for(client, old_path, lambda j: j["status"] in {"review", "failed"})
                        self.assertEqual(final["status"], "review", final)
                        self.assertEqual(len(final["clips"]), 1)
                        trace = (old.folder/final["highlight_trace"]).read_text()
                        rows = [json.loads(line) for line in trace.splitlines()]
                        self.assertTrue(any(row["stage"]=="ai_cache" and row["operation"]=="scan"
                                            and row["decision"]=="hit" for row in rows))
                        self.assertEqual(len((old.folder/"fixture-effort").read_text().splitlines()), 2)
                finally:
                    server.should_exit = True
                    thread.join(10)

    def test_watchdog_releases_nonresponsive_process_and_keeps_cache(self):
        from pipeline.twitch_analysis_process import supervise
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manager = Jobs(root/"jobs", root/"out")
            job = self.fixture(manager, "watchdog")
            job.update(status="analyzing", progress={"message": "River · тест"})
            cache = job.folder/"ai-preserved.json"
            cache.write_text('{"data": "saved"}')
            started = time.monotonic()
            supervise(job, command=lambda _: [sys.executable, "-c", "import time; time.sleep(80)"],
                      idle_timeout=.2)
            state = job.read()
            self.assertEqual(state["status"], "failed")
            self.assertIn("River · тест", state["error"])
            self.assertEqual(cache.read_text(), '{"data": "saved"}')
            self.assertLess(time.monotonic()-started, 5)

    def test_standalone_analysis_clears_processing_after_empty_selection(self):
        from pipeline.twitch_workflow import Job

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            jobs = Jobs(root / "jobs", root / "exports")
            self.addCleanup(jobs.close)
            job = jobs.create("", "No candidates")
            job.update(status="analyzing", production_status="processing")
            with patch.object(Job, "analyze", lambda current: current.update(status="review")):
                Jobs._run(job, "analyze")
            self.assertEqual(job.read()["production_status"], "no_candidates")
