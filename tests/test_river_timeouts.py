import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import httpx

from pipeline import twitch_editor as editor, twitch_river as river
from pipeline.highlight_trace import SelectionTrace
from pipeline.twitch_media import EditError
from pipeline.twitch_workflow import Jobs


class RiverTimeoutTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(river, "RIVER_DATA", Path(self.enterContext(TemporaryDirectory()))))

    def editor(self, handler, url=river.RIVER_URL):
        with patch.dict("os.environ", {"RIVER_API_KEY": "fixture"}):
            model = river.RiverEditor()
        model.close()
        model.client = httpx.Client(base_url=url, transport=httpx.MockTransport(handler))
        self.addCleanup(model.close)
        return model

    @staticmethod
    def response():
        return httpx.Response(200, headers={"x-river-request-id": "fixture-id"}, json={
            "choices": [{"message": {"content": '{"events":[]}'}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 2},
        })

    def test_ambiguous_post_never_retries(self):
        for failure in (httpx.ReadTimeout, httpx.WriteTimeout, httpx.RemoteProtocolError, 500, 503):
            with self.subTest(failure=failure):
                requests = []

                def reply(request):
                    requests.append(request)
                    if isinstance(failure, int):
                        return httpx.Response(failure)
                    raise failure("private data")

                model = self.editor(reply)
                with patch.object(editor.time, "sleep"), self.assertRaises(EditError):
                    model.query("fixture", editor.Scan)
                self.assertEqual(len(requests), 1)

    def test_lost_response_and_cache_survive_restart(self):
        requests = []

        def reply(request):
            requests.append(request)
            if len(requests) == 2:
                raise httpx.ReadTimeout("private data")
            return self.response()

        with TemporaryDirectory() as temp:
            root = Path(temp)
            manager = Jobs(root / "jobs", root / "out")
            job = manager.create("", "Fixture")
            model = self.editor(reply)
            with patch.object(editor, "analysis_config", return_value=("River", river.RIVER_MODEL, True)):
                first = SelectionTrace(job.folder, "fixture", 10, "studio")
                call = lambda: model.query("private prompt", editor.Scan)
                job._cloud_cache(["scan", 1], editor.Scan, call, trace=first)
                with patch.object(editor.time, "sleep"), self.assertRaises(EditError):
                    job._cloud_cache(["scan", 2], editor.Scan, call, trace=first)
                job = manager.get(job.id)
                again = SelectionTrace(job.folder, "fixture", 10, "studio")
                job._cloud_cache(["scan", 1], editor.Scan, call, trace=again)
                with self.assertRaises(EditError):
                    job._cloud_cache(["scan", 2], editor.Scan, call, trace=again)
                self.assertEqual(len(requests), 2)

    def test_respects_retry_after_or_stops_without_early_retry(self):
        for retry_after, expected_requests in (("2", 2), ("60", 1)):
            with self.subTest(retry_after=retry_after), TemporaryDirectory() as tmp, patch.object(river, "RIVER_DATA", Path(tmp)):
                requests = []

                def reply(request):
                    requests.append(request)
                    if len(requests) == 1:
                        return httpx.Response(429, headers={"Retry-After": retry_after})
                    return self.response()

                model = self.editor(reply)
                clock = [100.]
                def advance(seconds):
                    clock[0] += seconds
                with (patch.object(editor.time, "sleep", side_effect=advance) as sleep,
                      patch.object(river, "time", side_effect=lambda: clock[0])):
                    if expected_requests == 2:
                        self.assertEqual(model.query("fixture", editor.Scan)[1], {"input": 10, "output": 2})
                        self.assertGreaterEqual(sleep.call_args.args[0], 2)
                    else:
                        with self.assertRaises(EditError):
                            model.query("fixture", editor.Scan)
                self.assertEqual(len(requests), expected_requests)

    def test_pending_repair_blocks_same_operation_after_evidence_changes_only(self):
        from pipeline.river_analysis_state import RiverUncertain

        calls = []

        def reply(request):
            calls.append(request)
            if len(calls) == 1:
                return httpx.Response(429, headers={"x-river-request-id": "pending-repair"})
            return self.response()

        with TemporaryDirectory() as temp:
            manager = Jobs(Path(temp) / "jobs", Path(temp) / "out")
            self.addCleanup(manager.close)
            job = manager.create("", "Fixture")
            model = self.editor(reply)
            with patch.object(editor, "analysis_config", return_value=("River", river.RIVER_MODEL, True)):
                trace = SelectionTrace(job.folder, "fixture", 10, "studio")
                for evidence in ("old", "new"):
                    job = manager.get(job.id)
                    with self.assertRaises(RiverUncertain):
                        job._cloud_cache(["repair", evidence], editor.Scan, lambda: model.query("one", editor.Scan),
                                         trace=trace, request_scope="block-one")
                with (patch("pipeline.river_analysis_state.time", return_value=float("inf")),
                      patch.object(river, "time", return_value=10**10)):
                    job._cloud_cache(["repair", "different"], editor.Scan, lambda: model.query("two", editor.Scan),
                                     trace=trace, request_scope="block-two")
                self.assertEqual(job.river_state.latest_uncommitted()["request_id"], "pending-repair")
                self.assertEqual(len(calls), 2)

    def test_rate_delay_is_shared_across_clients_without_replaying_accepted_request(self):
        from pipeline.river_analysis_state import RiverUnavailable

        calls = []
        with TemporaryDirectory() as tmp, patch.object(river, "RIVER_DATA", Path(tmp)):
            def reply(request):
                calls.append(request)
                if len(calls) == 1:
                    return httpx.Response(429, headers={"Retry-After": "25", "x-river-request-id": "accepted"})
                return self.response()

            first, second = self.editor(reply), self.editor(reply)
            with patch.object(river, "time", return_value=100.):
                with self.assertRaises(EditError):
                    first.query("one", editor.Scan)
                with self.assertRaises(RiverUnavailable) as deferred:
                    second.query("two", editor.Scan)
                self.assertGreaterEqual(deferred.exception.retry_at, 125.)
                self.assertEqual(len(calls), 1)
            with patch.object(river, "time", return_value=130.):
                second.query("two", editor.Scan)
            self.assertEqual(len(calls), 2)

    def test_real_http_slow_timeout_and_scheduled_studio_failover(self):
        from dataclasses import asdict
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        from threading import Thread
        from time import monotonic, sleep
        from fastapi.testclient import TestClient

        from pipeline import twitch_media as media
        from pipeline.twitch_web import create_app

        calls = []

        class Provider(BaseHTTPRequestHandler):
            def do_GET(self):
                self.reply(json.dumps({"data": [{"id": river.RIVER_MODEL}, {"id": river.RIVER_FLASH}]}).encode())

            def do_POST(self):
                body = self.rfile.read(int(self.headers["Content-Length"]))
                requested = json.loads(body)["model"]
                calls.append((self.path, len(body), requested))
                sleep(.75 if len(calls) == 1 else .05)
                data = RiverTimeoutTests.response().json()
                self.reply(json.dumps(dict(data, model=requested)).encode())

            def reply(self, payload):
                try:
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("x-river-request-id", "integration-fixture")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                except (BrokenPipeError, ConnectionResetError):
                    pass

            def log_message(self, *_):
                pass

        def wait_for_job(client, path, status):
            deadline = monotonic() + 15
            while monotonic() < deadline:
                result = client.get(path).json()
                if result["status"] == status:
                    return result
                sleep(.03)
            self.fail(f"expected {status}, got {result}")

        with ThreadingHTTPServer(("127.0.0.1", 0), Provider) as server, TemporaryDirectory() as temp:
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                root = Path(temp)
                manager = Jobs(root / "jobs", root / "out")
                job = manager.create("", "Fixture", dubbing=False)
                src = job.folder / "source.mp4"
                media.ffmpeg("-f", "lavfi", "-i", "testsrc2=size=96x54:rate=10",
                             "-t", "4", "-c:v", "libx264", str(src))
                job.update(status="source_ready", source=src.name, source_info=asdict(media.probe(src)))
                path = f"/api/jobs/{job.id}"
                url = f"http://127.0.0.1:{server.server_port}/v1"
                env = {"RIVER_API_KEY": "fixture", "TWITCH_ANALYSIS_PROVIDER": "river",
                       "TWITCH_RIVER_SCAN_READ_TIMEOUT": ".25"}
                with patch.dict("os.environ", env), patch.object(river, "RIVER_URL", url):
                    with TestClient(create_app(manager), base_url="http://localhost") as client:
                        headers = {"x-twitch-token": client.get("/api/status").json()["token"]}
                        start = client.post(path + "/action", headers=headers, json={"action": "analyze"})
                        self.assertEqual(start.json()["status"], "analyzing")
                        deferred = wait_for_job(client, path, "paused")
                        self.assertIn("ReadTimeout", deferred["error"])
                        self.assertEqual(deferred["analysis_stats"]["timeouts"], 1)
                        self.assertEqual(len(calls), 1)

                    manager = Jobs(root / "jobs", root / "out")
                    with TestClient(create_app(manager), base_url="http://localhost") as client:
                        due = deferred["provider_retry"]["next_retry_at"]
                        manager.resume_due(now=due-1)
                        self.assertEqual(len(calls), 1)
                        manager.resume_due(now=due)
                        result = wait_for_job(client, path, "review")
                        rows = [json.loads(line) for line in
                                (job.folder / result["highlight_trace"]).read_text().splitlines()]
                        self.assertTrue(any(row.get("request_id") == "integration-fixture" for row in rows))
                        self.assertTrue(any(row["stage"] == "ai_dispatch" and row["payload_bytes"] == calls[1][1]
                                            and row["input_frames"] == 8 for row in rows))
                        self.assertTrue(all(target == "/v1/chat/completions" for target, _, _ in calls))
                        self.assertEqual([model for _, _, model in calls[:2]], [river.RIVER_MODEL, river.RIVER_FLASH])
                        self.assertTrue(all(model == river.RIVER_MODEL for _, _, model in calls[2:]))
                        (original,) = job.river_state._read()["uncertain_attempts"].values()
                        self.assertEqual(original["error_type"], "ReadTimeout")
                        self.assertTrue(list(job.folder.glob("ai-*.json")))
            finally:
                server.shutdown()
                thread.join(timeout=2)

    def test_legacy_trace_marks_exact_request_and_preserves_paid_cache(self):
        from pipeline.river_analysis_state import RiverAnalysisState, RiverUncertain

        with TemporaryDirectory() as temp:
            folder = Path(temp)
            name = "highlights-" + "1" * 32 + ".jsonl"
            cached, timed_out = "a" * 20, "b" * 20
            (folder / f"ai-{cached}.json").write_text("{}")
            rows = [
                dict(stage="ai_attempt", cache_id=cached, provider="River", estimated_usd=.001),
                dict(stage="ai_cache", cache_id=timed_out, window_start=660., window_end=810),
                dict(stage="ai_attempt", cache_id=timed_out, provider="River", operation="scan",
                     error_type="ReadTimeout"),
            ]
            (folder / name).write_text("\n".join(json.dumps(row) for row in rows))
            state = RiverAnalysisState(folder)
            state.recover_legacy({"highlight_trace": name}, folder)
            self.assertIsNone(state.pending(cached))
            with self.assertRaisesRegex(RiverUncertain, "660–810"):
                state.check(timed_out, None)
            self.assertEqual(json.loads(state.path.read_text())["spent"], .001)
            state.recover_legacy({"highlight_trace": name}, folder)
            self.assertEqual(json.loads(state.path.read_text())["spent"], .001)
            self.assertEqual((folder / f"ai-{cached}.json").read_text(), "{}")

    def test_persisted_cost_budget_stops_before_post_and_keeps_cache(self):
        calls = []
        model = self.editor(lambda request: calls.append(request) or self.response())
        with TemporaryDirectory() as temp:
            root = Path(temp)
            manager = Jobs(root / "jobs", root / "out")
            job = manager.create("", "Fixture")
            pay = lambda: model.query("fixture", editor.Scan)
            first = SelectionTrace(job.folder, "fixture", 10, "studio")
            with patch.object(editor, "analysis_config", return_value=("River", river.RIVER_MODEL, True)):
                job._cloud_cache(["scan", 1], editor.Scan, pay, trace=first)
                job = manager.get(job.id)
                with patch.dict("os.environ", {"TWITCH_RIVER_JOB_BUDGET_USD": ".00001"}):
                    job._cloud_cache(["scan", 1], editor.Scan, pay, trace=first)
                    with self.assertRaisesRegex(EditError, "лимит оценки расходов"):
                        job._cloud_cache(["scan", 2], editor.Scan, pay, trace=first)
                self.assertEqual(len(calls), 1)

    def test_supervisor_time_budget_persists_between_starts(self):
        from pipeline.twitch_analysis_process import supervise

        with TemporaryDirectory() as temp:
            root = Path(temp)
            manager = Jobs(root / "jobs", root / "out")
            job = manager.create("", "Fixture")
            job.update(status="analyzing")
            command = lambda _: ["/bin/sleep", "10"]
            with patch.dict("os.environ", {"TWITCH_ANALYSIS_JOB_SECONDS": ".20"}):
                supervise(job, command=command, idle_timeout=30)
                self.assertIn("лимит времени", job.read()["error"])
                job.update(status="analyzing")
                supervise(job, command=lambda _: self.fail("worker started after budget was exhausted"))
                self.assertIn("общий бюджет времени", job.read()["error"])


class ScheduledStudioRecoveryTests(unittest.TestCase):
    def test_restarts_waiting_job_once_and_preserves_its_budget(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch

        from pipeline.twitch_workflow import Jobs
        with TemporaryDirectory() as folder:
            root = Path(folder)
            studio = Jobs(root / "jobs", root / "out")
            job = studio.create("", "Resume")
            job.update(operation="assemble", status="automating", prepare_budget_limit=.30,
                       auto_stage="preview", river_uncertain={"token": "unconfirmed"})
            job.defer_retry("river", "Rate limited", now=100, not_before=140)
            studio.close()
            restarted = Jobs(root / "jobs", root / "out")
            try:
                with patch.object(restarted.worker, "submit") as submit:
                    restarted.recover()
                    restarted.resume_due(now=139.)
                    submit.assert_not_called()
                    restarted.resume_due(now=140.)
                    restarted.resume_due(now=141.)
                    self.assertEqual(submit.call_count, 1)
                state = job.read()
                self.assertEqual(state["status"], "automating")
                self.assertEqual(state["prepare_budget_limit"], .30)
                self.assertEqual(state["river_uncertain"], {"token": "unconfirmed"})
                self.assertIsNone(state["river_retry_confirmation"])
            finally:
                restarted.close()

    def test_pausing_a_scheduled_retry_survives_restart(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch

        from pipeline.twitch_workflow import Jobs
        with TemporaryDirectory() as folder:
            root = Path(folder)
            studio = Jobs(root / "jobs", root / "out")
            try:
                job = studio.create("", "Pause")
                job.update(operation="load", status="loading")
                job.defer_retry("source", "No network", now=100)
                studio.pause_analysis(job)
                with patch.object(studio.worker, "submit") as submit:
                    studio.resume_due(now=200.)
                    submit.assert_not_called()
                self.assertEqual(job.read()["status"], "paused")
                self.assertIsNone(job.read()["provider_retry"]["next_retry_at"])
            finally:
                studio.close()
