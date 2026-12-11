import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import httpx
from pydantic import BaseModel

from pipeline import twitch_editor as editor, twitch_river as river
from pipeline.river_analysis_state import RiverAnalysisStop


MODEL = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
LEGACY = "nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4"


class Result(BaseModel):
    ok: bool


class StrictRiverTests(TestCase):
    def setUp(self):
        directory = self.enterContext(TemporaryDirectory())
        self.audit_dir = Path(directory)
        self.enterContext(patch.object(river, "RIVER_DATA", self.audit_dir))

    def test_missing_and_blank_model_resolve_to_exact_deepseek(self):
        for variables in ({}, {"TWITCH_RIVER_MODEL": " "}):
            with patch.dict(os.environ, variables, clear=True):
                self.assertEqual(river.model_name(), MODEL)

    def test_incompatible_configuration_disables_river_and_prevents_network(self):
        with patch.dict(os.environ, RIVER_API_KEY="fixture", TWITCH_ANALYSIS_PROVIDER="river",
                        TWITCH_RIVER_MODEL=LEGACY), patch.object(river.httpx, "Client") as client:
            self.assertEqual(editor.analysis_config(), ("River", MODEL, False))
            with self.assertRaisesRegex(RiverAnalysisStop, "TWITCH_RIVER_MODEL"):
                river.RiverEditor()
            client.assert_not_called()

    def test_river_failure_never_selects_gemini_even_if_its_key_exists(self):
        with patch.dict(os.environ, GEMINI_API_KEY="fixture", clear=True):
            self.assertEqual(editor.analysis_config(), ("River", MODEL, False))

    def test_mutated_client_model_cannot_reach_http(self):
        def reply(request):
            self.fail("Wrong model reached the transport")

        with patch.dict(os.environ, RIVER_API_KEY="fixture", TWITCH_RIVER_MODEL=MODEL):
            model = river.RiverEditor()
            model.close()
            model.model = LEGACY
            with httpx.Client(base_url=river.RIVER_URL, transport=httpx.MockTransport(reply)) as client:
                model.client = client
                with self.assertRaisesRegex(RiverAnalysisStop, "заблокирован"):
                    model.query("Return JSON.", Result)
        self.assertFalse((self.audit_dir / "river-requests.jsonl").exists())

    def test_returned_model_mismatch_stops_without_schema_retry(self):
        calls = []

        def reply(request):
            calls.append(json.loads(request.content))
            return httpx.Response(200, headers={"x-river-request-id": "fixture-id"},
                                  json={"model": LEGACY, "choices": []})

        with patch.dict(os.environ, RIVER_API_KEY="fixture", TWITCH_RIVER_MODEL=MODEL):
            model = river.RiverEditor()
            model.close()
            with httpx.Client(base_url=river.RIVER_URL, transport=httpx.MockTransport(reply)) as client:
                model.client = client
                with self.assertRaisesRegex(RiverAnalysisStop, "fixture-id"):
                    model.query("Return JSON.", Result)
                self.assertEqual(len(calls), 1)
                self.assertEqual(calls[0]["model"], MODEL)
                with self.assertRaises(RiverAnalysisStop):
                    model.query("Do not send again.", Result)
                self.assertEqual(len(calls), 1)
                audit = [json.loads(line) for line in (self.audit_dir / "river-requests.jsonl").read_text().splitlines()]
                self.assertEqual([row["event"] for row in audit], ["dispatch", "model_mismatch"])
                self.assertEqual(audit[-1]["returned_model"], LEGACY)

    def test_scan_starts_without_thinking_and_adapts_after_truncation(self):
        from types import SimpleNamespace

        calls = []

        def reply(request):
            body = json.loads(request.content)
            calls.append(body)
            first = len(calls) == 1
            return httpx.Response(200, json={
                "model": MODEL,
                "choices": [{"finish_reason": "length" if first else "stop",
                             "message": {"content": '{"events":[],"camera":null}'}}],
            })

        with (patch.dict(os.environ, RIVER_API_KEY="fixture", TWITCH_RIVER_MODEL=MODEL),
              patch.object(river, "probe", return_value=SimpleNamespace(width=1920, height=1080, audio=False)),
              patch.object(river, "timestamped_frames", return_value=[])):
            model = river.RiverEditor()
            model.close()
            with httpx.Client(base_url=river.RIVER_URL, transport=httpx.MockTransport(reply)) as client:
                model.client = client
                result, _ = model.query("Find plausible episodes.", editor.Scan, Path("fixture.mp4"))
        self.assertEqual(result.events, [])
        self.assertEqual([call["model"] for call in calls], [MODEL, MODEL])
        self.assertEqual([call["reasoning_effort"] for call in calls], ["none", "none"])
        self.assertGreater(calls[1]["max_completion_tokens"], calls[0]["max_completion_tokens"])

    def test_cached_tokens_are_charged_at_cached_rate(self):
        self.assertAlmostEqual(river.river_cost({"input_tokens": 1000, "cached_tokens": 750,
                                                "output_tokens": 100}), 0.0000798)

    def test_budget_settles_cached_usage_and_writes_only_request_metadata(self):
        from pipeline.automation import Budget, active_budget

        def reply(request):
            self.assertEqual(json.loads(request.content)["model"], MODEL)
            self.assertEqual(json.loads(request.content)["reasoning_effort"], "none")
            return httpx.Response(200, headers={"x-river-request-id": "accounting-fixture"}, json={
                "model": MODEL,
                "choices": [{"message": {"content": '{"ok":true}'}}],
                "usage": {"prompt_tokens": 1000, "prompt_tokens_details": {"cached_tokens": 750},
                          "completion_tokens": 100},
            })

        with patch.dict(os.environ, RIVER_API_KEY="fixture-secret", TWITCH_RIVER_MODEL=MODEL):
            model = river.RiverEditor()
            model.close()
            model.job_id = "test-job"
            budget = Budget(self.audit_dir, 0.02)
            scope = active_budget.set(budget)
            try:
                with httpx.Client(base_url=river.RIVER_URL, transport=httpx.MockTransport(reply)) as client:
                    model.client = client
                    result, usage = model.query("private fixture prompt", Result)
            finally:
                active_budget.reset(scope)
        self.assertTrue(result.ok)
        self.assertEqual(usage, {"input": 1000, "output": 100, "cached": 750})
        (entry,) = budget.entries().values()
        self.assertAlmostEqual(entry["usd"], 0.0000798)
        log = (self.audit_dir / "river-requests.jsonl").read_text()
        row = json.loads(log.splitlines()[-1])
        self.assertEqual((row["job_id"], row["operation"], row["request_id"]), ("test-job", "Result", "accounting-fixture"))
        self.assertEqual(row["cached_tokens"], 750)
        self.assertAlmostEqual(row["estimated_cost"], 0.0000798)
        self.assertNotIn("private fixture prompt", log)
        self.assertNotIn("fixture-secret", log)

    def test_child_python_inherits_exact_model_configuration(self):
        environment = dict(os.environ, TWITCH_ANALYSIS_PROVIDER="river", TWITCH_RIVER_MODEL=MODEL,
                           RIVER_API_KEY="fixture", TWITCH_RIVER_AUDIT_DIR=str(self.audit_dir))
        child = subprocess.run(
            [sys.executable, "-c", "from pipeline.twitch_editor import analysis_config; print(analysis_config())"],
            env=environment, capture_output=True, text=True, check=True, timeout=15,
        )
        self.assertEqual(child.stdout.strip(), repr(("River", MODEL, True)))

    def test_legacy_preview_keys_can_be_read_without_relabeling_new_artifacts(self):
        from pipeline.twitch_workflow import Job, LEGACY_RIVER_ARTIFACT

        data = {"overlay_mode": "title_only"}
        clip = {"start": 0., "end": 5.}
        job = Job(self.audit_dir, self.audit_dir)
        with patch.dict(os.environ, RIVER_API_KEY="fixture", TWITCH_RIVER_MODEL=MODEL):
            old = Job.preview_identity(data, clip, analysis=LEGACY_RIVER_ARTIFACT)
            self.assertNotEqual(old, Job.preview_identity(data, clip))
            self.assertTrue(job.matches_preview_identity(data, clip, old))
            self.assertFalse(job.matches_preview_identity(data, dict(clip, end=6.), old))
