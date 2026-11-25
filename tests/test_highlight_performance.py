import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import httpx

from pipeline.highlight_trace import SelectionTrace
from pipeline import twitch_editor as editor
from pipeline.twitch_river import RiverEditor, RIVER_MODEL
from pipeline.twitch_workflow import Jobs


class HighlightPerformanceTests(unittest.TestCase):
    def test_transport_and_schema_retries_have_separate_attempts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            job = Jobs(root / "jobs", root / "outputs").create("", "fixture")
            trace = SelectionTrace(job.folder, "source", 10, "studio")
            river = RiverEditor.__new__(RiverEditor)
            river.model = RIVER_MODEL
            river.client = Mock()
            def response(content, tokens):
                return httpx.Response(200, json={
                    "choices": [{"message": {"content": content}}],
                    "usage": {"prompt_tokens": tokens, "completion_tokens": 2},
                })
            river.client.post.side_effect = [httpx.ConnectTimeout("must not appear in trace"),
                                             response("invalid", 10), response('{"events":[]}', 12)]
            create = lambda: river.query("private prompt", editor.Scan)
            with patch.object(editor.time, "sleep"), patch.object(editor, "analysis_config",
                                                                return_value=("River", RIVER_MODEL, True)):
                self.assertEqual(job._cloud_cache(["scan"], editor.Scan, create, trace=trace)[1],
                                 {"input": 22, "output": 4})
                self.assertEqual(job._cloud_cache(["scan"], editor.Scan, create, trace=trace)[1],
                                 {"input": 0, "output": 0})
            raw = trace.path.read_text()
            self.assertNotIn("private prompt", raw)
            self.assertNotIn("must not appear", raw)
            rows = [json.loads(line) for line in raw.splitlines()]
            attempts = [r for r in rows if r["stage"] == "ai_attempt"]
            self.assertEqual([r["decision"] for r in attempts], ["retry", "response", "response"])
            self.assertEqual([r.get("input_tokens") for r in attempts], [None, 10, 12])
            self.assertTrue(all(r["elapsed_seconds"] >= 0 for r in attempts))
            self.assertEqual(sum(r["stage"] == "ai_response" and r["decision"] == "invalid_schema" for r in rows), 1)
            self.assertEqual([r["decision"] for r in rows if r["stage"] == "ai_cache"], ["miss", "hit"])
            self.assertEqual(river.client.post.call_count, 3)
            stats = trace.request_totals()
            self.assertEqual(stats["generation_attempts"], 3)
            self.assertEqual(stats["transport_retries"], 1)
            self.assertEqual(stats["schema_retries"], 1)
            self.assertEqual(stats["reported_token_responses"], 2)
