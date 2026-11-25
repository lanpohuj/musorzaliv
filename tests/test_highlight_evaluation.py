import unittest
from tools.evaluate_highlights import evaluate


class GoldTests(unittest.TestCase):
    def test_one_to_one_scoring_and_missing_gold(self):
        header = dict(source_id="fixture", duration=50)
        rows = [header] + [dict(stage="final", decision="selected", candidate_id=str(i), start=a, end=b)
                           for i, (a, b) in enumerate([(0, 10), (0, 10), (20, 25)])]
        gold = dict(header, reviewed=True, events=[
            dict(id="A", start=0, end=9, strength="great"),
            dict(id="B", start=28, end=34, strength="good")])
        result = evaluate([dict(header, stage="run", decision="started"), *rows[1:]], gold)["final"]
        self.assertEqual(result["precision"], 1/3)
        self.assertEqual(result["recall"], .5)
        self.assertEqual(result["duplicate_rate"], 1/3)
        self.assertEqual(result["missed"], ["B"])
        self.assertEqual(result["false_positives"], ["1", "2"])
        self.assertEqual(result["boundary_mae_seconds"]["end"], 1)
        for invalid in (dict(gold, reviewed=False), dict(gold, source_id="other")):
            with self.assertRaises(ValueError):
                evaluate(rows, invalid)

    def test_historical_job_requires_same_source_and_has_only_final_metrics(self):
        import hashlib
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from tools.evaluate_highlights import load_baseline
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "source.mp4").write_bytes(b"fixture")
            path = root / "job.json"
            path.write_text(json.dumps(dict(source="source.mp4", source_info={"duration": 4},
                                            status="review", clips=[])))
            rows = load_baseline(path)
            report = evaluate(rows, dict(source_id=hashlib.sha256(b"fixture").hexdigest(), duration=4,
                                         reviewed=True, events=[]))
            self.assertIsNone(report["discovery"])
            self.assertIsNone(report["final"]["recall"])
            self.assertEqual(report["final"]["fp"], 0)
