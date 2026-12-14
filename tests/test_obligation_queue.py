import unittest
from pipeline import production_operations as ops


class EventQueue(unittest.TestCase):
    def setUp(self):
        self.gap = dict(source_start=2., source_end=4., reason="vad_without_asr")
        self.clip = dict(id="c", selected=True, start=1., end=8., source_sha256="one",
                         asr_review=dict(intervals=[self.gap]))
        self.state = dict(clips=[self.clip], dubbing=True)

    def run_queue(self):
        rows = ops.reconcile(self.state, [dict(id="c", reason="source")], set(), now=10)
        self.state["production_operations"] = rows
        return [row for row in rows.values() if row["stage"] == "source_speech"
                and row["status"] != "superseded"]

    def test_refined_bounds_keep_dispatch_history(self):
        row, = self.run_queue()
        row["attempts"].append(dict(strategy=row["next_action"], result="unresolved"))
        self.gap.update(event_id=row["segment_id"], source_start=2.97)
        new, = self.run_queue()
        self.assertEqual(new["operation_id"], row["operation_id"])
        self.assertEqual(new["evidence"]["segment"][:2], [2.97, 4.])
        self.assertNotEqual(new["next_action"], row["next_action"])
        self.clip["source_sha256"] = "two"
        changed, = self.run_queue()
        self.assertEqual(changed["attempts"], [])

    def test_legacy_children_do_not_replay_or_duplicate_history(self):
        gaps = self.clip["asr_review"]["intervals"]
        gaps.append(dict(self.gap, source_start=5., source_end=6.))
        first, second = self.run_queue()
        for row in (first, second):
            row["attempts"].append(dict(strategy=row["next_action"], result="unresolved"))
        gaps.pop()
        self.gap.update(event_id=first["segment_id"], prior_event_ids=[second["segment_id"]])
        for _ in range(3):
            merged, = self.run_queue()
            self.assertEqual(len(merged["attempts"]), 2)
            self.assertEqual(merged["next_action"], "check_stereo_channels")
        self.clip["source_sha256"] = "other"
        changed, = self.run_queue()
        self.assertEqual(changed["attempts"], [])

    def test_envelope_does_not_reblock_covered_words(self):
        self.gap.update(residual_spans=[[2.,2.3],[3.,4.]])
        self.assertFalse(ops.source_dependency(self.gap, 2.3, 3.))
        self.assertTrue(ops.source_dependency(self.gap, 2.29, 3.))
        self.assertTrue(ops.source_dependency(self.gap, 2.3, 3.1))

    def test_partial_wav_stops_at_next_residual(self):
        from pipeline import dub_timing
        self.gap.update(residual_spans=[[2.,2.3],[3.,4.]])
        turn = dict(start=1.3, end=1.8)
        self.assertEqual(dub_timing.partial_dub_end(turn, [], [self.gap], 1., 8.), 2.)
