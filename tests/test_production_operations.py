import unittest

from pipeline import dub_recovery, production_operations


class ProductionOperationsTests(unittest.TestCase):
    def test_distinct_recovery_is_queued_and_then_exhausted(self):
        clip = {"id": "fixture", "selected": True, "start": 1., "end": 8., "scripted": True,
                "manual_error": "Акустическая проверка"}
        issue = {"id": "fixture", "reason": clip["manual_error"]}
        state = {"clips": [clip], "dubbing": True}
        rows = production_operations.reconcile(state, [issue], set(), now=100)
        due = production_operations.next_due(rows, 100)
        self.assertEqual(due["stage"], "render")
        self.assertEqual(due["status"], "queued")
        state.update(production_operations=rows, recovery_operation=due["operation_id"])
        exhausted = production_operations.reconcile(state, [issue], set(), now=101)
        self.assertIsNone(production_operations.next_due(exhausted, 101))
        self.assertTrue(next(iter(exhausted.values()))["terminal_reason"])

    def test_audio_partitions_preserve_every_token(self):
        text = "Нельзя регистрировать ни самолёты, ни лодки. Но доступны два самолёта. Первый принадлежит Питу."
        parts = dub_recovery.semantic_delivery_parts(text)
        self.assertEqual(len(parts), 3)
        self.assertEqual(" ".join(parts), text)

    def test_source_review_creates_dependencies_for_each_interval(self):
        clip = {"id": "fixture", "selected": True, "start": 1., "end": 8.,
                "asr_review": {"intervals": [{"source_start": 2., "source_end": 3., "reason": "unconfirmed_retry"},
                                            {"source_start": 4., "source_end": 5., "reason": "vad_without_asr"}]}}
        rows = production_operations.reconcile({"clips": [clip]}, [{"id": "fixture", "reason": "ASR"}], set(), now=100)
        self.assertEqual(sum(r["stage"] == "source_speech" and r["segment_id"] is not None for r in rows.values()), 2)
        translation = next(r for r in rows.values() if r["stage"] == "translation")
        self.assertEqual(translation["status"], "waiting_dependency")
