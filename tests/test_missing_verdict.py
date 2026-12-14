import unittest
from pipeline import translation_coverage as tc, production_operations as ops


class MissingVerdict(unittest.TestCase):
    def test_missing_verdict_on_repeated_line_uses_bounded_occurrence_audit(self):
        source = [dict(start=i,end=i+.8,text="We continue.") for i in (0,1)]
        blocks = tc.source_blocks("repeat",source)
        saved = [dict(b,translated_text="Продолжаем.",adapted_text="Продолжаем.",timing_status="ready",
                      coverage_status="pending_review" if i else "equivalent",emotion="neutral",
                      adaptation_done=True,missing_audit_attempted=True,reason=tc.NO_VERDICT)
                 for i,b in enumerate(blocks)]
        stages=[]
        def call(stage,rows,ctx,schema):
            stages.append(stage)
            if stage == "audit-occurrences":
                self.assertEqual([r["id"] for r in rows],[blocks[1]["id"]])
                self.assertEqual(rows[0]["clip_relative_s"],[1,1.8])
                return schema(lines=[dict(id=rows[0]["id"],status="equivalent",reason="",source_quote="")])
            return schema(lines=[])
        tc.process(blocks,saved,call)
        self.assertTrue(tc.ready(blocks))
        self.assertEqual(stages.count("audit-occurrences"),1)

    def test_recovered_continuation_releases_covered_phrase_only(self):
        gap=dict(source_start=1.,source_end=1.3,context_alternative="Hey, come b***",
                 recovered_continuation=[1.3,1.7])
        self.assertTrue(ops.source_dependency(gap,1.2,2.))
        self.assertFalse(ops.source_dependency(gap,1.3,2.))
        self.assertTrue(ops.source_dependency(gap,1.31,1.45))
