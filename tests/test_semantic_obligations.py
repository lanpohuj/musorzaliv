import unittest

from pipeline import dub_recovery, dub_timing, translation_coverage as tc


class SemanticObligations(unittest.TestCase):
    def test_quantized_overlap_preserves_negative_scope_and_provenance(self):
        rows = [dict(start=1., end=2.2, text="want nothing to", timing_evidence="word_evidence_fusion_v1"),
                dict(start=2.199, end=2.42, text="do"),
                dict(start=2.42, end=3., text="with you")]
        block, = tc.source_blocks("test", rows)
        self.assertEqual(block["source_text"], "want nothing to do with you")
        self.assertEqual(block["source_rows"], [0, 1, 2])
        self.assertEqual((block["source_start"], block["source_end"]), (1., 3.))
        self.assertEqual(rows[1]["start"], 2.199)
        rows[1]["start"] = 1.99
        self.assertEqual(len(tc.source_blocks("test", rows)), 2)
        rows[1].update(start=2.199, speaker="guest")
        rows[0]["speaker"] = "streamer"
        self.assertEqual(len(tc.source_blocks("test", rows)), 2)

    def test_verdict_cannot_override_missing_polarity_or_spoken_quantity(self):
        verdict = tc.Verdict(id="x", status="equivalent", reason="", source_quote="")
        for source, russian, kind in [
            ("We want nothing to do with you", "Хотим иметь с тобой дело", "negation"),
            ("It", "Не, я бросаю", "negation"),
            ("Them", "Они не придут", "negation"),
            ("She didn’t go", "Она пошла", "negation"),
            ("He cannot come", "Он может прийти", "negation"),
            ("I saw four people", "Я видел троих", "number"),
            ("Press twice", "Нажми один раз", "number"),
        ]:
            with self.subTest(source=source):
                result = tc.coverage(dict(source_text=source, adapted_text=russian), verdict)
                self.assertEqual(result["coverage_status"], "suspected")
                self.assertEqual(result["structural_kind"], kind)

    def test_implicit_negatives_still_need_independent_review(self):
        for source, russian in [
            ("We want nothing to do with you", "Нам с тобой нечего делать"),
            ("You can't enter", "Вход запрещён"),
            ("He cannot come", "Ему невозможно прийти"),
            ("She came without her keys", "Она пришла без ключей"),
            ("They tried twice", "Они попробовали дважды"),
            ("There are four", "Их четверо"),
            ("Not only a game", "Больше чем игра"),
        ]:
            with self.subTest(source=source):
                self.assertEqual(tc.coverage(dict(source_text=source, adapted_text=russian), None)
                                 ["coverage_status"], tc.PENDING_REVIEW)

    def test_atomic_rewrite_cannot_drop_second_negative(self):
        self.assertFalse(dub_recovery.same_atomic_facts("Не зови и не жди", "Не зови и жди"))

    def test_matching_audio_does_not_excuse_wrong_source_translation(self):
        bad = "Я хочу с тобой работать"
        self.assertEqual(dub_timing.final_mix_verdict(
            bad, bad, bad, None, source="I don't want to work with you", equivalent=True), "source_conflict")
        self.assertEqual(dub_timing.final_mix_verdict(
            "Мне два", "Мне два", "", None, source="Give me 3", equivalent=True), "source_conflict")
        self.assertEqual(dub_timing.final_mix_verdict(
            "Это невозможно", "Это возможно", "Это возможно", None), "critical_conflict")
