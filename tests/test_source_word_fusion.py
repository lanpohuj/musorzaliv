import unittest

from pipeline import asr_review


def reading(*words):
    return asr_review.SpeechRows(
        [{"words": [dict(word=text, start=lo, end=hi, probability=p) for text, lo, hi, p in words]}],
        {"status": "success", "intervals": [], "vad_spans": [[101., 104.]]},
    )


class SourceWordFusionTests(unittest.TestCase):
    def test_recovers_isolated_word_and_disjoint_agreement(self):
        issue = dict(source_start=101., source_end=104., reason="vad_without_asr")
        original = asr_review.SpeechRows([], dict(intervals=[issue], status="uncertain"))
        primary = reading(("No", .97, 1.21, .99), ("look", 2.8, 3.18, .94), ("here", 3.2, 3.44, .96))
        second = reading(("No", 1., 1.22, .98), ("here", 3.23, 3.49, .97))
        result = asr_review.fuse_source_words(original, issue, 100., 100., [
            ("small", "whisper", "mix", primary), ("turbo", "whisper", "speech_band", second)
        ])
        self.assertEqual([row["text"] for row in result], ["No", "here"])
        self.assertTrue(result.review["intervals"])

    def test_zipformer_can_corroborate_one_word_without_full_window(self):
        issue = dict(source_start=101., source_end=104., reason="vad_without_asr")
        original = asr_review.SpeechRows([], dict(intervals=[issue], status="uncertain"))
        primary = reading(("square", 1.32, 1.76, .89))
        zipformer = dict(words=[dict(word="SQUARE", start=1.46)])
        result = asr_review.fuse_source_words(original, issue, 100., 100.,
            [("small", "whisper", "mix", primary)], [("zipformer", "mix", zipformer)])
        self.assertEqual(result[0]["words"][0]["end"], 1.76)
        wrong = reading(("triangle", 1.32, 1.76, .99))
        self.assertIsNone(asr_review.fuse_source_words(original, issue, 100., 100., [
            ("small", "whisper", "mix", primary), ("turbo", "whisper", "mix", wrong)
        ], [("zipformer", "mix", zipformer)]))

    def test_leaves_unverified_gap_between_corroborated_words(self):
        issue = dict(source_start=101., source_end=102., reason="vad_without_asr")
        original = asr_review.SpeechRows([], dict(intervals=[issue], status="uncertain"))
        observations = reading(("do", 1., 1.25, .99), ("go", 1.30, 2., .98))
        result = asr_review.fuse_source_words(original, issue, 100., 100., [
            ("small", "whisper", "mix", observations), ("turbo", "whisper", "mix", observations),
        ])
        self.assertEqual([(i["source_start"], i["source_end"]) for i in result.review["intervals"]],
                         [(101.25, 101.3)])
