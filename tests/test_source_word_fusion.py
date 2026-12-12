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
        self.assertEqual([row["text"] for row in result], ["do", "go"])
        self.assertEqual([(i["source_start"], i["source_end"]) for i in result.review["intervals"]],
                         [(101.25, 101.3)])

    def test_source_alignment_rejects_wrong_text_and_distant_anchor(self):
        import numpy as np
        from pipeline import source_alignment

        vocab = {"<pad>": 0, "|": 1, "N": 2, "O": 3, "W": 4, "T": 5}
        logits = np.full((150, len(vocab)), -14., dtype=np.float32)
        decoded = [0] * len(logits)
        decoded[51], decoded[54], decoded[57] = 2, 3, 4
        logits[np.arange(len(decoded)), decoded] = 0.
        supported = source_alignment.supports(logits, vocab, "now", 101., 100.)
        self.assertEqual([x["unit"] for x in supported[0]["graphemes"]], ["N", "O", "W"])
        self.assertGreater(supported[0]["start"], 1.)
        self.assertEqual(source_alignment.supports(logits, vocab, "not", 101., 100.), [])
        self.assertEqual(source_alignment.supports(logits, vocab, "now", 102., 100.), [])
        logits[60] = -14.
        logits[60, 5] = 0.
        self.assertEqual(source_alignment.supports(logits, vocab, "now", 101., 100.), [])

    def test_conflicting_aligned_words_stay_pending(self):
        issue = dict(source_start=101., source_end=102., reason="vad_without_asr")
        original = asr_review.SpeechRows([], dict(intervals=[issue], status="uncertain"))
        observations = reading()
        alignments = [dict(word=dict(word=word, start=1.25, end=1.46), audio_variant=variant)
                      for word, variant in (("now", "mix"), ("not", "speech_band"))]
        self.assertIsNone(asr_review.fuse_source_words(original, issue, 100., 100.,
            [("small", "whisper", "mix", observations)], alignments=alignments))

    def test_ffprobe_and_real_extraction_keep_separate_streams(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from pipeline import source_acoustics as acoustics, twitch_media as media
        from pipeline.speech_integrity import source_hash

        with TemporaryDirectory() as directory:
            folder = Path(directory)
            source = folder / "audio.mkv"
            media.ffmpeg("-f", "lavfi", "-i", "sine=frequency=440:duration=1",
                         "-f", "lavfi", "-i", "sine=frequency=1000:duration=1",
                         "-map", "0:a", "-map", "1:a", "-metadata:s:a:0", "language=eng",
                         "-metadata:s:a:1", "language=jpn", "-c:a", "pcm_s16le", str(source))
            digest = source_hash(source)
            tracks = acoustics.audio_streams(source, digest)
            self.assertEqual([stream["tags"]["language"] for stream in tracks], ["eng", "jpn"])
            first, _ = acoustics.audio_variant(source, folder, digest, 0., .5, acoustics.MIX)
            second, identity = acoustics.audio_variant(source, folder, digest, 0., .5, acoustics.MIX, track=1)
            self.assertEqual(identity["audio_track"], 1)
            self.assertNotEqual(source_hash(first), source_hash(second))
