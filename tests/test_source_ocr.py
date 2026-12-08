import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from pipeline import source_ocr, twitch_editor, twitch_media
from pipeline.speech_integrity import source_hash


class SourceOCRTests(unittest.TestCase):
    def test_candidates_require_a_contextual_match(self):
        self.assertIn("Neral Voskin", list(source_ocr.candidates(
            "NERAL VOSKIN", "We took the Neral Vosken through the gate.")))
        self.assertEqual(list(source_ocr.candidates("UNLOCK REWARDS", "We took the Neral Voskin.")), [])

    @unittest.skipUnless(sys.platform == "darwin" and shutil.which("ffmpeg") and shutil.which("swift"),
                         "Requires FFmpeg and macOS Vision")
    def test_real_frames_create_reusable_evidence_for_an_unfamiliar_name(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "new-source.mp4"
            twitch_media.ffmpeg("-f", "lavfi", "-i", "color=c=black:s=960x540:d=3",
                                "-vf", "drawtext=text=NERAL VOSKIN:fontsize=80:fontcolor=white:x=(w-tw)/2:y=(h-th)/2",
                                "-c:v", "libx264", str(source))
            kwargs = dict(block_id="new-block", transcript="Do not move the Neral Vosken yet.",
                          start=0, end=3)
            labels = source_ocr.collect(root, source, source_hash(source), **kwargs)
            self.assertGreaterEqual(len(labels), 2)
            self.assertEqual({item["canonical_name"] for item in labels}, {"Neral Voskin"})
            self.assertEqual({item["block_id"] for item in labels}, {"new-block"})
            self.assertTrue(twitch_editor.read_json(root / "source-frame-labels-v1.json")["automatic_observations"])
            with patch.object(twitch_media, "ffmpeg", side_effect=AssertionError("OCR cache was ignored")):
                self.assertEqual(source_ocr.collect(root, source, source_hash(source), **kwargs), labels)
