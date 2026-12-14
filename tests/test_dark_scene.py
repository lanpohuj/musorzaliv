import subprocess
import tempfile
import unittest
from pathlib import Path

from pipeline import twitch_media as media


class DarkScene(unittest.TestCase):
    def test_sparse_subject_requires_original_structure(self):
        with tempfile.TemporaryDirectory() as folder:
            def make(name, filters):
                path = Path(folder) / (name + ".mp4")
                subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                                "color=black:s=320x180:d=1:r=30" + filters, str(path)], check=True)
                return path

            subject = ",drawbox=x=40:y=60:w=14:h=48:color=white:t=fill"
            portrait = ",pad=320:568:0:194,drawbox=x=20:y=30:w=60:h=12:color=white:t=fill"
            source = make("source", subject)
            target = make("target", subject + portrait)
            self.assertTrue(media.black_frame_runs(target, 1))
            self.assertFalse(media.black_frame_runs(source, 1, source_start=0))
            result = media.verify_visual_export(target, 1, source=source, source_start=0)
            self.assertTrue(result["matched_dark_scenes"])
            for candidate in (make("black", portrait), make("wrong", subject.replace("x=40", "x=90") + portrait)):
                with self.assertRaises(media.EditError):
                    media.verify_visual_export(candidate, 1, source=source, source_start=0)
            for duration in (.25, .65):
                fading = subject + f",fade=t=out:st={1-duration}:d=0.1"
                ref = make(str(duration), fading)
                rendered = make("fade"+str(duration), fading + portrait)
                if duration < .5:
                    media.verify_visual_export(rendered, 1, source=ref)
                else:
                    with self.assertRaises(media.EditError):
                        media.verify_visual_export(rendered, 1, source=ref)
