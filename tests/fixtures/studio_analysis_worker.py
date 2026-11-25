"""Local subprocess fixture. It uses the real workflow and FFmpeg, with a free editor."""
from pathlib import Path
import sys
from time import sleep
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from pipeline import twitch_editor as editor, twitch_media as media
from pipeline.twitch_analysis_process import main


class FixtureEditor:
    model = "local-test"
    provider = "Fixture"

    def scan(self, video, duration, **options):
        # Give the HTTP client time to see the running state in the browser.
        sleep(1.)
        return editor.Scan(events=[editor.Event(
            start=0, peak=2, end=5, title="Тестовый эпизод", kind="play",
            evidence="Видеоряд изменился", reason="Проверка процесса",
            hook=92, payoff=95, standalone=90, energy=80)]), {"input": 0, "output": 0}

    def refine(self, video, seed, transcript, duration, **options):
        folder = Path(sys.argv[1])
        with (folder / "fixture-effort").open("a") as log:
            log.write("refine\n")
        first = folder / "fixture-block"
        if first.exists():
            sleep(90.)
        item = self.scan(video, duration)[0].events[0]
        return editor.Refinement(event=item, cameras=[]), {"input": 0, "output": 0}

    def judge_opening(self, *args, **kwargs):
        return editor.OpeningReview(
            publish=True, hook_at=0, payoff_at=2, novelty=90,
            opening="Начало теста", payoff="Смена кадров"), {"input": 0, "output": 0}

    def close(self):
        pass


if __name__ == "__main__":
    with (patch.object(editor, "analysis_config", return_value=("Fixture", "local-test", True)),
          patch.object(editor, "create_editor", side_effect=FixtureEditor),
          patch.object(editor, "FishVoices", side_effect=AssertionError("No Fish call in analysis")),
          patch.object(media, "visual_bursts", return_value=[])):
        main()
