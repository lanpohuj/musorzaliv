import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from pipeline import twitch_editor as e, twitch_media as media
from pipeline.twitch_workflow import Jobs

USAGE = {"input": 0, "output": 0}


class ReviewFixture:
    model = "fixture"

    def scan(self, path, duration):
        return e.Scan(events=[e.Event(start=18, peak=24, end=29, title="quiet payoff", kind="story",
                         hook=85, payoff=85, standalone=85, energy=30, evidence="answer", reason="setup")]), USAGE

    def edit_highlight(self, path, transcript, duration, seed):
        peak = seed["peak"]
        return e.HighlightEdit(publish=True, start_at=peak-6, hook_at=peak-5, payoff_at=peak,
                               end_at=peak+3, title="story", opening="question", payoff="answer",
                               novelty=83, cameras=[]), USAGE

    def verify_highlight(self, *args):
        return e.OpeningReview(publish=True, hook_at=1, payoff_at=6, novelty=83,
                               opening="question", payoff="answer"), USAGE

    def rank_highlights(self, clips):
        return e.HighlightRanking(indices=list(range(len(clips)))), USAGE

    def close(self):
        pass


class DiscoveryTests(unittest.TestCase):
    def test_all_verified_episodes_survive(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            job = Jobs(root / "jobs", root / "exports").create("", "fixture")
            job.update(source="x.mp4", source_info={"duration": 1200, "audio": False})
            job.source.touch()
            with (patch.object(media, "visual_bursts", return_value=[]),
                  patch.object(e, "create_editor", return_value=ReviewFixture()),
                  patch.object(media, "cloud_window", side_effect=lambda src, lo, hi, dst, **kw: dst.touch())):
                job.analyze()
            result = job.read()
            self.assertEqual(len(result["clips"]), len(e.window_ranges(1200)))
            records = [json.loads(line) for line in (job.folder / result["highlight_trace"]).read_text().splitlines()]
            self.assertEqual(sum(r["decision"] == "selected" for r in records), len(result["clips"]))

    def test_seven_events_fit_in_one_scan(self):
        item = ReviewFixture().scan(None, 30)[0].events[0]
        self.assertEqual(len(e.Scan(events=[item] * 7).events), 7)

    def test_between_frame_silent_event_reaches_exact_cut(self):
        import subprocess
        import main

        class VisualEditor:
            model = "pixel-fixture"

            def scan(self, path, duration, *, fps=e.SCAN_FPS):
                raw = subprocess.check_output([media.executable("ffmpeg"), "-v", "error", "-i", str(path),
                    "-vf", f"fps={fps},scale=1:1,format=gray", "-f", "rawvideo", "-"])
                hits = [index / fps for index, value in enumerate(raw) if value > 150]
                if not hits:
                    return e.Scan(events=[]), USAGE
                at = hits[0]
                item = e.Event(start=at, peak=at, end=at+1/fps, title="flash", kind="play",
                               hook=85, payoff=85, standalone=85, energy=30, evidence="bright frame", reason="flash")
                return e.Scan(events=[item]), USAGE

            def refine(self, path, seed, hints, duration, *, fps):
                self.fps = fps
                return e.Refinement(event=e.Event(start=0, peak=seed["peak"], end=duration, title="flash",
                    kind="play", hook=85, payoff=85, standalone=85, energy=30, evidence="flash", reason="build-up"),
                    cameras=[]), USAGE

            def judge_opening(self, path, dialogue, duration, *, fps):
                assert fps == self.fps == media.VISUAL_FPS
                return e.OpeningReview(publish=True, hook_at=0, payoff_at=2.4, novelty=90,
                                       opening="dark", payoff="flash"), USAGE

            def close(self):
                pass

        with TemporaryDirectory() as tmp:
            source = Path(tmp) / "pulse.mp4"
            media.ffmpeg("-f", "lavfi", "-i", "color=black:s=160x90:r=60:d=5",
                         "-vf", "drawbox=color=white:t=fill:enable='between(t,2.34,2.46)'", str(source))
            with patch("dotenv.load_dotenv"), patch.object(e, "create_editor", return_value=VisualEditor()):
                clips = main.studio_clips(source, tmp, [])
            self.assertEqual(len(clips), 1)
            trace = next(Path(tmp).rglob("highlights-*.jsonl"))
            rows = [json.loads(s) for s in trace.read_text().splitlines()]
            self.assertEqual([r["proposals"] for r in rows if r["stage"] == "window"], [0, 1])
            self.assertAlmostEqual(next(r["peak"] for r in rows if r["stage"] == "final"), 2.4)

    def test_same_title_with_different_payoffs_survives_overlap(self):
        first = dict(start=10, end=27, peak=15, score=85, title="Unexpected", evidence="Door falls off")
        second = dict(start=11, end=30, peak=24, score=82, title="Unexpected", evidence="Cat wakes the dog")
        self.assertEqual(e.deduplicate([first, second]), [first, second])

    def test_refined_payoff_inside_the_proposed_scene_receives_review(self):
        # Observed River times from the 120 s film: context starts at 56, payoff is at 96.
        class FilmReview:
            model = "recorded-times"

            def scan(self, *args):
                return e.Scan(events=[e.Event(start=71, peak=114.5, end=119, title="scene",
                    kind="play", evidence="action", reason="result", hook=85, payoff=85, standalone=85, energy=85)]), USAGE

            def refine(self, *args):
                return e.Refinement(cameras=[], event=e.Event(start=26, peak=40, end=64, title="scene",
                    kind="play", evidence="action", reason="result", hook=85, payoff=85, standalone=85, energy=85)), USAGE

            def judge_opening(self, *args):
                return e.OpeningReview(publish=False, hook_at=0, payoff_at=14, opening="", payoff="", novelty=0), USAGE

            def close(self):
                pass

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            job = Jobs(root/"jobs", root/"out").create("", "film")
            job.update(source="source.mp4", source_info={"duration": 120, "audio": False})
            job.source.touch()
            with (patch.object(e, "create_editor", return_value=FilmReview()),
                  patch.object(media, "cloud_window", side_effect=lambda src, a, b, dst, **kw: dst.touch()),
                  patch.object(media, "visual_bursts", return_value=[])):
                job.analyze()
            state = job.read()
            self.assertEqual(state["clips"], [])
            self.assertEqual(state["debug_stats"]["opening_dropped"], 1)

    def test_review_form_accepts_all_independently_selected_clips(self):
        from pipeline.twitch_web import Action
        rows = [dict(id=str(i), selected=True, start=i*30, end=i*30+20) for i in range(40)]
        self.assertEqual(len(Action(action="script", clips=rows).clips), 40)

    def test_late_hook_cannot_publish_after_required_setup_was_trimmed(self):
        class LateHook:
            model = "late-hook"

            def scan(self, *args):
                self.event = e.Event(start=0, peak=16, end=25, title="story", kind="story",
                    evidence="reply", reason="setup", hook=90, payoff=90, standalone=90, energy=50)
                return e.Scan(events=[self.event]), USAGE

            def refine(self, *args):
                return e.Refinement(event=self.event, cameras=[]), USAGE

            def judge_opening(self, path, transcript, duration):
                if duration >= 25:
                    return e.OpeningReview(publish=True, novelty=85, hook_at=8, payoff_at=16,
                                           opening="question", payoff="answer"), USAGE
                return e.OpeningReview(publish=False, novelty=30, hook_at=0, payoff_at=8,
                                       opening="missing reference", payoff="answer"), USAGE

            def close(self):
                pass

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            job = Jobs(root/"jobs", root/"out").create("", "story")
            job.update(source="source.mp4", source_info={"duration": 30, "audio": False})
            job.source.touch()
            with (patch.object(e, "create_editor", return_value=LateHook()),
                  patch.object(media, "cloud_window", side_effect=lambda src, a, b, dst, **kw: dst.touch()),
                  patch.object(media, "has_visual_change", return_value=True),
                  patch.object(media, "visual_bursts", return_value=[])):
                job.analyze()
            self.assertEqual(job.read()["clips"], [])

    def test_clear_exact_cut_uses_novelty_to_rank(self):
        # Both final verdicts come from the same 120-second film. A negative decision stays binding.
        item = dict(start=82, end=120, peak=96, score=79.3)
        verdict = e.OpeningReview(publish=True, hook_at=0, payoff_at=16, novelty=72,
                                  opening="sniper aims", payoff="sleeping neighbour is revealed")
        result = e.apply_opening(item, verdict)
        self.assertEqual(result["peak"], 98)
        self.assertLess(result["score"], item["score"])
        self.assertIsNone(e.apply_opening(item, verdict.model_copy(update={"publish": False})))
