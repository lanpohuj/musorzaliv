import unittest

from pipeline import story_analysis


class BoundaryAuditTests(unittest.TestCase):
    def test_whole_source_speech_catches_clipped_window_annotation(self):
        speech = [{"start": 10.5, "end": 12.4, "text": "The sentence starts before the cut."},
                  {"start": 46.5, "end": 48.2, "text": "This is how it ends."}]
        result = story_analysis.crossing_speech_edges(12, 47, speech)
        self.assertEqual([row["edge"] for row in result], ["start", "end"])
        self.assertEqual(story_analysis.crossing_speech_edges(10.5, 48.2, speech), [])

    def test_small_asr_edge_error_does_not_raise_a_flag(self):
        speech = [{"start": 2.0, "end": 3.0, "text": "That's it."}]
        self.assertEqual(story_analysis.crossing_speech_edges(2.05, 2.96, speech), [])

    def test_blind_annotation_excludes_non_standalone_episode(self):
        from tools.evaluate_highlights import evaluate
        header = {"source_id": "source", "duration": 30, "stage": "run", "decision": "started"}
        rows = [header, {"stage": "final", "decision": "selected", "start": 1, "end": 8, "candidate_id": "a"}]
        annotations = {**header, "reviewed": True, "events": [
            {"id": "a", "strength": "great", "start": 1, "end": 8, "independent_story": False}]}
        result = evaluate(rows, annotations)["final"]
        self.assertEqual((result["tp"], result["fp"], result["recall"]), (0, 1, None))

    def test_story_route_keeps_seven_verified_candidates(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        from pipeline import twitch_editor as e, twitch_media as media
        from pipeline.twitch_workflow import Jobs

        usage = {"input": 0, "output": 0}

        class Provider:
            def scan(self, path, duration, **kwargs):
                if duration < 25:
                    return e.Scan(events=[]), usage
                return e.Scan(events=[e.Event(start=5, peak=15, end=27, title="Story", kind="story",
                                              evidence="payoff", reason="setup", hook=82, payoff=83,
                                              standalone=90, energy=61)]), usage

            def edit_story(self, path, hints, duration, seed, cues):
                at = max(0, seed["start"])
                return story_analysis.StoryEdit(publish=True, context_start=at, hook_at=at+1,
                    event_start=at+2, development_at=at+6, climax_at=at+12, action_end=at+15,
                    reaction_at=None, end_at=at+20, title="Story", hook="question", setup="context",
                    development="actions", payoff="answer", ending="conclusion", audio_evidence="",
                    video_evidence="action", confidence=83, score=83, reason="complete",
                    duration_explanation="", needs_context="none"), usage

            def verify_story(self, *args):
                return e.OpeningReview(publish=True, hook_at=1, payoff_at=12, opening="question",
                                       payoff="answer", novelty=82), usage

            def close(self):
                pass

        with TemporaryDirectory() as directory:
            manager = Jobs(Path(directory)/"jobs", Path(directory)/"out")
            job = manager.create("", "fixture")
            job.update(source="source.mp4", source_info={"duration": 800, "audio": False})
            job.source.touch()
            with (patch.object(media, "visual_bursts", return_value=[]),
                  patch.object(media, "cloud_window"),
                  patch.object(story_analysis, "chapters", return_value=[]),
                  patch.object(story_analysis, "scene_changes", return_value=[]),
                  patch.object(story_analysis, "screen_headings", return_value=([], "unavailable")),
                  patch.object(e, "create_editor", return_value=Provider())):
                job.analyze()
            self.assertEqual(len(job.read()["clips"]), 7)
            self.assertEqual(len(job.read()["candidate_library"]), 7)
