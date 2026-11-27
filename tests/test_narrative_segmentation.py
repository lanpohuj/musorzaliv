import unittest

from pipeline import narrative


def line(start, end, text):
    return dict(start=start, end=end, text=text)


def map_for(rows, duration, genre="commentary", scenes=()):
    return narrative.build("fixture", duration, dict(speech=rows, scenes=scenes, markers=[]), genre=genre)


class NarrativeRegressionTests(unittest.TestCase):
    def test_thesis_example_and_conclusion_are_one_argument_even_with_a_visual_cut(self):
        rows = [line(0, 26, "The public railway needs more investment."),
                line(30, 67, "For example, one electric train replaces two hundred cars."),
                line(72, 101, "Therefore the railway is the cheapest way to reduce traffic.")]
        result = map_for(rows, 105, scenes=[29, 69])
        self.assertEqual(len(result["parts"]), 1)
        arc = result["parts"][0]["narrative"]
        self.assertIn("example", arc["examples"][0]["text"])
        self.assertIn("Therefore", arc["conclusion"]["text"])

    def test_review_finds_conclusion_after_proposed_boundary(self):
        rows = [line(0, 20, "Walkable streets improve safety."),
                line(21, 39, "For example, people slow down near raised crossings."),
                line(50, 54, "Therefore the crossing design reduces injuries.")]
        review = narrative.completeness(0, 40, rows, "commentary")
        self.assertEqual(review["status"], "NEEDS_REVIEW")
        self.assertEqual(review["extend_to"], 54)
        self.assertIsNone(review["conclusion"])

    def test_moving_on_and_two_independent_arguments_without_pause(self):
        rows = [line(0, 20, "Walkable streets improve safety."),
                line(20, 39, "Therefore better crossings prevent injuries."),
                line(39, 61, "Moving on, public housing lowers rents."),
                line(61, 79, "In short, supply makes housing more affordable.")]
        result = map_for(rows, 79)
        self.assertEqual([row["end"] for row in result["parts"]], [39, 79])

    def test_uninterrupted_story_can_run_130_seconds_across_input_windows(self):
        rows = [line(0, 39, "The hike was difficult because we lost the trail."),
                line(39, 81, "We continued across the mountain and"),
                line(81, 129, "found the missing hikers. In the end, everyone was safe.")]
        result = map_for(rows, 130, "gameplay", scenes=[42, 80, 100])
        self.assertEqual([(p["start"], p["end"]) for p in result["parts"]], [(0, 130)])

    def test_advertisement_has_its_own_boundaries(self):
        result = map_for([line(0, 39, "In short, trees reduce the need for air conditioning."),
                          line(40, 55, "Today's sponsor is a bakery. Use promo code GREEN."),
                          line(55, 61, "Back to the topic. Let's talk about shade."),
                          line(61, 100, "Therefore the best trees are those that give shade.")], 100)
        self.assertEqual([part["category"] for part in result["parts"]].count("advertising"), 1)

    def test_related_series_is_linked_and_uncertain_video_is_never_ready(self):
        result = map_for([line(0, 40, "In short, the timber frame is now stable."),
                          line(40, 85, "Moving on to part two, the timber frame needs insulation."),
                          line(85, 100, "Therefore insulation prevents heat loss.")], 100)
        self.assertEqual(len(result["parts"]), 2)
        self.assertTrue(result["parts"][0]["narrative"]["next_link"])
        unknown = map_for([], 100, "mixed", [20., 40., 60.])
        self.assertEqual(unknown["parts"][0]["narrative"]["status"], "NEEDS_REVIEW")
        self.assertIsNone(unknown["parts"][0]["narrative"]["conclusion"])

    def test_independent_conclusions_can_separate_topics_without_pause_or_transition_word(self):
        rows = [line(0, 25, "Diesel trains serve coastal villages on narrow tracks."),
                line(25, 50, "Therefore electrified rail reduces pollution around schools and farms."),
                line(50, 75, "Housing cooperatives lower rents and build ownership over time."),
                line(75, 100, "In short, shared land prevents sudden eviction and stabilizes entire neighborhoods.")]
        result = map_for(rows, 100)
        self.assertEqual([p["end"] for p in result["parts"]], [50, 100])

    def test_source_clock_words_from_overlapping_asr_windows(self):
        from pipeline.story_analysis import owned_dialogue
        windows = [(0, 65), (45, 130)]
        first = dict(start=0, end=40, text="One hiking group searched for the missing hikers.",
                     words=[{"start": 3, "end": 3.5}])
        second = dict(start=12, end=84, text="In the end everyone was safe.",
                      words=[{"start": 13, "end": 13.4}])
        tracks = dict(zip(windows, ([first], [second])))
        merged = owned_dialogue(windows, lambda a,b: tracks[(a,b)], with_words=True)
        self.assertEqual(merged[1]["words"], [dict(start=58, end=58.4)])
        result = map_for(merged, 130, "gameplay", scenes=[59, 88])
        self.assertEqual(len(result["parts"]), 1)
        self.assertEqual(result["parts"][0]["narrative"]["conclusion"]["end"], 129)

    def test_genre_override_and_word_safety(self):
        rows = [line(0, 40, "Walkable streets improve safety. Therefore design matters."),
                line(40, 80, "Moving on, public housing lowers rents and improves stability.")]
        data = dict(speech=rows, words=[dict(start=39.8,end=40.2)], scenes=[], markers=[])
        result = narrative.build("fixture", 80, data, genre="interview")
        self.assertEqual(result["classification"]["kind"], "interview")
        self.assertEqual(result["classification"]["origin"], "manual")
        self.assertEqual(len(result["parts"]), 1)
        self.assertIn("время попадает внутрь распознанного слова", result["boundary_candidates"][0]["reasons"])

    def test_remote_cannot_verify_a_final_outside_the_clip(self):
        row = map_for([line(0, 24, "We should invest in public transport today."),
                       line(24, 49, "Therefore more passengers can leave the car at home.")], 50)["parts"][0]
        values = dict(category="recommended", score=91, confidence=93, standalone=True, hook_at=3, payoff_at=46,
                      final_at=62, final_evidence="The key spoken conclusion.", missing_setup=False, continues_after=False,
                      title="Транспорт", setup="Тезис", development="Доказательство", payoff="Итог", ending="Заключение",
                      story_summary="Пересказ", reason="Есть законченная история.", story_completeness="verified",
                      hook_quality="strong", standalone_clarity="verified", retention_potential="moderate",
                      boundary_confidence="verified")
        verdict = narrative.Review(**values)
        result = narrative.apply_review(row, verdict, 0, [], [])
        self.assertEqual(result["narrative"]["status"], "NEEDS_REVIEW")
        self.assertNotEqual(result["category"], "recommended")
        result = narrative.apply_review(row, verdict.model_copy(update={"final_at": 48}), 0, [], [])
        self.assertEqual(result["narrative"]["status"], "VERIFIED")
        self.assertEqual(result["narrative"]["conclusion"]["start"], 48)

    def test_five_genres_and_ambiguity_are_represented(self):
        examples = (
            ("interview", [line(i, i+4, f"How did the project change in year {i}?") for i in range(0, 25, 5)], None),
            ("comedy", [line(0, 9, "The comedian set up a prank and used a surprising punchline.")], None),
            ("gameplay", [line(0, 9, "We are still inside the building.")], "twitch"),
            ("mixed", [line(0, 9, "Someone is inside the building.")], None),
            ("commentary", [line(i, i+4, "Moving on, this argument explains a distinct issue.") for i in range(0,25,5)], None),
        )
        for expected, rows, kind in examples:
            with self.subTest(genre=expected):
                detected = narrative.classify(rows, 25, source_kind=kind)
                self.assertEqual(detected["kind"], expected)
                self.assertEqual(detected["ambiguous"], expected == "mixed")

    def test_editor_can_extend_a_draft_without_losing_the_next_part(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from fastapi.testclient import TestClient
        from pipeline import full_story, twitch_editor
        from pipeline.twitch_web import create_app
        from pipeline.twitch_workflow import Jobs

        source_id = "a"*64
        evidence = dict(speech=[line(0, 20, "The railway removes street traffic."),
                                line(21, 39, "For example, the express train takes hundreds of passengers."),
                                line(50, 54, "Therefore the railway reduces vehicle trips."),
                                line(60, 77, "The better buses can also help.")], scenes=[], markers=[])
        initial = narrative.build(source_id, 80, evidence, genre="commentary")
        before = full_story.edit(initial, evidence, "split", initial["parts"][0]["story_id"], at=40)
        before = narrative.update_edited(before, initial, evidence)
        sid = before["parts"][0]["story_id"]
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            jobs = Jobs(root/"jobs", root/"outputs")
            job = jobs.create("", "Draft")
            before["evidence_file"] = "story-evidence-fixture.json"
            twitch_editor.write_json(job.folder/before["evidence_file"], evidence)
            job.update(story_map=before, status="review", analysis_mode="stories", source_info={"duration":80})
            with TestClient(create_app(jobs), base_url="http://127.0.0.1") as client:
                headers = {"x-twitch-token":client.get("/api/status").json()["token"]}
                route = f"/api/jobs/{job.id}/story-map"
                denied = client.post(route, headers=headers, json=dict(action="queue", revision=1, story_id=sid))
                self.assertEqual(denied.status_code, 400)
                response = client.post(route, headers=headers, json=dict(action="extend", revision=1, story_id=sid))
                self.assertEqual(response.status_code, 200, response.text)
                parts = response.json()["story_map"]["parts"]
                self.assertEqual([(p["start"], p["end"]) for p in parts], [(0,54), (54,60), (60,80)])
                self.assertIn("Therefore", parts[0]["narrative"]["conclusion"]["text"])

    def test_long_narrative_review_has_a_fixed_frame_budget(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import Mock, patch
        from pipeline import full_story_run
        from pipeline.highlight_trace import SelectionTrace
        from pipeline.twitch_river import RIVER_MODEL
        from pipeline.twitch_workflow import Jobs

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            jobs = Jobs(root/"jobs", root/"outputs")
            self.addCleanup(jobs.close)
            job = jobs.create("", "Long story")
            job.update(source="source.mp4")
            evidence = dict(speech=[line(0,270,"An ongoing discussion with no proven conclusion.")], markers=[], scenes=[])
            story = narrative.build("fixture",280,evidence,genre="commentary")
            remote = Mock()
            remote.query.return_value = (narrative.Review(
                category="uncertain", score=0, confidence=0, standalone=False, hook_at=None, payoff_at=None,
                final_at=None, final_evidence="", missing_setup=False, continues_after=True, title="", setup="",
                development="", payoff="", ending="", story_summary="", reason="Chapter needs human review",
                story_completeness="missing_evidence", hook_quality="unverified", standalone_clarity="unverified",
                retention_potential="unverified", boundary_confidence="contested"), {"input":0,"output":0})
            with (patch("pipeline.twitch_editor.analysis_config",return_value=("River", RIVER_MODEL, True)),
                  patch("pipeline.twitch_editor.create_editor",return_value=remote),
                  patch("pipeline.twitch_media.cloud_window") as prepare):
                trace = SelectionTrace(job.folder, "fixture", 280, "test")
                full_story_run._visual(job, job.read(), ["fixture"], story, evidence, trace, lambda *_: None)
            self.assertEqual(remote.query.call_count, 1)
            self.assertAlmostEqual(remote.query.call_args.kwargs["fps"]*280, 135)
            self.assertEqual(remote.query.call_args.kwargs["focus"], 280)
            self.assertEqual(prepare.call_args.args[1:3], (0,280))
