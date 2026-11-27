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
