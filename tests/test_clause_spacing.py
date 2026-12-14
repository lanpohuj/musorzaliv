import unittest
from pipeline import dub_timing as dt


class ClauseSpacing(unittest.TestCase):
    def test_only_measured_clause_pauses_may_fill_a_long_tail(self):
        turn=dict(start=0.,tts_seconds=8.,tempo=1.,coverage_status="equivalent",
                  source_span=dict(first_token=0,end=12.8),heard_words=[
                    dict(word="Первое,",start=0.,end=2.),dict(word="второе,",start=2.14,end=4.4),
                    dict(word="третье,",start=4.63,end=6.5),dict(word="последнее.",start=6.5,end=7.8)])
        gaps=[[7.8,12.8]]
        plan=dt.clause_spacing(turn,gaps,0.,13.,[(2.1,.95),(4.6,.95),(6.49,.35)])
        self.assertIsNotNone(plan)
        self.assertGreaterEqual(plan[0],.85)
        self.assertIsNone(dt.clause_spacing(turn,gaps,0.,13.,[]))
        self.assertIsNone(dt.clause_spacing(turn,gaps,0.,9.,[(2.1,.95),(4.6,.95),(6.49,.35)]))
        self.assertIsNone(dt.clause_spacing(dict(turn,coverage_status="pending_review"),gaps,0.,13.,[(2.1,.95),(4.6,.95),(6.49,.35)]))
