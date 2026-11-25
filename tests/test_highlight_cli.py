import unittest
from unittest.mock import Mock, patch

from pipeline.analyzer_qwen import QwenAnalyzer
from pipeline.segmenter import Segmenter


class CliSelectionTests(unittest.TestCase):
    def test_editorial_empty_or_single_is_authoritative(self):
        analyzer = QwenAnalyzer({})
        shortlist = [dict(duration=22, scores={"total": 80}, text="Question and answer.")]
        for picks, expected in [('[]', []), ('[{"id":0}]', [0])]:
            with patch.object(analyzer, "is_available", return_value=True), patch.object(
                analyzer, "_call_qwen", return_value='{"picks":' + picks + '}'
            ):
                self.assertEqual(analyzer._llm_rerank(shortlist)[0], expected)

    def test_empty_review_cannot_become_automatic_slices(self):
        segmenter = Segmenter({})
        segmenter.analyzer = Mock()
        segmenter.analyzer.filter_segments.side_effect = lambda rows: rows
        segmenter.analyzer.analyze_transcript.return_value = []
        self.assertEqual(segmenter.find_clips([], 100), [])
        with patch.object(segmenter, "_find_clips_clusters", side_effect=AssertionError("rescued empty result")):
            self.assertEqual(segmenter.find_clips([{"start": 0, "end": 20, "text": "routine"}], 20), [])

    def test_rerank_batch_size_limits_each_request_and_preserves_all_picks(self):
        from pipeline import analyzer_qwen as module

        analyzer = QwenAnalyzer({"ranking": {"rerank_top": 3, "min_total_score": 60}})
        candidates = [dict(start=i*25, end=i*25+20, duration=20, scores={"total": 80 if i < 12 else 20},
                           words=[], text=f"scene {i}", source="sliding") for i in range(13)]
        calls = []
        def choose(batch):
            calls.append(len(batch))
            return [i for i, c in enumerate(batch) if c["text"] != "scene 4"], {}
        def make_clip(index, start, end, *args, **kwargs):
            return dict(index=index, start=start, end=end)
        with (patch.object(analyzer, "is_available", return_value=False),
              patch.object(module.interest_labeler, "label_transcript", return_value=[]),
              patch.object(module.clip_ranker, "generate_candidates", return_value=candidates),
              patch.object(module.clip_ranker, "score_all"),
              patch.object(module.clip_ranker, "apply_cold_open", side_effect=lambda c, *a, **k: c),
              patch.object(analyzer, "_llm_rerank", side_effect=choose),
              patch.object(analyzer, "_create_clip_object", side_effect=make_clip)):
            result = analyzer._run_ranked_pipeline([], [], 325, [])
        self.assertEqual(calls, [3, 3, 3, 3])
        self.assertEqual([c["start"] for c in result], [i*25 for i in range(12) if i != 4])
