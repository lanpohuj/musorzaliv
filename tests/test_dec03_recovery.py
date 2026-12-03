import unittest
from pipeline.overlay import title_result


class BatchRecoveryTests(unittest.TestCase):
    def test_public_title_requires_three_usable_russian_variants(self):
        self.assertEqual(title_result({"variants":["Аргумент 1","Sovet nomer tri",
                                                  "Хватит ли денег на адвоката?"]},
                                      "Аргумент 3", editorial=True)["origin"],"missing")

    def test_numeric_ranges_share_russian_scale(self):
        from pipeline.translation_coverage import spoken_numbers
        self.assertEqual(list(spoken_numbers(
            "from $65 ,000 to $205 ,000 and $500 ,000",
            "от 65 до 205 тысяч и ещё 500 тысяч")), [])
        self.assertEqual(list(spoken_numbers("from $65,000 to $205,000",
                                             "от 65 до 208 тысяч")), ["205000"])

    def test_speech_export_requires_nonempty_caption_intervals(self):
        from pipeline.twitch_media import EditError, require_caption_data
        with self.assertRaisesRegex(EditError, "Нет проверенных меток"):
            require_caption_data([], [{"text":"Слово","start":1,"end":1}], 2, speech=True)
        require_caption_data([], [{"text":"Слово","start":.5,"end":1}], 2, speech=True)
        require_caption_data([], [], 2, speech=False)
