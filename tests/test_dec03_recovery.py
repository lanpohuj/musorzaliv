import unittest
from pipeline.overlay import title_result


class BatchRecoveryTests(unittest.TestCase):
    def test_public_title_requires_three_usable_russian_variants(self):
        self.assertEqual(title_result({"variants":["Аргумент 1","Sovet nomer tri",
                                                  "Хватит ли денег на адвоката?"]},
                                      "Аргумент 3", editorial=True)["origin"],"missing")
