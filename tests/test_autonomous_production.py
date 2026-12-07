from unittest import TestCase

from pipeline import asr_review, dub_recovery, translation_coverage as coverage


class AutonomousProductionTests(TestCase):
    def test_inflected_ordinal_matches_the_source_chapter_only(self):
        source = "Get a key cloner from Randy in Chapter 3."
        self.assertEqual(list(coverage.spoken_numbers(source, "Клонер можно найти в третьей главе.")), [])
        self.assertEqual(list(coverage.spoken_numbers(source, "Клонер можно найти в четвёртой главе.")), ["3"])

    def test_phonetic_entity_keeps_display_and_rejects_different_audio(self):
        from pipeline.twitch_editor import DubVerificationError, captions_for_turn
        row = {"source":"Take the Zephyr Vantara.", "russian":"Возьми Zephyr Vantara."}
        phonetic = coverage.phonetic_candidate(row, "Zephyr Vantara", "Зефир Вантара")
        turn = {"start":0., "russian":row["russian"], "phonetic_repair":phonetic}
        def heard(words):
            return [{"words":[dict(word=word, start=i*.25, end=(i+1)*.25)
                              for i, word in enumerate(words.split())]}]
        captions = captions_for_turn(turn, heard("Возьми Зефир Вантара."), 1.)
        self.assertEqual(captions[0]["text"], "Возьми Zephyr Vantara.")
        with self.assertRaises(DubVerificationError):
            captions_for_turn(turn, heard("Брось Зефир Вантара."), 1.)
        self.assertIsNone(coverage.phonetic_candidate(row, "Vortex Vantara", "Вортекс Вантара"))

    def test_cache_only_is_applied_to_the_first_synthesis(self):
        def synthesize(turn, *, cache_only=False):
            self.assertTrue(cache_only)
            raise dub_recovery.CachedTakeUnavailable()

        with self.assertRaises(dub_recovery.CachedTakeUnavailable):
            dub_recovery.recover_take({"russian": "Готовая реплика"}, "", synthesize, {},
                                      lambda **_kw: None, cache_only=True)

    def test_existing_audio_is_rechecked_before_a_new_paid_take(self):
        from pipeline.twitch_editor import DubVerificationError

        calls = []

        def synthesize(_turn, *, alternate_take=False, cache_only=False):
            calls.append((alternate_take, cache_only))
            if alternate_take:
                raise dub_recovery.CachedTakeUnavailable()
            raise DubVerificationError("missed by ASR", recognized="Готовая")

        saved = object()
        self.assertIs(dub_recovery.recover_take(
            {"russian": "Готовая реплика"}, "", synthesize, {}, lambda **_kw: None,
            cache_only=True, recheck=lambda: saved), saved)
        self.assertEqual(calls, [(False, True), (True, True)])

    def test_boundary_needs_both_local_readings_to_match(self):
        def speech(values):
            return asr_review.SpeechRows(
                [{"words": [dict(word=word, start=start, end=end, probability=.95)
                            for word, start, end in values]}], {"intervals": []})

        previous = [("right", .35, .5), ("here.", .52, .6)]
        original = speech(previous)
        first = speech(previous + [("Then", .82, 1.12), ("drive", 1.13, 1.4)])
        same = speech(previous + [("Then", .83, 1.12), ("drive", 1.13, 1.4)])
        disagreement = speech(previous + [("Then", .83, 1.12), ("stop", 1.13, 1.4)])
        self.assertTrue(asr_review.confirmed_sentence_boundary(original, first, same, 10., 10.60, 11.))
        self.assertFalse(asr_review.confirmed_sentence_boundary(original, first, disagreement, 10., 10.60, 11.))

    def test_evidence_repair_supports_unseen_entity_and_preserves_numeric_facts(self):
        block = {"id": "b", "source_text": "Do not spend 500 on the Zephyr Vantara.",
                 "translated_text": "Не тратьте 500 на Zephyr Vantara.",
                 "adapted_text": "Не надо тратить 500 на Zephyr Vantara."}
        def repair(text):
            def call(stage, rows, context, schema):
                if stage.startswith("audit-"):
                    return coverage.AuditBatch(lines=[coverage.Verdict(
                        id="b", status="equivalent", source_quote="", reason="")])
                return schema(lines=[{"id":"b", "repair_type":"REPHRASE_WITH_SAME_MEANING",
                                      "text":text, "explanation":"Distinct wording."}])
            return coverage.evidence_grounded_repair(
                block, call, issue="ASR_UNCERTAIN", available_seconds=4, previous="", following="",
                readings=["не тратьте на зефир", "не тратьте на зефира"])
        self.assertEqual(repair("Не тратьте 500 на Zephyr Vantara."), "Не тратьте 500 на Zephyr Vantara.")
        self.assertIsNone(repair("Не тратьте 700 на Zephyr Vantara."))
        self.assertIsNone(repair("Тратьте 500 на Zephyr Vantara."))
