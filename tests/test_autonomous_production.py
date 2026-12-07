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
        self.assertEqual(captions_for_turn(turn, heard("Возьми Zephyr Vantara."), 1.), captions)
        with self.assertRaises(DubVerificationError):
            captions_for_turn(turn, heard("Брось Зефир Вантара."), 1.)
        with self.assertRaises(DubVerificationError):
            captions_for_turn(turn, heard("Возьми Zephyr Vortex."), 1.)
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

    def test_restart_reuses_last_committed_take_over_unfinished_verification(self):
        previous = dict(stage="VERIFY", wav="accepted.wav", sha256="audited")
        journal = {"events": [
            previous, dict(stage="COMMIT", wav="accepted.wav"),
            dict(stage="VERIFY", wav="candidate.wav", sha256="unfinished"),
            dict(stage="VERIFY", result="blocked"),
        ]}
        self.assertEqual(dub_recovery.committed_take(journal), previous)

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

    def test_long_cached_take_reports_measurement_without_new_synthesis(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import Mock

        from pipeline import twitch_editor as editor, twitch_media as media

        with TemporaryDirectory() as folder:
            work = Path(folder)
            sample = work / "source.wav"
            media.ffmpeg("-f", "lavfi", "-i", "sine=frequency=440:duration=1.1", str(sample))
            fish = Mock(model="s3-pro")
            fish.synthesize.return_value = sample.read_bytes()
            speech = Mock()
            speech.provenance.return_value = {"model": "test"}
            turn = dict(start=0., end=.5, russian="Это длинная реплика.", emotion="neutral")
            token = editor.assemble_dub_verification.set(True)
            try:
                measurements = []
                for cache_only in (False, True):
                    with self.assertRaises(editor.DubVerificationError) as result:
                        editor.dub_turn(turn, "voice", work, fish, None, speech, cache_only=cache_only)
                    measurements.append(result.exception.timing_evidence)
                self.assertEqual(measurements[0], measurements[1])
                self.assertGreater(measurements[0]["speech_seconds"], measurements[0]["slot_seconds"])
                self.assertEqual(fish.synthesize.call_count, 1)
            finally:
                editor.assemble_dub_verification.reset(token)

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

    def test_cyrillic_display_and_canonical_asr_require_audited_equivalence(self):
        from pipeline.twitch_editor import DubVerificationError, captions_for_turn

        source = "Take the Zephyr Vantara."
        display = "Возьми Зефир Вантара."
        block = dict(id="b", source_text=source, adapted_text=display, translated_text=display)

        def repair(canonical_is_equivalent):
            def call(stage, rows, context, schema):
                if stage.startswith("audit-"):
                    return schema(lines=[dict(id=row["id"], source_quote="", reason="",
                                               status="equivalent" if i == 0 or canonical_is_equivalent else "changed")
                                         for i, row in enumerate(rows)])
                return schema(lines=[dict(id="b", text=display, repair_type="RESOLVE_ENTITY", explanation="Spelling.",
                                          canonical_name="Zephyr Vantara", spoken_form="Зефир Вантара",
                                          display_form="Зефир Вантара")])
            return coverage.evidence_grounded_repair(
                block, call, issue="ASR_UNCERTAIN", available_seconds=2., previous="", following="", readings=[])

        self.assertIsNone(repair(False))
        turn = dict(start=0., russian=display, phonetic_repair=repair(True))
        self.assertIsNotNone(turn["phonetic_repair"])
        def heard(text):
            return [{"words": [dict(word=word, start=i*.25, end=(i+1)*.25)
                               for i, word in enumerate(text.split())]}]

        self.assertEqual(captions_for_turn(turn, heard("Возьми Zephyr Vantara."), 1.)[0]["text"], display)
        with self.assertRaises(DubVerificationError):
            captions_for_turn(turn, heard("Возьми Zephyr Vortex."), 1.)
