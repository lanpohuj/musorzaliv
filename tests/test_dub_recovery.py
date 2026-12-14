import unittest

from pipeline import twitch_editor as editor
from pipeline.speech_integrity import same_unsubtitled_speech
from pipeline.twitch_workflow import Job


def heard(text):
    return [{"words": [
        {"word": word, "start": i * .2, "end": (i + 1) * .2, "probability": .95}
        for i, word in enumerate(text.split())
    ]}]


class DubRecoveryTests(unittest.TestCase):
    def test_dub_captions_keep_approved_text_with_fewer_asr_tokens(self):
        turn = {"start": 0., "russian": "Отложи двадцать две тысячи долларов."}
        readings = heard("Отложи 22 000 долларов.")
        cues = editor.captions_for_turn(turn, readings, 1.)
        self.assertEqual(" ".join(c["text"] for c in cues), turn["russian"])
        spoken = {**turn, "heard_words": readings[0]["words"], "tts_seconds": 1.}
        self.assertEqual(" ".join(c["text"] for c in Job.caption_words([spoken])), turn["russian"])

    def test_percentage_and_currency_are_not_punctuation(self):
        for expected, observed in (("Скидка 20%.", "Скидка 20."),
                                   ("Отложи $20.", "Отложи 20."),
                                   ("Отложи $20.", "Отложи €20.")):
            with self.subTest(expected=expected, observed=observed):
                with self.assertRaises(editor.DubVerificationError):
                    editor.captions_for_turn({"start": 0., "russian": expected}, heard(observed), 1.)

    def test_money_range_keeps_both_endpoints_and_units(self):
        expected = "От 65 до 205 тысяч долларов."
        self.assertTrue(same_unsubtitled_speech(expected, "65 000–205 000 долларов."))
        self.assertFalse(same_unsubtitled_speech(expected, "205 000 долларов."))
        self.assertFalse(same_unsubtitled_speech(expected, "65 000–205 000 рублей."))
        self.assertFalse(same_unsubtitled_speech(expected, "От 65 до 250 тысяч долларов."))

    def test_felipe_variant_requires_source_context(self):
        expected = "Четвёртое: разберись с Фелипом до пауэр-плея."
        observed = heard("Четвертое. Разберись с Филиппом до пауэрплея.")
        turn = dict(start=0., russian=expected, english="Number four, deal with Felipe before Power Play.")
        self.assertTrue(editor.captions_for_turn(turn, observed, 2.))
        for english in ("Deal with Philip.", ""):
            with self.assertRaises(editor.DubVerificationError):
                editor.captions_for_turn(dict(turn, english=english), observed, 2.)

    def test_cafe_requires_verified_identity_and_keeps_screen_form(self):
        turn = dict(start=0., russian="Кафе Оркидеа находится в Оушен-Бич.",
                    english="Head to the cafe or Qidea in Ocean Beach.",
                    verified_english="Head to Café Orchidea in Ocean Beach.")
        text = "Кафе Orchidia находится в Ocean Beach."
        rendered = editor.captions_for_turn(turn, heard(text), 2.)
        self.assertEqual(" ".join(c["text"] for c in rendered), turn["russian"])
        for altered in ("Кафе Orchidia находится в Ocean Drive.", "Кафе другое находится в Ocean Beach."):
            with self.assertRaises(editor.DubVerificationError):
                editor.captions_for_turn(turn, heard(altered), 2.)

    def test_car_identity_is_independent_from_model_numbers(self):
        turn = dict(start=0., russian="Комет Эс Два и Баллер Эс Тэ Дэ.",
                    english="The Comet S2 and Baller STD.")
        self.assertTrue(editor.captions_for_turn(turn, heard("Камет С2 и Байлер СТД."), 2.))
        for text in ("Камет С3 и Байлер СТД.", "Камет С2 и Камачо.", "Камет С2."):
            with self.assertRaises(editor.DubVerificationError):
                editor.captions_for_turn(turn, heard(text), 2.)

    def test_mission_and_character_need_the_correct_identity(self):
        turn = dict(start=0., russian="В миссии Мейкинг Гейнз предложили Лусии стероиды.",
                    english="During Making Gains, they offered Lucia steroids.")
        self.assertTrue(editor.captions_for_turn(turn, heard("В миссии Making Gains предложили Луси и стероиды."), 3.))
        for text in ("В миссии Making Games предложили Луси и стероиды.",
                     "В миссии Making Gains предложили Джейсону стероиды.",
                     "В миссии Making Gains не предложили Луси и стероиды."):
            with self.assertRaises(editor.DubVerificationError):
                editor.captions_for_turn(turn, heard(text), 3.)

    def test_perks_different_notation_preserves_all_three_values(self):
        turn = dict(start=0., russian="На поездки Райд Ми скидка двадцать процентов. "
                                      "На гаражи тоже двадцать. На раскраски — десять процентов.",
                    verified_english="That unlocks 20% off all RydeMe journeys, "
                                     "20% off garage purchases and 10% off liveries.")
        recognized = "На поездке Райтми скидка 20%, на гаражи тоже 20%, на раскраске 10%."
        self.assertTrue(editor.captions_for_turn(turn, heard(recognized), 4.))
        for wrong in (recognized.replace("20%", "200%", 1),
                      recognized.replace("10%", "20%"),
                      recognized.replace("раскраске", "библиотеки")):
            with self.assertRaises(editor.DubVerificationError):
                editor.captions_for_turn(turn, heard(wrong), 4.)

    def test_long_source_tail_needs_a_complete_anchored_dub(self):
        from pipeline.dub_timing import verified_source_tails
        turn = dict(start=1., translation_id="line", heard_words=heard("Готово")[0]["words"],
                    source_span={"start": 11., "end": 13., "rows": [1, 2]})
        gaps = [[1.2, 3.], [3.1, 4.9]]
        self.assertFalse(verified_source_tails(gaps, [turn], 10.))
        self.assertFalse(verified_source_tails(gaps, [{**turn, "heard_words": []}], 10.))
        self.assertFalse(verified_source_tails([[1.2, 3.1]], [turn], 10.))

    def test_number_disagreement_only_becomes_hard_fail_with_consensus(self):
        from pipeline.dub_recovery import classify_failure
        expected = "Скидка 20%."
        self.assertEqual(classify_failure(expected, ["Скидка 200%.", "Скидка 200%."]).cause, "NUMBER_MISMATCH")
        self.assertEqual(classify_failure(expected, ["Скидка 20%.", "Скидка 200%."]).cause, "ASR_UNCERTAIN")

    def test_audio_recheck_state_is_not_ready(self):
        from pipeline.translation_coverage import ready
        block = {"coverage_status": "human_verified", "adapted_text": "Перевод",
                 "timing_status": "rechecking_audio"}
        self.assertFalse(ready([block]))
        self.assertTrue(ready([block], audio_pending=True))

    def test_failed_wav_reuses_paid_audio_and_asr_failure_evidence(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import Mock, patch

        from pipeline import twitch_media as media

        with TemporaryDirectory() as folder:
            work = Path(folder)
            sample = work / "sample.wav"
            media.ffmpeg("-f", "lavfi", "-i", "sine=frequency=440:duration=0.6", str(sample))
            fish = Mock(model="fish-test")
            fish.synthesize.return_value = sample.read_bytes()
            speech = Mock()
            speech.provenance.return_value = {"model": "test"}
            speech.read.return_value = heard("Открой дверь.")
            turn = dict(start=0., end=1., russian="Не открой дверь.", emotion="neutral")
            token = editor.assemble_dub_verification.set(True)
            try:
                with patch.object(editor, "cached_dub_verifier", return_value=None), patch.object(
                        editor, "dub_verifier_path", return_value=None):
                    for _ in range(2):
                        with self.assertRaises(editor.DubVerificationError):
                            editor.dub_turn(turn, "voice", work, fish, None, speech)
                    self.assertEqual(fish.synthesize.call_count, 1)
                    self.assertEqual(speech.read.call_count, 1)
                    self.assertEqual(len(list((work / "fish-raw").glob("*.wav"))), 1)
                    self.assertFalse(list(work.glob("*.partial.wav")))
            finally:
                editor.assemble_dub_verification.reset(token)

    def test_full_calendar_date_remains_distinct_from_other_days_and_decimals(self):
        self.assertTrue(same_unsubtitled_speech("До 4.12.2026.", "До 4 декабря 2026 года."))
        self.assertTrue(same_unsubtitled_speech("Четвёртое декабря 2026 года.", "04.12.2026."))
        self.assertFalse(same_unsubtitled_speech("4.12.2026.", "4 декабря 2025 года."))
        self.assertFalse(same_unsubtitled_speech("4.12.", "4 12."))

    def test_now_moves_with_next_speaker_turn_only_with_safe_ad_boundary(self):
        from pipeline.dub_timing import delivery_turns
        previous = dict(start=0., end=1., role="streamer", emotion="neutral", english="We left.",
                        russian="Мы ушли.", translation_id="a")
        now = dict(previous, start=1.1, end=1.26, english="Now,", russian="Теперь", translation_id="b")
        following = dict(previous, start=1.3, end=2.7, english="we can return.", russian="можно вернуться.",
                         translation_id="c")
        joined = delivery_turns([previous, now, following])
        self.assertEqual(joined[1]["semantic_ids"], ["b", "c"])
        self.assertEqual(joined[1]["russian"], "Теперь можно вернуться.")
        self.assertEqual(delivery_turns([now, following], 1.28), [now, following])
        guest = dict(following, role="guest")
        self.assertEqual(delivery_turns([now, guest]), [now, guest])


class StructuredRecoveryTests(unittest.TestCase):
    def test_partial_dub_can_borrow_quiet_time_without_crossing_pending_speech(self):
        from pipeline.dub_timing import partial_dub_end

        turn = {"start": 5., "end": 5.3}
        blocks = [{"source_start": 5.}, {"source_start": 6.5}]
        pending = [{"source_start": 105.7, "source_end": 106.2}]
        self.assertAlmostEqual(partial_dub_end(turn, blocks, pending, 100., 110.), 5.7)
        self.assertAlmostEqual(partial_dub_end(turn, blocks, pending, 100., 110., ad_at=5.5), 5.5)

    def test_cache_only_timing_failure_recovers_full_text_from_a_verified_reserve_take(self):
        from pipeline.dub_recovery import CachedTakeUnavailable, recover_take
        from pipeline.dub_timing import TIMING_REVIEW

        turn = {"russian": "Не выключайте двигатель."}
        attempts = []

        def synthesize(line, *, cache_only, alternate_take=False, tts_model=None):
            self.assertTrue(cache_only)
            self.assertEqual(line, turn)
            attempts.append((alternate_take, tts_model))
            if tts_model == "reserve":
                return "verified full take"
            if alternate_take:
                raise CachedTakeUnavailable()
            raise editor.DubVerificationError("overflow", timing_status=TIMING_REVIEW)

        result = recover_take(turn, "", synthesize, {}, lambda **details: None,
                              cache_only=True, fallback_models=("reserve",))
        self.assertEqual(result, "verified full take")
        self.assertEqual(attempts, [(False, None), (True, None), (False, "reserve")])

    def test_long_take_can_be_split_at_a_complete_sentence_without_changing_words(self):
        from pipeline.dub_recovery import sentence_delivery_parts

        first = "Сначала нужно выключить двигатель и медленно отпустить рычаг до упора."
        second = "Затем проверьте приборы и убедитесь что давление больше не растёт."
        self.assertEqual(sentence_delivery_parts(f"{first} {second}"), (first, second))
        self.assertIsNone(sentence_delivery_parts("Давление ещё не падает."))
        self.assertIsNone(sentence_delivery_parts(f"{first[:-1]}, {second}"))

    def test_splits_intact_entity_at_natural_boundary(self):
        from pipeline.dub_recovery import phrase_parts

        self.assertEqual(phrase_parts("На месте нас ждёт — Северный Форт Холден.",
                                      "Северный Форт Холден"),
                         ("На месте нас ждёт.", "Северный Форт Холден."))
        self.assertIsNone(phrase_parts("Северный Форт — Холден ждёт нас внутри.",
                                       "Северный Форт Холден"))
        self.assertIsNone(phrase_parts("Это — Северный Форт Холден.",
                                       "Северный Форт Холден"))

class TimedPhraseRecoveryTests(unittest.TestCase):
    def run_phrase(self, *, audited=None, paid=True, duration=1.4):
        from pipeline import dub_recovery as recovery, dub_timing
        self.requests = []
        def synthesize(turn, *, cache_only=False, tts_model=None, **kwargs):
            if tts_model or kwargs.get("alternate_take"):
                if cache_only:
                    raise recovery.CachedTakeUnavailable()
                self.requests.append((tts_model, turn["russian"]))
                return "verified"
            failure = editor.DubVerificationError("overflow", timing_status=dub_timing.TIMING_REVIEW)
            failure.timing_evidence = dict(speech_seconds=duration, slot_seconds=.86, max_rate=1.3)
            raise failure
        return recovery.recover_take({"russian":"Да ты шутишь!"}, "You're kidding!", synthesize,
            {"audited_text":audited}, lambda **kw: None, audited_repair=lambda error: self.fail(),
            fallback_models=("reserve",), allow_paid_fallback=paid)

    def test_near_fit_on_same_voice(self):
        self.assertEqual(self.run_phrase(), "verified")
        self.assertEqual(self.requests, [("reserve", "Да ты шутишь!")])

    def test_near_fit_after_verified_compaction(self):
        self.assertEqual(self.run_phrase(audited="Ты шутишь!"), "verified")
        self.assertEqual(self.requests, [("reserve", "Ты шутишь!")])

    def test_prohibit_paid_or_unrealistic_fit(self):
        for options in (dict(paid=False), dict(duration=4.)):
            with self.assertRaises(editor.DubVerificationError):
                self.run_phrase(**options)
            self.assertFalse(self.requests)
