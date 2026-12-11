from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

from pipeline import twitch_editor as editor, twitch_media as media
from pipeline.speech_integrity import russian_fish_text, same_spoken_tokens, same_unsubtitled_speech
from pipeline.twitch_workflow import Jobs


def line(at, text):
    return editor.Turn(start=at, end=at+1, role="guest", english=text,
                       russian="Проверка", emotion="neutral")


class SpeechIntegrityTests(TestCase):
    def test_local_dub_notation_keeps_meaning_and_preserves_numbers(self):
        from pipeline.speech_integrity import same_unsubtitled_speech
        self.assertTrue(same_unsubtitled_speech("Команда Рау заставляет вас ограбить несколько банков Fleeca.",
                                               "Командарау заставляет вас ограбить несколько банков флика."))
        self.assertTrue(same_unsubtitled_speech("Не начинайте последнюю миссию 3-й главы.",
                                               "Не начинайте последнюю миссию третьей главы."))
        self.assertFalse(same_unsubtitled_speech("Номер девять. Стой у бронированных фургонов.",
                                                "Номер три. Стои у бронированных фургонов."))
        self.assertFalse(same_unsubtitled_speech("Не стой у бронированных фургонов.",
                                                "Стои у бронированных фургонов."))

    def test_game_names_and_four_digit_codes_preserve_the_spoken_content(self):
        from pipeline.speech_integrity import same_unsubtitled_speech as match
        self.assertTrue(match("Код банка Донована — ноль, один, ноль, четыре.",
                              "Код банка Денована 0104."))
        self.assertFalse(match("Код банка Донована — ноль, один, ноль, четыре.",
                               "Код банка Денована 014."))
        self.assertTrue(match("Тропик Хейз Смоук Шоп в Литл-Кьюбе.",
                              "Тропик Хейс Смоук Шоп в Литл Кюбе."))
        self.assertTrue(match("Ещё я забрал хот-род «32 Хастлер».", "Еще я забрал Hot Rod 32 Hustler."))
        self.assertFalse(match("Ещё я забрал хот-род «32 Хастлер».", "Еще я забрал Hot Rod 23 Hustler."))
        self.assertTrue(match("Скидка на «Эври Райд Ми» — 20 процентов. На покупки в гараже — тоже 20 процентов.",
                              "Скидка на EveryWrite .me 20%, на покупки в гараже тоже 20%."))
        self.assertFalse(match("Скидка 20 процентов.", "Скидка 200%."))


    def test_game_names_use_spoken_forms_without_masking_a_different_name_or_number(self):
        written = "В GTA 6 Halifax и Yasmani обсуждают Pink Growler и Randy."
        spoken = "В ГТА шесть Галифакс и Ясмани обсуждают Пинк Граулер и Рэнди."
        self.assertEqual(russian_fish_text(written), spoken)
        self.assertTrue(same_unsubtitled_speech(written, spoken))
        self.assertFalse(same_unsubtitled_speech(written, spoken.replace("Ясмани", "Рэнди")))
        self.assertFalse(same_unsubtitled_speech(written, spoken.replace("шесть", "пять")))

    def test_grouped_prices_match_the_spoken_amount_and_keep_the_currency(self):
        self.assertTrue(same_unsubtitled_speech("За 22 000 долларов.", "За двадцать две тысячи долларов."))
        self.assertFalse(same_unsubtitled_speech("За 22 000 долларов.", "За 23 тысячи долларов."))
        self.assertFalse(same_unsubtitled_speech("За 22 000 долларов.", "За 22 тысячи рублей."))

    def test_verified_yasmani_split_keeps_a_real_negation(self):
        self.assertTrue(same_unsubtitled_speech("Ясмани даже подскажет совет.", "Ясма не даже подскажет совет."))
        self.assertFalse(same_unsubtitled_speech("Ясмани даже подскажет совет.", "Ясма не даже не подскажет совет."))
        self.assertFalse(same_unsubtitled_speech("Ясмани подскажет совет.", "Ясма не подскажет совет."))

    def test_whisper_final_consonant_variation_keeps_the_place_name(self):
        self.assertTrue(same_unsubtitled_speech("Я ехал через Бэйсайд.", "Я ехал через Бейсайт."))
        self.assertFalse(same_unsubtitled_speech("Я ехал через Бэйсайд.", "Я ехал через Вайс-Сити."))

    def test_default_fish_model_reaches_sdk_http_header_and_has_known_budget(self):
        import os

        from fishaudio import FishAudio
        import httpx
        from pipeline import narration
        from pipeline.automation import Budget, active_budget
        from pipeline.twitch_web import fish_price

        with patch.dict(os.environ) as env, TemporaryDirectory() as tmp:
            env.pop("TWITCH_FISH_MODEL", None)
            work = Path(tmp)
            fixture = work / "speech.wav"
            media.ffmpeg("-f", "lavfi", "-i", "sine=d=0.2", str(fixture))
            fish = editor.FishVoices()
            tone = narration.delivery(
                {"emotion": "excited"}, narration.Style(delivery="calm"), fish.model)
            russian = "Код доступа — семьдесят пять."

            def respond(request):
                self.assertEqual(request.url.path, "/v1/tts")
                self.assertEqual(request.headers["model"], "s3-pro")
                return httpx.Response(200, content=fixture.read_bytes())

            with httpx.Client(base_url="https://api.fish.audio", transport=httpx.MockTransport(respond)) as transport:
                fish._client = FishAudio(api_key="test", httpx_client=transport)
                budget = Budget(work, 0.01)
                scope = active_budget.set(budget)
                try:
                    result = fish.synthesize("voice", russian, tone)
                finally:
                    active_budget.reset(scope)
            fixture.write_bytes(result)
            self.assertAlmostEqual(media.probe(fixture, require_video=False).duration, 0.2, places=2)
            self.assertEqual(tone, "calm, conversational")
            self.assertEqual(fish_price(), {"model": "s3-pro", "usd_per_million_utf8_bytes": 15.0})
            (entry,) = budget.entries().values()
            self.assertAlmostEqual(entry["usd"], len(f"[{tone}] {russian}".encode()) * 15 / 1_000_000)

    def test_fish_payment_response_pauses_automatic_work_and_releases_reservation(self):
        import httpx
        from pipeline.automation import Budget, BudgetExceeded, active_budget

        with TemporaryDirectory() as tmp:
            budget = Budget(Path(tmp), None)
            request = httpx.Request("POST", "https://api.fish.audio/v1/tts")
            response = httpx.Response(402, request=request)
            fish = editor.FishVoices()
            fish.model = "s2.1-pro"
            fish._client = Mock()
            fish._client.tts.convert.side_effect = httpx.HTTPStatusError("payment", request=request, response=response)
            scope = active_budget.set(budget)
            try:
                with self.assertRaisesRegex(BudgetExceeded, "баланс"):
                    fish.synthesize("voice", "Готовая реплика", "neutral")
            finally:
                active_budget.reset(scope)
            self.assertEqual(fish._client.tts.convert.call_count, 1)
            self.assertEqual(budget.entries(), {})

    def test_fish_429_respects_retry_after_and_leaves_river_available(self):
        import httpx
        from time import time

        from pipeline.automation import Budget, FishUnavailable, active_budget

        requests = []

        def respond(request):
            requests.append(request)
            return httpx.Response(429, json={"detail": "rate limit"}, headers={"Retry-After": "75"})

        http_client = httpx.Client
        with (TemporaryDirectory() as tmp, patch.dict("os.environ", FISH_API_KEY="fixture"),
              patch("httpx.Client", side_effect=lambda **options: http_client(
                  **options, transport=httpx.MockTransport(respond)))):
            budget = Budget(Path(tmp), None)
            fish = editor.FishVoices()
            fish.model = "s3-pro"
            self.addCleanup(fish.close)
            scope = active_budget.set(budget)
            try:
                before = time()
                for _ in range(2):
                    with self.assertRaises(FishUnavailable) as stopped:
                        fish.synthesize("voice", "Готовая реплика", "neutral")
                    self.assertGreaterEqual(stopped.exception.retry_at, before + 75)
                restarted = Budget(Path(tmp), None)
                with self.assertRaises(FishUnavailable):
                    restarted.reserve("Fish Audio", .001)
                self.assertEqual(len(requests), 1)
                self.assertEqual(requests[0].headers["model"], "s3-pro")
                self.assertEqual(budget.entries(), {})
                self.assertTrue(budget.reserve("River", .005))
            finally:
                active_budget.reset(scope)

    def test_fish_credit_displays_only_finite_provider_value(self):
        response = Mock()
        with (patch.dict("os.environ", FISH_API_KEY="fixture"),
              patch("httpx.get", return_value=response) as call):
            response.json.return_value = {"credit": "1.250", "user_id": "private"}
            self.assertEqual(editor.FishVoices.credit_balance(), "1.250")
            self.assertTrue(call.call_args.args[0].endswith("/wallet/self/api-credit"))
            response.json.return_value = {"credit": "NaN"}
            with self.assertRaisesRegex(media.EditError, "баланс API недоступен"):
                editor.FishVoices.credit_balance()

    def test_ambiguous_fish_request_survives_retry_without_resubmission(self):
        import httpx

        with TemporaryDirectory() as tmp:
            work = Path(tmp)
            fish = editor.FishVoices()
            fish._client = Mock()
            fish._client.tts.convert.side_effect = httpx.ReadTimeout("response lost")
            speech = Mock()
            speech.provenance.return_value = {"model": "test"}
            turn = line(0., "Speech.").model_dump()
            for _ in range(2):
                with self.assertRaisesRegex(media.EditError, "результат.*неизвестен"):
                    editor.dub_turn(turn, "voice", work, fish, None, speech)
            self.assertEqual(fish._client.tts.convert.call_count, 1)

    def test_same_game_name_and_loanword_survive_russian_asr_spellings(self):
        self.assertTrue(same_unsubtitled_speech("Катсцена, и Lucía прыгнет.", "Катсцена, и Лусия прыгнет."))
        self.assertTrue(same_unsubtitled_speech("После Girls Trip.", "После Гёрлз Трип."))
        self.assertTrue(same_unsubtitled_speech("Нельзя быть topless.", "Нельзя быть топлис."))
        self.assertTrue(same_unsubtitled_speech("Для гоунеров.", "Для гонеров."))
        self.assertTrue(same_unsubtitled_speech("Вы получаете topless Лусию.", "Вы получаете топлислусию."))
        self.assertFalse(same_unsubtitled_speech("Вы получаете topless Лусию.", "Вы получаете топлис Джейсона."))
        self.assertFalse(same_unsubtitled_speech("Катсцена, и Lucía прыгнет.", "Катсцена, и Джейсон прыгнет."))
        self.assertFalse(same_unsubtitled_speech("Нельзя быть topless.", "Можно быть топлис."))
        self.assertTrue(same_unsubtitled_speech('И потом на «Снять текущую».', "И потом наснять текущую."))
        self.assertFalse(same_unsubtitled_speech('И потом на «Снять текущую».', "И потом надеть текущую."))
        self.assertTrue(same_unsubtitled_speech('Нельзя вернуться в мотель «Старлет».', "Нельзя вернуться в мотель Starlet."))
        self.assertFalse(same_unsubtitled_speech('Нельзя вернуться в мотель «Старлет».', "Можно вернуться в мотель Starlet."))
        self.assertTrue(same_unsubtitled_speech("Вся оплата за Викки.", "Вся оплата за Вики."))
        self.assertFalse(same_unsubtitled_speech("Вся оплата за Викки.", "Вся оплата за Лусию."))

    def test_numeric_asr_notation_is_accepted_without_accepting_a_different_amount(self):
        words = [{"word": value, "start": i*.2, "end": (i+1)*.2}
                 for i, value in enumerate(("заработай", "5", "тысяч", "и", "сохрани", "50", "тысяч"))]
        turn = {"start": 2., "russian": "Заработай пять тысяч и сохрани пятьдесят тысяч."}
        cues = editor.captions_for_turn(turn, [{"words": words}], 1.5)
        self.assertEqual(" ".join(c["text"] for c in cues), turn["russian"])
        self.assertAlmostEqual(cues[0]["start"], 2.)
        self.assertAlmostEqual(cues[-1]["end"], 3.4)
        words[1]["word"] = "50"
        with self.assertRaises(media.EditError):
            editor.captions_for_turn(turn, [{"words": words}], 1.5, build=False)

    def test_spelling_variant_in_concessive_phrase_does_not_relax_negation(self):
        self.assertTrue(same_spoken_tokens("что ни сделай три звезды".split(), "что не сделай 3 звезды".split()))
        self.assertFalse(same_spoken_tokens("не делай этого".split(), "ни делай этого".split()))
        self.assertFalse(same_spoken_tokens("не делай этого".split(), "делай этого".split()))

    def test_failed_word_check_reports_recognized_text(self):
        turn = {"start": 0., "russian": "Не открывай дверь"}
        words = [{"word": "Открывай", "start": 0., "end": .4}, {"word": "дверь", "start": .4, "end": .7}]
        with self.assertRaises(editor.DubVerificationError) as error:
            editor.captions_for_turn(turn, [{"words": words}], 1., build=False)
        self.assertEqual(error.exception.recognized, "Открывай дверь")

    def test_game_button_and_chapter_orthography_preserve_meaning(self):
        expected = "В ГТА ошибка номер десять. Не зажимай игрек или эл два в приложении Райди Ми."
        actual = "В GTA ошибка №10. Не зажимай Y или L2 в приложении Ryde Mi."
        self.assertTrue(same_unsubtitled_speech(expected, actual))
        self.assertFalse(same_unsubtitled_speech(expected, actual.replace("L2", "LT")))
        self.assertFalse(same_unsubtitled_speech(expected, actual.replace("№10", "№11")))
        self.assertFalse(same_unsubtitled_speech(expected, actual.replace("Не ", "")))
        self.assertTrue(same_unsubtitled_speech("От тридцати до двухсот тысяч.", "От 30 до 200 тысяч."))
        self.assertFalse(same_unsubtitled_speech("От тридцати до двухсот тысяч.", "От 30 до 300 тысяч."))
        self.assertTrue(same_unsubtitled_speech("Отложи пять тысяч.", "Отложи 5000."))
        self.assertFalse(same_unsubtitled_speech("Отложи пять тысяч.", "Отложи 50000."))
        self.assertTrue(same_unsubtitled_speech("От тысячи до двух тысяч.", "От 1000 до 2000."))
        self.assertFalse(same_unsubtitled_speech("Тысячи людей.", "1000 людей."))
        self.assertTrue(same_unsubtitled_speech("Ганадо Джейсона", "Ганада Джейсона"))
        self.assertFalse(same_unsubtitled_speech("Ганадо Джейсона", "Ганада Люсии"))

    def test_local_verifier_must_independently_confirm_all_words(self):
        turn = {"start": 0., "russian": "Не открывай"}
        speech = Mock()
        verifier = Mock()
        primary = [{"words": [{"word": "Открывай", "start": .1, "end": .5}]}]
        recognized = [{"words": [{"word": "Не", "start": 0., "end": .1}, *primary[0]["words"]]}]
        speech.read.return_value = primary
        verifier.transcribe.return_value = (recognized, None, "ru")
        verifier.provenance.return_value = {"model": "local-second-pass"}
        with TemporaryDirectory() as tmp:
            (Path(tmp)/"model.bin").touch()
            with (patch.dict("os.environ", TWITCH_TTS_VERIFIER_PATH=tmp),
                  patch.object(editor, "_dub_verifier", return_value=verifier)):
                heard, _, provenance = editor.verified_dub_words(Path(tmp)/"audio.wav", turn, 1., speech, False)
                self.assertEqual(heard, recognized)
                self.assertEqual(provenance["model"], "local-second-pass")
                verifier.transcribe.return_value = (primary, None, "ru")
                with self.assertRaises(editor.DubVerificationError):
                    editor.verified_dub_words(Path(tmp)/"audio.wav", turn, 1., speech, False)

    def test_audio_only_verifies_a_recognized_word_at_a_shared_asr_boundary(self):
        turn = {"start": 0., "russian": "Сниму о ней целое видео."}
        words = [{"word": word, "start": start, "end": end} for word, start, end in (
            ("Сниму", 0., .4), ("о", .4, .42), ("ней", .42, .42),
            ("целое", .42, .74), ("видео", .74, 1.2))]
        speech = Mock()
        speech.read.return_value = [{"words": words}]
        with patch.dict("os.environ", TWITCH_TTS_VERIFIER_PATH=""):
            heard, cues, _ = editor.verified_dub_words(Path("audio.wav"), turn, 1.25, speech, False)
            self.assertEqual(cues, [])
            self.assertEqual(heard[0]["words"][1], {"word": "о ней", "start": .4, "end": .42, "shared_boundary": True})
            self.assertEqual(words[2]["word"], "ней")
            with self.assertRaises(editor.DubVerificationError):
                editor.verified_dub_words(Path("audio.wav"), turn, 1.25, speech, True)
            with self.assertRaises(editor.DubVerificationError):
                editor.verified_dub_words(Path("audio.wav"), dict(turn, russian="Не сниму о ней целое видео."),
                                          1.25, speech, False)
            words[2].update(start=.41, end=.41)
            with self.assertRaises(editor.DubVerificationError):
                editor.verified_dub_words(Path("audio.wav"), turn, 1.25, speech, False)

    def test_caption_mode_rechecks_shared_boundaries_without_resynthesizing(self):
        with TemporaryDirectory() as tmp:
            work = Path(tmp)
            fixture = work / "fixture.wav"
            media.ffmpeg("-f", "lavfi", "-i", "sine=d=0.5", str(fixture))
            fish = Mock(model="fixture-fish")
            fish.synthesize.return_value = fixture.read_bytes()
            model = Mock(model="fixture-editor")
            speech = Mock()
            speech.provenance.return_value = {"model": "fixture-asr"}
            words = [{"word": "Ты", "start": 0., "end": .2},
                     {"word": "слышишь", "start": .2, "end": .2}]
            speech.read.return_value = [{"words": words}]
            turn = {"start": 0., "end": 1., "russian": "Ты слышишь", "emotion": "neutral"}
            with patch.dict("os.environ", TWITCH_TTS_VERIFIER_PATH=""):
                _, spoken, _ = editor.dub_turn(turn, "voice", work, fish, model, speech, build_captions=False)
                self.assertTrue(spoken["tts_phrase_anchors"])
                with self.assertRaises(editor.DubVerificationError):
                    editor.dub_turn(turn, "voice", work, fish, model, speech)
            self.assertEqual(fish.synthesize.call_count, 1)

    def test_missing_middle_is_rejected_before_saving_script(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            job = Jobs(root/"jobs", root/"out").create("", "coverage")
            job.update(source="source.mp4")
            job.source.touch()
            clip = {"id": "clip", "start": 10, "peak": 15, "end": 20}
            (job.folder/"clip").mkdir()
            turns = [line(0, "first"), line(4, "do not open"), line(8, "last")]
            speech = Mock()
            speech.provenance.return_value = {"model": "fixture"}
            speech.from_video.return_value = [dict(start=t.start, end=t.end, text=t.english) for t in turns]
            model = Mock()
            model.adapt.return_value = editor.Script(turns=turns[::2], cameras=[]), {}
            with patch.object(media, "cloud_window"), self.assertRaises(media.EditError):
                job._script_clip(clip, model, speech, True)
            self.assertFalse(clip.get("scripted"))

    def test_overlap_at_end_preserves_both_lines_for_review(self):
        script = editor.Script(turns=[line(1, "first"), line(1, "second")], cameras=[])
        self.assertEqual(len(editor.checked_turns(script, 2)), 2)

    def test_missing_middle_tts_word_requires_review(self):
        heard = [{"words": [{"word": "Я", "start": 0, "end": .2},
                            {"word": "согласен", "start": .5, "end": 1}]}]
        with self.assertRaises(media.EditError):
            editor.captions_for_turn({"start": 10, "russian": "Я не согласен"}, heard, 1)

    def test_cache_key_tracks_model_params_source_and_reuses_identical_result(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            job = Jobs(root/"jobs", root/"out").create("", "cache")
            job.update(source="source.mp4")
            job.source.write_bytes(b"source A")
            clip = dict(id="clip", start=10, peak=13, end=20)
            speech = Mock()
            speech.from_video.return_value = [dict(start=1, end=2, text="Hello")]
            model = Mock()
            model.adapt.return_value = editor.Script(turns=[line(1, "Hello")], cameras=[]), {}
            with patch.object(media, "cloud_window"):
                for index, signature in enumerate([("small", .35), ("small", .35), ("medium", .35), ("medium", .4)]):
                    speech.provenance.return_value = dict(model=signature[0], threshold=signature[1])
                    self.assertEqual(job._script_clip(clip, model, speech, True), index != 1)
                job.source.write_bytes(b"source B")
                self.assertTrue(job._script_clip(clip, model, speech, True))
            self.assertEqual(speech.from_video.call_count, 4)
            self.assertEqual(model.adapt.call_count, 4)
            self.assertEqual(clip["turns"][0]["source_span"]["start"], 11)

    def test_too_long_voice_never_rewrites_approved_text(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = root/"tone.wav"
            media.ffmpeg("-f", "lavfi", "-i", "sine=frequency=600:duration=2", str(raw))
            fish, model, speech = Mock(model="tts"), Mock(model="llm"), Mock()
            fish.synthesize.return_value = raw.read_bytes()
            speech.provenance.return_value = {}
            with self.assertRaises(editor.DubVerificationError) as failure:
                editor.dub_turn(line(0, "no").model_dump(), "voice", root, fish, model, speech)
            self.assertEqual(failure.exception.timing_status, "NEEDS_TIMING_REVIEW")
            model.shorten.assert_not_called()
            fish.synthesize.assert_called_once()
            with self.assertRaises(media.EditError):
                editor.dub_turn(line(0, "no").model_dump(), "voice", root, fish, model, speech)
            fish.synthesize.assert_called_once()

    def test_repeated_words_have_distinct_source_positions(self):
        from pipeline.speech_integrity import attach_source_spans
        turns = [line(at, "again").model_dump() for at in (1, 8)]
        rows = [dict(start=t["start"], end=t["end"], text=t["english"]) for t in turns]
        attach_source_spans(turns, rows, 100)
        self.assertEqual([t["source_span"]["first_token"] for t in turns], [0, 1])
        self.assertEqual([t["source_span"]["start"] for t in turns], [101, 108])

    def test_final_mix_rejects_silent_replacement(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            voice = root/"voice.wav"
            silent = root/"silent.m4a"
            media.ffmpeg("-f", "lavfi", "-i", "sine=frequency=700:duration=1", str(voice))
            media.ffmpeg("-f", "lavfi", "-i", "anullsrc", "-t", "1", str(silent))
            timeline = [dict(start=0, output_slot_start=0, heard_words=[{"start": .25, "end": .75}])]
            with self.assertRaises(media.EditError):
                media.measure_dub_sync(silent, voice, timeline)

    def test_unknown_voice_fails_before_fish_or_routing_to_streamer(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            job = Jobs(root/"jobs", root/"out").create("", "roles")
            turn = line(0, "first").model_dump()
            turn["role"] = "unknown"
            job.update(clips=[{"selected": True, "turns": [turn]}])
            with patch.object(editor, "FishVoices") as fish, self.assertRaisesRegex(media.EditError, "голос"):
                job.preview()
            fish.assert_not_called()

    def test_repeated_phrase_alignment_consumes_distinct_audio_words(self):
        script = editor.Script(turns=[line(.1, "yes"), line(.21, "yes")], cameras=[])
        rows = [dict(words=[dict(word="yes", start=.2, end=.6), dict(word="yes", start=.85, end=1.2)])]
        aligned = editor.align_turns_to_speech(script, rows, 2)
        self.assertAlmostEqual(aligned.turns[1].start, .8)

    def test_partial_source_and_translation_meaning_are_independently_checked(self):
        class Model(editor.EditingModel):
            def query(self, prompt, schema, *args, **kwargs):
                if schema is editor.Script:
                    return editor.Script(turns=[line(0, "do not run")], cameras=[]), {}
                return editor.TranslationReview(omissions=["Утрата отрицания"]), {}
        with self.assertRaisesRegex(media.EditError, "отрицания"):
            Model().adapt(Path("video.mp4"), [dict(start=0, end=1, text="do not run")], 2)

    def test_local_speech_recovers_middle_without_replacing_other_lines(self):
        speech = editor.LocalSpeech()

        def row(at, text):
            return dict(start=at, end=at+1, text=text, words=[
                dict(word=word, start=at+i*.5, end=at+(i+1)*.5, probability=.95)
                for i, word in enumerate(text.split())
            ])

        known = [row(0, "the first"), row(8, "the last")]
        regions = [(0, 1), (4, 5), (8, 9)]
        with TemporaryDirectory() as tmp:
            work = Path(tmp)
            source = work/"fixture.wav"
            media.ffmpeg("-f", "lavfi", "-i", "sine=frequency=440:duration=10", str(source))
            with patch.object(speech, "read", side_effect=[known, [row(.45, "the middle")]]) as read, \
                    patch("pipeline.asr_review.detect", return_value=regions):
                recovered = speech.from_video(source, work, True, vad_filter=False)
            self.assertEqual([r["text"] for r in recovered], ["the first", "the middle", "the last"])
            self.assertAlmostEqual(recovered[1]["start"], 4)
            self.assertEqual(recovered.review["status"], "success")
            self.assertEqual([c.kwargs["vad_filter"] for c in read.call_args_list], [False, False])

    def test_legacy_cache_isolated_by_input_and_model(self):
        import main
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            transcriber, segmenter = Mock(), Mock()
            transcriber.transcribe.return_value = ([], 0, "en")
            segmenter.find_clips.return_value = []
            with patch.object(main, "get_video_duration", return_value=10), patch.object(main, "extract_audio"):
                for folder, model in [("a", "small"), ("a", "small"), ("b", "small"), ("b", "tiny")]:
                    source = root/folder/"same.mp4"
                    source.parent.mkdir(exist_ok=True)
                    if not source.exists():
                        source.write_text(folder)
                    transcriber.provenance.return_value = dict(model=model)
                    main.analyze_video(str(source), {"paths": {"temp_dir": str(root/"cache")}}, transcriber, segmenter)
            self.assertEqual(transcriber.transcribe.call_count, 3)
