import unittest

import numpy as np

from pipeline.dub_acoustics import align, assess


class DubAcousticTests(unittest.TestCase):
    vocab = {"<pad>": 0, "а": 1, "б": 2, "в": 3, "г": 4, "д": 5, "|": 6}

    def emissions(self, path):
        result = np.full((len(path), len(self.vocab)), -9.0)
        result[np.arange(len(path)), path] = 0
        return result

    def test_verified_reference_uses_the_exact_glossary_pronunciation(self):
        from pipeline.dub_acoustics import reference_variants

        original = "В GTA 6 есть NPC."
        variants = list(reference_variants(original, original, "In GTA 6 there are NPCs."))
        self.assertIn("В ГТА шесть есть НПС.", variants)
        self.assertNotIn("В ГТА пять есть НПС.", variants)

    def test_complete_phrase_gets_measured_word_bounds(self):
        logits = self.emissions([0, 1, 1, 2, 0, 6, 0, 3, 4, 4, 0])
        proof = assess(logits, self.vocab, "аб вг", .22)
        self.assertTrue(proof["verified"])
        self.assertEqual([item["word"] for item in proof["words"]], ["аб", "вг"])
        self.assertLessEqual(proof["words"][0]["end"], proof["words"][1]["start"])

    def test_missing_assets_are_reported_without_downloading_or_loading(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        from pipeline import dub_acoustics

        with TemporaryDirectory() as empty, patch.dict("os.environ", {"TWITCH_DUB_CTC_DIR": empty}):
            status = dub_acoustics.installation_status()
            self.assertFalse(status["ready"])
            self.assertEqual(set(status["assets"].values()), {"missing"})
            self.assertIsNone(dub_acoustics.model_path())
            self.assertEqual(list(Path(empty).iterdir()), [])
        self.assertEqual(status["repair"], "bash tools/setup_studio_acoustics.sh")

    def test_other_fish_model_is_rejected_before_studio_network_dispatch(self):
        from unittest.mock import Mock
        from pipeline import twitch_editor as editor

        fish = editor.FishVoices()
        fish.model = "s2.1-pro"
        fish._client = Mock()
        token = editor.assemble_dub_verification.set(True)
        try:
            with self.assertRaisesRegex(editor.EditError, "s3-pro"):
                fish.synthesize("fixture", "Готовая реплика", "neutral")
            fish._client.tts.convert.assert_not_called()
        finally:
            editor.assemble_dub_verification.reset(token)

    def test_forced_fit_cannot_hide_substitution_omission_truncated_ending_or_silence(self):
        for actual in ([0, 1, 2, 6, 3, 5, 0], [0, 1, 2, 0, 0, 0, 0],
                       [0, 1, 2, 6, 3, 0, 0], [0] * 12):
            with self.subTest(actual=actual):
                logits = self.emissions(actual)
                self.assertIsNotNone(align(logits, self.vocab, "аб вг"))
                self.assertFalse(assess(logits, self.vocab, "аб вг", len(actual)*.02)["verified"])

    def test_word_breaks_and_hyphens_do_not_change_words_spoken(self):
        logits = self.emissions([0, 1, 2, 0, 3, 4, 0])
        self.assertTrue(assess(logits, self.vocab, "аб-вг", .14)["verified"])

    def test_scoped_exact_entity_links_independent_latin_spelling_to_ctc_reference(self):
        from pipeline.dub_acoustics import entity_readings

        expected = "Сверни на Брайтроуд"
        form = dict(canonical_name="Bright Road", spoken_form="Брайт-Роуд")
        readings = ["Сверни на Bright Road", "Сверни на Bright Row", "Сверни на Брайтроуд"]
        self.assertEqual(entity_readings(readings, form, expected), readings)
        self.assertEqual(entity_readings(readings, form, "Сверни на Брайт Роуд"),
                         ["Сверни на Брайт-Роуд", *readings[1:]])
        self.assertEqual(entity_readings(readings, form, "Сверни на Брайт Роу"),
                         readings)
        form = dict(canonical_name="Orvio Guild", spoken_form="Орвио Гильд")
        self.assertEqual(entity_readings(["RXGuild строит порт", "RX Guild строит порт",
                                         "Unrelated Gold строит порт"], form, "Орвио Гильд строит порт"),
                         ["RX Гильд строит порт", "RX Гильд строит порт", "Unrelated Gold строит порт"])

    def test_ctc_does_not_hide_additional_numbers_negations_and_wrong_units(self):
        from pipeline.dub_acoustics import reference

        expected = "он не взял 12 долларов"
        cases = [("он не взял двенадцать долларов", True), ("он взял двенадцать долларов", False),
                 ("он не взял тринадцать долларов", False), ("он не взял двенадцать рублей", False),
                 ("он не взял двенадцать долларов два", False)]
        self.assertEqual(reference(expected), "он не взял двенадцать долларов")
        vocab = {label: index for index, label in enumerate(["<pad>", "|", *"абвгдежзийклмнопрстуфхцчшщъыьэюя"])}
        for actual, verified in cases:
            labels = [vocab[char] for char in actual.replace(" ", "|")]
            frames = [point for label in labels for point in (0, label, label, 0)]
            logits = np.full((len(frames), len(vocab)), -10.)
            logits[np.arange(len(frames)), frames] = 0
            with self.subTest(actual=actual):
                self.assertEqual(assess(logits, vocab, expected, len(frames)*.02)["verified"], verified)

    def test_stretch_requires_complete_bound_turn_and_stays_inside_ad_boundary(self):
        from pipeline.dub_timing import plan_tail_stretch

        turn = dict(start=0., end=4., tts_seconds=4., coverage_status="equivalent",
                    heard_words=[dict(word="проверено", start=.1, end=4.)],
                    source_span=dict(first_token=0, start=10., end=15.85))
        spans = [[0., 5.85]]
        (index, speed, delay), = plan_tail_stretch(spans, [turn], 10., 7.)
        self.assertEqual(index, 0)
        self.assertGreaterEqual(speed, .85)
        self.assertEqual(delay, 0)
        self.assertEqual(list(plan_tail_stretch(spans, [turn], 10., 7., ad_at=4.25)), [])
        self.assertEqual(list(plan_tail_stretch(spans, [dict(turn, coverage_status="suspected")], 10., 7.)), [])

    def test_verified_shorter_dub_can_use_a_small_delay_before_a_later_source_tail(self):
        from pipeline.dub_timing import plan_tail_stretch

        turn = dict(start=39.48, end=44.635, tts_seconds=5.155, coverage_status="equivalent",
                    heard_words=[dict(word="проверено", start=.1, end=4.92)],
                    source_span=dict(first_token=150, start=605.2, end=612.62))
        spans = [[39.48, 42.72], [43.16, 44.28], [44.58, 46.9]]
        (_, speed, delay), = plan_tail_stretch(spans, [turn], 565.72, 121)
        self.assertGreaterEqual(speed, .85)
        self.assertGreater(delay, 0)
        self.assertLessEqual(delay, .28)
        self.assertEqual(list(plan_tail_stretch(spans, [turn], 565.72, 121, ad_at=45.4)), [])

    def test_visible_spelling_corrects_only_the_attested_source_name(self):
        from pipeline.dub_recovery import verified_entity_reading
        from pipeline.translation_coverage import source_label_pronunciation

        turn = dict(english="Don't touch the Alpine Carrier BGA.", russian="Не трогай Alpine Carrier BGA.")
        evidence = dict(observed="Alpine Carrier BGA", canonical="Alpine Carrier Baya",
                        spoken="Алпайн Кэрриер Бая", audible_forms=["Алпайн Кэрьер Бая"],
                        source_label="ALPINE CARRIER BAYA")
        result = source_label_pronunciation(turn, evidence)
        self.assertEqual(result["english"], turn["english"])
        self.assertEqual(result["russian"], "Не трогай Alpine Carrier Baya.")
        self.assertEqual(result["phonetic_repair"]["tts_text"], "Не трогай Алпайн Кэрриер Бая.")
        self.assertTrue(verified_entity_reading(result["russian"], result["phonetic_repair"]["tts_text"],
                                              "Не трогай Алпайн Кэрьер Бая.",
                                              audible_forms=result["phonetic_repair"]["audible_forms"]))
        self.assertFalse(verified_entity_reading(result["russian"], result["phonetic_repair"]["tts_text"],
                                               "Трогай Алпайн Кэрьер Бая.",
                                               audible_forms=result["phonetic_repair"]["audible_forms"]))
        self.assertIsNone(source_label_pronunciation(turn, dict(evidence, source_label="Other model")))
        self.assertIsNone(source_label_pronunciation(dict(turn, english="Don't touch the Prism."), evidence))

        extended = dict(english=turn["english"] + " Meet River Crown.",
                        russian=turn["russian"] + " Найди River Crown.")
        first = source_label_pronunciation(extended, evidence)
        second = source_label_pronunciation(first, dict(observed="River Crown", canonical="River Crown",
            spoken="Ривер Краун", source_label="RIVER CROWN", audible_forms=["Ривер Кроун"]))
        self.assertEqual(second["phonetic_repair"]["tts_text"],
                         "Не трогай Алпайн Кэрриер Бая. Найди Ривер Краун.")
        self.assertIn("Не трогай Алпайн Кэрьер Бая. Найди Ривер Кроун.",
                      second["phonetic_repair"]["audible_forms"])


class DubAcousticMediaTests(unittest.TestCase):
    def test_unfamiliar_entity_wrong_take_corrected_and_rendered(self):
        import shutil
        import subprocess
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import Mock

        from pipeline import dub_acoustics, source_ocr, twitch_editor as editor, twitch_media as media
        from pipeline.translation_coverage import evidence_grounded_repair

        if not dub_acoustics.model_path() or not editor.cached_dub_verifier() or not shutil.which("say"):
            self.skipTest("Local Russian acoustic models and macOS speech fixtures are unavailable")
        voices = subprocess.check_output(["say", "-v", "?"], text=True)
        if not any(line.startswith("Milena ") for line in voices.splitlines()):
            self.skipTest("Russian macOS fixture voice is unavailable")
        with TemporaryDirectory() as folder:
            work = Path(folder)
            full = "У ворот нас встретит Ratmir Zorin."
            source_text = "Ratmir Zorin will meet us at the gate."
            expected = dict(start=0., end=4., russian=full, english=source_text, emotion="neutral")
            source = work / "fixture.mp4"
            media.ffmpeg("-f", "lavfi", "-i", "color=black:s=640x360:r=30:d=4",
                         "-vf", "drawtext=text=RATMIR ZORIN:fontsize=55:fontcolor=white:x=(w-tw)/2:y=(h-th)/2",
                         "-c:v", "libx264", str(source))
            self.assertFalse((work / "source-frame-labels-v1.json").exists())

            def waveform(stem, text):
                audio = work / f"{stem}.aiff"
                subprocess.run(["say", "-v", "Milena", "-o", str(audio), text], check=True)
                return audio.read_bytes()

            def audited_repair(stage, rows, context, schema):
                self.assertTrue(any(label["canonical_name"] == "Ratmir Zorin"
                                    for label in context["source_frame_labels"]))
                if stage.startswith("audit-"):
                    return schema(lines=[dict(id=r["id"], status="equivalent", source_quote="", reason="")
                                         for r in rows])
                return schema(lines=[dict(id="line", text=full, repair_type="CORRECT_PRONUNCIATION",
                                          canonical_name="Ratmir Zorin", spoken_form="Ратмир Зорин",
                                          explanation="Use a grounded Russian pronunciation.")])

            fish = Mock(model="s3-pro")
            fish.synthesize.side_effect = [
                waveform("wrong", "У ворот нас встретит Виктор Зорин."),
                waveform("correct", "У ворот нас встретит Ратмир Зорин."),
            ]
            speech = editor.LocalSpeech()
            token = editor.assemble_dub_verification.set(True)
            try:
                with self.assertRaises(editor.DubVerificationError):
                    editor.dub_turn(expected, "fixture", work, fish, None, speech)
                labels = source_ocr.collect(work, source, editor.source_hash(source),
                                            block_id="line", transcript=source_text, start=0, end=4)
                self.assertGreaterEqual(len(labels), 2)
                proposal = evidence_grounded_repair(
                    dict(id="line", source_text=source_text, translated_text=full, adapted_text=full),
                    audited_repair, issue="ENTITY_MISMATCH", available_seconds=4., previous="", following="",
                    readings=["У ворот нас встретит Виктор Зорин."], strategy="pronunciation", source_labels=labels)
                revised = dict(expected, phonetic_repair=proposal)
                wav, turn, cues = editor.dub_turn(revised, "fixture", work, fish, None, speech,
                                                  pronunciation_text=proposal["tts_text"])
            finally:
                editor.assemble_dub_verification.reset(token)
            self.assertEqual(fish.synthesize.call_count, 2)
            self.assertIn("Ratmir Zorin", " ".join(row["text"] for row in cues))
            track = work / "voice.wav"
            media.voice_track([dict(start=0., end=turn["end"], path=wav)], 4., track)
            output = work / "export.mp4"
            media.render(source, dict(start=0., end=4., camera_mode="off", title="У ворот"), False,
                         work, output, voice=track, cues=cues, title="У ворот")
            self.assertTrue(media.probe(output).audio)
            media.ffmpeg("-xerror", "-i", str(output), "-map", "0:v:0", "-map", "0:a:0", "-f", "null", "-")


class EntitySoundTests(unittest.TestCase):
    def test_only_the_attested_occurrence_can_use_final_devoicing(self):
        from pipeline.dub_acoustics import localized_name_variants

        entity = dict(canonical_name="Bright Road", spoken_form="Брайт Роуд")
        self.assertEqual(
            list(localized_name_variants("Сверни на Брайт Роуд. Дальше есть пруд.", entity,
                                         "Turn onto Bright Road. There is a pond.")),
            [("сверни на брайт роут дальше есть пруд", (3,))])
        self.assertEqual(list(localized_name_variants("Сверни на Брайт Роуд.", entity,
                                                      "Turn onto Bright Row.")), [])

    def test_devoiced_name_still_needs_its_final_consonant_and_negation(self):
        from pipeline.dub_acoustics import localized_name_variants

        entity = dict(canonical_name="Bright Road", spoken_form="Брайт Роуд")
        (reference, changed), = localized_name_variants("Не сверни на Брайт Роуд", entity, "Avoid Bright Road")
        vocab = {ch: i for i, ch in enumerate(["<pad>", "|", *sorted(set(reference.replace(" ", "")))])}
        for actual, valid in [(reference, True), (reference.removeprefix("не "), False),
                              (reference.removesuffix("т"), False), (reference + " не", False)]:
            path = [frame for ch in actual.replace(" ", "|") for frame in (0, vocab[ch], vocab[ch], 0)]
            logits = np.full((len(path), len(vocab)), -10.)
            logits[np.arange(len(path)), path] = 0.
            with self.subTest(actual=actual):
                self.assertEqual(assess(logits, vocab, reference, len(path)*.02,
                                        independent_readings=(reference, reference),
                                        strong_words=changed)["verified"], valid)

    def test_reduction_needs_canonical_reading_and_measured_vowel_contrast(self):
        from unittest.mock import patch
        from pipeline.dub_acoustics import measured_vowel_reduction

        variant = "рошан"
        vocab = {ch: i for i, ch in enumerate(["<pad>", "|", *variant])}
        frames = [frame for ch in variant for frame in (0, vocab[ch], 0, 0, 0)]
        logits = np.full((len(frames), len(vocab)), -10.)
        logits[np.arange(len(frames)), frames] = 0.
        with patch("faster_whisper.audio.decode_audio") as decode:
            samples = np.full(len(frames)*320, .03, dtype=np.float32)
            samples[1400:2400] = .3
            decode.return_value = samples
            self.assertTrue(measured_vowel_reduction("fixture.wav", logits, vocab, "рошон",
                                                    variant, ["Рошон"], variant))
            self.assertIsNone(measured_vowel_reduction("fixture.wav", logits, vocab, "рошон",
                                                       variant, ["Рошар"], variant))
            samples[1400:2400] = .03
            self.assertIsNone(measured_vowel_reduction("fixture.wav", logits, vocab, "рошон",
                                                       variant, ["Рошон"], variant))
