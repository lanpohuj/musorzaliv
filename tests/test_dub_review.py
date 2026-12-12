from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock

from pipeline import dub_recovery, dub_timing, twitch_editor as editor


class DubReviewTests(TestCase):
    def test_ctc_references_can_verify_an_initial_double_consonant_as_a_single_sound(self):
        from pipeline.dub_acoustics import reference_variants

        text = "Зайдём в «Аннелор» за покупками."
        self.assertIn("Зайдём в «Анелор» за покупками.",
                      list(reference_variants(text, text, "We will stop at Annelor.")))
        self.assertNotIn("Зайдём в «Анелор» за покупками.",
                         list(reference_variants(text, text, "We will stop at Anelor.")))
    def test_final_mix_corroborates_verified_waveform_without_waiving_conflicting_facts(self):
        measured = dict(correlations=[.998], word_errors_s=[.001], gain_db=[-.5],
                        ending=dict(correlation=.99, error_s=0., gain_db=-.8))
        expected = "Нельзя оставить два ящика."
        self.assertEqual(dub_timing.final_mix_verdict(
            expected, "Нельзя бросить два ящика.", "Нельзя оставить два ящика.", measured),
            "waveform_corroborated")
        for wrong in ("Можно оставить два ящика.", "Нельзя оставить три ящика."):
            self.assertEqual(dub_timing.final_mix_verdict(expected, wrong, wrong, measured), "critical_conflict")
        self.assertEqual(dub_timing.final_mix_verdict(
            expected, "Нельзя бросить два ящика.", "", None), "inconclusive")
    def test_tail_needs_exact_verified_translation_and_complete_audio(self):
        turn = dict(start=1., end=3.4, tts_seconds=2.4, english="Take it, then close the door.",
                    russian="Возьми это.", translation_id="line",
                    heard_words=[dict(word="Возьми это.", start=0., end=2.4)],
                    source_span=dict(start=11., end=15., rows=[0], first_token=0, token_count=6))
        self.assertEqual(dub_timing.verified_source_tails([[3.4, 5.0]], [turn], 10.), [])
        blocks = [dict(id="line", coverage_status="human_verified", verified_text=turn["russian"],
                       source_text=turn["english"], source_rows=[0])]
        turn["russian"] = blocks[0]["verified_text"] = "Возьми это, затем закрой дверь."
        self.assertEqual(dub_timing.verified_source_tails([[3.4, 5.0]], [turn], 10., blocks), [])
        turn["heard_words"] = [dict(word=turn["russian"], start=0., end=2.4)]
        self.assertEqual(len(dub_timing.verified_source_tails([[3.4, 5.0]], [turn], 10., blocks)), 1)
        blocks[0]["verified_text"] = "Другая версия."
        self.assertEqual(dub_timing.verified_source_tails([[3.4, 5.0]], [turn], 10., blocks), [])

    def test_caption_uses_local_anchors_when_whisper_inserts_a_token(self):
        text = ("Я не могу передать. Я зашёл в гараж и оставил ключи под сиденьем. "
                "На выходе я выключил свет и закрыл дверь.")
        observed = ("И Я не могу передать. Я зашёл в гараж и оставил ключи под сиденьем. "
                    "На выходе я выключил свет и закрыл дверь.").split()
        anchors = dub_recovery.caption_anchors(text, [dict(word=w,start=i*.2,end=(i+1)*.2)
            for i,w in enumerate(observed)], len(observed)*.2)
        self.assertGreater(len(anchors), 12)
        self.assertEqual(" ".join(a["text"] for a in anchors), text)
        self.assertEqual(anchors[-1]["text"], "дверь.")
        self.assertEqual(anchors[-1]["end"], len(observed)*.2)
        self.assertTrue(all(a["end"] <= b["start"] for a,b in zip(anchors, anchors[1:])))

    def test_one_pronunciation_retry_follows_failed_cache_lookup(self):
        turn = dict(russian="Возьми Fister Growler у гаража.", english="Take the Fister Growler by the garage.")
        error = editor.DubVerificationError("mismatch")
        error.readings = ["Возьми Фистер Гролер у гаража.", "Возьми Фистер Гролер у гаража."]
        error.pronunciation_readings = error.readings
        synthesize = Mock(side_effect=[error, dub_recovery.CachedTakeUnavailable(), ("wav", turn, [])])
        checkpoint = {}
        with TemporaryDirectory() as folder:
            log = Path(folder)/"checkpoint.json"
            def persist(**record):
                editor.write_json(log, checkpoint)
            result = dub_recovery.recover_take(turn, turn["english"], synthesize, checkpoint, persist)
            self.assertEqual(result[0], "wav")
            self.assertEqual(synthesize.call_args_list[2].kwargs["pronunciation_text"], "Возьми Фистер Граулер у гаража.")
            self.assertTrue(log.exists())
            self.assertEqual(synthesize.call_count, 3)

    def test_final_sample_keeps_whole_turn_and_uses_approved_text(self):
        timeline = [dict(output_slot_start=8., output_audio_end=14., russian="Утверждённый текст.",
                         heard_words=[dict(word="Отброшенный",start=0.,end=.5),
                                      dict(word="текст",start=5.,end=5.5)])]
        self.assertEqual([(r["start"],r["end"],r["expected"]) for r in dub_timing.final_speech_windows(timeline)],
                         [(8.,14.,"Утверждённый текст.")])

    def test_recovery_uses_one_new_input_and_resumes_with_real_wave_files(self):
        import wave
        from unittest.mock import patch
        from pipeline import twitch_media as media

        class Speech:
            def provenance(self, language, vad):
                return {"model": "primary", "vad": vad}

            def read(self, path, *args, **kwargs):
                with wave.open(str(path)) as stream:
                    seconds = stream.getnframes()/stream.getframerate()
                text = ("Возьми Фистер Граулер у гаража." if seconds > .95
                        else "Возьми Фистер Гролер у гаража.")
                words = [dict(word=w, start=i*.11, end=(i+1)*.11, probability=.95)
                         for i,w in enumerate(text.split())]
                return [dict(words=words)]

        speech = Speech()
        verifier = Mock()
        verifier.provenance.return_value = {"model": "second", "vad": False}
        verifier.transcribe.side_effect = lambda path, vad_filter: (speech.read(path), None, "ru")

        with TemporaryDirectory() as folder:
            root = Path(folder)
            good, bad = root/"good.wav", root/"bad.wav"
            for path, seconds in [(good, 1.2), (bad, .8)]:
                media.ffmpeg("-f", "lavfi", "-i", f"sine=frequency=380:duration={seconds}",
                             "-c:a", "pcm_s16le", str(path))
            fish = Mock(model="fish-test")
            fish.synthesize.side_effect = lambda voice,text,tone: (
                good.read_bytes() if "Граулер" in text else bad.read_bytes())
            turn = dict(start=0., end=2., russian="Возьми Fister Growler у гаража.",
                        english="Take the Fister Growler by the garage.", emotion="neutral")
            log = root/"checkpoint.json"
            def synthesize(line, **kwargs):
                return editor.dub_turn(line, "saved-voice", root, fish, None, speech,
                                       verified_english=turn["english"], **kwargs)
            token = editor.assemble_dub_verification.set(True)
            try:
                with patch.object(editor, "cached_dub_verifier", return_value="model-path"), patch.object(
                        editor, "_dub_verifier", return_value=verifier):
                    for _ in range(2):
                        checkpoint = editor.read_json(log) or {}
                        path, spoken, cues = dub_recovery.recover_take(
                            turn, turn["english"], synthesize, checkpoint,
                            lambda **_: editor.write_json(log, checkpoint))
                        self.assertTrue(path.is_file())
                        self.assertEqual(spoken["russian"], turn["russian"])
                        self.assertEqual(spoken["synthesis_text"], "Возьми Фистер Граулер у гаража.")
                        self.assertEqual(" ".join(c["text"] for c in cues), turn["russian"])
                self.assertEqual(fish.synthesize.call_count, 2)
                self.assertEqual(len(list((root/"fish-raw").glob("*.wav"))), 2)
            finally:
                editor.assemble_dub_verification.reset(token)

    def test_uncertain_and_already_attempted_readings_never_request_another_take(self):
        turn = dict(russian="Возьми Fister Growler у гаража.", english="Take the Fister Growler by the garage.")
        for readings, prior in [
            (["Возьми Фистер Гролер у гаража."], {}),
            (["Возьми Фистер Гролер у гаража."] * 2,
             {"pronunciation_attempt": "Возьми Фистер Граулер у гаража."}),
        ]:
            error = editor.DubVerificationError("mismatch")
            error.pronunciation_readings = readings
            synthesize = Mock(side_effect=[error, dub_recovery.CachedTakeUnavailable(), dub_recovery.CachedTakeUnavailable()])
            with self.assertRaises(editor.DubVerificationError):
                dub_recovery.recover_take(turn, turn["english"], synthesize, prior, lambda **_: None)
            self.assertTrue(all(call.kwargs.get("cache_only") for call in synthesize.call_args_list[1:]))

    def test_adjacent_orthographic_substitutions_keep_the_percentage_anchor(self):
        approved = ("На поездки Райд Ми скидка двадцать процентов. "
                    "На гаражи тоже двадцать. На раскраски — десять процентов.")
        reading = "На поездке Райт мискидка 20%, на гаражи тоже 20%, на раскраске 10%.".split()
        source = "20% off all RydeMe journeys, 20% off garage purchases and 10% off liveries."
        anchors = dub_recovery.caption_anchors(approved, [
            dict(word=w, start=i*.18, end=(i+1)*.18) for i,w in enumerate(reading)], 3., source)
        self.assertEqual(next(a["start"] for a in anchors if a["text"] == "двадцать процентов."), .72)
        self.assertEqual([a["text"] for a in anchors[-2:]], ["раскраски", "десять процентов."])
        self.assertTrue(all(a["end"] <= b["start"] for a,b in zip(anchors,anchors[1:])))

    def test_last_part_of_word_cannot_disappear_after_its_loudest_peak(self):
        from pipeline import twitch_media as media

        with TemporaryDirectory() as folder:
            root = Path(folder)
            reference, truncated = root/"voice.wav", root/"truncated.wav"
            # The start dominates the existing whole-word peak metric.
            # A quieter second component represents the word's ending.
            signal = r"aevalsrc=if(lt(t\,0.25)\,0.8*sin(2*PI*241*t)\,0.4*sin(2*PI*907*t)):d=0.5:s=48000"
            media.ffmpeg("-f","lavfi","-i",signal,"-c:a","pcm_s16le",str(reference))
            media.ffmpeg("-i",str(reference),"-af","volume=0:enable='gte(t,0.26)'",str(truncated))
            timeline = [dict(start=0.,output_slot_start=0.,english="Closing",russian="Закрываю",
                             heard_words=[dict(start=.01,end=.49,word="Закрываю")])]
            self.assertTrue(media.measure_dub_sync(truncated,reference,timeline))
            with self.assertRaises(media.EditError):
                media.measure_dub_sync(truncated,reference,timeline,verify_endings=True)
            self.assertGreater(media.measure_dub_sync(
                reference,reference,timeline,verify_endings=True)[0]["ending"]["correlation"], .99)


class RepairedMixTests(TestCase):
    def test_final_mix_checks_repaired_name_outside_normal_sample_windows(self):
        timeline = [dict(output_slot_start=float(i), output_audio_end=i+.8, russian=str(i),
                         heard_words=[dict(word=str(i), start=.1, end=.7)]) for i in range(7)]
        timeline[1]["tts_recovery_evidence"] = dict(
            acoustics=dict(verified=True, entity_sound_variant="измеренная форма"))
        samples = dub_timing.final_speech_windows(timeline)
        self.assertEqual([row["start"] for row in samples], [0., 1., 3., 6.])

    def test_short_black_lead_is_repairable_only_before_speech(self):
        self.assertTrue(dub_timing.can_hold_black_lead([dict(start=2.34, end=5.)], 2.235567))
        self.assertFalse(dub_timing.can_hold_black_lead([dict(start=1.2, end=5.)], 2.235567))
        self.assertFalse(dub_timing.can_hold_black_lead([dict(start=3.5, end=5.)], 3.2))
        self.assertFalse(dub_timing.can_hold_black_lead([], 2.235567))
