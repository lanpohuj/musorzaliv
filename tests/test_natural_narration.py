from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import wave

from pipeline import narration
from pipeline.speech_integrity import russian_fish_text
from pipeline.editorial_preferences import Preferences
from pipeline import twitch_editor, twitch_media
from tools.studio_dub_candidate import replace_pcm


class NaturalNarrationTests(unittest.TestCase):
    def test_tone_is_contextual_and_legacy_models_keep_their_label(self):
        turn = {"english": "And it's not just a car.", "russian": "Это не просто тачка.", "emotion": "neutral"}
        self.assertEqual(narration.delivery(turn, narration.Style(), "s2.1-pro"),
                         "conversational, emphasizing the contrast")
        self.assertEqual(narration.delivery(turn, narration.Style(), "s2-pro"), "neutral")
        self.assertEqual(narration.delivery(dict(turn,start=4,end=5),narration.Style(),"s2.1-pro"),"neutral")
        protected = dict(turn, english="This video is sponsored by a store!", emotion="excited")
        self.assertEqual(narration.delivery(protected, narration.Style(), "s2.1-pro"), "neutral")

    def test_unmotivated_gross_language_falls_back_to_precise_translation(self):
        style = narration.Style()
        self.assertFalse(narration.accept_register("The gate is open.", "Ворота открыты.",
                                                   "Блядь, ворота открыты.", "neutral", style))
        self.assertTrue(narration.accept_register("Check the wheels.", "Проверьте колёса.",
                                                  "Глянь на колёса.", "neutral", style))
        self.assertTrue(narration.accept_register("The engine needs a repair.", "Мотор надо починить.",
                                                  "Двигатель требует ремонта.", "neutral", style))

    def test_contextual_glossary_preserves_unrelated_name_and_digits(self):
        self.assertEqual(russian_fish_text("Fister Growler, 12 000", contextual=True), "Фистер Граулер, 12 000")
        self.assertEqual(russian_fish_text("Fister Industries", contextual=True), "Fister Industries")
        self.assertEqual(russian_fish_text("Fister Growler"), "Fister Граулер")

    def test_timing_flags_are_measured(self):
        report = narration.quality(1.38, 1.17, 1.2, True)
        self.assertEqual(report["timing"], "accelerated")
        self.assertEqual(report["completeness"], "verified_words")
        self.assertEqual(report["delivery"], "listening_required")

    def test_profile_survives_other_preference_changes(self):
        with TemporaryDirectory() as directory:
            profile = Preferences(Path(directory)/"profile.db")
            style = narration.Style(delivery="calm",slang="off")
            profile.configure_narration(style)
            profile.configure(profile.settings().model_copy(update={"enabled":False}))
            self.assertEqual(profile.narration_style(),style)

    def test_replacement_leaves_pcm_before_and_after_the_slot_identical(self):
        with TemporaryDirectory() as directory:
            old,new,result = (Path(directory)/name for name in ("old.wav","new.wav","result.wav"))
            for path,frames in ((old,b"\x01\x00"*480),(new,b"\x02\x00"*95)):
                with wave.open(str(path),"wb") as file:
                    file.setparams((1,2,48000,0,"NONE","not compressed"))
                    file.writeframes(frames)
            replace_pcm(old,new,result,.002,.006)
            with wave.open(str(result),"rb") as audio:
                self.assertEqual(audio.readframes(480),b"\x01\x00"*96+b"\x02\x00"*95+
                                 bytes(2*97)+b"\x01\x00"*192)
            replace_pcm(old,new,result,.002,.006,lead_seconds=.001)
            with wave.open(str(result),"rb") as audio:
                self.assertEqual(audio.readframes(480),b"\x01\x00"*96+bytes(2*48)+b"\x02\x00"*95+
                                 bytes(2*49)+b"\x01\x00"*192)

    def test_changed_direction_misses_raw_cache_and_unchanged_requests_reuse_it(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            raw = root/"provided.wav"
            twitch_media.ffmpeg("-f","lavfi","-i","sine=frequency=150:duration=0.5",str(raw))

            class Fish:
                model = "s2.1-pro"
                calls = []

                def synthesize(self, voice, text, tone):
                    self.calls.append((voice,text,tone))
                    return raw.read_bytes()

            class Speech:
                def provenance(self, *_):
                    return {"fixture":True}

                def read(self, *_, **kwargs):
                    return [{"words":[dict(word="Машина",start=.03,end=.48)]}]

            fish = Fish()
            line = dict(english="It's a car.",russian="Машина.",emotion="neutral",start=0,end=2)
            for style in (None,narration.Style(),narration.Style(delivery="calm"),narration.Style(delivery="calm")):
                _, spoken, cues = twitch_editor.dub_turn(line,"same-voice",root,fish,None,Speech(),narration_style=style)
                self.assertEqual(spoken["tempo"],1.)
                self.assertEqual(cues[0]["text"],"Машина.")
            self.assertEqual(fish.calls,[("same-voice","Машина.","neutral"),
                                         ("same-voice","Машина.","calm, conversational")])
