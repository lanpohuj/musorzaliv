import unittest
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess

from pipeline import twitch_editor as editor
from pipeline import twitch_media as media


class DubSyncTests(unittest.TestCase):
    def test_cached_voice_retime_preserves_pcm_and_original(self):
        import wave
        from pipeline import dub_timing
        with TemporaryDirectory() as directory:
            path = Path(directory)/"voice.wav"
            target = Path(directory)/"voice-repaired.wav"
            pattern = b"\x42\x01"*200
            original = bytes(1200)+pattern+bytes(400)
            with wave.open(str(path),"wb") as out:
                out.setparams((1,2,1000,1000,"NONE",""))
                out.writeframes(original)
            dub_timing.retime_voice(path,target,[dict(start=.6,end=.8)],[dict(start=.5,end=.7)])
            with wave.open(str(target),"rb") as repaired:
                self.assertEqual(repaired.readframes(1000), bytes(1000)+pattern+bytes(600))
            with wave.open(str(path),"rb") as unchanged:
                self.assertEqual(unchanged.readframes(1000), original)

    def test_repair_advances_verified_same_voice_across_a_compression_gap(self):
        from pipeline import dub_timing
        left = {"start":18.46,"end":26.401,"role":"streamer","source_span":{"end":127.74},
                "heard_words":[{"start":7.24,"end":7.74}]}
        right = {"start":28.44,"end":29.50,"role":"streamer","source_span":{"start":127.82},
                 "heard_words":[{"start":0.,"end":.84}]}
        spans = [[15.18,45.62]]
        shift = dub_timing.repair_advance(left,right,spans)
        self.assertGreater(shift,.65)
        self.assertLessEqual(shift,.85)
        self.assertEqual(dub_timing.uncovered_speech(spans,[left,{**right,"start":right["start"]-shift}])[0],
                         [15.18,25.7])
        self.assertEqual(dub_timing.repair_advance(left,{**right,"role":"guest"},spans),.25)

    def test_align_turns_to_speech_snaps_to_word_timestamps(self):
        script = editor.Script(
            turns=[
                editor.Turn(
                    start=1.0,
                    end=3.5,
                    role="streamer",
                    english="What an incredible shot",
                    russian="Какой невероятный выстрел!",
                    emotion="excited",
                ),
                editor.Turn(
                    start=6.0,
                    end=8.0,
                    role="guest",
                    english="No way",
                    russian="Да ладно!",
                    emotion="surprised",
                ),
            ],
            cameras=[],
        )

        transcript = [
            {
                "start": 1.2,
                "end": 3.1,
                "text": "What an incredible shot",
                "words": [
                    {"word": "What", "start": 1.22, "end": 1.45},
                    {"word": "an", "start": 1.48, "end": 1.60},
                    {"word": "incredible", "start": 1.62, "end": 2.40},
                    {"word": "shot", "start": 2.45, "end": 3.05},
                ],
            },
            {
                "start": 6.3,
                "end": 7.5,
                "text": "No way",
                "words": [
                    {"word": "No", "start": 6.35, "end": 6.65},
                    {"word": "way", "start": 6.70, "end": 7.42},
                ],
            },
        ]

        aligned = editor.align_turns_to_speech(script, transcript, duration=10.0)
        self.assertEqual(len(aligned.turns), 2)

        t1 = aligned.turns[0]
        # Exact word boundaries are 1.22 and 3.05, with 0.05s speech padding: ~1.17 to 3.10
        self.assertAlmostEqual(t1.start, 1.17, places=2)
        self.assertAlmostEqual(t1.end, 3.10, places=2)

        t2 = aligned.turns[1]
        # Exact word boundaries are 6.35 and 7.42, with 0.05s speech padding: ~6.30 to 7.47
        self.assertAlmostEqual(t2.start, 6.30, places=2)
        self.assertAlmostEqual(t2.end, 7.47, places=2)

    def test_checked_turns_eliminates_cascading_forward_drift(self):
        # Turn 1 and Turn 2 slightly overlap, while Turn 3 starts much later at 8.0s
        script = editor.Script(
            turns=[
                editor.Turn(
                    start=1.0,
                    end=3.2,
                    role="streamer",
                    english="First sentence here",
                    russian="Первая фраза тут",
                    emotion="neutral",
                ),
                editor.Turn(
                    start=3.1,
                    end=4.5,
                    role="streamer",
                    english="Second sentence follows",
                    russian="Вторая фраза следует",
                    emotion="neutral",
                ),
                editor.Turn(
                    start=8.0,
                    end=10.0,
                    role="guest",
                    english="Third sentence way later",
                    russian="Третья фраза намного позже",
                    emotion="neutral",
                ),
            ],
            cameras=[],
        )

        turns = editor.checked_turns(script, duration=12.0)
        self.assertEqual(len(turns), 3)

        # Turn 1 tail trimmed slightly, Turn 2 slightly shifted to avoid collision
        self.assertLessEqual(turns[0]["end"], 3.2)
        self.assertGreaterEqual(turns[1]["start"], turns[0]["end"] + 0.04)

        # Crucially: Turn 3 MUST NOT be shifted forward by a cascading cursor!
        self.assertEqual(turns[2]["start"], 8.0)
        self.assertEqual(turns[2]["end"], 10.0)

    def test_empty_russian_asr_requires_review(self):
        turn = {
            "start": 2.0,
            "end": 6.5,
            "russian": "Посмотри как круто он только что запушил эту точку на карте",
            "emotion": "excited",
        }
        # heard is empty (ASR match 0% < 50%)
        heard = []
        speech_length = 4.0

        with self.assertRaises(media.EditError):
            editor.captions_for_turn(turn, [], 4.0)

    def test_ducking_volume_expression_syntax_and_ffmpeg_eval(self):
        intervals = [(1.5, 4.0), (4.15, 6.0), (8.5, 11.0)]
        expr = media.build_ducking_volume_expr(intervals, base_vol=0.78, duck_vol=0.16, fade=0.10)

        # Contains ducking levels
        self.assertIn("0.78", expr)
        self.assertIn("0.16", expr)
        self.assertIn("between(t,", expr)

        # Validate with FFmpeg evaluation
        cmd = [
            "ffmpeg", "-f", "lavfi", "-i", "sine=frequency=1000:duration=12",
            "-af", f"volume=eval=frame:volume='{expr}'",
            "-f", "null", "-",
        ]
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        self.assertEqual(res.returncode, 0, f"FFmpeg failed with: {res.stderr}")

    def test_ducking_many_intervals_preserves_gain_at_both_ends(self):
        import wave
        from array import array

        intervals = [(i + .25, i + .65) for i in range(80)]
        expr = media.build_ducking_volume_expr(intervals)
        with TemporaryDirectory() as tmp:
            target = Path(tmp) / "ducked.wav"
            media.ffmpeg("-f", "lavfi", "-i", "sine=frequency=1000:sample_rate=48000:duration=80",
                         "-af", f"volume=eval=frame:volume='{expr}'", "-c:a", "pcm_s16le", str(target))
            with wave.open(str(target)) as audio:
                def peak(at):
                    audio.setpos(round(at * 48000))
                    return max(array("h", audio.readframes(480)))

                for second in (0, 40, 79):
                    normal = peak(second + .88)
                    self.assertAlmostEqual(peak(second + .52) / normal, .16/.78, delta=.01)
                    ramp = peak(second + .21)
                    self.assertGreater(ramp, peak(second + .52))
                    self.assertLess(ramp, normal)

    def test_voice_bed_never_truncates_even_one_sample_of_speech(self):
        import wave
        with TemporaryDirectory() as tmp:
            work = Path(tmp)
            src = work / "turn.wav"
            with wave.open(str(src), "wb") as stream:
                stream.setparams((1, 2, media.RATE, 0, "NONE", "not compressed"))
                stream.writeframes(b"\x01\x00" * (media.RATE + 1))
            with self.assertRaises(media.EditError):
                media.voice_track([dict(start=0, end=1, path=src)], 1, work / "voice.wav")

    def test_final_mix_preserves_the_last_word_with_or_without_an_ad(self):
        with TemporaryDirectory() as tmp:
            work = Path(tmp)
            src, voice, out = (work / name for name in ("source.mp4", "voice.wav", "out.mp4"))
            chapters = work / "chapters.txt"
            chapters.write_text(";FFMETADATA1\n[CHAPTER]\nTIMEBASE=1/1000\nSTART=0\nEND=6000\ntitle=Source chapter\n")
            media.ffmpeg("-f", "lavfi", "-i", "testsrc2=s=160x90:r=30:d=6",
                         "-f", "lavfi", "-i", "anullsrc=r=48000", "-i", str(chapters),
                         "-map_chapters", "2", "-t", "6", str(src))
            media.ffmpeg("-f", "lavfi", "-i", "sine=580:r=48000:d=0.2",
                         "-af", "adelay=5700,apad=whole_dur=6", str(voice))
            for ad in (None, src):
                with self.subTest(ad=bool(ad)):
                    media.render(src, dict(start=0, end=6, camera_mode="off", ad_at=3), True, work, out,
                                 voice=voice, ad=ad, ad_info=media.probe(src) if ad else None)
                    self.assertEqual(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries",
                        "chapter=start_time", "-of", "csv=p=0", str(out)], text=True).strip(), "")
                    timeline = [dict(start=0, output_slot_start=6 if ad else 0, english="last",
                                     russian="Конец", heard_words=[dict(start=5.72, end=5.89)])]
                    measured = media.measure_dub_sync(out, voice, timeline)
                    self.assertGreater(measured[0]["correlations"][0], .9)

    def test_dubbed_export_cannot_accept_a_prepared_original_audio_track(self):
        from pipeline.twitch_workflow import Job
        from pipeline.speech_integrity import source_hash
        clip = {"id": "test", "selected": True, "preview_key": "current", "turns": []}
        with TemporaryDirectory() as tmp:
            job = Job(Path(tmp), Path(tmp))
            media_source = Path(tmp) / "source.mp4"
            media_source.touch()
            editor.write_json(job.record, {"source": media_source.name})
            (Path(tmp) / "test").mkdir()
            editor.write_json(Path(tmp) / "test" / "prepared.json", {
                "voice": False, "key": "current", "media_key": "current", "source_sha256": source_hash(media_source),
            })
            with (patch.object(job, "preview_identity", return_value="current"),
                  patch.object(job, "media_identity", return_value="current")):
                self.assertTrue(job.ready_to_export({"dubbing": False, "clips": [clip]}))
                self.assertFalse(job.ready_to_export({"dubbing": True, "clips": [clip]}))
                clip["turns"] = [{"russian": "Проверено"}]
                self.assertFalse(job.ready_to_export({"dubbing": True, "clips": [clip]}))

    def test_digital_trim_preserves_quiet_phonemes_and_pauses(self):
        import wave
        from pipeline import dub_timing

        with TemporaryDirectory() as tmp:
            audio = Path(tmp) / "take.wav"
            margin = round(.035 * media.RATE)
            silence = b"\0\0" * (media.RATE // 5)
            phoneme = b"\x02\x00" * (media.RATE // 20)
            with wave.open(str(audio), "wb") as stream:
                stream.setparams((1, 2, media.RATE, 0, "NONE", "not compressed"))
                stream.writeframes(silence + phoneme + silence + phoneme + silence)
            dub_timing.trim_digital_silence(audio)
            with wave.open(str(audio)) as stream:
                pcm = stream.readframes(stream.getnframes())
            self.assertEqual(pcm, b"\0\0" * margin + phoneme + silence + phoneme + b"\0\0" * margin)

    def test_missing_speech_is_reported_but_a_source_pause_is_not(self):
        from pipeline.dub_timing import speech_intervals, uncovered_speech
        source = [{"words": [{"start": 0, "end": 3}, {"start": 5, "end": 8}]}]
        spans = speech_intervals(source, 8)
        self.assertEqual(spans, [[0, 3], [5, 8]])
        rendered = [{"start": 0, "heard_words": [{"start": 0, "end": 3}, {"start": 7, "end": 8}]}]
        self.assertEqual(uncovered_speech(spans, rendered), [[5, 7]])

    def test_missing_voice_in_one_clip_does_not_discard_ready_exports(self):
        from pipeline.twitch_workflow import Job
        from pipeline.speech_integrity import source_hash

        with TemporaryDirectory() as tmp:
            work = Path(tmp)
            job = Job(work, work / "out")
            source = work / "source.mp4"
            source.touch()
            clips = [dict(id=f"{i:020x}", title=f"Episode {i}", start=0, end=1, selected=True,
                          turns=[dict(russian="Целая реплика")]) for i in range(8)]
            editor.write_json(job.record, dict(source=source.name, dubbing=True, clips=clips,
                                                source_info=dict(audio=True)))
            for i, clip in enumerate(clips):
                folder = work / clip["id"]
                folder.mkdir()
                voice = folder / "voice.wav"
                if i != 4:
                    voice.write_bytes(b"checked voice")
                editor.write_json(folder / "prepared.json", dict(
                    key="current", source_sha256=source_hash(source), duration=1, voice=i != 4, cues=[], asr={},
                    voice_sha256=source_hash(voice) if voice.exists() else None, timeline=[{}], dialogue={"source_speech": [[0, 1]]},
                ))

            def render(_source, _clip, _audio, _work, target, **kwargs):
                self.assertTrue(kwargs["voice"].is_file())
                target.write_bytes(b"decoded MP4 fixture")

            with (patch.object(job, "preview_identity", return_value="current"),
                  patch.object(media, "render", side_effect=render), patch.object(media, "measure_dub_sync", return_value=[])):
                job.export()
            result = job.read()
            self.assertEqual(result["status"], "review")
            self.assertEqual(len(result["files"]), 7)
            self.assertIn("дорожка отсутствует", result["clips"][4]["manual_error"])

    def test_one_clip_preview_can_start_with_other_selected_clips_untranslated(self):
        from pipeline.twitch_web import ClipEdit, edited_clips

        clips = [dict(id=f"{i:020x}", title=f"Episode {i}", start=0., end=2., selected=True, scripted=i == 0)
                 for i in range(8)]
        state = dict(clips=clips, source_info=dict(duration=3.), dubbing=True)
        edits = [ClipEdit(id=c["id"], start=0., end=2, selected=True) for c in clips]
        result = edited_clips(state, edits, "preview", preview_clip=clips[0]["id"])
        self.assertEqual([c["selected"] for c in result], [True] * 8)
        with self.assertRaisesRegex(media.EditError, "подготовьте перевод"):
            edited_clips(state, edits, "preview", preview_clip=clips[1]["id"])

    def test_dub_turn_fits_longer_audio_without_clipping(self):
        self._check_dub_turn_fit(440, 2.5)

    def test_dub_turn_corrects_rendered_audio_overrun(self):
        # FFmpeg's padded atempo output is longer than the calculated duration.
        self._check_dub_turn_fit(55, 2.04)

    def test_natural_delivery_keeps_short_take_and_reuses_the_same_fish_audio(self):
        self._check_dub_turn_fit(440, 1.55, natural=True)

    def _check_dub_turn_fit(self, frequency, seconds, *, natural=False):
        with TemporaryDirectory() as tmp:
            work = Path(tmp)
            raw_audio = work / "synth.wav"
            media.ffmpeg("-f", "lavfi", "-i", f"sine=frequency={frequency}:sample_rate=48000",
                         "-t", str(seconds), "-c:a", "pcm_s16le", str(raw_audio))

            class MockFish:
                model = "mock-fish"
                requests = 0
                def synthesize(self, voice_id, text, emotion):
                    self.requests += 1
                    return raw_audio.read_bytes()

            class MockModel:
                model = "mock-gemini"
                def shorten(self, turn, factor):
                    return "Короче"

            class MockSpeech:
                def provenance(self, language, vad_filter):
                    return {"model": "fixture"}

                def read(self, path, language, vad_filter=True):
                    return [{"words": [{"word": w, "start": i*.2, "end": (i+1)*.2}
                                       for i,w in enumerate("Это довольно длинное предложение для озвучки".split())]}]

            turn = {
                "start": 1.0,
                "end": 3.0,
                "russian": "Это довольно длинное предложение для озвучки",
                "english": "This is quite a long sentence for dubbing",
                "emotion": "neutral",
            }

            fish = MockFish()
            settings = dict(
                voice_id="0123456789abcdef0123456789abcdef",
                work=work,
                fish=fish,
                model=MockModel(),
                speech=MockSpeech(),
            )
            target, res_turn, cues = editor.dub_turn(turn, **settings)

            self.assertTrue(target.is_file())
            dur = media.probe(target, require_video=False).duration
            self.assertLessEqual(dur, 2.0)
            self.assertEqual(res_turn["russian"], turn["russian"])
            self.assertGreater(len(cues), 0)
            if natural:
                self.assertEqual(res_turn["tempo"], 1.)
                self.assertAlmostEqual(res_turn["raw_tts_seconds"], dur, delta=.03)
                self.assertEqual(res_turn["redistributed_pauses"], [])
                self.assertEqual(editor.dub_turn(turn, **settings)[0], target)
                self.assertNotEqual(editor.dub_turn(dict(turn, end=3.5), **settings)[0], target)
                self.assertNotEqual(editor.dub_turn(turn, **settings, build_captions=False)[0], target)
                self.assertEqual(fish.requests, 1)


if __name__ == "__main__":
    unittest.main()
