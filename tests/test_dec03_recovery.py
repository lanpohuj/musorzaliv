import unittest
from pipeline.overlay import title_result


class BatchRecoveryTests(unittest.TestCase):
    def test_public_title_requires_three_usable_russian_variants(self):
        self.assertEqual(title_result({"variants":["Аргумент 1","Sovet nomer tri",
                                                  "Хватит ли денег на адвоката?"]},
                                      "Аргумент 3", editorial=True)["origin"],"missing")

    def test_editorial_title_rejects_risk_template_and_near_duplicate(self):
        result = title_result({"variants": [
            "Он пошёл на риск — и вот что случилось",
            "Быстрый ремонт машины увеличивает бонус",
            "За исправный автомобиль дадут больше денег",
            "Где починить автомобиль по пути к заказчику",
            "Как сохранить награду за доставку",
        ]}, "", used={"Быстрый ремонт машины увеличивает бонусы"}, editorial=True)
        self.assertEqual(result["text"], "За исправный автомобиль дадут больше денег")
        self.assertEqual(len(result["variants"]), 4)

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

    def test_caption_pixels_read_back_rendered_video(self):
        import shutil
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from pipeline import twitch_media as media
        from pipeline.studio_appearance import Appearance, appearance_data

        if not shutil.which("ffmpeg"):
            self.skipTest("FFmpeg unavailable")
        with TemporaryDirectory() as directory:
            work = Path(directory)
            target, plain = work / "with.mp4", work / "without.mp4"
            media.write_ass(work / "captions.ass",
                            [{"text":"Проверка русских субтитров","start":.2,"end":1.2}],
                            duration=2, appearance=appearance_data(Appearance()))
            for path, filters in [(target, ["-vf","ass=captions.ass"]),(plain, [])]:
                media.ffmpeg("-f","lavfi","-i","color=c=0x224488:s=540x960:r=30:d=2",
                             *filters,"-c:v","libx264","-pix_fmt","yuv420p",str(path),cwd=work)
            self.assertTrue(media.verify_caption_pixels(target,work))
            with self.assertRaisesRegex(media.EditError, "не совпали"):
                media.verify_caption_pixels(plain,work)

    def test_project_mode_updates_only_selected_clips_and_survives_readback(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from fastapi.testclient import TestClient
        from pipeline.studio_appearance import render_mode
        from pipeline.twitch_web import create_app
        from pipeline.twitch_workflow import Jobs

        with TemporaryDirectory() as directory:
            root = Path(directory)
            manager = Jobs(root/"jobs",root/"exports")
            job = manager.create("", "Проверка режима", overlay_mode="title_only")
            appearance = {"overlay_mode":"title_only","video":{"blur":12},"captions":{"size":76}}
            clips = [dict(id=f"{i:020x}", start=float(i), end=float(i+1), selected=i<11,
                          title=f"Эпизод {i}", appearance=appearance) for i in range(13)]
            job.update(clips=clips)
            with TestClient(create_app(manager),base_url="http://localhost") as api:
                token = {"X-Twitch-Token":api.get("/api/status").json()["token"]}
                response = api.put(f"/api/jobs/{job.id}/overlay-mode/subtitles_and_title",headers=token)
                self.assertEqual(response.status_code,200,response.text)
            restored = manager.get(job.id).read()
            self.assertEqual(restored["overlay_mode"],"subtitles_and_title")
            for clip in restored["clips"][:11]:
                self.assertEqual(render_mode(restored,clip),"subtitles_and_title")
                self.assertEqual(clip["appearance"]["video"]["blur"],12)
                self.assertEqual(clip["appearance"]["captions"]["size"],76)
            self.assertEqual(restored["clips"][11:],clips[11:])

    def test_source_review_accepts_only_a_confirmed_partial_next_section_marker(self):
        from pipeline.asr_review import confirmed_next_section_cut

        def word(text, start, end):
            return {"word":text,"start":start,"end":end,"probability":.95}

        original = [{"words":[word("your",.8,1),word("money.",1,1.3)]}]
        span = [{"words":[word("your",.8,1),word("money.",1,1.3),
                          word("Number",1.84,2.12),word("four,",2.12,2.4),
                          word("deal",2.4,2.6)]}]
        self.assertTrue(confirmed_next_section_cut(original,span,span,10,10,11.3,11.9))
        jitter = [{"words":[span[0]["words"][0],word("money.",1,1.42),*span[0]["words"][2:]]}]
        self.assertTrue(confirmed_next_section_cut(original,jitter,span,10,10,11.3,11.9))
        self.assertFalse(confirmed_next_section_cut(original,span,span,10,10,11.3,12.15))
        wrong = [{"words":[*span[0]["words"][:2],word("Actually",1.84,2.12),*span[0]["words"][3:]]}]
        self.assertFalse(confirmed_next_section_cut(original,span,wrong,10,10,11.3,11.9))

    def test_caption_verification_accepts_attested_number_and_name_notation(self):
        from pipeline.speech_integrity import same_unsubtitled_speech
        self.assertTrue(same_unsubtitled_speech("Зарегистрируй за три тысячи сто пятьдесят.",
                                               "Зарегистрируй за 3 150."))
        self.assertFalse(same_unsubtitled_speech("Зарегистрируй за три тысячи сто пятьдесят.",
                                                "Зарегистрируй за 3155."))
        self.assertTrue(same_unsubtitled_speech("Он оставит подарок в Ла Перле.",
                                               "Он оставит подарок в Лаперле."))
        self.assertFalse(same_unsubtitled_speech("Он оставит подарок в Ла Перле.",
                                                "Он не оставит подарок в Лаперле."))

    def test_auto_dub_repair_keeps_verified_manual_translation(self):
        from pipeline.translation_coverage import compact_dub, pronunciation_candidates

        def no_provider(*args):
            self.fail("Reviewed wording must not be replaced by a paid rephrase")

        block = {"id":"A","source_text":"liveries","translated_text":"раскраски",
                 "adapted_text":"раскраски","manual_text":True,"coverage_status":"human_verified"}
        self.assertIsNone(compact_dub(block,no_provider,available_seconds=1))
        self.assertEqual(list(pronunciation_candidates(block,no_provider,"библиотеки")),[])
