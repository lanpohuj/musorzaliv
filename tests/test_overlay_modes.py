import tempfile
import unittest
from pathlib import Path

from pipeline.subtitles import SubtitleGenerator
from pipeline import twitch_media


class OverlayTests(unittest.TestCase):
    def test_legacy_title_only_with_old_subtitle_flag_off(self):
        generator = SubtitleGenerator({"overlay_mode": "title_only", "subtitles": {"enabled": False}})
        clip = dict(start=0, end=6, duration=6, hook_title="Он слишком рано поверил в победу",
                    words=[dict(word="Реплика", start=1, end=2)])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "overlay.ass"
            generator.generate_ass(clip, str(path))
            rows = [row.split(",")[3] for row in path.read_text().splitlines() if row.startswith("Dialogue:")]
            self.assertEqual(rows, ["HookTitle"])

    def test_studio_title_only_with_empty_cues(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "overlay.ass"
            twitch_media.write_ass(path, [], split=2, ad_length=1, title="Он поставил на один выстрел")
            rows = [row.split(",")[:4] for row in path.read_text().splitlines() if row.startswith("Dialogue:")]
            self.assertEqual(rows, [["Dialogue: 1", "0:00:00.00", "0:00:02.00", "HookTitle"]])

    def test_validated_coverage_remains_required_without_caption_events(self):
        from pipeline.twitch_editor import captions_for_turn
        turn = {"start": 0, "russian": "Раз два три"}
        heard = [{"words": [{"word": text, "start": i, "end": i + .5}
                            for i, text in enumerate(("Раз", "два", "три"))]}]
        self.assertEqual(captions_for_turn(turn, heard, 3, build=False), [])
        with self.assertRaises(twitch_media.EditError):
            captions_for_turn(turn, [{"words": heard[0]["words"][::2]}], 3, build=False)

    def test_ranked_titles_reject_generic_and_duplicates(self):
        from pipeline.overlay import title_result
        self.assertEqual(title_result({"variants": ["Смотри до конца!", "ТЫ НЕ ПОВЕРИШЬ", "Это просто жесть"]}, "")["origin"],
                         "fallback")
        variants = ["Он пошёл один против троих", "Зачем он остался без команды?", "Один патрон на троих"]
        self.assertEqual(title_result({"variants": variants, "reason": "Риск понятен сразу"}, "")["text"], variants[0])

    def test_real_preview_and_export_all_modes_with_existing_caption(self):
        import subprocess
        from dataclasses import asdict
        from unittest.mock import patch
        from PIL import Image
        from io import BytesIO
        from pipeline import twitch_editor
        from pipeline.twitch_workflow import Jobs

        def frame(path, at):
            raw = subprocess.check_output([twitch_media.executable("ffmpeg"), "-v", "error", "-ss", str(at),
                "-i", str(path), "-frames:v", "1", "-vf", "scale=270:480", "-f", "image2pipe", "-c:v", "png", "-"])
            return Image.open(BytesIO(raw)).convert("RGB")

        def white(image, box):
            return sum(min(pixel) > 200 for pixel in image.crop(box).getdata())

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "input.mp4"
            twitch_media.ffmpeg("-f", "lavfi", "-i", "color=c=0x143460:s=320x180:r=30:d=5",
                "-f", "lavfi", "-i", "sine=frequency=440:duration=5",
                "-vf", "drawtext=text=SOURCE CAPTION:fontcolor=lime:fontsize=17:x=2:y=h-th-2", "-c:v", "libx264", "-c:a", "aac", str(source))
            manager = Jobs(root / "jobs", root / "exports")
            for mode, captions, title in [("subtitles_only", True, False), ("subtitles_and_title", True, True),
                                          ("title_only", False, True)]:
                with self.subTest(mode=mode), patch.object(twitch_editor.LocalSpeech, "provenance", return_value={"model": "fixture"}), patch.object(
                    twitch_editor.LocalSpeech, "from_video", return_value=[dict(start=.5, end=2, text="Проверка речи")]
                ) as asr, patch.object(twitch_editor, "FishVoices") as fish:
                    job = manager.create("", mode, overlay_mode=mode, dubbing=False)
                    local = job.folder / "source.mp4"
                    local.hardlink_to(source)
                    clip = dict(id="fixture", start=0, end=5, selected=True, camera_mode="off", title="Заголовок",
                                turns=[], overlay_title=dict(text="Риск на последней секунде", bounds=[0, 5], origin="manual"))
                    job.update(source=local.name, source_info=asdict(twitch_media.probe(local)), clips=[clip], status="review",
                               title_settings={"duration": 2, "animation": False})
                    job.preview()
                    fish.assert_not_called()
                    asr.assert_called_once()
                    job.export()
                    export = next(job.output.glob("*.mp4"))
                    for path in (job.folder / "fixture" / "preview.mp4", export):
                        early, late = frame(path, 1), frame(path, 3)
                        self.assertEqual(white(early, (0, 35, 270, 135)) > 40, title)
                        self.assertLess(white(late, (0, 35, 270, 135)), 8)
                        self.assertGreater(sum(g > 160 and g > 2*r for r,g,b in early.getdata()), 15)
                        subprocess.run([twitch_media.executable("ffmpeg"), "-v", "error", "-xerror", "-i", str(path),
                                        "-f", "null", "-"], check=True)
                    ass = (job.folder / "fixture" / "captions.ass").read_text()
                    self.assertEqual(any(",Subtitle," in line for line in ass.splitlines() if line.startswith("Dialogue:")), captions)
                    self.assertEqual(any(",HookTitle," in line for line in ass.splitlines() if line.startswith("Dialogue:")), title)

    def test_youtube_uses_studio_downloader_and_keeps_job_settings(self):
        from unittest.mock import patch
        from pipeline.twitch_workflow import Jobs
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            url = "https://www.youtube.com/watch?v=r3oAEokOT5w"
            job = Jobs(root / "jobs", root / "out").create(url, "Example", overlay_mode="title_only", dubbing=False)

            def download(link, folder, *, quality, progress):
                self.assertEqual(link, url)
                self.assertIsNone(quality)
                self.assertTrue(callable(progress))
                path = Path(folder) / "source.mp4"
                path.write_bytes(b"fixture")
                return path

            info = twitch_media.Media(5, 320, 180, True)
            with (patch.object(twitch_media, "fetch_youtube", side_effect=download),
                  patch.object(twitch_media, "probe", return_value=info), patch.object(twitch_media, "still")):
                job.prepare_source()
            self.assertEqual(job.read()["status"], "source_ready")
            self.assertEqual(job.read()["overlay_mode"], "title_only")
            self.assertFalse(job.read()["dubbing"])
            self.assertEqual(job.source.read_bytes(), b"fixture")

    def test_legacy_renderer_exports_title_even_with_old_subtitle_flag_off(self):
        import subprocess
        from pipeline.renderer import Renderer
        from main import render_clips
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "input.mov"
            twitch_media.ffmpeg("-f", "lavfi", "-i", "color=c=0x143460:s=320x180:r=30:d=6",
                "-f", "lavfi", "-i", "sine=frequency=440:duration=6", "-c:v", "libx264", "-c:a", "aac", str(source))
            config = {"overlay_mode": "title_only", "paths": {"temp_dir": str(root), "output_dir": str(root / "out")},
                      "subtitles": {"enabled": False}, "video": {"use_nvenc": False, "speed": 1.1, "uniquize": {"enabled": False}}}
            clip = dict(index=1, start=0, end=6, duration=6, title="action",
                        hook_title="Он рискнул на последней секунде", overlay_mode="title_only")
            with patch("main.generate_clip_metadata", wraps=__import__("main").generate_clip_metadata):
                files = render_clips(source, config, [clip], SubtitleGenerator(config), Renderer(config), None, None)
            self.assertEqual(len(files), 1)
            path = Path(files[0])
            import json
            self.assertEqual(json.loads(path.with_suffix(".json").read_text())["overlay_mode"], "title_only")
            info = twitch_media.probe(path)
            self.assertEqual((info.width, info.height), (1080, 1920))
            self.assertAlmostEqual(info.duration, 6/1.1, delta=.15)
            command = [twitch_media.executable("ffmpeg"), "-v", "error", "-ss", "1", "-i", str(path), "-frames:v", "1",
                       "-vf", "crop=1080:550:0:0,format=gray", "-f", "rawvideo", "-"]
            self.assertGreater(sum(gray > 200 for gray in subprocess.check_output(command)), 200)

    def test_long_title_only_export_has_no_text_during_ad_or_at_end(self):
        import subprocess
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, ad, output = (root / name for name in ("source.mp4", "ad.mp4", "out.mp4"))
            for target, seconds, color in ((source, 90, "0x143460"), (ad, 1, "0x300040")):
                twitch_media.ffmpeg("-f", "lavfi", "-i", f"color={color}:s=160x90:r=30:d={seconds}",
                                   "-c:v", "libx264", "-threads", "2", str(target))
            clip = dict(start=0, end=90, ad_at=3, camera_mode="off")
            twitch_media.render(source, clip, False, root, output, title="Риск был понятен сразу",
                                title_settings={"animation": False}, preserve_frame=True,
                                ad=ad, ad_info=twitch_media.probe(ad))
            self.assertAlmostEqual(twitch_media.probe(output).duration, 91, delta=.04)
            for time, present in ((1, True), (3.5, False), (5, False), (45, False), (89, False)):
                command = [twitch_media.executable("ffmpeg"), "-v", "error", "-ss", str(time), "-i", str(output),
                           "-frames:v", "1", "-vf", "crop=1080:500:0:0,scale=270:125,format=gray", "-f", "rawvideo", "-"]
                self.assertEqual(sum(gray > 200 for gray in subprocess.check_output(command)) > 40, present)

    def test_preview_identity_tracks_manual_title_and_mode(self):
        from pipeline.twitch_web import ClipEdit, edited_clips
        from pipeline.twitch_workflow import Job
        job = dict(overlay_mode="subtitles_and_title", clips=[dict(
            id="clip", title="Original", start=0, end=5, peak=3, selected=True, turns=[],
            reference_start=0, reference_end=6, scripted=True)])
        first = ClipEdit(id="clip", selected=True, start=0, end=5, overlay_title="Прежняя версия")
        second = first.model_copy(update={"overlay_title": "Новая версия"})
        original = edited_clips(job, [first], "preview")[0]
        edited = edited_clips(job, [second], "preview")[0]
        old_key = Job.preview_identity(job, original)
        self.assertNotEqual(old_key, Job.preview_identity(job, edited))
        self.assertNotEqual(old_key, Job.preview_identity({**job, "overlay_mode": "title_only"}, original))

    def test_regeneration_rejects_repeated_variants_and_preserves_previous_title(self):
        from unittest.mock import Mock, patch
        from pipeline.twitch_editor import OverlayTitles
        from pipeline.twitch_workflow import Jobs

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            job = Jobs(root / "jobs", root / "out").create("", "fixture")
            job.update(source="source.mp4")
            old = ["Он пошёл один против троих", "Зачем он остался без команды?", "Один патрон на троих"]
            clip = dict(id="fixture", start=0, end=5, title="Сцена", regenerate_title=True,
                        overlay_title=dict(text=old[0], variants=old, bounds=[0, 5], origin="ai"))
            newer = ["Перезарядка под огнём", "Что он успел между выстрелами?", "Пять секунд без прикрытия"]
            model = Mock()
            model.query.side_effect = [(OverlayTitles(variants=old, reason="repeat"), {}),
                                       (OverlayTitles(variants=newer, reason="fresh"), {})]
            with patch.object(twitch_media, "cloud_window"):
                title = job._overlay_title(clip, model, [], job.folder, set())
                self.assertEqual(title["variants"], newer)
                clip["regenerate_title"] = True
                model.query.side_effect = None
                model.query.return_value = OverlayTitles(variants=old, reason="repeat"), {}
                with self.assertRaisesRegex(twitch_media.EditError, "новые варианты"):
                    job._overlay_title(clip, model, [], job.folder, set())
            self.assertEqual(clip["overlay_title"]["text"], old[0])

    def test_legacy_layer_matrix_with_midroll_and_speed(self):
        clip = dict(start=10, end=16, duration=6, hook_title="Риск на последней секунде",
                    words=[dict(word="До", start=10.7, end=11.4), dict(word="После", start=14, end=14.7)])
        expected = {
            "subtitles_only": ({"Subtitle"}, {"Subtitle"}),
            "subtitles_and_title": ({"HookTitle", "Subtitle"}, {"Subtitle"}),
            "title_only": ({"HookTitle"}, set()),
        }

        def events(path):
            return [row.split(",", 9) for row in Path(path).read_text().splitlines()
                    if row.startswith("Dialogue:")] if path else []

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for mode, (left, right) in expected.items():
                with self.subTest(mode=mode):
                    generator = SubtitleGenerator({"overlay_mode": mode})
                    before, after = generator.generate_ass_split(
                        clip, 3, str(root / "before.ass"), str(root / "after.ass"), speed=1.25
                    )
                    self.assertEqual({r[3] for r in events(before)}, left)
                    self.assertEqual({r[3] for r in events(after)}, right)
                    if "HookTitle" in left:
                        self.assertEqual(next(r[2] for r in events(before) if r[3] == "HookTitle"), "0:00:02.40")
                    if right:
                        self.assertEqual(events(after)[0][1], "0:00:00.80")

    def test_manual_title_cancels_failed_regeneration(self):
        from pipeline.twitch_web import ClipEdit, edited_clips

        job = dict(dubbing=False, clips=[dict(id="clip", title="Scene", start=0, end=5, peak=3,
                                               reference_start=0, reference_end=5, turns=[],
                                               regenerate_title=True)])
        edit = ClipEdit(id="clip", selected=True, start=0, end=5,
                        overlay_title="Вручную после ответа модели")
        result = edited_clips(job, [edit], "preview")[0]
        self.assertFalse(result.get("regenerate_title", False))
        self.assertEqual(result["overlay_title"]["text"], edit.overlay_title)


class PreserveEmbeddedCaptionTests(unittest.TestCase):
    def test_title_only_keeps_right_edge_with_zoomed_preset(self):
        from PIL import Image
        from pipeline.studio_appearance import Appearance

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "source.mp4"
            twitch_media.ffmpeg("-f", "lavfi", "-i", "color=c=black:s=320x180:r=30:d=1",
                "-vf", "drawbox=x=309:y=149:w=11:h=18:color=lime:t=fill", "-c:v", "libx264", str(source))
            clip = dict(start=0., end=1., camera_mode="off")
            appearance = Appearance().model_dump()
            appearance["video"]["zoom"] = 1.6
            appearance["video"]["blur"] = 18
            img = root / "frame.png"
            twitch_media.render(source, clip, False, root, img, frame_at=.5, preserve_frame=True,
                                appearance=appearance, title="ПРОВЕРКА")
            frame = Image.open(img).convert("RGB")
            roi = frame.crop((1044, 1130, 1080, 1225))
            self.assertGreater(sum(g > 160 and g > 2*r for r,g,b in roi.get_flattened_data()), 100)
