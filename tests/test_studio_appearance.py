import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from PIL import Image
from pipeline import twitch_media as media


class StudioAppearanceTests(unittest.TestCase):
    def test_visual_caption_corrections_are_bound_to_recorded_word_times(self):
        words = [dict(text="РАЗ",start=.1,end=.3),dict(text="ДВА",start=.4,end=.7)]
        edit = dict(index=0,base=dict(words[0]),text="ОДИН",start=.12,end=.32)
        changed = media.corrected_caption_words(words,[edit],1,strict=True)
        self.assertEqual(changed[0],dict(text="ОДИН",start=.12,end=.32))
        self.assertEqual(words[0]["text"],"РАЗ")
        with self.assertRaises(media.EditError):
            media.corrected_caption_words(words,[{**edit,"end":.42}],1,strict=True)
        stale = [{**edit,"base":{**edit["base"],"start":.11}}]
        self.assertEqual(media.corrected_caption_words(words,stale,1),words)
        with self.assertRaises(media.EditError):
            media.corrected_caption_words(words,stale,1,strict=True)

    def test_preserve_layout_renders_explicit_captions_at_timed_words(self):
        from pipeline.studio_appearance import Appearance, Captions, Video, appearance_data

        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root/"source.mp4"
            media.ffmpeg("-f", "lavfi", "-i", "color=blue:size=320x180:rate=30:duration=2", str(source))
            words = [dict(text="ЗАБИРАЙ",start=.20,end=.55), dict(text="МАШИНУ",start=.8,end=1.1)]
            for enabled in (False, True):
                appearance = appearance_data(Appearance(overlay_mode="subtitles_only", video=Video(fit="preserve"),
                    captions=Captions(enabled=enabled, x=600, lines=2, color="#FFFF00", active="#FFFF00")))
                for at, expected in ((.33, enabled),(.65,False),(.9,enabled),(1.3,False)):
                    target = root/"frame.png"
                    media.render(source, dict(start=0,end=2), False, root, target, appearance=appearance,
                                 timed_words=words, frame_at=at, preview=True)
                    with Image.open(target) as frame:
                        red,green,_ = frame.convert("RGB").split()
                        self.assertEqual(red.getextrema()[1] > 190 and green.getextrema()[1] > 190, expected)

    def test_gameplay_geometry_matches_shared_browser_cases(self):
        from pipeline.studio_appearance import Video, gameplay_geometry

        for case in json.loads((Path(__file__).parent/"fixtures/studio_gameplay_geometry.json").read_text()):
            with self.subTest(case=case):
                video = Video(**case["video"]).model_dump()
                self.assertEqual(list(gameplay_geometry(video, *case["source"], 540, 960)), case["geometry"])

    def test_default_blur_preserves_source_color(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root/"source.mp4"
            media.ffmpeg("-f", "lavfi", "-i", "color=0xCA7840:size=640x360:duration=1", str(source))
            target = root/"frame.png"
            media.render(source, dict(start=0, end=1), False, root, target, preview=True, frame_at=.5)
            with Image.open(target) as image:
                frame = image.convert("RGB")
                center = frame.getpixel((270, 480))
                for y in (30, 930):
                    background = frame.getpixel((270, y))
                    self.assertLessEqual(max(abs(a-b) for a,b in zip(background, center)), 4,
                                         (background, center))

    def test_background_keeps_left_and_right_scene_colors(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root/"source.mp4"
            media.ffmpeg("-f", "lavfi", "-i", "color=blue:size=640x360:duration=1",
                         "-vf", "drawbox=x=0:y=0:w=200:h=360:color=red:t=fill", str(source))
            target = root/"frame.png"
            media.render(source, dict(start=0, end=1), False, root, target, preview=True, frame_at=.5)
            with Image.open(target) as image:
                frame = image.convert("RGB")
                for y in (50, 910):
                    self.assertGreater(frame.getpixel((60, y))[0], 220)
                    self.assertGreater(frame.getpixel((480, y))[2], 220)

    def test_background_zoom_preserves_foreground_and_fills_canvas(self):
        from pipeline.studio_appearance import Appearance, Video, appearance_data

        self.assertEqual(Video.model_validate({"zoom": 1.25}).background_zoom, 1)
        self.assertNotIn("background_zoom", appearance_data(Appearance())["video"])
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root/"source.mp4"
            media.ffmpeg("-f", "lavfi", "-i", "color=blue:size=640x360:rate=30:duration=1",
                         "-vf", "drawbox=x=0:y=0:w=640:h=90:color=red:t=fill", str(source))
            views = []
            for zoom, brightness, offset in ((1, -.16, 0), (1.5, -.16, 0), (1.5, .1, 0), (1.5, -.16, 220)):
                appearance = Appearance(video=Video(fit="classic", framing="crop", zoom=1.25,
                                                    background_zoom=zoom, background=brightness,
                                                    background_offset_y=offset)).model_dump()
                target = root/"frame.png"
                media.render(source, dict(start=0, end=1), False, root, target, preview=True,
                             frame_at=.5, appearance=appearance)
                with Image.open(target) as frame:
                    views.append(frame.convert("RGB"))
            for frame in views:
                self.assertGreater(min(max(frame.getpixel(pixel)) for pixel in [(0,0),(539,0),(0,959),(539,959)]), 35)
            foreground = (0, 340, 540, 600)
            self.assertEqual(views[0].crop(foreground).tobytes(), views[1].crop(foreground).tobytes())
            self.assertNotEqual(views[0].getpixel((270, 208)), views[1].getpixel((270, 208)))
            self.assertGreater(sum(views[2].getpixel((270, 208))), sum(views[1].getpixel((270, 208))))
            self.assertEqual(views[1].crop(foreground).tobytes(), views[3].crop(foreground).tobytes())
            self.assertNotEqual(views[1].getpixel((270, 208)), views[3].getpixel((270, 208)))

    def test_explicit_crop_enlarges_the_source_even_in_title_only(self):
        from pipeline.studio_appearance import Appearance, Video

        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root/"source.mp4"
            media.ffmpeg("-f", "lavfi", "-i", "color=blue:size=640x360:rate=30:duration=1",
                         "-vf", "drawbox=x=0:y=0:w=48:h=360:color=red:t=fill", str(source))
            for framing, zoom, expected_height in (("contain", 1, 304), ("contain", .75, 228),
                                                    ("crop", 1.25, 380), ("crop", 1.5, 456),
                                                    ("crop", 1.8, 546)):
                with self.subTest(framing=framing, zoom=zoom):
                    target = root/"frame.png"
                    appearance = Appearance(video=Video(fit="clean", framing=framing, zoom=zoom)).model_dump()
                    media.render(source, dict(start=0, end=1), False, root, target, preview=True,
                                 preserve_frame=True, frame_at=.5, appearance=appearance)
                    with Image.open(target) as frame:
                        rgb = frame.convert("RGB")
                        self.assertAlmostEqual(sum(rgb.getpixel((270, y))[2] > 200 for y in range(960)),
                                               expected_height, delta=2)
                        self.assertEqual(rgb.getpixel((8, 480))[0] > 200, framing == "contain" and zoom == 1)

    def test_sharp_source_stays_centered_with_title_in_real_mp4(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root/"source.mp4"
            media.ffmpeg("-f", "lavfi", "-i", "color=c=blue:size=640x360:rate=30:duration=1",
                         # A side marker stays outside the background's centered crop.
                         "-vf", "drawbox=x=40:y=0:w=60:h=360:color=red:t=fill",
                         "-c:v", "libx264", str(source))
            clip = dict(start=0, end=1, camera_mode="off")
            target = root/"preview.mp4"
            media.render(source, clip, False, root, target, preview=True, title="ПРОВЕРКА",
                         title_settings={"animation": False}, preserve_frame=True)
            frame = root/"frame.png"
            media.ffmpeg("-i", str(target), "-frames:v", "1", "-update", "1", str(frame))
            with Image.open(frame) as im:
                rgb = im.convert("RGB")
                sharp = [y for y in range(rgb.height) if rgb.getpixel((55, y))[0] > 235]
            self.assertAlmostEqual((sharp[0]+sharp[-1])/2, 479.5, delta=2)
            self.assertAlmostEqual(len(sharp), 304, delta=3)

    def test_yellow_title_first_and_last_real_frames_at_requested_lengths(self):
        from pipeline.studio_appearance import PRESETS
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root/"source.mp4"
            media.ffmpeg("-f", "lavfi", "-i", "color=c=gray:size=320x180:rate=30:duration=137",
                         "-preset", "ultrafast", "-c:v", "libx264", str(source))
            for duration in (30, 60, 90, 137):
                for position in (0, duration):
                    with self.subTest(duration=duration, at=position):
                        frame = root/"frame.png"
                        media.render(source, dict(start=0, end=duration, camera_mode="off"), False,
                                     root, frame, preview=True, title="КОНТРОЛЬНЫЙ ЗАГОЛОВОК",
                                     appearance=PRESETS["TikTok Yellow Bold"], frame_at=position)
                        with Image.open(frame) as image:
                            yellow = sum(r > 185 and g > 130 and b < 65 for r, g, b in image.convert("RGB").getdata())
                        self.assertGreater(yellow, 200)
                        ass = (root/"captions.ass").read_text()
                        self.assertIn(media.format_ass_time(duration)+",HookTitle,", ass)
                        self.assertFalse(any(line.startswith("Dialogue:") and ",Subtitle," in line
                                             for line in ass.splitlines()))

    def test_cover_and_source_preserving_layouts_are_real_render_choices(self):
        from pipeline.studio_appearance import PRESETS
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root/"source.mp4"
            media.ffmpeg("-f", "lavfi", "-i", "color=c=blue:size=640x360:rate=30:duration=1",
                         "-vf", "drawbox=x=0:y=0:w=125:h=360:color=red:t=fill", "-c:v", "libx264", str(source))
            clip = dict(start=0, end=1, camera_mode="off")
            for name in ("Вертикальное кадрирование", "Сохранение исходного кадра"):
                frame = root/(name+".png")
                media.render(source, clip, False, root, frame, appearance=PRESETS[name], frame_at=.5,
                             preview=True, preserve_frame=True)
                with Image.open(frame) as image:
                    pixel = image.convert("RGB").getpixel
                    if name == "Вертикальное кадрирование":
                        self.assertGreater(pixel((20, 40))[2], 220)
                        self.assertLess(pixel((20, 480))[0], 20)
                    else:
                        self.assertLess(max(pixel((20, 40))), 30)
                        self.assertGreater(pixel((20, 480))[0], 220)

    def test_webcam_proportions_seam_and_preview_match_export(self):
        from pipeline.studio_appearance import Appearance, Video
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root/"source.mp4"
            media.ffmpeg("-f", "lavfi", "-i", "color=c=blue:size=640x360:rate=30:duration=1",
                         "-vf", "drawbox=x=0:y=0:w=160:h=180:color=red:t=fill", "-c:v", "libx264", str(source))
            clip = dict(start=0, end=1, camera_mode="manual", camera_box=[0, 0, .25, .5])
            meshes = []
            for percent in (30, 50):
                appearance = Appearance(video=Video(webcam=percent)).model_dump()
                sample = root/"sample.png"
                common = {"appearance": appearance, "title": "МОМЕНТ"}
                media.render(source, clip, False, root, sample, frame_at=.5, preview=True, **common)
                export, frame = root/f"output-{percent}.mp4", root/"out-frame.png"
                media.render(source, clip, False, root, export, **common)
                media.ffmpeg("-ss", "0.5", "-i", str(export), "-vf", "scale=540:960",
                             "-frames:v", "1", "-update", "1", str(frame))
                with Image.open(sample) as first, Image.open(frame) as second:
                    regions = []
                    for image in (first, second):
                        im = image.convert("RGB")
                        top_panel = [y for y in range(950) if im.getpixel((25, y))[0] > 220]
                        labels = [y for y in range(960) if any(r > 185 and g > 130 and b < 70
                                  for r,g,b in [im.getpixel((x,y)) for x in range(80,450,3)])]
                        self.assertTrue(labels)
                        self.assertGreater(min(labels), max(top_panel))
                        self.assertGreater(im.getpixel((450, 850))[2], 210)
                        regions.append((max(top_panel), min(labels)))
                    for preview, actual in zip(*regions):
                        self.assertAlmostEqual(preview, actual, delta=3)
                    meshes.append(regions[0][0])
            self.assertGreater(meshes[1]-meshes[0], 150)

    def test_range_and_ad_keep_independent_speech_word_timing(self):
        from pipeline.studio_appearance import Appearance, Captions, Title
        with TemporaryDirectory() as directory:
            path = Path(directory)/"captions.ass"
            style = Appearance(title=Title(timing="range", start=1.25, end=5.25),
                               captions=Captions(words=2, active="#22FF77", y=1310)).model_dump()
            media.write_ass(path, [], split=2, ad_length=1.5, duration=5, title="50 000",
                            appearance=style, timed_words=[
                                dict(start=.2,end=.6,text="первое"), dict(start=.65,end=1.2,text="второе"),
                                dict(start=3.8,end=4.98,text="последнее")])
            content = path.read_text()
            self.assertIn("0:00:01.25,0:00:02.00,HookTitle", content)
            self.assertIn("0:00:02.00,0:00:03.50,HookTitle", content)
            self.assertIn("0:00:03.50,0:00:05.25,HookTitle", content)
            self.assertIn("0:00:05.30,0:00:06.48,Subtitle", content)
            self.assertIn("50\u00a0000", content)
            self.assertIn(r"\pos(490,1310)", content)
            self.assertIn(r"\c&H0077FF22&", content)
            style["title"]["timing"] = "hidden"
            media.write_ass(path, [], title="СКРЫТО", duration=5, appearance=style)
            self.assertNotIn("Dialogue:", path.read_text())

    def test_prepare_and_export_are_separate_local_operations(self):
        from time import monotonic, sleep
        from unittest.mock import patch
        from fastapi.testclient import TestClient
        from pipeline import twitch_editor as editor
        from pipeline.twitch_web import create_app
        from pipeline.twitch_workflow import Jobs

        with TemporaryDirectory() as directory:
            base = Path(directory)
            jobs = Jobs(base/"jobs", base/"exports")
            with (patch.object(editor, "create_editor", side_effect=AssertionError("River called")),
                  patch.object(editor, "FishVoices", side_effect=AssertionError("Fish called")),
                  patch.object(editor.LocalSpeech, "read", side_effect=AssertionError("Whisper called")),
                  TestClient(create_app(jobs), base_url="http://localhost") as api):
                token = {"x-twitch-token":api.get("/api/status").json()["token"]}
                made = api.post("/api/jobs", headers=token, json=dict(automatic_mode="manual",
                                overlay_mode="title_only", dubbing=False, review_before_preparation=True))
                assert made.status_code == 200, made.text
                job = jobs.get(made.json()["id"])
                jobpath = "/api/jobs/"+job.id
                source = job.folder/"source.mp4"
                media.ffmpeg("-f","lavfi","-i","testsrc2=size=320x180:rate=30:duration=3",
                             "-f","lavfi","-i","sine=frequency=620:duration=3",
                             "-c:v","libx264",str(source))
                clip = dict(id="1"*20, start=0.,end=3.,title="Контрольное видео",selected=True,
                            camera_mode="off",turns=[],ad_enabled=False,scripted=True)
                job.update(status="review", source=source.name, source_info={"audio":True,"duration":3},
                           clips=[clip],manual_mode=True)
                read = lambda: api.get(jobpath).json()
                style = api.get("/api/appearance/presets").json()["Чистый заголовок"]
                saved = api.put(jobpath+"/appearance",headers=token,json=dict(clip_id=clip["id"],
                                                                              title="Мой заголовок",appearance=style))
                assert saved.status_code == 200, saved.text
                scope = jobpath+"/appearance/"+clip["id"]
                draft = api.post(scope+"/sample",headers=token,json=dict(appearance=style,full=True,title="Мой заголовок"))
                assert draft.status_code == 200 and draft.headers["x-studio-audio"] == "source"
                assert not read()["exports"]
                def wait():
                    end = monotonic()+25
                    while monotonic()<end:
                        state = read()
                        if state["status"] not in {"automating","rebuilding"}:
                            return state
                        sleep(.12)
                    raise AssertionError("timeout")
                started = api.post(jobpath+"/action",headers=token,json=dict(action="prepare",
                                   prepare_clip_ids=[clip["id"]],defer_export=True))
                assert started.status_code == 200, started.text
                prepared = wait()
                assert prepared["status"] == "preview" and not prepared["exports"], prepared.get("error")
                assert prepared["clips"][0]["restyle_ready"] and not prepared["clips"][0]["can_prepare"]
                prepared_path = job.folder/clip["id"]/"prepared.json"
                assert prepared_path.is_file()
                started = api.post(jobpath+"/action",headers=token,json=dict(action="rebuild",restyle_clip_ids=[clip["id"]]))
                assert started.status_code == 200, started.text
                final = wait()
                assert final["status"] == "done" and len(final["exports"]) == 1, final.get("error")
                row = final["exports"][0]
                assert row["qa_status"] == "passed"
                info = media.probe(job.output / row["file"])
                self.assertEqual((info.width, info.height, info.audio_codec, info.duration), (1080, 1920, "aac", 3.0))

                # The main workspace can prepare and publish a second selection in one request.
                fresh = {**clip, "id":"2"*20, "title":"Следующая нарезка"}
                first = job.read()["clips"][0]
                first["selected"] = False
                job.update(status="review", clips=[first,fresh])
                assembled = api.post(jobpath+"/action", headers=token,
                                     json=dict(action="assemble",prepare_clip_ids=[fresh["id"]]))
                self.assertEqual(assembled.status_code,200,assembled.text)
                final = wait()
                self.assertEqual(final["status"],"done",final.get("error"))
                self.assertEqual(len(final["exports"]),2)
                self.assertEqual(final["exports"][0]["file"],row["file"])

    def test_visual_draft_works_before_audio_preparation(self):
        from pipeline.studio_appearance import PRESETS
        from unittest.mock import patch
        from fastapi.testclient import TestClient
        from pipeline import twitch_editor as editor
        from pipeline.twitch_web import create_app
        from pipeline.twitch_workflow import Jobs
        with TemporaryDirectory() as directory:
            root = Path(directory)
            jobs = Jobs(root/"jobs", root/"exports")
            job = jobs.create("", "Visual draft", overlay_mode="title_only", dubbing=True)
            source = job.folder/"source.mp4"
            media.ffmpeg("-f", "lavfi", "-i", "testsrc2=size=320x180:rate=30:duration=4",
                         "-f", "lavfi", "-i", "sine=frequency=620:duration=4", "-c:v", "libx264", str(source))
            clip = dict(id="c"*20, start=1, end=4, selected=True, camera_mode="off", turns=[], title="Сюжет")
            job.update(status="review", source=source.name, source_info={"audio":True,"duration":4}, clips=[clip])
            with (patch.object(editor, "create_editor", side_effect=AssertionError("River called")),
                  patch.object(editor, "FishVoices", side_effect=AssertionError("Fish called")),
                  patch.object(editor, "LocalSpeech", side_effect=AssertionError("Whisper called"))):
                api = TestClient(create_app(jobs), base_url="http://localhost")
                headers = {"x-twitch-token":api.get("/api/status").json()["token"]}
                base = f"/api/jobs/{job.id}/appearance/{clip['id']}"
                payload = dict(appearance=PRESETS["Clean White"], title="Мой титр", position=68.3)
                for _ in range(2):
                    frame = api.post(base+"/frame", headers=headers, json=payload)
                    self.assertEqual(frame.status_code, 200, frame.text[:300] if frame.status_code != 200 else "")
                    self.assertEqual(frame.headers["content-type"], "image/png")
                sample = api.post(base+"/sample", headers=headers,
                                  json={**payload, "sample_length":1, "position":70})
                self.assertEqual(sample.status_code, 200, sample.text[:300] if sample.status_code != 200 else "")
                self.assertEqual(sample.headers["x-studio-audio"], "source")
                self.assertAlmostEqual(float(sample.headers["x-studio-start"]), 1.6, places=2)
                path = root/"sample.mp4"
                path.write_bytes(sample.content)
                info = media.probe(path)
                self.assertEqual((info.width, info.height, info.audio_codec), (540, 960, "aac"))
                self.assertAlmostEqual(info.duration, 1, places=1)
                self.assertFalse(job.read()["clips"][0].get("preview_key"))

    def test_prepared_metadata_migrates_and_http_changes_render_without_providers(self):
        from unittest.mock import patch
        from fastapi.testclient import TestClient
        from pipeline import twitch_editor as editor
        from pipeline.speech_integrity import source_hash
        from pipeline.twitch_web import create_app
        from pipeline.twitch_workflow import Jobs
        with TemporaryDirectory() as directory:
            root = Path(directory)
            jobs = Jobs(root/"jobs", root/"exports")
            job = jobs.create("", "Fixture", overlay_mode="title_only", dubbing=False)
            source = job.folder/"source.mp4"
            media.ffmpeg("-f", "lavfi", "-i", "color=c=red:size=640x360:rate=30:duration=1",
                         "-c:v", "libx264", str(source))
            digest = source_hash(source)
            clip = dict(id="a"*20, start=0, end=1, selected=True, camera_mode="off", turns=[], title="Сюжет",
                        preview_source_sha256=digest,
                        overlay_title=dict(text="СЮЖЕТ", bounds=[0,1], origin="ai"))
            state = job.update(status="done", source=source.name, source_info={"audio":False,"duration":1},
                               clips=[clip], manual_mode=True)
            clip["preview_key"] = job.preview_identity(state, clip, version=5)
            work = job.folder/clip["id"]
            work.mkdir()
            editor.write_json(work/"prepared.json", dict(key=clip["preview_key"], source_sha256=digest, voice=False,
                              cues=[], timeline=[], overlay_mode="title_only", title="СЮЖЕТ", duration=1, asr=None))
            job.update(clips=[clip])
            with (patch.object(editor,"create_editor", side_effect=AssertionError("River called")),
                  patch.object(editor,"FishVoices", side_effect=AssertionError("Fish called")),
                  patch.object(editor,"LocalSpeech", side_effect=AssertionError("Whisper called"))):
                api = TestClient(create_app(jobs), base_url="http://localhost")
                headers = {"x-twitch-token": api.get("/api/status").json()["token"]}
                preset = api.get("/api/appearance/presets").json()["TikTok Yellow Bold"]
                base = f"/api/jobs/{job.id}/appearance"
                saved = api.put("/api/appearance/presets", headers=headers,
                                json={"name":"Тестовый", "appearance":preset})
                self.assertEqual(saved.status_code, 200)
                self.assertIn("Тестовый", api.get("/api/appearance/presets").json())
                updated = api.put(base, headers=headers, json={"all_clips":True,"appearance":preset})
                self.assertEqual(updated.status_code, 200)
                clip_style = {**preset,"video":{**preset["video"],"center_y":803},"title":{**preset["title"],"size":76}}
                updated = api.put(base, headers=headers, json={"clip_id":clip["id"],"appearance":clip_style,"title":"МОЙ ТИТР"})
                self.assertEqual(updated.status_code, 200)
                self.assertFalse(job.ready_to_export(job.read()))
                sample = api.post(base+"/"+clip["id"]+"/frame", headers=headers,
                                  json={"appearance":clip_style,"position":100})
                self.assertEqual(sample.status_code, 200)
                self.assertEqual(sample.headers["content-type"], "image/png")
                cue = dict(text="ТЕСТ", start=0, end=.9)
                cache = editor.read_json(work/"prepared.json")
                cache["timed_words"] = [cue]
                editor.write_json(work/"prepared.json", cache)
                from io import BytesIO
                def overlay_pixels(mode):
                    style = {**clip_style, "overlay_mode":mode,
                             "captions":{**clip_style["captions"], "active":"#00FF00"}}
                    result = api.post(base+"/"+clip["id"]+"/frame",headers=headers,
                                      json={"appearance":style,"position":50,"title":"ЖЁЛТЫЙ"})
                    self.assertEqual(result.status_code,200)
                    with Image.open(BytesIO(result.content)) as image:
                        pixels = list(image.convert("RGB").getdata())
                    return (sum(r>180 and g>130 and b<70 for r,g,b in pixels),
                            sum(g>180 and r<70 and b<70 for r,g,b in pixels))
                title_only, subtitles_only, combined = [overlay_pixels(mode) for mode in
                    ("title_only","subtitles_only","subtitles_and_title")]
                self.assertGreater(title_only[0],150)
                self.assertEqual(title_only[1],0)
                self.assertEqual(subtitles_only[0],0)
                self.assertGreater(subtitles_only[1],80)
                self.assertGreater(combined[0],150)
                self.assertGreater(combined[1],80)
                unprepared = dict(clip, id="b"*20, title="Ждёт обработки", preview_key=None)
                job.update(clips=[job.read()["clips"][0], unprepared], restyle_focus_ids=[clip["id"]])
                job.restyle()
                self.assertIsNone(job.read()["clips"][1]["preview_key"])
                offering = job.read()["clips"]
                offering[1]["selected"] = False
                job.update(clips=offering)
                job.export()
                self.assertEqual(job.read()["status"], "done")
                manifest = editor.read_json(job.output/"manifest.json")
                actual = manifest["clips"][clip["id"]]
                self.assertEqual(actual["appearance"], clip_style)
                self.assertEqual(actual["title"]["text"], "МОЙ ТИТР")
                self.assertEqual((actual["source_start"], actual["source_end"]), (0, 1))
                previous = job.output/actual["file"]
                old_digest = source_hash(previous)
                updated = api.put(base, headers=headers, json={"clip_id":clip["id"],"appearance":preset})
                self.assertEqual(updated.status_code, 200)
                job.update(files=[])
                response = api.post(f"/api/jobs/{job.id}/action", headers=headers,
                                    json={"action":"rebuild", "restyle_clip":clip["id"]})
                self.assertEqual(response.status_code, 200, response.text)
                from time import monotonic, sleep
                until = monotonic()+10
                while job.read()["status"] == "rebuilding" and monotonic() < until:
                    sleep(.03)
                self.assertEqual(job.read()["status"], "done")
                self.assertEqual(source_hash(previous), old_digest)
                exports = api.get(f"/api/jobs/{job.id}").json()["exports"]
                self.assertEqual(sorted(row["version"] for row in exports), [1, 2])
                self.assertEqual(api.get(f"/api/jobs/{job.id}/exports/{previous.name}").status_code, 200)
                latest = job.output/next(row["file"] for row in exports if row["version"] == 2)
                self.assertEqual(editor.read_json(latest.with_suffix(".sync.json"))["audio_from"], previous.name)
                latest_digest = source_hash(latest)
                self.assertEqual(api.put(base, headers=headers, json={
                    "clip_id":clip["id"], "appearance":clip_style, "title":"НЕУДАЧНАЯ ПРАВКА"}).status_code, 200)
                with patch.object(media, "verify_visual_export", side_effect=media.EditError("Ошибка QA")):
                    response = api.post(f"/api/jobs/{job.id}/action", headers=headers,
                                        json={"action":"rebuild", "restyle_clip":clip["id"]})
                    self.assertEqual(response.status_code, 200)
                    until = monotonic()+10
                    while job.read()["status"] == "rebuilding" and monotonic() < until:
                        sleep(.03)
                self.assertEqual(job.read()["status"], "review")
                self.assertEqual(source_hash(previous), old_digest)
                self.assertEqual(source_hash(latest), latest_digest)
                self.assertEqual(len(api.get(f"/api/jobs/{job.id}").json()["exports"]), 2)
                selection = job.read()["clips"]
                selection[1]["selected"] = True
                job.update(clips=selection)
                payload = {"scope":"selected", "appearance":preset, "preset":"TikTok Yellow Bold"}
                self.assertEqual(api.put(base, headers=headers, json=payload).status_code, 400)
                stale = api.put(base, headers=headers, json={**payload, "overwrite":True, "clip_ids":[clip["id"]]})
                self.assertEqual(stale.status_code, 409)
                self.assertEqual(job.read()["clips"][0]["appearance"], clip_style)
                shared = api.put(base, headers=headers,
                                 json={**payload, "overwrite":True, "clip_ids":[clip["id"], unprepared["id"]]})
                self.assertEqual(shared.status_code, 200)
                self.assertEqual(shared.json()["clips"][0]["overlay_title"]["text"], "НЕУДАЧНАЯ ПРАВКА")
                self.assertEqual(shared.json()["clips"][1]["overlay_title"]["text"], "СЮЖЕТ")
                undo = api.put(base, headers=headers, json={"clip_id":clip["id"], "restore":True})
                self.assertEqual(undo.json()["clips"][0]["appearance"], clip_style)
                sample = api.post(base+"/"+clip["id"]+"/sample", headers=headers, json={"appearance":preset})
                self.assertEqual(sample.status_code, 200, sample.text[:150] if sample.status_code != 200 else "")
                self.assertEqual(sample.headers["content-type"], "video/mp4")

    def test_caption_active_word_uses_its_own_color_until_end_of_speech(self):
        from pipeline.studio_appearance import Appearance, Captions
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root/"source.mp4"
            media.ffmpeg("-f", "lavfi", "-i", "color=c=gray:size=320x180:rate=30:duration=1",
                         "-c:v", "libx264", str(source))
            appearance = Appearance(captions=Captions(color="#FFFFFF", active="#22FF55", words=2, y=1350)).model_dump()
            def green_center(at):
                frame = root/"at.png"
                media.render(source, dict(start=0,end=1,camera_mode="off"), False, root, frame,
                             appearance=appearance, preview=True, frame_at=at,
                             timed_words=[{"text":"ОДИН","start":.05,"end":.40},
                                          {"text":"ДВА","start":.45,"end":.98}])
                with Image.open(frame) as im:
                    rgb = im.convert("RGB")
                    xs = [x for y in range(600,750) for x in range(120,380)
                          if (lambda p: p[1] > 180 and p[0] < 90 and p[2] < 130)(rgb.getpixel((x,y)))]
                    self.assertGreater(len(xs), 35)
                    return sum(xs)/len(xs)
            self.assertLess(green_center(.25), green_center(.96))
