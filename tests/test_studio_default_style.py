import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from fastapi.testclient import TestClient
from pipeline.studio_appearance import PRESETS
from pipeline.twitch_web import create_app
from pipeline.twitch_workflow import Jobs


class StudioDefaultStyle(unittest.TestCase):
    def test_saved_style_defaults_and_explicit_choice(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            presets = root/"appearance-presets.json"
            with TestClient(create_app(Jobs(root, root/"outputs")), base_url="http://localhost") as client:
                def status():
                    return client.get("/api/status").json()

                def create(mode="highlights", **kwargs):
                    response = client.post("/api/jobs", json=dict(automatic_mode=mode, **kwargs),
                                           headers={"x-twitch-token":status()["token"]})
                    self.assertEqual(response.status_code, 200, response.text)
                    return response.json()

                initial = create()
                self.assertEqual(initial["appearance"], PRESETS["TikTok Yellow Bold"])
                style = dict(PRESETS["Чистый заголовок"], overlay_mode="subtitles_and_title")
                presets.write_text(json.dumps({"Гташка":style}))
                self.assertEqual(status()["default_preset"], "Гташка")
                for mode in ("highlights","stories","manual"):
                    job = create(mode)
                    self.assertEqual(job["appearance"],style)
                    self.assertEqual(job["appearance_preset"],"Гташка")
                    self.assertEqual(job["overlay_mode"],"subtitles_and_title")
                self.assertEqual(create(preset="TikTok Yellow Bold")["appearance"], initial["appearance"])
                self.assertEqual(client.get("/api/jobs/"+initial["id"]).json()["appearance"],initial["appearance"])
                presets.write_text(json.dumps({"гташка":initial["appearance"]}))
                self.assertEqual(create()["appearance_preset"],"гташка")

class TitleRecovery(unittest.TestCase):
    def test_untranslated_fallback(self):
        from pipeline.automation import needs_local_title
        state = dict(youtube_url="youtube", dubbing=True, overlay_mode="subtitles_and_title")
        title = dict(origin="fallback", text="Garage upgrades")
        clip = dict(overlay_title=title)
        self.assertTrue(needs_local_title(state, clip))
        self.assertFalse(needs_local_title(dict(state, recovery_cache_only=True), clip))
        title.update(origin="manual")
        self.assertFalse(needs_local_title(state, clip))
        title.update(origin="fallback", text="Где улучшить машину")
        self.assertFalse(needs_local_title(state, clip))

    def test_generated_promise_after_complete_chapter_name(self):
        from pipeline.automation import chapter_title
        clip = dict(title="Гонки на пляже", start=1, end=35)
        title = dict(origin="ai",bounds=[1,35],text="Гонки на пляже: победа без усилий")
        self.assertEqual(chapter_title(clip,title)["text"],clip["title"])
        manual = dict(title,origin="manual")
        self.assertEqual(chapter_title(clip,manual),manual)
        different = dict(title,text="Заезд на пляже: поворот на старте")
        self.assertEqual(chapter_title(clip,different),different)
