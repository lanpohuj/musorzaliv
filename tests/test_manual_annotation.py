import json
import unittest
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from fastapi.testclient import TestClient
from pipeline import twitch_media as media
from pipeline.speech_integrity import source_hash
from pipeline.twitch_web import create_app
from pipeline.twitch_workflow import Jobs


class ManualAnnotationTests(unittest.TestCase):
    def test_full_import_keeps_order_identity_and_boundaries_without_ai(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            jobs = Jobs(root/"jobs", root/"out")
            job = jobs.create("", "video")
            job.update(source="source.mp4", source_info=asdict(media.Media(981.146833, 1280, 720, True)),
                       status="source_ready")
            job.source.write_bytes(b"fixture")
            original = json.loads((Path(__file__).parent/"fixtures"/"manual-annotations-r3o.json").read_text())
            events = original["events"]
            pairs = [(row["start"], row["end"]) for row in events]
            data = {**original, "source_id": source_hash(job.source)}
            url = f"/api/jobs/{job.id}/manual-annotations"
            with (patch("pipeline.twitch_workflow.Job.analyze", side_effect=AssertionError("discovery called")),
                  TestClient(create_app(jobs), base_url="http://localhost") as client):
                headers = {"x-twitch-token": client.get("/api/status").json()["token"]}
                mismatch = client.post(url, headers=headers, json={"annotation": {**data, "source_id": "a"*64}})
                self.assertEqual(mismatch.status_code, 409, mismatch.text)
                self.assertIsNone(mismatch.json()["reference_match"])
                other = jobs.create("", "original")
                other.update(source="source.mp4", source_info=job.read()["source_info"], status="source_ready")
                other.source.write_bytes(b"original fixture")
                mismatched = {**data, "source_id": source_hash(other.source)}
                with patch.object(media, "compare_video_samples", return_value=False):
                    denied = client.post(url, headers=headers, json={"annotation": mismatched,
                                         "confirmed_source_id": data["source_id"]})
                    self.assertEqual(denied.status_code, 400, denied.text)
                with patch.object(media, "compare_video_samples", return_value=True):
                    offered = client.post(url, headers=headers, json={"annotation": mismatched})
                    self.assertEqual(offered.status_code, 409, offered.text)
                    self.assertTrue(offered.json()["reference_match"])
                response = client.post(url, headers=headers, json={"annotation": data})
                self.assertEqual(response.status_code, 200, response.text)
                state = response.json()
                self.assertEqual(state["status"], "review")
                self.assertEqual([(clip["start"], clip["end"]) for clip in state["clips"]], pairs)
                self.assertEqual([clip["annotation_event_id"] for clip in state["clips"]], [x["id"] for x in events])
                self.assertTrue(all(clip["selected"] for clip in state["clips"]))
                self.assertEqual(state["overlay_mode"], "title_only")
                self.assertTrue(state["dubbing"])
                self.assertEqual(json.loads((job.folder/"manual-annotations.json").read_text()), data)
                self.assertEqual(client.post(url, headers=headers, json={"annotation": data}).json()["id"], job.id)
                self.assertEqual(client.post(f"/api/jobs/{job.id}/action", headers=headers,
                                             json={"action": "script", "clips": []}).status_code, 400)
                self.assertEqual(client.post(f"/api/jobs/{job.id}/action", headers=headers,
                                             json={"action": "analyze"}).status_code, 400)
                self.assertEqual(client.get("/api/editorial/preferences", headers=headers).json()["likes"], 12)

    def test_twelve_item_batch_reuses_translation_preview_and_manifest(self):
        from pipeline import editorial_preferences, manual_annotations as m, twitch_editor as editor

        zero = {"input": 0, "output": 0}
        calls = []

        class Provider:
            model = "fixture"
            def describe_manual_episode(self, *args):
                calls.append("content")
                return m.EpisodeContent(opening="Начало", topic="Тема", sequence=["Действие"],
                                        spoken_context="Контекст", payoff="Итог", emotions=["Интерес"],
                                        intrigue="Вопрос", visual_evidence=["Кадр"], speaker_observations="Рассказчик"), zero

            def localize_manual_batch(self, indexed, story):
                calls.append("translate")
                return m.Localization(lines=[m.LocalizedLine(index=row["index"], russian="Хорошая история.",
                                      role="streamer", emotion="neutral") for row in indexed]), zero

            def query(self, prompt, schema):
                calls.append("title")
                n = calls.count("title")
                return editor.OverlayTitles(variants=[f"Почему это сработало {n}", f"Где произошёл поворот {n}",
                                                       f"Зачем он это сделал {n}"], reason="Точный хук"), zero

            def close(self):
                pass

        class Speech:
            def provenance(self, *args):
                return {"language": None}

            def from_video(self, source, work, has_audio, **kwargs):
                return [{"start": .1, "end": 2., "text": "A good story."}]

        class Fish:
            def close(self):
                pass

        def dub(turn, voice, work, *args, **kwargs):
            calls.append("tts")
            path = work / "turn.wav"
            path.write_bytes(b"test")
            return path, {**turn, "tts_seconds": 1.3}, []

        def render(source, clip, has_audio, work, target, **kwargs):
            calls.append("preview" if kwargs.get("preview") else "export")
            self.assertEqual(kwargs["cues"], [])
            self.assertTrue(kwargs["preserve_frame"])
            self.assertTrue(kwargs["voice"].is_file())
            target.write_bytes(b"fixture MP4")
            return media.frames(clip["end"]-clip["start"])/media.FPS

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            jobs = Jobs(root/"jobs", root/"out")
            job = jobs.create("", "video")
            job.update(source="source.mp4", source_info=asdict(media.Media(981.146833, 1280, 720, True)),
                       status="source_ready")
            job.source.write_bytes(b"fixture")
            original = json.loads((Path(__file__).parent/"fixtures"/"manual-annotations-r3o.json").read_text())
            with TestClient(create_app(jobs), base_url="http://localhost") as client:
                headers = {"x-twitch-token": client.get("/api/status").json()["token"]}
                annotated = client.post(f"/api/jobs/{job.id}/manual-annotations", headers=headers,
                                        json={"annotation": {**original, "source_id": source_hash(job.source)}})
                self.assertEqual(annotated.status_code, 200, annotated.text)
            job.update(voices={"streamer": "a"*32, "guest": "b"*32})

            def voice_track(parts, duration, target):
                target.write_bytes(b"mix")

            with (patch.object(editor, "analysis_config", return_value=("Fixture", "test", True)),
                  patch.object(editor, "create_editor", side_effect=Provider),
                  patch.object(editor, "LocalSpeech", side_effect=Speech),
                  patch.object(editor, "FishVoices", side_effect=Fish),
                  patch.object(editor, "dub_turn", side_effect=dub),
                  patch.object(media, "cloud_window"), patch.object(media, "voice_track", side_effect=voice_track),
                  patch.object(media, "render", side_effect=render), patch.object(media, "verify_export"),
                  patch.object(media, "measure_dub_sync", return_value=[])):
                job.script()
                job.preview()
                job.export()
                totals = {key: calls.count(key) for key in set(calls)}
                self.assertEqual(totals, dict(content=12, translate=12, title=12, tts=12, preview=12, export=12))
                # A crash between publishing the media and writing the manifest must not rerender it.
                (job.output/"manifest.json").unlink()
                job.script()
                job.preview()
                job.export()
                self.assertEqual({key: calls.count(key) for key in set(calls)}, totals)
            manifest = json.loads((job.output/"manifest.json").read_text())
            outputs = list(manifest["clips"].values())
            self.assertEqual([c["event_id"] for c in outputs], [e["id"] for e in original["events"]])
            self.assertEqual(len(list(job.output.glob("*.mp4"))), 12)
            self.assertGreater(outputs[6]["duration"], 120)
            self.assertTrue(all(len(c["title"]["variants"]) == 3 for c in outputs))
            self.assertEqual(len({c["title"]["text"] for c in outputs}), 12)
            profile = editorial_preferences.Preferences(editorial_preferences.profile_path(jobs.root))
            self.assertEqual((profile.summary()["likes"], profile.summary()["dislikes"]), (12, 0))
