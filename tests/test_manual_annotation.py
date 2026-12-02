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
    def test_translation_repairs_only_missing_lines_and_reuses_parts(self):
        from pipeline import manual_annotations as annotations, twitch_editor as editor

        class Provider:
            def __init__(self):
                self.calls = []

            def localize_manual_batch(self, indexed, story):
                self.calls.append([row["text"] for row in indexed])
                rows = [row for row in indexed if len(indexed) == 1 or row["index"] != 1]
                return annotations.Localization(lines=[
                    annotations.LocalizedLine(index=row["index"], russian="Точный перевод " + row["text"],
                                              role="streamer", emotion="neutral") for row in rows]), {"input": 1, "output": 1}

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            job = Jobs(root/"jobs", root/"out").create("", "translation")
            provider = Provider()
            transcript = [dict(start=i, end=i+.9, text=word) for i, word in enumerate(("first", "middle", "last"))]
            clip = {"manual_content": {"topic": "fixture"}}
            with patch.object(editor, "analysis_config", return_value=("Fixture", "test", True)):
                for _ in range(2):
                    script = job._manual_translation("source-key", transcript, clip, lambda: provider, None)
                    self.assertEqual([t.english for t in script.turns], ["first", "middle", "last"])
                    self.assertEqual([t.start for t in script.turns], [0., 1., 2.])
            self.assertEqual(provider.calls, [["first", "middle", "last"], ["middle"]])

    def test_rejected_local_validation_is_not_an_ambiguous_river_response(self):
        from pipeline import twitch_editor as editor
        from pipeline.highlight_trace import SelectionTrace
        from pipeline.twitch_river import RIVER_MODEL

        def reject():
            editor.record_remote("ai_dispatch", "started", projected_usd=.02)
            editor.record_remote("ai_attempt", "response", input_tokens=100, output_tokens=40)
            raise media.EditError("invalid received reply")

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            job = Jobs(root/"jobs", root/"out").create("", "river")
            trace = SelectionTrace(job.folder, "source", 10., "manual-script")
            with patch.object(editor, "analysis_config", return_value=("River", RIVER_MODEL, True)):
                with self.assertRaisesRegex(media.EditError, "invalid received reply"):
                    job._cloud_cache(["manual-title-v2"], editor.OverlayTitles, reject, trace=trace)
            self.assertIsNone(job.river_state.latest_uncommitted())
            self.assertGreater(job.river_state._read()["spent"], 0)

    def test_local_asr_exposes_review_coordinates_without_contacting_providers(self):
        from pipeline import twitch_editor as editor

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            job = Jobs(root/"jobs", root/"out").create("", "ASR")
            job.update(manual_mode=True, source_info={"audio": True},
                       clips=[dict(id="episode", selected=True, title="Эпизод", start=120., end=135.)])
            transcript = [dict(start=2.1, end=3.4, text="a game",
                               words=[dict(start=2.1, end=2.5, word="a", probability=.8),
                                      dict(start=2.55, end=3.4, word="game", probability=.4)],
                               alternatives=["again"])]
            result = ("cached", "fingerprint", {}, job.folder/"speech-cached.json", transcript, "other")
            with (patch.object(job, "_clip_speech", return_value=result),
                  patch.object(editor, "create_editor", side_effect=AssertionError("cloud called")),
                  patch.object(editor, "FishVoices", side_effect=AssertionError("Fish called"))):
                job.manual_asr()
            audio = job.read()["clips"][0]["local_asr"]
            self.assertEqual(audio["segments"], 1)
            self.assertEqual([(w["source_start"], w["source_end"]) for w in audio["warnings"]],
                             [(122.1, 123.4), (122.55, 123.4)])
            self.assertIn("again", audio["warnings"][0]["message"])

    def test_invalid_title_does_not_poison_cache_or_drop_requested_regeneration(self):
        from pipeline import twitch_editor as editor

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            job = Jobs(root/"jobs", root/"out").create("", "titles")
            clip = dict(id="episode", start=1., end=10., title="Эпизод",
                        manual_content={"topic": "Сохранение игры"}, regenerate_title=True,
                        overlay_title={"text": "Как работает сохранение", "bounds": [1., 10.]})
            bad = editor.OverlayTitles(variants=["Ты не поверишь", "Смотри до конца", "Это просто жесть"], reason="")
            good = editor.OverlayTitles(variants=["Зачем нужен отдельный сейв", "В какой момент сохранить игру",
                                                  "Когда решает старое сохранение"], reason="Хук")
            usage = {"input": 1, "output": 1}
            with self.assertRaisesRegex(media.EditError, "провайдера"):
                job._overlay_title(clip, None, [], job.folder, set())
            self.assertTrue(clip["regenerate_title"])
            with patch.object(editor, "create_editor") as create:
                provider = create.return_value
                provider.query.side_effect = [(bad, usage), (good, usage)]
                with self.assertRaises(media.EditError):
                    job._overlay_title(clip, provider, [], job.folder, set())
                self.assertTrue(clip["regenerate_title"])
                title = job._overlay_title(clip, provider, [], job.folder, set())
                self.assertEqual(title["variants"], good.variants)
                self.assertEqual(provider.query.call_count, 2)
                self.assertNotIn("regenerate_title", clip)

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
        export_errors = set()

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

            def review_translation(self, pairs):
                calls.append("review")
                return editor.TranslationReview(omissions=["0.10 с: уточните смысл первой реплики"]
                                                 if calls.count("review") == 1 else []), zero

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
            if not kwargs.get("preview") and clip["id"] in export_errors:
                raise media.EditError("FFmpeg fixture failure")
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
                checked = job.read()
                self.assertEqual(calls.count("review"), 12)
                self.assertIn("уточните смысл", checked["clips"][0]["speech_warnings"][0])
                self.assertFalse(checked["clips"][0]["speech_reviewed"])
                checked["clips"][0]["speech_reviewed"] = True
                job.update(clips=checked["clips"])
                job.preview()
                fourth = job.read()["clips"][3]["id"]
                export_errors.add(fourth)
                with self.assertRaises(media.EditError):
                    job.export()
                self.assertEqual(len(list(job.output.glob("*.mp4"))), 11)
                self.assertIn("FFmpeg fixture failure", job.read()["clips"][3]["manual_error"])
                export_errors.clear()
                job.export()
                totals = {key: calls.count(key) for key in set(calls)}
                self.assertEqual(totals, dict(content=12, translate=12, review=12, title=12, tts=12, preview=12, export=13))
                # A crash between publishing the media and writing the manifest must not rerender it.
                (job.output/"manifest.json").unlink()
                job.script()
                job.preview()
                job.export()
                self.assertEqual({key: calls.count(key) for key in set(calls)}, totals)
                published = {path.name: path.stat().st_ino for path in job.output.glob("*.mp4")}
                state = job.read()
                first = state["clips"][0]
                first["overlay_title"] = {**first["overlay_title"], "origin": "manual",
                                          "text": "Мой заголовок для первого эпизода"}
                job.update(clips=state["clips"])
                job.preview()
                job.export()
                updated = {path.name: path.stat().st_ino for path in job.output.glob("*.mp4")}
                self.assertEqual(set(updated) - set(published), {f"01-{first['id'][:8]}-v2.mp4"})
                self.assertEqual({name: updated[name] for name in published}, published)
                self.assertEqual(calls.count("preview"), totals["preview"] + 1)
                self.assertEqual(calls.count("export"), totals["export"] + 1)
                self.assertEqual(calls.count("title"), totals["title"])
            manifest = json.loads((job.output/"manifest.json").read_text())
            outputs = list(manifest["clips"].values())
            self.assertEqual([c["event_id"] for c in outputs], [e["id"] for e in original["events"]])
            self.assertEqual(len(list(job.output.glob("*.mp4"))), 13)
            self.assertEqual(manifest["versions"][first["id"]][0]["version"], 1)
            self.assertGreater(outputs[6]["duration"], 120)
            self.assertTrue(all(len(c["title"]["variants"]) == 3 for c in outputs))
            self.assertEqual(len({c["title"]["text"] for c in outputs}), 12)
            self.assertEqual(outputs[0]["title"]["text"], "Мой заголовок для первого эпизода")
            profile = editorial_preferences.Preferences(editorial_preferences.profile_path(jobs.root))
            self.assertEqual((profile.summary()["likes"], profile.summary()["dislikes"]), (12, 0))
class AutomaticManualRecoveryTests(unittest.TestCase):
    def test_saved_manual_translation_retries_legacy_tts_without_visual_search(self):
        from unittest.mock import patch
        from pipeline import asr_review, translation_coverage as coverage, dub_timing
        from pipeline.twitch_workflow import Jobs
        from pipeline import twitch_editor as editor

        class CachedEditor:
            def translation_stage(self, *args):
                raise AssertionError("Verified translation must come from the saved project")

            def close(self):
                pass

        with TemporaryDirectory() as folder:
            root = Path(folder)
            job = Jobs(root/"jobs", root/"outputs").create("", "Saved")
            rows = asr_review.SpeechRows([dict(start=0., end=2., text="This game works.")],
                                        dict(status="success", intervals=[], language="en"))
            block = coverage.source_blocks(["fingerprint", 0., 3.], rows)[0]
            block.update(translated_text="Эта игра работает.", adapted_text="Эта игра работает.",
                         speaker="unknown", emotion="neutral", coverage_status="human_verified",
                         timing_status="tts_review", dub_qa_version=dub_timing.QA_VERSION,
                         timing_reason="Previous TTS reading failed")
            clip = dict(id="clip", selected=True, title="Saved episode", start=0., end=3.,
                        translation_blocks=[block], turns=[])
            job.update(status="automating", source="source.mp4", source_info=dict(duration=3., audio=True),
                       manual_mode=True, automatic_mode="manual", dubbing=True, clips=[clip])
            job.source.touch()
            transcript = job.folder/"clip"/"speech.json"
            with (patch.object(job, "_clip_speech", return_value=("script", "fingerprint", {}, transcript, rows, "other")),
                  patch.object(job, "_manual_content", side_effect=AssertionError("Visual search forbidden")),
                  patch.object(editor, "create_editor", return_value=CachedEditor())):
                job.script()
            result = job.read()["clips"][0]
            self.assertTrue(result["scripted"])
            self.assertEqual(result["turns"][0]["voice_assignment"], "default")
            self.assertEqual((result["start"], result["end"]), (0., 3.))
