import tempfile
import unittest
from pathlib import Path


def example(i, vote, topic, **patch):
    return dict(source_id=f"{i:064x}", episode_id="a", genre="gameplay", kind="play",
                title=topic, hook=topic, payoff=topic, vote=vote) | patch


class EditorialPreferencesTests(unittest.TestCase):
    def test_persistence_portable_and_independent_bookmark(self):
        from pipeline.editorial_preferences import Preferences, Feedback
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"profile.sqlite3"
            item = Feedback(**example(1, "like", "quiet joke", ai_bounds=(20, 45),
                                      edited_bounds=(10, 85), saved=True, reasons=["humor"]))
            Preferences(path).put(item)
            reopened = Preferences(path)
            self.assertEqual(reopened.rows(), [item])
            clone = Preferences(Path(tmp)/"copy.sqlite3")
            clone.import_data(reopened.export_data())
            self.assertEqual(clone.rows(), [item])
            clone.put(Feedback(**example(2, None, "pending", saved=True)))
            self.assertEqual(clone.summary()["dislikes"], 0)

    def test_ranks_unseen_videos_and_preserves_membership(self):
        from pipeline.editorial_preferences import PreferenceModel, Feedback
        rows = [Feedback(**example(i, "like", "quiet joke twist")) for i in (1, 2, 3)]
        rows += [Feedback(**example(i, "dislike", "routine combat grinding")) for i in (4, 5, 6)]
        options = [dict(id="grind", kind="play", title="routine combat grinding", score=72),
                   dict(id="new", kind="story", title="unknown puzzle", score=71),
                   dict(id="joke", kind="play", title="quiet joke twist", score=70)]
        self.assertEqual([c["id"] for c in PreferenceModel(rows[:2]).rank(options)], ["grind", "new", "joke"])
        model = PreferenceModel(rows)
        self.assertEqual([c["id"] for c in model.rank(options)], ["joke", "new", "grind"])
        self.assertEqual(set(c["id"] for c in model.rank(options)), {"grind", "new", "joke"})
        self.assertFalse(PreferenceModel(rows, excluded_source=rows[0].source_id).active)

    def test_start_and_end_are_learned_separately(self):
        from pipeline.editorial_preferences import Feedback, PreferenceModel
        rows = [Feedback(**example(i, None, "quiet joke", ai_bounds=(20, 45), edited_bounds=(10, 85)))
                for i in (1, 2, 3)]
        self.assertEqual(PreferenceModel(rows[:2]).context_padding("gameplay", "play"), (0, 0))
        before, after = PreferenceModel(rows).context_padding("gameplay", "play")
        self.assertGreater(before, 0)
        self.assertGreater(after, before)
        self.assertEqual(PreferenceModel(rows, excluded_source=rows[0].source_id).context_padding("gameplay", "play"), (0, 0))

    def test_http_feedback_keeps_initial_ai_bounds_and_survives_restart(self):
        from fastapi.testclient import TestClient
        from pipeline.twitch_web import create_app
        from pipeline.twitch_workflow import Jobs

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manager = Jobs(root/"jobs", root/"out")
            job = manager.create("", "Fixture", dubbing=False)
            clip = dict(id="a", candidate_id="episode", kind="story", title="An explanation",
                        start=20., end=45., peak=25., reference_start=15, reference_end=50,
                        selected=True, scripted=False, turns=[], score=77,
                        story={"hook": "A prediction", "payoff": "It happened"})
            (job.folder/"source.mp4").write_bytes(b"source fingerprint fixture")
            job.update(source="source.mp4", source_info={"duration": 90}, status="review", clips=[clip],
                       editorial_algorithm="studio-story-test")
            path = f"/api/jobs/{job.id}"
            with TestClient(create_app(manager), base_url="http://localhost") as client:
                self.assertEqual(client.get("/api/editorial/export").status_code, 403)
                headers = {"x-twitch-token": client.get("/api/status").json()["token"]}
                edit = client.put(path+"/editorial-genre", headers=headers, json={"genre": "guide"})
                self.assertEqual(edit.status_code, 200, edit.text)
                vote = client.put(path+"/feedback/episode", headers=headers,
                                  json={"vote": "like", "reasons": ["useful"]})
                self.assertEqual(vote.status_code, 200, vote.text)
                save = client.put(path+"/feedback/episode", headers=headers,
                                  json={"saved": True, "corrected_title": "Заголовок редактора"})
                self.assertEqual(save.json()["vote"], "like")
                self.assertEqual(job.read()["clips"][0]["overlay_title"]["text"], "Заголовок редактора")
                changed = client.post(path+"/curation", headers=headers,
                                      json={"action": "save", "clips": [{**clip, "start": 10, "end": 85}]})
                self.assertEqual(changed.status_code, 200, changed.text)
            fresh = Jobs(root/"jobs", root/"out")
            with TestClient(create_app(fresh), base_url="http://localhost") as client:
                headers = {"x-twitch-token": client.get("/api/status").json()["token"]}
                item = client.get(path).json()["feedback"]["episode"]
                self.assertEqual(item["ai_bounds"], [20, 45])
                self.assertEqual(item["edited_bounds"], [10, 85])
                self.assertEqual(item["reasons"], ["useful"])
                self.assertEqual(item["corrected_title"], "Заголовок редактора")
                self.assertEqual(item["algorithm"], "studio-story-test")
                self.assertEqual(item["ai_score"], 77)
                self.assertEqual(item["genre"], "guide")
                self.assertTrue(item["saved"])
                archive = client.get("/api/editorial/export", headers=headers).json()
                self.assertEqual(client.post("/api/editorial/import", headers=headers, json=archive).json(), {"imported": 0})
                self.assertEqual(client.post("/api/editorial/import", headers=headers, json={"bad": True}).status_code, 400)
                summary = client.put("/api/editorial/preferences", headers=headers,
                                     json={"enabled": False, "ai_examples": False}).json()
                self.assertEqual((summary["likes"], summary["dislikes"], summary["boundary_examples"]), (1, 0, 1))
                self.assertFalse(summary["settings"]["enabled"])

    def test_cloud_examples_are_categorical_and_holdout_metric_does_not_leak(self):
        from pipeline.editorial_preferences import Feedback, PreferenceModel
        from tools.evaluate_editorial_preferences import evaluate

        rows = []
        for video in range(1, 5):
            rows.extend([Feedback(**example(video, "like", "quiet joke twist", reasons=["humor"],
                                           ai_score=70, episode_id="liked")),
                         Feedback(**example(video, "dislike", "routine combat grinding", reasons=["bored"],
                                           ai_score=72, episode_id="disliked"))])
        unseen = PreferenceModel(rows, excluded_source=rows[0].source_id)
        cues = unseen.examples([{"title": "quiet joke twist", "kind": "play"}], "gameplay")
        self.assertTrue(cues)
        self.assertTrue(all(set(row) == {"vote", "kind", "traits", "genre"} for row in cues))
        report = evaluate(rows, 1)
        self.assertEqual(report["eligible_videos"], 4)
        self.assertEqual((report["average_baseline"], report["average_personalized"]), (0., 1.))
        self.assertTrue(all(fold["unchanged_membership"] for fold in report["folds"]))

    def test_opt_in_ai_rerank_contract_keeps_indices_and_anonymous_context(self):
        from unittest.mock import Mock
        from pipeline import twitch_editor as editor
        from pipeline.editorial_preferences import Feedback, PreferenceModel

        rows = [Feedback(**example(i, "like" if i < 4 else "dislike", "A private funny joke"))
                for i in range(1, 7)]
        model = PreferenceModel(rows)
        candidates = [{"title": "A funny joke", "kind": "play", "score": 68}]
        examples = model.examples(candidates, "gameplay")
        self.assertTrue(examples)
        provider = editor.EditingModel()
        provider.query = Mock(return_value=(editor.Nominations(indices=[0]), {"input": 0, "output": 0}))
        result, _ = provider.editorial_rerank(candidates, examples)
        self.assertEqual(result.indices, [0])
        prompt, schema = provider.query.call_args.args
        self.assertIn("Return all indices", prompt)
        self.assertNotIn("private", prompt)
        self.assertNotIn("source_id", prompt)
        self.assertIs(schema, editor.Nominations)
        self.assertFalse(PreferenceModel(rows, enabled=False).examples(candidates, "gameplay"))
