import unittest

from pipeline import twitch_editor as editor
from pipeline.twitch_web import ClipEdit, edited_clips


class StoryCurationTests(unittest.TestCase):
    def test_edit_long_clip_beyond_reference_and_old_peak(self):
        original = dict(id="a", title="Explanation", start=244.46, peak=250, end=277.94,
                        reference_start=239.46, reference_end=282.94, turns=[], scripted=True)
        state = dict(clips=[original], source_info={"duration": 981.146833}, dubbing=False)
        edit = ClipEdit(id="a", selected=True, start=300, end=470)
        result = edited_clips(state, [edit], "preview")[0]
        self.assertEqual((result["start"], result["end"], result["peak"]), (300, 470, 385))
        self.assertFalse(result["scripted"])

    def test_story_context_can_contain_a_late_payoff(self):
        from pipeline.story_analysis import context_window
        seed = {"start": 119, "peak": 129, "end": 140}
        start, end = context_window(seed, 300, [], expand="after")
        self.assertLessEqual(start, 119)
        self.assertGreaterEqual(end, 225)

    def test_conventional_llm_threshold_does_not_delete_candidate(self):
        from pipeline.story_analysis import candidate_library
        seed = dict(candidate_id="candidate", start=20, peak=41, end=83, evidence="Visual consequence", reason="Hook")
        library = candidate_library([seed], {"candidate": {"item": None, "rejection": "opening"}}, [], {}, {})
        self.assertEqual(library[0]["status"], "rejected")
        self.assertEqual((library[0]["source_start"], library[0]["source_end"]), (20, 83))

    def test_semantic_beats_and_sentence_edges(self):
        from pipeline.story_analysis import StoryEdit, checked_story

        seed = dict(start=119, peak=129, end=140, kind="story")
        values = dict(publish=True, context_start=16.5, hook_at=18, event_start=22, development_at=40,
                      climax_at=144, action_end=150, reaction_at=153, end_at=155,
                      title="The late payoff", hook="Prediction", setup="What is at stake",
                      development="Several attempts", payoff="Punchline", ending="Reaction",
                      audio_evidence="A complete punchline", video_evidence="", confidence=90, score=84,
                      reason="Prediction pays off", duration_explanation="The follow-up establishes the outcome.",
                      needs_context="none")
        speech = [dict(start=15, end=18, text="Complete setup"), dict(start=153, end=156, text="Complete reaction")]
        item = checked_story(StoryEdit(**values), 100, 270, seed, speech)
        self.assertEqual((item["start"], item["peak"], item["end"]), (115, 244, 256))
        self.assertEqual(item["story"]["reaction_at"], 253)
        self.assertIsNone(checked_story(StoryEdit(**{**values, "duration_explanation": ""}), 100, 270, seed, speech))
        self.assertIsNone(checked_story(StoryEdit(**{**values, "reaction_at": 160}), 100, 270, seed, speech))

    def test_structural_marker_without_observed_story_is_not_a_proposal(self):
        from pipeline.story_analysis import marker_proposals

        timeline = dict(markers=[dict(at=8, text="Mistake #4", origin="screen")], scenes=[], speech=[])
        self.assertEqual(list(marker_proposals(timeline, [], 90, editor.stable_id)), [])
        timeline["speech"] = [dict(start=9, end=12, text="Setup"), dict(start=48, end=52, text="Outcome")]
        rows = list(marker_proposals(timeline, [], 90, editor.stable_id))
        self.assertEqual([(row["start"], row["peak"], row["end"]) for row in rows], [(8, 48, 90)])

    def test_http_restore_merge_split_and_save_long_clip(self):
        from dataclasses import asdict
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from fastapi.testclient import TestClient

        from pipeline import twitch_media as media
        from pipeline.twitch_web import create_app
        from pipeline.twitch_workflow import Jobs

        with TemporaryDirectory() as directory:
            root = Path(directory)
            manager = Jobs(root/"jobs", root/"outputs")
            job = manager.create("", "Story", dubbing=False)
            source = job.folder/"source.mp4"
            media.ffmpeg("-f", "lavfi", "-i", "testsrc2=size=96x54:rate=2", "-t", "190", "-c:v", "libx264", str(source))
            seed = dict(candidate_id="story", start=10, end=70, peak=60, title="Rejected but reviewable",
                        kind="story", evidence="Consequence", reason="Setup", status="rejected", score=61)
            job.update(source=source.name, source_info=asdict(media.probe(source)), status="review",
                       candidate_library=[seed])
            path = "/api/jobs/" + job.id

            with TestClient(create_app(manager), base_url="http://localhost") as client:
                headers = {"x-twitch-token": client.get("/api/status").json()["token"]}
                self.assertEqual(client.get(path+"/source", headers={"Range": "bytes=0-31"}).status_code, 206)
                self.assertEqual(client.get(path).json()["candidate_library"][0]["status"], "rejected")

                def curate(action, *, clips=None, status=200, **options):
                    if clips is None:
                        clips = job.read()["clips"]
                    response = client.post(path+"/curation", headers=headers,
                                           json=dict(action=action, clips=clips, **options))
                    self.assertEqual(response.status_code, status, response.text)
                    return response.json()

                first = curate("restore", ids=["story"])["clips"][0]
                second = curate("add", start=85, end=155, title="Another scene")["clips"][1]
                merged = curate("merge", ids=[first["id"], second["id"]])["clips"][0]
                self.assertEqual((merged["start"], merged["end"]), (10, 155))
                status = curate("save", clips=[dict(merged, start=2, end=182)])
                self.assertEqual(status["clips"][0]["end"]-status["clips"][0]["start"], 180)
                self.assertEqual(job.read()["clips"][0]["end"], 182)
                curate("save", clips=[dict(merged, start=2, end=183)], status=400)
                parts = curate("split", ids=[merged["id"]], start=90)["clips"]
                self.assertEqual([(c["start"], c["end"]) for c in parts], [(2, 90), (90, 182)])
                self.assertEqual(client.get(path).json()["candidate_library"][0]["status"], "rejected")

    def test_story_workflow_expands_across_scan_windows_and_keeps_rejections(self):
        from dataclasses import asdict
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch

        from pipeline import story_analysis, twitch_media as media
        from pipeline.twitch_workflow import Jobs

        usage = dict(input=0, output=0)
        calls = []

        class Provider:
            provider = "Fixture"

            def scan(self, _video, duration, **_):
                calls.append(("scan", duration))
                events = []
                if duration == 150:
                    specs = [(30, 40, 60, "silent"), (116, 129, 142, "late"), (117, 131, 144, "nearby")]
                    for start, peak, end, title in specs:
                        events.append(editor.Event(start=start, peak=peak, end=end, title=title, kind="story",
                                                   evidence=title, reason="setup", hook=70, payoff=80,
                                                   standalone=85, energy=80))
                return editor.Scan(events=events), usage

            def edit_story(self, _video, _speech, duration, seed, _cues):
                title = seed["title"]
                calls.append((title, duration))
                late = title == "late"
                probe_again = late and duration < 100
                ending = 105 if late and not probe_again else 27 if title == "nearby" else 29
                payoff = 91 if late and not probe_again else 22
                return story_analysis.StoryEdit(publish=False, context_start=1, hook_at=2,
                                               event_start=3, development_at=8, climax_at=payoff,
                                               action_end=payoff+2, reaction_at=payoff+3, end_at=ending,
                                               title=title, hook="hook", setup="setup", development="action",
                                               payoff=title, ending="reaction", audio_evidence="",
                                               video_evidence="visible result", confidence=80, score=82,
                                               reason="editorial decision", duration_explanation="",
                                               needs_context="after" if probe_again else "none"), usage

            def verify_story(self, _video, _speech, duration):
                calls.append(("verify", duration))
                return editor.OpeningReview(publish=duration != 26, hook_at=1, payoff_at=duration-5,
                                            opening="setup", payoff="result", novelty=0), usage

            def close(self):
                pass

        with TemporaryDirectory() as directory:
            root = Path(directory)
            manager = Jobs(root/"jobs", root/"outputs")
            job = manager.create("", "Fixtures", dubbing=False)
            source = job.folder/"source.mp4"
            media.ffmpeg("-f", "lavfi", "-i", "color=c=red:size=96x54:rate=3", "-t", "245",
                         "-c:v", "libx264", str(source))
            job.update(source=source.name, source_info=asdict(media.probe(source)), status="source_ready")
            with patch.object(editor, "create_editor", side_effect=Provider):
                job.analyze()
                state = job.read()
                first = len(calls)
                self.assertEqual(state["status"], "review")
                self.assertEqual({row["title"]: row["status"] for row in state["candidate_library"]},
                                 {"silent": "recommended", "late": "recommended", "nearby": "rejected"})
                late = next(row for row in state["clips"] if row["title"] == "late")
                self.assertEqual(late["end"]-late["start"], 104)
                self.assertGreater(late["end"], 150)
                self.assertEqual(sum(name == "late" for name, _ in calls), 2)
                job.analyze()
                self.assertEqual(len(calls), first)

    def test_call_to_action_only_is_never_a_payoff(self):
        from pipeline.story_analysis import promotional_payoff

        self.assertTrue(promotional_payoff("Посмотреть рекомендуемое видео прямо сейчас.",
                                           "Make sure to watch this video right here."))
        self.assertFalse(promotional_payoff("The code pays off when the door opens.",
                                            "The door opens, then they say to watch this video."))
