import unittest
from pipeline import translation_coverage as coverage


class SceneEdit(unittest.TestCase):
    def test_fragment_with_pause(self):
        rows = [dict(text=text, start=i*.7, end=i*.45+.45, speaker="guest",
                     timing_evidence="word_evidence_fusion_v1")
                for i,text in enumerate(["That was", "not", "my decision."])]
        self.assertEqual([b["source_text"] for b in coverage.source_blocks([], rows)],
                         ["That was not my decision."])
        rows[1]["speaker"] = "streamer"
        self.assertEqual(len(coverage.source_blocks([], rows)), 3)

    def test_independent_scene(self):
        from pipeline.scene_edit import scenes
        texts = ["Oh!", "Let's talk about the race. There are two possible winners. First is Tom.",
                 "The second is Mike. Both have a real chance.", "No!"]
        blocks = [dict(source_start=i*10,source_end=i*10+9,source_text=t) for i,t in enumerate(texts)]
        self.assertEqual(list(scenes(blocks)), [(1, 3)])
        blocks[2]["source_text"] = "The second is"
        self.assertEqual(list(scenes(blocks)), [])

    def test_background_requires_context(self):
        from pipeline.scene_edit import incidental
        event = dict(source_start=15, source_end=16, alternatives=["Oh!"])
        self.assertTrue(incidental([event], [(10,20)], True))
        self.assertFalse(incidental([event], [(10,20)], False))
        self.assertFalse(incidental([event], [(16,20)], True))
        self.assertFalse(incidental([dict(event, alternatives=["Oh", "No!"])], [(10,20)], True))
        self.assertFalse(incidental([dict(event, alternatives=[])], [(10,20)], True))

    def test_youtube_form_does_not_force_review(self):
        import subprocess
        from pathlib import Path
        js = Path("web_twitch/studio.js").read_text().split("function newOptions",1)[1].split("\n}",1)[0]
        program = """let opt=false;
        const $=id=>({value:id==='new-mode'?'stories':'',checked:id==='new-review'?opt:true});
        function newOptions""" + js + """
        }
        if(newOptions(true).review_before_preparation || !newOptions(false).review_before_preparation)throw Error();
        opt=true;
        if(!newOptions(true).review_before_preparation)throw Error();
        """
        subprocess.run(["node","-e",program],check=True)

    def test_scene_needs_both_translation_and_audit(self):
        from pipeline.scene_edit import scenes
        blocks = [dict(source_text=t, coverage_status="equivalent", translation_boundary=b,
                       audit_boundary=b) for t,b in [
            ("My sister missed the last bus home.", "setup"),
            ("She started walking in the rain.", "inside"),
            ("The driver came back just for her.", "resolution")]]
        self.assertEqual(list(scenes(blocks)), [(0,3)])
        blocks[-1]["audit_boundary"] = "inside"
        self.assertFalse(list(scenes(blocks)))

    def test_fragment_is_deferred_without_waiving_meaning(self):
        from pipeline.translation_coverage import dependent_fragment
        self.assertTrue(dependent_fragment(dict(source_text="not", adapted_text="не")))
        self.assertTrue(dependent_fragment(dict(source_text="and", adapted_text="и")))
        self.assertFalse(dependent_fragment(dict(source_text="No!", adapted_text="Нет!")))
        self.assertFalse(dependent_fragment(dict(source_text="Not now!", adapted_text="Не сейчас!")))
        self.assertFalse(dependent_fragment(dict(source_text="Stop!", adapted_text="Стой!")))

    def test_automatic_scene_review_is_source_relative_and_retains_conflicts(self):
        from pipeline.scene_edit import review_background
        from pipeline.asr_review import SpeechRows
        rows = [dict(start=0.,end=4.,text="There are two options. Here is the first one."),
                dict(start=7.,end=11.,text="The second one is much more expensive.")]
        event = dict(source_start=105.,source_end=106.,reason="unconfirmed_retry", alternatives=["Oh!"])
        failure = dict(event, reason="recognizer_error")
        original = SpeechRows(rows, dict(intervals=[event],language="en"))
        original.cache_name="source"
        result = review_background(original,100.)
        self.assertEqual(result.review["intervals"], [])
        self.assertEqual(result.review["background_events"],[event])
        self.assertEqual(original.review["intervals"],[event])
        for conflict in [failure,dict(event,alternatives=["not"]),dict(event,source_end=108.)]:
            original.review["intervals"]=[event,conflict]
            self.assertIs(review_background(original,100.),original)

    def test_bad_provider_reply_preserves_neighbors_and_charge_guards(self):
        from concurrent.futures import Future
        from pipeline.twitch_river import InvalidRiverResponse
        from pipeline.river_analysis_state import RiverUnavailable
        from pipeline.twitch_workflow import candidate_result
        from pipeline.story_analysis import candidate_library
        fail, valid, paused = Future(), Future(), Future()
        fail.set_exception(InvalidRiverResponse("Incomplete"))
        paused.set_exception(RiverUnavailable(429))
        valid.set_result(({"title":"Valid"}, {"input":1,"output":2}, None))
        item, usage, reason = candidate_result(fail)
        self.assertIsNone(item)
        self.assertEqual("provider_error",reason)
        self.assertEqual(candidate_result(valid),valid.result())
        with self.assertRaises(RiverUnavailable):
            candidate_result(paused)
        row = candidate_library([dict(candidate_id="x",start=0,end=8)],
                                {"x":dict(item=None,rejection=reason)},[],{},{} )[0]
        self.assertEqual(row["status"], "reserve")
        self.assertIn("сервис",row["review_reason"])

    def test_reaction_covers_its_original_decoder_window_only(self):
        from pipeline.scene_edit import incidental
        reaction = dict(source_start=5.2, source_end=6., context_bounds=[5.,6.],
                        context_alternative="Ow.", origin="gap_second_read")
        prefix = dict(source_start=5.,source_end=5.2,reason="unconfirmed_retry")
        self.assertTrue(incidental([prefix, reaction], [(4.,7.)], True))
        self.assertFalse(incidental([dict(prefix,source_start=4.9),reaction], [(4.,7.)], True))

    def test_protect_production_only_when_user_budget_would_run_out(self):
        from pipeline.automation import production_forecast
        entries = [{"operation":"StoryEdit", "usd":.03}, {"operation":"OpeningReview","usd":.02}]
        self.assertTrue(production_forecast(.2,entries,1,4,60,.001)["defer"])
        self.assertFalse(production_forecast(.5,entries,1,4,60,.001)["defer"])
        self.assertFalse(production_forecast(None,entries,1,4,60,.001)["defer"])
        self.assertFalse(production_forecast(.2,entries,1,4,0,.001)["defer"])

    def test_only_archived_candidate_failure_can_be_set_aside(self):
        from pipeline.twitch_workflow import spent_review
        p = dict(operation="story-verify-v1", recovered_from="receipt", cache_id="key")
        self.assertTrue(spent_review(p))
        self.assertFalse(spent_review(dict(p, operation="full")))
        self.assertFalse(spent_review(dict(p, recovered_from=None)))

    def test_same_verified_export_with_different_focus_peaks(self):
        from pipeline.twitch_editor import deduplicate
        a = dict(start=10., end=48., peak=20., title="The door", score=82,
                 story=dict(exact_review=dict(publish=True, hook_at=0., payoff_at=10.)))
        b = dict(a, peak=20.42, title="The key", score=77,
                 story=dict(exact_review=dict(publish=True, hook_at=0., payoff_at=10.35)))
        self.assertEqual(deduplicate([a,b]), [a])
        b["story"]["exact_review"]["payoff_at"] = 31.
        self.assertEqual(deduplicate([a,b]), [a,b])

    def test_clean_opening_before_exact_review(self):
        from pipeline.story_analysis import clean_opening
        rows = [dict(start=i*4, end=i*4+4, text=t) for i,t in enumerate(
            ["We picked up a gold", "watch and left.", "Next we found the key."])]
        item = dict(start=4, end=29, story=dict(hook_at=9, event_start=10, context_start=4))
        revised = clean_opening(item, rows)
        self.assertEqual(revised["start"], 8)
        self.assertEqual(revised["story"]["context_start"], 8)
        self.assertEqual(item["start"], 4)
        for key in ("event_start", "hook_at"):
            protected = dict(item, story={**item["story"], key:6})
            self.assertEqual(clean_opening(protected, rows), protected)
        rows[0]["text"] += "."
        self.assertEqual(clean_opening(item, rows), item)

    def test_no_extended_join_across_topic_change(self):
        rows = [dict(text="a white shirt and", start=0, end=1),
                dict(text="next we have another story", start=1.45, end=3)]
        self.assertEqual(len(coverage.source_blocks([], rows)), 2)

    def test_source_boundaries_before_review(self):
        from pipeline.story_analysis import full_lines
        rows = [dict(start=0, end=3), dict(start=32, end=36)]
        item = dict(start=1, end=34, story=dict(hook_at=5))
        cut = full_lines(item, rows, 40)
        self.assertEqual((cut["start"],cut["end"]), (0,36))
        self.assertEqual(cut["story"]["end_at"],36)
        self.assertEqual(full_lines(item, rows, 35), item)
        item["story"]["hook_at"] = 9
        self.assertEqual(full_lines(item, rows, 40), item)

    def test_rejection_reason_beats_plan_praise(self):
        from pipeline.story_analysis import candidate_library
        seed = dict(start=1, end=2, candidate_id="a")
        for code in ("context", None):
            rows = candidate_library([seed], {"a":dict(rejection=code)}, [], {}, {"a":dict(reason="Great")})
            self.assertNotEqual(rows[0]["review_reason"], "Great")

    def test_scene_needs_complete_unchanged_source(self):
        from pipeline.scene_edit import matches_transcript
        blocks = [dict(source_text="I did not leave.", coverage_status="equivalent")]
        self.assertTrue(matches_transcript(blocks, [dict(text="I did not"), dict(text="leave.")]))
        self.assertFalse(matches_transcript(blocks, [dict(text="I did leave.")]))
        self.assertFalse(matches_transcript([dict(blocks[0], coverage_status="pending")],
                                            [dict(text="I did not leave.")]))

    def test_recut_existing_verified_edit_only_at_complete_block(self):
        from pipeline.scene_edit import opening_blocks
        rows = [dict(start=i*4, end=i*4+4, text=t) for i,t in enumerate(
            ["We picked up a gold", "watch and left.", "Next we found the key."])]
        blocks = [dict(source_start=0,source_end=4),dict(source_start=4,source_end=25)]
        item = dict(start=4, end=29, translation_blocks=blocks,
                    story=dict(hook_at=9, event_start=10, context_start=4, exact_review=dict(publish=True)))
        self.assertEqual(opening_blocks(item, rows), blocks[1:])
        blocks[1]["source_start"] = 5
        self.assertFalse(opening_blocks(item, rows))
        item["story"] = {}
        self.assertFalse(opening_blocks(item, rows))

    def test_scene_action_includes_verified_original_and_keeps_done(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from unittest.mock import patch
        from pipeline import automation, twitch_editor
        from pipeline.twitch_workflow import Job
        with TemporaryDirectory() as root:
            job = Job(Path(root), Path(root)/"out")
            twitch_editor.write_json(job.record, dict(auto_stage="scenes", previous="done",
                prepare_focus_ids=["a"], studio_finalize=True, clips=[dict(id="a")], files=["a.mp4"]))
            with patch.object(automation, "current_batch_export", return_value=True), \
                    patch("pipeline.scene_edit.publish", return_value=[]) as publish:
                automation.run(job)
            self.assertEqual(publish.call_args.args[1], ["a"])
            self.assertEqual(job.read()["status"], "done")
            job.update(auto_stage="scenes", prepare_focus_ids=["a"], auto_issues=[dict(id="b")])
            with patch("pipeline.scene_edit.publish", return_value=[]):
                automation.run(job)
            self.assertEqual(job.read()["status"], "review")
            self.assertEqual(job.read()["production_status"], "partial_result")

    def test_numbered_reset_and_next_topic_preserve_payoff(self):
        from pipeline.scene_edit import opening_blocks
        rows = [dict(source_start=i*4., source_end=i*4.+3.9, source_text=t) for i,t in enumerate([
            "Remember to take care.", "Number three, call the manager.", "She tells you who won.",
            "Next two are about the prizes."])]
        story = dict(context_start=10, hook_at=13.7, event_start=15, action_end=21, reaction_at=None,
                     exact_review=dict(publish=True, hook_at=3.6, payoff_at=10))
        item = dict(start=10, end=26, translation_blocks=rows, story=story)
        self.assertEqual(opening_blocks(item, []), rows[1:-1])
        story.update(event_start=10, reaction_at=24)
        self.assertEqual(opening_blocks(item, []), [])

    def test_numeric_thousands_in_final_mix(self):
        from pipeline.dub_timing import final_mix_verdict
        for amount, words in [("100 000", "100 тысяч"), ("21 000", "21 тысяча"), ("32 000", "32 тысячи")]:
            expected = "Не платите " + amount + " долларов"
            heard = "Не платите " + words + " долларов"
            self.assertEqual(final_mix_verdict(expected, heard, heard, None), "equivalent")
            for wrong in ("Платите " + words + " долларов", "Не платите 11 тысяч долларов",
                          "Не платите 21,5 тысячи долларов", "Не платите 100 долларов"):
                self.assertEqual(final_mix_verdict(expected, wrong, wrong, None), "critical_conflict")

    def test_shared_row_split_requires_proven_sentence_boundary(self):
        from pipeline.scene_edit import scene_row
        from pipeline.twitch_media import EditError
        words = [dict(word=w, start=i, end=i+1) for i,w in enumerate(["We","left.","Next","story."])]
        row = dict(start=0, end=4, text="We left. Next story.", words=words)
        self.assertEqual(scene_row(row,2,4)["text"], "Next story.")
        self.assertEqual(scene_row(row,0,2)["words"], words[:2])
        for start in (1, 2.5):
            with self.assertRaises(EditError):
                scene_row(row,start,4)
        with self.assertRaises(EditError):
            scene_row(dict(row, text="We never left. Next story."),2,4)
        self.assertEqual(len(row["words"]),4)

    def test_scene_with_audio_padding_is_not_repeated(self):
        from pipeline.scene_edit import already_edited
        child = dict(id="b",scene_parent="a",start=5.,end=8.12)
        self.assertTrue(already_edited(dict(clips=[child],scene_edits=[
            dict(parent="a",clip_id="b",source_video_s=[5.,8.])]), "a",5.,8.))
        self.assertFalse(already_edited(dict(clips=[child]),"a",5.,9.))

    def test_failed_intro_requires_independent_anchor_and_verified_remainder(self):
        from pipeline.scene_edit import after_intro
        blocks = [dict(id=str(i),source_start=i*2.,source_end=i*2.+1.9,source_text=text,
                       coverage_status="equivalent", timing_status="ready") for i,text in enumerate(
                       ["And one more for today.", "When you arrive, look up.", "There is the surprise."])]
        blocks[0]["timing_status"]="NEEDS_TIMING_REVIEW"
        c=dict(start=10,end=16,translation_blocks=blocks,tts_issues=[dict(semantic_ids=["0"])],
               story=dict(publish=True,hook_at=12,event_start=13,action_end=15,
                          exact_review=dict(publish=True,payoff_at=4.5)))
        self.assertEqual(after_intro(c), blocks[1:])
        blocks[0]["source_text"]="Don't forget the ticket."
        self.assertFalse(after_intro(c))
        blocks[0]["source_text"]="And one more for today."
        blocks[2]["timing_status"]="NEEDS_TIMING_REVIEW"
        self.assertFalse(after_intro(c))
