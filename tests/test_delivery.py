import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from pipeline import production_operations as ops, source_acoustics as audio


class DeliveryTests(TestCase):
    def test_activation_is_not_execution(self):
        clip = dict(id="a", start=1, end=4, selected=True)
        state = dict(clips=[clip])
        issues = [dict(id="a", reason="render")]
        rows = ops.reconcile(state, issues, set(), now=1)
        key = ops.next_due(rows, 1)["operation_id"]
        state.update(production_operations=rows, recovery_operations=[key])
        self.assertEqual(ops.reconcile(state, issues, set(), now=2)[key]["attempts"], [])

    def test_changed_handler_reopens_unresolved(self):
        self.assertFalse(ops.current_attempt(dict(strategy="fuse_timed_words_v1", handler_revision=1,
                                                  result="unresolved")))

    def test_block_receipts_survive_unrelated_source_gap(self):
        clip = dict(id="a", start=0, end=5, selected=True, asr_review=dict(intervals=[
            dict(source_start=3, source_end=4)]), translation_blocks=[
            dict(id="x", coverage_status="equivalent", adapted_text="Привет", start=0, end=1)],
            block_audio={"x":dict(status="verified",sha256="abc")})
        rows = ops.reconcile(dict(clips=[clip], dubbing=True), [dict(id="a",reason="source")], set(), now=1)
        dub = next(row for row in rows.values() if row.get("segment_id")=="x" and row["stage"]=="dub")
        self.assertEqual(dub["status"],"complete")
        self.assertEqual(dub["artifact_identity"],"abc")

    def test_short_gap_needs_independent_negative_evidence(self):
        self.assertFalse(audio.confirmed_pause(.03, [-25], False, False, False))
        self.assertFalse(audio.confirmed_pause(.03, [-80], True, False, False))
        self.assertFalse(audio.confirmed_pause(.03, [-80], False, True, False))
        self.assertFalse(audio.confirmed_pause(.03, [-80], False, False, True))
        self.assertTrue(audio.confirmed_pause(.03, [-80], False, False, False))

    def test_model_recovery_rejects_wrong_bundle(self):
        from pipeline.model_store import restore
        with TemporaryDirectory() as d:
            root = Path(d)
            bundle = root / "bundle"
            bundle.mkdir()
            expected = {"asset": hashlib.sha256(b"correct").hexdigest()}
            (bundle/"asset").write_bytes(b"incorrect")
            self.assertEqual(restore(root, bundle, expected), ["asset"])
            self.assertFalse((root/"asset").exists())
            (bundle/"asset").write_bytes(b"correct")
            self.assertFalse(restore(root,bundle,expected))
            (root/"asset").write_bytes(b"corrupt")
            self.assertFalse(restore(root,bundle,expected))
            self.assertEqual((root/"asset").read_bytes(), b"correct")

    def test_local_contention_defers_before_post(self):
        from unittest.mock import patch
        from pipeline import twitch_river as river
        with patch.object(river.fcntl, "flock", side_effect=BlockingIOError):
            with self.assertRaises(river.RiverUnavailable) as exc:
                with river.generation_slot(0, None):
                    self.fail("entered busy slot")
            self.assertIsNotNone(exc.exception.retry_at)

    def test_independent_take_consults_audited_repair_once(self):
        from pipeline import twitch_editor as ed, dub_recovery as dub, dub_timing
        from unittest.mock import Mock
        failed = ed.DubVerificationError("too long", timing_status=dub_timing.TIMING_REVIEW)
        take = Mock(side_effect=[failed, dub.CachedTakeUnavailable(), "verified"])
        propose = Mock(return_value="Смысл сохранён.")
        pending = {}
        turn = dict(russian="Смысл фразы сохранён.")
        self.assertEqual(dub.recover_take(turn, "meaning", take, pending, Mock(), audited_repair=propose), "verified")
        self.assertEqual(take.call_args.args[0]["russian"], propose.return_value)
        take.reset_mock(side_effect=True)
        take.return_value = "cached"
        dub.recover_take(turn, "meaning", take, pending, Mock(), audited_repair=propose)
        self.assertEqual(propose.call_count, 1)
        self.assertTrue(take.call_args.kwargs["cache_only"])

    def test_only_concessive_particle_is_homophonous(self):
        from pipeline.dub_timing import final_mix_verdict
        heard = "Как бы сильно не звонили"
        self.assertEqual(final_mix_verdict("Как бы сильно ни звонили", heard, heard, None), "equivalent")
        self.assertEqual(final_mix_verdict("Не звонили", "Звонили", "Звонили", None), "critical_conflict")

    def test_recheck_exposes_speech_beyond_initial_vad(self):
        from pipeline import asr_review as ar
        speech = ar.SpeechRows([dict(start=2.,end=3.,text="Somebody help")],
                                dict(vad_spans=[[12.,13.]],intervals=[]))
        prior = [dict(source_start=10.,source_end=10.2)]
        gaps = ar.untracked_phrases(speech,10.,15.,prior)
        self.assertEqual([(g["source_start"],g["source_end"]) for g in gaps], [(12.,13.)])
        self.assertFalse(ar.untracked_phrases(speech,10.,15.,prior+gaps))

    def test_limited_version_is_opt_in_and_rejects_overlap_or_corruption(self):
        import wave
        with TemporaryDirectory() as d:
            folder = Path(d)
            path = folder/"sample.wav"
            with wave.open(str(path),"wb") as stream:
                stream.setparams((1,2,48000,0,"NONE",""))
                stream.writeframes(b"\x01\x00"*48000)
            sha = hashlib.sha256(path.read_bytes()).hexdigest()
            clip = dict(start=2.,end=6.,asr_review=dict(intervals=[dict(source_start=5.,source_end=6.)]),
                        block_audio={"a":dict(status="verified", wav=path.name,sha256=sha,source_bounds=[2.,3.])})
            self.assertFalse(ops.limited_parts({},clip,folder))
            state = dict(allow_mixed_preview=True)
            self.assertEqual(len(ops.limited_parts(state,clip,folder)),1)
            clip["asr_review"]["intervals"][0]["source_start"]=2.5
            self.assertFalse(ops.limited_parts(state,clip,folder))
            clip["asr_review"]["intervals"][0]["source_start"]=5.
            path.write_bytes(b"corrupt")
            self.assertFalse(ops.limited_parts(state,clip,folder))

    def test_youtube_reuse_requires_matching_source(self):
        from pipeline import twitch_media as media
        from unittest.mock import patch
        import json
        url = "https://www.youtube.com/watch?v=ABCDEFGHIJK"
        with TemporaryDirectory() as d, patch.object(media,"_validate_source_mp4"), \
                patch.object(media,"_fetch_youtube_file", side_effect=RuntimeError("download")) as fetch:
            folder = Path(d)
            source = folder/"source.mp4"
            source.write_bytes(b"video")
            for other, digest in [("12345678901",hashlib.sha256(b"video").hexdigest()), ("ABCDEFGHIJK","bad")]:
                (folder/"youtube-source.json").write_text(json.dumps(dict(video_id=other, sha256=digest)))
                with self.assertRaisesRegex(RuntimeError,"download"):
                    media.fetch_youtube(url,folder)
            self.assertEqual(fetch.call_count,2)

    def test_editorial_reassessment_requires_ordered_quotes(self):
        from pipeline import story_analysis as story
        text = "We set out to explore the universe. Then the first team arrived safely."
        score = story.StoryRating(complete=True, opening="set out to explore", payoff="first team arrived",
                                  interest=69, reason="Arrival completes journey")
        self.assertEqual(story.rating_score(score,text),69)
        self.assertIsNone(story.rating_score(score,text.replace("arrived","left")))
        self.assertIsNone(story.rating_score(score,"first team arrived and we set out to explore"))
        self.assertIsNone(story.rating_score(score.model_copy(update={"complete":False}),text))

    def test_all_substantive_youtube_proposals_can_be_reviewed(self):
        from pipeline import story_analysis as story
        seeds = [dict(kind="story", score=60, candidate_id=str(i)) for i in range(88)]
        filler = dict(kind="filler", score=5, candidate_id="weak")
        self.assertEqual(story.substantive_proposals([filler]+seeds),seeds)

    def test_native_health_reports_running_python_sources(self):
        from fastapi.testclient import TestClient
        from pipeline import twitch_web
        with TemporaryDirectory() as d:
            jobs = twitch_web.Jobs(Path(d)/"jobs",Path(d)/"out")
            with TestClient(twitch_web.create_app(jobs), base_url="http://localhost") as client:
                self.assertEqual(len(client.get("/api/health").json()["backend_sha256"]),64)

    def test_spoken_hyphen_must_preserve_all_letters(self):
        from pipeline.speech_integrity import same_unsubtitled_speech as match
        self.assertTrue(match("Кто-то нашёл интернет-магазин.", "Кто-то нашёл интернетмагазин."))
        self.assertFalse(match("Кто-то нашёл интернет-магазин.", "Кто-то нашёл интернетмагазины."))
        self.assertFalse(match("Скидка 5-7 процентов", "Скидка 57 процентов"))

    def test_advance_uses_verified_clear_pause_only(self):
        from pipeline.dub_timing import clear_lead
        t = dict(start=3.,end=4.)
        self.assertAlmostEqual(clear_lead(t,2.0,[],0,None),.36)
        self.assertAlmostEqual(clear_lead(t,2.9,[],0,None),.075)
        self.assertEqual(clear_lead(t,2.,[dict(source_start=2.,source_end=3.)],0,None),0)
        self.assertEqual(clear_lead(t,2.,[],0,3.),0)

    def test_overlapping_context_and_orphaned_prefix_remain_disputed(self):
        from pipeline import asr_review as ar
        reading = ar.SpeechRows([dict(start=0.,end=2.,text="Stay away")],
            dict(vad_spans=[[10.,12.]],intervals=[dict(source_start=13.,source_end=14.,
                alternatives=["They never said"]) ]))
        prior = [dict(source_start=10.,source_end=10.5)]
        rows = ar.untracked_phrases(reading,10.,15.,prior)
        self.assertEqual([(r["source_start"],r["source_end"]) for r in rows],[(10.5,12.),(13.,14.)])

    def test_stale_receipt_must_fit_current_gaps(self):
        from pipeline.dub_timing import receipt_fits
        receipt = dict(status="verified",sha256="abc")
        meta = dict(turn=dict(start=1.,end=2.6),wav_sha256="abc")
        self.assertFalse(receipt_fits(receipt,meta,1.,2.5))
        self.assertFalse(receipt_fits(receipt,meta,1.1,3.))
        self.assertTrue(receipt_fits(receipt,meta,1.,2.6))

    def test_continuation_of_uncertain_phrase_is_not_independent(self):
        gap = dict(source_start=2, source_end=2.96, context_alternative="They never wanted to-",
                   origin="gap_second_read")
        clip = dict(id="a", start=1, end=5, selected=True, asr_review=dict(intervals=[gap]),
                    translation_blocks=[dict(id="x", coverage_status="equivalent", start=2, end=3)],
                    block_audio={"x":dict(status="verified",sha256="abc")})
        rows = ops.reconcile(dict(clips=[clip], dubbing=True), [dict(id="a", reason="source")], set(), now=1)
        stages = [row for row in rows.values() if row.get("segment_id") == "x"]
        self.assertEqual([r["status"] for r in stages], ["waiting_dependency"]*2)

    def test_nested_story_same_quoted_hook_and_climax(self):
        from pipeline import twitch_editor as editor
        story = dict(hook_at=5, hook="Opening «We need to find our way back»", action_end=26)
        a = dict(start=5, end=27, peak=24, score=76, title="one", evidence="ignition", story=story)
        b = dict(start=0, end=32, peak=25, score=62, title="two", evidence="запуск",
                 story=dict(story, hook="«We need to find our way back» — цель", action_end=28))
        self.assertEqual(editor.deduplicate([a,b]), [a])
        b["story"]["hook"] = "Another event"
        self.assertEqual(editor.deduplicate([a,b]), [a,b])

    def test_timed_tail_requires_same_adjacent_words_and_silence_between(self):
        words = [dict(word="April",start=1,end=1.4),dict(word="1998.",start=1.4,end=2),
                 dict(word="They",start=2.8,end=3)]
        cloud = [dict(text="April",start=1,end=1.4),dict(text="1998",start=1.45,end=2.5),
                 dict(text="They",start=2.85,end=3)]
        reading = [("april",1),("nineteen",1.4),("ninety",1.75),("eight",2.1),("they",2.85)]
        self.assertTrue(audio.anchored_tail(words,cloud,reading,reading,2,2.5))
        for extra in ["not", "two"]:
            conflict = reading[:-1]+[(extra,2.38),reading[-1]]
            self.assertFalse(audio.anchored_tail(words,cloud,conflict,reading,2,2.5))
            self.assertFalse(audio.anchored_tail(words,cloud,reading,conflict,2,2.5))

    def test_source_attested_initials_need_exact_letter_order(self):
        from pipeline.dub_recovery import equivalent_reading
        self.assertTrue(equivalent_reading("MRT уже здесь.", "МРТ уже здесь.", "MRT is here."))
        self.assertFalse(equivalent_reading("MRT уже здесь.", "МТР уже здесь.", "MRT is here."))
        self.assertFalse(equivalent_reading("MRT уже здесь.", "МРТ уже здесь.", "It is here."))
        self.assertFalse(equivalent_reading("MRT уже здесь.", "МРТ ещё не здесь.", "MRT is here."))

    def test_censored_tail_next_to_fragment_requires_context(self):
        self.assertTrue(ops.source_dependency(dict(source_start=1,source_end=1.97,
            context_alternative="Don't say a w**d!"),2,2.5))

    def test_full_delivery_fits_cached_take_before_shortening(self):
        from pipeline import dub_timing as dt, twitch_editor as editor
        calls = []
        def render(line, **opts):
            calls.append((line["start"],opts.get("cache_only")))
            if line["start"] == 2.:
                raise editor.DubVerificationError("overflow", timing_status=dt.TIMING_REVIEW)
            return line["start"]
        self.assertEqual(dt.fit_take(render,dict(start=2.),.24),1.76)
        self.assertEqual(calls,[(2.,None),(1.76,True)])
        with self.assertRaises(editor.DubVerificationError):
            dt.fit_take(render,dict(start=2.),0.)

    def test_bridge_only_short_interior_source_blackout(self):
        from pipeline import twitch_media as media
        runs = [(0,1),(2,2.1),(3,3.8),(5,8),(9,10)]
        self.assertEqual(media.bridge_frames(runs,300),[[90,114]])

    def test_resume_full_adaptation_only_when_bound_and_automatic(self):
        from pipeline import dub_timing as dt
        block=dict(id="x",compact_dub_repaired=True,previous_adaptation="Полное название",
                   translated_text="Полное название", adapted_text="ПН",coverage_status="equivalent")
        turn=dict(translation_id="x",russian="ПН")
        receipt=dict(status="verified",block_id="x",delivered_text="Полное название")
        self.assertFalse(dt.restore_wording(turn,dict(block,manual_text=True),receipt))
        self.assertFalse(dt.restore_wording(turn,block,dict(receipt,delivered_text="Другой текст")))
        self.assertTrue(dt.restore_wording(turn,block,receipt))
        self.assertEqual(turn["russian"],"Полное название")

    def test_dialogue_bed_does_not_restore_english_between_short_adjacent_pauses(self):
        from pipeline import twitch_media as media
        spans = [(0,3.8),(4.8,6),(6.9,13.4),(16.5,18)]
        self.assertEqual(media.dialogue_bed(spans,18),[(0,14.05),(16.3,18)])
        self.assertEqual(spans[0],(0,3.8))

    def test_mix_change_requires_reinspection_even_if_voice_is_identical(self):
        from pipeline.twitch_workflow import requires_mix_check
        self.assertTrue(requires_mix_check(True, True, True, True, True, None))
        self.assertFalse(requires_mix_check(True, True, True, True, True, Path("verified.mp4")))

    def test_background_stem_preserves_stereo_clock(self):
        import numpy as np
        track = np.array([[0,1,2,3],[0,4,5,6]])
        self.assertEqual(audio.aligned_stereo(track,1,4).tolist(),[[1,4],[2,5],[3,6],[0,0]])
        self.assertEqual(audio.aligned_stereo(track,-1,4).tolist(),[[0,0],[0,0],[1,4],[2,5]])

    def test_no_full_volume_attack_when_dialogue_starts_at_zero(self):
        from pipeline.twitch_media import build_ducking_volume_expr
        expr = build_ducking_volume_expr([(0,2)],base_vol=.78,duck_vol=.09)
        self.assertNotIn("between(t,0.000,0.000)",expr)

    def test_cached_dub_reading_bound_to_exact_audio_without_post(self):
        from pipeline import twitch_editor as editor
        import json
        with TemporaryDirectory() as d:
            f=Path(d)/"take.json"
            self.assertIsNone(editor.cached_reading(f,["x"]))
            f.write_text(json.dumps(dict(provenance=["x"],segments=[{"text":"слово"}])))
            self.assertIsNone(editor.cached_reading(f,["y"]))
            self.assertIsNotNone(editor.cached_reading(f,["x"]))
