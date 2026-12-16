import unittest
from pipeline.tip_reels import groups, eligible


def parts(*lengths):
    return [dict(source_start=i*100, source_end=i*100+d, duration=d, clip_id=str(i),
                 title={"text": "Советы по игре"}) for i,d in enumerate(lengths)]


class TipReels(unittest.TestCase):
    def test_no_stranded_short(self):
        for lengths in [(15,20), (15,20,30), (30,30,30,15), (30,15,15,15,15), (16,37)]:
            rows = parts(*lengths)
            reels = groups(rows[::-1])
            self.assertEqual([r for g in reels for r in g], rows)
            self.assertTrue(all(35 <= sum(r["duration"] for r in g) <= 90 for g in reels))

    def test_keep_full_and_dont_repeat_or_pad(self):
        self.assertEqual(groups(parts(40,55)), [])
        self.assertEqual(groups(parts(12,17)), [])
        self.assertEqual(groups(parts(15,110)), [])
        rows = parts(20,25)
        rows[1]["source_start"] = 19
        self.assertEqual(groups(rows), [])
        self.assertEqual(groups(parts(50,18,22,60)), [parts(50,18,22,60)[1:3]])

    def test_only_automatic_guide(self):
        state = dict(youtube_url='url', automatic_mode='highlights', dubbing=True,
                     label="39 tips for a game")
        self.assertTrue(eligible(state))
        for opts in [dict(manual_mode=True), dict(ad="sponsor"), dict(youtube_url=""),
                     dict(automatic_mode="stories"),dict(label="My cat")]:
            self.assertFalse(eligible(state | opts))

    def test_short_tips_separated_by_independent_long_episode(self):
        rows = parts(15, 110, 25, 115, 17)
        self.assertEqual(groups(rows), [[rows[0], rows[2], rows[4]]])

    def test_real_join(self):
        import tempfile
        from pathlib import Path
        from pipeline import twitch_media as media
        from pipeline.tip_reels import render
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            sources = []
            for i, color in enumerate(["red", "green", "blue"]):
                f = path/f"{i}.mp4"
                media.ffmpeg("-f", "lavfi", "-i", f"color={color}:s=180x320:r=30",
                             "-f", "lavfi", "-i", f"anoisesrc=seed={i+1}:amplitude=0.1:r=48000",
                             "-t", "1.1", "-ac", "2", "-c:v", "libx264", "-c:a", "aac", str(f))
                sources.append(f)
            dest = path/"combined.mp4"
            metrics = render(sources, dest, size=(180,320))
            self.assertEqual([x["first_frame"] for x in metrics], [0,33,66])
            self.assertAlmostEqual(media.probe(dest).duration, 3.3, places=2)

    def test_chapter_coverage_before_second_angle(self):
        from pipeline.tip_reels import chapter_order
        markers = [{"at": 0, "end": 32, "text": "Tips"}, {"at": 32, "end": 63, "text": "Tricks"}]
        seeds = [dict(peak=p) for p in [1,10,22,35,60]]
        self.assertEqual([row["peak"] for row in chapter_order(seeds, markers)], [1,35,10,60,22])
        self.assertEqual(chapter_order(seeds, []), seeds)

    def test_first_url_forecast_prefers_exact_source_when_available(self):
        import tempfile
        from pathlib import Path
        from pipeline.automation import historical_delivery_rate, write_json
        state = dict(youtube_url="first",voices={"streamer":"voice"},dubbing=True,status="done",
                     clips=[dict(start=0,end=50,selected=True,preview_key="key")])
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for url, amount in [("other", .05), ("first", .03)]:
                p = root/url
                p.mkdir()
                write_json(p/"job.json", dict(state, youtube_url=url))
                write_json(p/"automation-spend.json", {"a":dict(provider="Fish Audio", usd=amount, operation="tts")})
                self.assertAlmostEqual(historical_delivery_rate(root/"new", state), amount/50)
            self.assertEqual(historical_delivery_rate(root/"new",dict(state,voices={})), 0)

    def test_source_sentences_can_share_a_row(self):
        from pipeline.story_analysis import sentence_edges, guide_bounds
        words = "and walk away. Another trick works well. Next, you need time.".split()
        row = dict(start=0, end=11, text=" ".join(words),
                   words=[dict(start=i,end=i+1,word=w) for i,w in enumerate(words)])
        edges = sentence_edges([(0,11)], lambda *_:[row])
        item = dict(start=0, end=8, story=dict(hook_at=3.4,event_start=4,action_end=6.8,
                    duration_explanation="short",context_start=0,end_at=8))
        edited = guide_bounds(item,edges,[],11)
        self.assertEqual((edited["start"],edited["end"]),(3,7))
        self.assertEqual(item["start"],0)
        contrast = [dict(line, text=line["text"].replace("Next,", "However,")) for line in edges]
        self.assertEqual(guide_bounds(item,contrast,[],11)["end"],11)
        changed = dict(item, story=dict(item["story"],action_end=7.8,hook_at=1))
        self.assertEqual(guide_bounds(changed,edges,[],11)["end"],11)
        self.assertEqual(guide_bounds(changed,edges,[],11)["start"],0)
        self.assertEqual(guide_bounds(item,[],[],11),item)

    def test_overlapping_versions_compare_absolute_payoff(self):
        from pipeline.tip_reels import unique_tips
        def tip(lo,hi,peak,payoff):
            return dict(start=lo, end=hi, peak=peak, story=dict(exact_review=dict(
                publish=True, payoff_at=payoff)))
        first = tip(104,134,116,19)
        same = tip(100,134,126,23.2)
        other = tip(100,134,132,32)
        longer = tip(83,134,115,40)
        self.assertEqual(unique_tips([first,same,other,longer]),[first,other,longer])
        self.assertEqual(unique_tips([first,tip(104,134,130,26)]),[first])
        self.assertEqual(unique_tips([first,tip(104,131,116.5,25)]),[first])

    def test_teaser_requires_speech_and_author_label(self):
        from pipeline.tip_reels import teaser
        markers = [dict(at=0,end=17,text="Intro")]
        speech = [dict(start=0,end=7,text="Here are three things you may not know.")]
        self.assertTrue(teaser(dict(start=0,end=8),markers,speech))
        self.assertFalse(teaser(dict(start=0,end=25),markers,speech))
        self.assertFalse(teaser(dict(start=0,end=8),[],speech))
        self.assertFalse(teaser(dict(start=0,end=8),markers,[dict(speech[0],text="Take the road east.")]))

    def test_nested_guide_material_stays_in_one_complete_edit(self):
        from pipeline.tip_reels import included_tips
        whole = dict(start=5,end=60,candidate_id="whole")
        part = dict(start=10,end=30,candidate_id="part")
        adjacent = dict(start=58,end=70,candidate_id="next")
        self.assertEqual(included_tips([part,adjacent,whole]), {"part":"whole"})
        self.assertEqual(included_tips([whole,adjacent]), {})

    def test_confirmed_chapter_opening_requires_complete_prior_line(self):
        from pipeline.scene_edit import opening_blocks
        blocks = [dict(source_start=0,source_end=1,source_text="its own."),
                  dict(source_start=1.2,source_end=7,source_text="Next, open the menu."),
                  dict(source_start=7,source_end=16,source_text="Choose your favourite colour.")]
        parent = dict(start=40,end=56,translation_blocks=blocks,story=dict(hook_at=40.4,
            event_start=41,context_start=40,exact_review=dict(publish=True,payoff_at=12)))
        chapter = [dict(at=41,end=56,text="How to change colour")]
        self.assertFalse(opening_blocks(parent,[],[]))
        self.assertEqual(opening_blocks(parent,[],chapter),blocks[1:])
        parent["story"].update(hook_at=43, event_start=43)
        self.assertEqual(opening_blocks(parent,[],chapter),blocks[1:])
        parent["story"].update(hook_at=40.4, event_start=41)
        blocks[0]["source_text"] = "You must not"
        self.assertFalse(opening_blocks(parent,[],chapter))

    def test_percent_has_its_own_acoustic_duration(self):
        from pipeline.twitch_editor import captions_for_turn, DubVerificationError
        words = [dict(start=i*.25, end=(i+1)*.25, word=w) for i,w in enumerate(["Уже", "30", "%"])]
        turn = dict(russian="Уже 30%", start=2.)
        self.assertEqual(captions_for_turn(turn,[dict(words=words)],1)[0]["end"],2.75)
        with self.assertRaises(DubVerificationError):
            captions_for_turn(turn,[dict(words=words[:2])],1)
        with self.assertRaises(DubVerificationError):
            captions_for_turn(dict(turn,russian="Уже 30"),[dict(words=words)],1)

    def test_subframe_residue_is_valid_ffmpeg_seek(self):
        from pipeline import dub_timing, twitch_media as media
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        from pathlib import Path
        with TemporaryDirectory() as directory:
            root = Path(directory)
            clip = root/"silence.mp4"
            media.ffmpeg("-f","lavfi","-i","anullsrc=r=48000:cl=stereo","-t","0.7",str(clip))
            with patch.object(dub_timing,"final_speech_windows",return_value=[dict(start=2**-50,end=.5)]):
                with self.assertRaisesRegex(media.EditError,"финальном MP4"):
                    dub_timing.inspect_final_speech(clip,root,[],.7,None)

    def test_lead_uses_only_time_already_freed_by_a_verified_neighbor(self):
        from pipeline.dub_timing import delivery_lead
        prior = dict(role="streamer",end=9.15,automatic_advance_s=.85,heard_words=[dict(end=2.)])
        line = dict(role="streamer",start=10.)
        self.assertEqual(delivery_lead(line,prior,10.,[],100.,None),.36)
        self.assertEqual(delivery_lead(line,dict(prior,role="guest"),10.,[],100.,None),0.)
        self.assertEqual(delivery_lead(line,dict(prior,heard_words=[]),10.,[],100.,None),0.)
        self.assertAlmostEqual(delivery_lead(line,prior,10.,[],100.,9.9),.075)
        self.assertAlmostEqual(delivery_lead(line,dict(prior,end=9.92),10.,[],100.,None),.055)

    def test_overflow_on_previous_chapter_tail(self):
        from pipeline.scene_edit import after_intro
        story = dict(publish=True, hook_at=10.,event_start=15.,action_end=22.,
                     exact_review=dict(publish=True,payoff_at=11))
        blocks = [dict(id=str(i), source_start=start, source_end=end, coverage_status="equivalent",
                       source_text=text, timing_status="ready" if i else "NEEDS_TIMING_REVIEW")
                  for i,(start,end,text) in enumerate([(0,.7,"this was yours."), (1,6,"Next, try this."),
                                                       (6,13,"Here is what happens.")])]
        parent = dict(story=story,start=10.,translation_blocks=blocks,tts_issues=[dict(semantic_ids=["0"])])
        marks = [dict(at=10.5,end=24)]
        self.assertFalse(after_intro(parent))
        self.assertEqual(after_intro(parent, marks),blocks[1:])
        blocks[0]["source_text"]="do not."
        self.assertFalse(after_intro(parent,marks))

class DeliveryVerification(unittest.TestCase):
    def test_level_endpoints(self):
        from pipeline.speech_integrity import same_unsubtitled_speech as same
        text = 'с 1-го до 4-го уровня'
        self.assertTrue(same(text, 'с 1 до 4 уровня'))
        self.assertFalse(same(text, 'с 1 до 5 уровня'))

    def test_setup_transcription(self):
        from pipeline.dub_recovery import equivalent_reading as same
        from pipeline.speech_integrity import same_unsubtitled_speech as exact
        self.assertTrue(exact("ставлю Drift Setup", "ставлю дрифт-сетап"))
        self.assertTrue(exact("тюнинг-ателье стрит-рейсинг", "тюнинг -отелье стрит -рейсинг"))
        self.assertFalse(exact("тюнинг-ателье", "тюнинг отеля"))
        self.assertTrue(same('ставлю Drift Setup', 'ставлю дрифт-сетап', 'a drift setup'))
        self.assertTrue(same('стритрейсинг', 'стрит-рейсинг', 'street racing setup'))
        self.assertFalse(same('ставлю Drift Setup', 'не ставлю дрифт-сетап', 'a drift setup'))

    def test_cached_rejection_tracks_both_spellings(self):
        from pipeline.twitch_editor import LEVEL_OR_SETUP
        for text in ("дрифт-сетап", "Drift Setup", "стрит-рейсинг", "с 1-го до 4-го уровня"):
            self.assertRegex(text, LEVEL_OR_SETUP)
        self.assertNotRegex("другая реплика", LEVEL_OR_SETUP)

    def test_recut_preserves_sample_count_at_half_sample_offset(self):
        from pipeline.scene_edit import shifted_audio
        from pipeline.twitch_media import RATE
        start, end = shifted_audio(0., 225141/RATE, 559430.5/RATE)
        self.assertEqual(round(end*RATE)-round(start*RATE),225141)

    def test_chapter_start_near_estimated_hook_and_earlier_break(self):
        from pipeline.story_analysis import guide_bounds
        lines = [dict(start=0,end=2,text="An older tip."), dict(start=2.1,end=5,text="Previous ending."),
                 dict(start=5.2,end=28,text="Around town you can explore."), dict(start=28.2,end=31,text="Next topic")]
        for event in (5.1, 7):
            item = dict(start=0,end=31,story=dict(hook_at=5,event_start=event,action_end=27))
            cut = guide_bounds(item,lines,[dict(at=5,end=28)],40)
            self.assertEqual((cut["start"],cut["end"]), (5.2,28))

    def test_resume_guide_uses_new_bounds_and_avoids_existing_cut(self):
        from pipeline.tip_reels import uncovered_chapters
        story = dict(publish=True, hook_at=5,event_start=5,action_end=27,exact_review=dict(publish=False))
        row = dict(start=0,end=28,peak=23,story=story,status="rejected",candidate_id="a")
        lines = [dict(start=0,end=5,text="Older tip."),dict(start=5.2,end=28,text="Around town.")]
        args = [lines,[dict(at=5,end=28)],40]
        state = dict(candidate_library=[row],clips=[])
        self.assertEqual([r["start"] for r in uncovered_chapters(state,*args)],[5.2])
        state["clips"] = [dict(start=5.2,end=28)]
        self.assertFalse(uncovered_chapters(state,*args))

    def test_vice_city_spelling_preserves_names_and_negation(self):
        from pipeline.speech_integrity import same_unsubtitled_speech as same
        self.assertTrue(same("В Вайс-Сити", "В Vice City"))
        self.assertFalse(same("В Вайс-Сити", "Не в Vice City"))
        self.assertFalse(same("В Вайс-Сити", "В Liberty City"))

    def test_nested_versions_remain_available_outside_reels(self):
        from pipeline.tip_reels import alternate_cuts
        rows = parts(55,15,30)
        rows[1].update(source_start=15,source_end=30)
        rows[2].update(source_start=40,source_end=70)
        self.assertEqual(alternate_cuts(rows), {"1":"0"})

    def test_end_cut_needs_a_verified_successor_and_complete_payoff(self):
        from pipeline.scene_edit import opening_blocks
        blocks=[dict(source_start=a,source_end=a+9.8,source_text="A full sentence.") for a in (0,10,20,30,40)]
        parent=dict(start=0,end=50,translation_blocks=blocks,story=dict(context_start=0,hook_at=0,event_start=2,
                    action_end=28,exact_review=dict(publish=True,payoff_at=26)))
        chapters=[dict(at=30,end=65)]
        self.assertFalse(opening_blocks(parent,[],chapters))
        self.assertEqual(opening_blocks(parent,[],chapters,[(30,64)]),blocks[:3])
        parent["story"]["exact_review"]["payoff_at"]=38
        self.assertFalse(opening_blocks(parent,[],chapters,[(30,64)]))
