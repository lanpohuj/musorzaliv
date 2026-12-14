import tempfile
import unittest
from pathlib import Path

from pipeline import asr_review as ar, cloud_windows as cloud, twitch_editor as editor
from pipeline.automation import Budget, FishUnavailable


class CloudWindows(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.calls = []
        self.clip = dict(start=100., end=160., id="c")
        self.rows = ar.SpeechRows([],dict(intervals=[dict(source_start=x,source_end=x+.2,event_id=str(x),
            origin="gap_second_read") for x in [104.,105.,150.]],language="en"))
        self.rows.cache_name = "base"
        self.budget = Budget(self.folder,None)

    def dispatch(self, source, folder, fingerprint, start, end, **kw):
        self.assertFalse(kw["cache_only"])
        self.calls.append((start,end,kw["variant"]))
        proof = [editor.FISH_ASR_MODEL,fingerprint,"en",start,end,kw["variant"],"verbatim-v1",{}]
        name = f"fish-asr-{editor.stable_id(proof)}.json"
        result = dict(provenance=proof,duration=end-start,segments=[dict(start=1.,end=1.2,text="word")],
                      request_id=name,cache_name=name,text="word")
        editor.write_json(folder/name,result)
        return result

    def run_review(self, **options):
        return cloud.review(self.rows,self.clip,self.folder/"source",self.folder,"sha",{},
            dispatch=options.pop("dispatch",self.dispatch),
            recover=options.pop("recover",lambda rows,*a,**kw:(rows,{"decision":"unknown"})),
            budget=self.budget, **options)

    def test_late_untracked_phrases_batched_and_reused_across_boundary_changes(self):
        self.run_review()
        self.assertEqual(len(self.calls),4)
        self.assertTrue(all(100 <= lo < hi <= 160 for lo,hi,_ in self.calls))
        self.rows.review["intervals"][0]["source_start"] -= .02
        self.run_review()
        self.assertEqual(len(self.calls),4)

    def test_no_second_charge_after_resolution_and_no_dispatch_in_local_mode(self):
        self.run_review(cache_only=True)
        self.assertFalse(self.calls)
        def resolve(rows, issue, start, windows, **kwargs):
            if not windows:
                return rows, {}
            return ar.SpeechRows([],dict(rows.review,intervals=[x for x in rows.review["intervals"] if x != issue])),{}
        result = self.run_review(recover=resolve)
        self.assertFalse(result.review["intervals"])
        self.assertEqual([v for _,_,v in self.calls],["context","context"])
        self.assertEqual(result.cache_name,"base")

    def test_uncertain_never_switches_variant_on_same_audio(self):
        def uncertain(*args,**kw):
            self.calls.append(kw["variant"])
            raise editor.FishSynthesisUncertain()
        result=self.run_review(dispatch=uncertain)
        self.assertEqual(self.calls,["context","context"])
        self.assertTrue(result.review["intervals"])

    def test_provider_backoff_stops_dispatch(self):
        def busy(*args,**kw):
            self.calls.append(1)
            raise FishUnavailable(429,100.)
        with self.assertRaises(FishUnavailable):
            self.run_review(dispatch=busy)
        self.assertEqual(len(self.calls),1)

    def test_loud_neighbours_can_mask_confirmed_local_words(self):
        self.rows.extend([dict(start=0.,end=3.,text="These are several words"),
                          dict(start=4.3,end=5.,text="stay",words=[dict(start=4.3,end=5.,word="stay")]),
                          dict(start=6.,end=9.,text="Another clear sentence here")])
        self.run_review()
        self.assertEqual(self.calls.count((103.,106.,"context")),1)
        self.run_review()
        self.assertEqual(self.calls.count((103.,106.,"context")),1)

    def test_legacy_per_interval_call_is_cache_only_for_english_batch(self):
        from pipeline.twitch_workflow import Job
        from pipeline.automation import active_budget
        from unittest.mock import Mock,patch
        worker = Mock(folder=self.folder)
        worker.read.return_value = dict(studio_finalize=True, dubbing=True)
        scope=active_budget.set(self.budget)
        try:
            with patch.object(editor,"FishVoices") as fish:
                Job._corroborate_cloud_speech(worker,self.clip,self.rows,"sha","en",
                    [(dict(bounds=[104.,104.2],context_bounds=[100.,108.2]),[],[])])
                fish.return_value.transcribe_window.assert_not_called()
        finally:
            active_budget.reset(scope)
