import unittest
from unittest.mock import patch

from pipeline import asr_review as ar
from pipeline import cloud_consensus as cc


def word(text, start, end, p=.83):
    return dict(word=text, start=start, end=end, probability=p)


def fish(*pieces, text="", checksum="source"):
    return dict(provenance=["transcribe-2-pro",checksum,"en",9.,13.,"mix"],
                text=text or " ".join(w["word"] for w in pieces), duration=4.,
                segments=[dict(start=w["start"]-9,end=w["end"]-9,text=w["word"]) for w in pieces])


class CloudConsensus(unittest.TestCase):
    def setUp(self):
        self.issue = dict(source_start=10., source_end=11., reason="vad_without_asr", event_id="stable")
        self.transcript = ar.SpeechRows([],dict(language="en", intervals=[self.issue]))
        self.words = [word("Stay",10.1,10.35),word("there!",10.35,10.73)]
        self.decoders = [("small",self.words),("large",self.words)]
        self.attempts = []

    def run_review(self, *windows):
        with patch.object(cc.ob, "cached_readings", return_value=iter(self.decoders)), \
             patch.object(cc.ob, "cached_zip_words", return_value=iter([])):
            return cc.recover(self.transcript, self.issue, 8., windows, folder=None,
                              fingerprint="source", attempts=self.attempts)[0]

    def test_two_models_and_cloud_recover_exact_part_once(self):
        result = self.run_review(fish(*self.words), fish(*self.words))
        self.assertEqual(result[0]["text"],"Stay there!")
        self.assertEqual(result[0]["start"],2.1)
        issue, = result.review["intervals"]
        self.assertEqual(issue["event_id"],"stable")
        self.assertEqual(issue["residual_spans"],[[10.,10.1],[10.73,11.]])
        self.transcript,self.issue = result,issue
        self.assertIs(self.run_review(fish(*self.words)),result)

    def test_same_model_twice_or_stale_evidence_is_not_consensus(self):
        self.assertIs(self.run_review(fish(*self.words,checksum="else")),self.transcript)
        self.decoders = self.decoders[:1]*2
        self.assertIs(self.run_review(fish(*self.words)),self.transcript)

    def test_do_not_hide_negative_or_quantity(self):
        for token in ("don't","not","seven","19","zero"):
            self.decoders = self.decoders[:2]+[("other",[word(token,10.29,10.32,.2)])]
            self.assertIs(self.run_review(fish(*self.words)),self.transcript)
            self.decoders = self.decoders[:2]
            self.assertIs(self.run_review(fish(*self.words),fish(word(token,10.29,10.32))),self.transcript)

    def test_anchored_effect_requires_acoustic_support_and_no_competing_word(self):
        self.issue.update(source_end=10.4)
        self.transcript.append(dict(start=1.5,end=2.,text="Again.",words=[word("Again.",1.5,2.)]))
        anchor = word("Again.",9.5,10.05,.99)
        self.decoders = [("small",[anchor]),("large",[anchor])]
        cloud = fish(anchor,word("Then",10.8,11.),text="Again. [sound effect] Then!")
        self.assertIs(self.run_review(cloud),self.transcript)
        self.attempts = [dict(evidence=dict(variants=[dict(provenance=dict(source_sha256="source",
            variant="original_mix",audio_sha256="abc"),audio_events=dict(target=[10.,10.4],
            audio="abc",status="observed",tags=dict(target=[dict(label="Music",score=.82)])))]))]
        self.assertIs(self.run_review(fish(anchor)),self.transcript)
        self.assertFalse(self.run_review(cloud).review["intervals"])
        self.decoders.append(("other",[word("No",10.13,10.15,.1)]))
        self.assertIs(self.run_review(cloud),self.transcript)

    def test_phrase_does_not_stop_after_two_words(self):
        self.words.append(word("now",10.73,11.))
        result = self.run_review(fish(*self.words))
        self.assertEqual(result[0]["text"],"Stay there! now")

    def test_untimed_critical_alternative_and_looping_tags_stay_open(self):
        self.issue.update(alternatives=["Don't stay there"])
        self.assertIs(self.run_review(fish(*self.words)),self.transcript)
        self.issue.pop("alternatives")
        self.assertIs(self.run_review(fish(*self.words,text="Stay there! "+"[screaming] "*12)),self.transcript)

    def test_source_captions_with_competing_facts_require_review(self):
        self.attempts = [dict(evidence=dict(source_captions=[dict(word="not",source_video_s=10.2)]))]
        self.assertIs(self.run_review(fish(*self.words)),self.transcript)

    def test_recover_source_prefix_outside_events_only_from_an_anchored_phrase(self):
        anchor = word("there!",2.35,2.73)
        row = dict(start=2.35,end=2.73,words=[anchor],text="there!")
        rows = ar.SpeechRows([row],dict(language="en",intervals=[]))
        self.words[0]["probability"] = .98
        self.words[1]["probability"] = .97
        with patch.object(cc.ob,"cached_readings",side_effect=lambda *a:iter(self.decoders)), \
             patch.object(cc.ob,"cached_zip_words",return_value=[]):
            def restore(data):
                return cc.restore_prefixes(data,8.,[fish(*self.words)],folder=None,fingerprint="source")[0]
            result = restore(rows)
            self.assertEqual(result[0]["text"],"Stay there!")
            self.assertEqual(result[0]["words"][-1],anchor)
            self.assertIs(restore(result),result)
            self.assertEqual(rows[0],row)
            rows.review["intervals"]=[self.issue]
            self.assertIs(restore(rows),rows)
            rows.review["intervals"]=[]
            self.decoders.append(("other",[word("no",10.22,10.24,.1)]))
            self.assertIs(restore(rows),rows)

    def test_restore_turn_edges_only_with_both_signal_variants_and_two_decoders(self):
        originals = [word("I",9.,9.3),word("saw",9.3,9.8),word("him!",9.8,10.1),
                     word("They",10.2,10.3),word("did",10.3,10.6),word("nothing",10.6,11.)]
        def local(w):
            return dict(w,start=w["start"]-8,end=w["end"]-8)
        rows = ar.SpeechRows([dict(start=1.,end=1.8,text="I saw",words=list(map(local,originals[:2]))),
                              dict(start=2.3,end=3.,text="did nothing",words=list(map(local,originals[4:])))],
                       dict(intervals=[dict(source_start=9.8,source_end=10.1,event_id="a"),
                                       dict(source_start=10.28,source_end=10.3,event_id="b")]))
        windows = [fish(*originals),fish(*originals)]
        for entry,mode in zip(windows,["context","vocals"]):
            entry["provenance"][5]=mode
        def review(windows, reads):
            with patch.object(cc.ob,"cached_readings",return_value=iter(reads)):
                return cc.restore_turn_edges(rows,8.,windows,folder=None,fingerprint="source")[0]
        reads = [("a",originals),("b",originals)]
        self.assertIs(review(windows[:1],reads),rows)
        self.assertIs(review(windows,reads[:1]),rows)
        self.assertIs(review(windows,reads+[("c",[word("not",10.2,10.3,.1)])]),rows)
        result = review(windows,reads)
        self.assertFalse(result.review["intervals"])
        self.assertEqual([r["text"] for r in result],["I saw","him!","They","did nothing"])
        self.assertEqual(result[-1],rows[-1])

class CaptionBridgeTests(unittest.TestCase):
    def bridge(self, conflict=None):
        a,b,c = word("ice",10.,10.18),word("cream",10.18,10.47,.97),word("and",10.47,10.66)
        issue=dict(source_start=10.2,source_end=10.53,event_id="gap",reason="unconfirmed_retry")
        self.rows=ar.SpeechRows([dict(text=w["word"],start=w["start"],end=w["end"],words=[w])
            for w in [dict(a,end=10.2),dict(c,start=10.53)]],dict(language="en",intervals=[issue]))
        local=[("large",[a,b,c]),("small",[a,b,c])]
        if conflict:
            local.append(("large",[a,dict(b,word=conflict),c]))
        cues=[dict(source_video_s=w["start"],word=w["word"]) for w in [a,b,c]]
        with patch.object(cc.ob,"cached_readings",return_value=iter(local)),patch.object(cc.ob,"cached_zip_words",return_value=[]):
            return cc.recover(self.rows,issue,0.,[fish(word("Later",11.,11.5))],folder=None,
                fingerprint="source",attempts=[dict(evidence=dict(source_captions=cues))])[0]

    def test_caption_bridges_word_with_independent_aligned_context(self):
        result=self.bridge()
        self.assertEqual([r["text"] for r in result],["ice","cream","and"])
        self.assertEqual(result[1]["start"],10.2)
        self.assertEqual(result.review["intervals"][0]["residual_spans"],[[10.47,10.53]])
        self.assertEqual(result.review["intervals"][0]["event_id"],"gap")

    def test_anchored_disagreement_vetoes_bridge(self):
        for conflict in ("not","eight","cube"):
            self.assertIs(self.bridge(conflict),self.rows)

    def test_join_confirmed_modifier_after_compound_repair(self):
        from pipeline.translation_coverage import source_blocks
        words=[word("fresh",9.7,9.96),word("ice",9.96,10.2),word("cream",10.2,10.47)]
        cues=[dict(source_video_s=w["start"],word=w["word"]) for w in words]
        issue=dict(source_start=9.9,source_end=10.,event_id="spacing",reason="unconfirmed_retry")
        base=self.bridge()
        base.review["intervals"].append(issue)
        base.insert(0,dict(start=9.7,end=9.9,text="fresh",words=[dict(words[0],end=9.9)],
                           timing_evidence="word_evidence_fusion_v1"))
        base[1]["timing_evidence"]="word_evidence_fusion_v1"
        for extra in (["not"],[]):
            reads=[("large",words),("small",words)]+[("small",[word(t,9.91,9.97,.1)]) for t in extra]
            with patch.object(cc.ob,"cached_readings",return_value=iter(reads)),patch.object(cc.ob,"cached_zip_words",return_value=[]):
                result=cc.recover(base,issue,0.,[fish(word("Later",11.,11.5))],folder=None,
                    fingerprint="source",attempts=[dict(evidence=dict(source_captions=cues))])[0]
            if extra:
                self.assertIs(result,base)
            else:
                self.assertEqual(source_blocks("clip",result)[0]["source_text"],"fresh ice cream")
                self.assertEqual(result[0]["end"],9.9)
                self.assertEqual(result[1]["start"],10.)
                self.assertEqual(len(result.review["intervals"]),1)
