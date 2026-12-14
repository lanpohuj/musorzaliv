import unittest

from pipeline import asr_review as ar
from pipeline.twitch_editor import stable_id


def heard(*words):
    return ar.SpeechRows([dict(words=[dict(word=text, start=a, end=b, probability=.99)
                                      for text, a, b in words])], dict(vad_spans=[[10., 13.]], intervals=[]))


def fuse(issue, *words):
    reading = heard(*words)
    return ar.fuse_source_words(ar.SpeechRows([], dict(intervals=[issue])), issue, 10., 10.,
                                [("small", "whisper", "mix", reading),
                                 ("large", "whisper", "mix", reading)])


class Obligations(unittest.TestCase):
    def test_disjoint_words_stay_one_event_across_retries(self):
        issue = ar._issue(0., 3., 10., "unconfirmed_retry")
        result = fuse(issue, ("two", .2, .5), ("not", 1., 1.2))
        self.assertEqual(len(result.review["intervals"]), 1)
        event, = result.review["intervals"]
        self.assertEqual(event["event_id"], stable_id([10., 13., None]))
        self.assertEqual(event["residual_spans"], [[10.,10.2], [10.5,11.], [11.2,13.]])
        reading = heard(("two", .2, .5), ("not", 1., 1.2))
        self.assertIsNone(ar.fuse_source_words(result, event, 10., 10.,
            [("small","whisper","mix",reading), ("large","whisper","mix",reading)]))

    def test_short_residual_needs_independent_evidence(self):
        issue = ar._issue(0., .4, 10., "vad_without_asr")
        plain = fuse(issue, ("stay", .0, .19), ("here", .2, .4))
        self.assertTrue(plain.review["intervals"])
        other = heard(("stay", .0, .21), ("here", .21, .4))
        result = ar.fuse_source_words(ar.SpeechRows([], dict(intervals=[issue])), issue, 10., 10., [
            ("small","whisper","mix",heard(("stay", .0,.19),("here",.2,.4))),
            ("large","whisper","mix",other)])
        self.assertFalse(result.review["intervals"])
        self.assertEqual(result.review["acoustic_events"][0]["category"], "covered_word_boundary")

    def test_short_negation_and_number_must_survive(self):
        for word in ("not", "2"):
            issue = dict(ar._issue(0., .4, 10., "unconfirmed_retry"), alternatives=["stay "+word+" here"])
            result = fuse(issue, ("stay", .0, .199), ("here", .2, .4))
            pending, = result.review["intervals"]
            self.assertEqual(pending["alternatives"], issue["alternatives"])
            self.assertTrue(ar.blocks_dubbing(dict(asr_review=result.review), automatic=True))

    def test_repeat_second_read_cannot_split_same_phrase(self):
        speech = ar.SpeechRows([dict(start=0.,end=2.,text="Stay here")],dict(vad_spans=[[10.,12.]]))
        pending = ar.untracked_phrases(speech,10.,12.,[])
        pending[0].update(source_start=10.2, source_end=11.9)
        self.assertFalse(ar.untracked_phrases(speech,10.,12.,pending))

    def test_legacy_siblings_migrate_once_with_their_attempts(self):
        issue = ar._issue(0., 1., 10., "vad_without_asr")
        parts = [dict(issue,source_end=10.3), dict(issue,source_start=10.8)]
        word = dict(word="not",start=.3,end=.8)
        rows = ar.SpeechRows([dict(start=.3,end=.8,text="not",words=[word])],
                dict(intervals=parts, automatic_retries=[dict(method="fuse_timed_words_v1",bounds=[10.,11.])]))
        result = ar.adjudicate(rows, 10.)
        event, = result.review["intervals"]
        self.assertEqual(len(event["prior_event_ids"]), 2)
        self.assertEqual(event["event_id"],stable_id([10.,11.,None]))
        self.assertIs(ar.adjudicate(result,10.),result)
        self.assertEqual(result, rows)

    def test_nonlexical_evidence_but_not_vad_or_empty_asr_can_close(self):
        issue = ar._issue(0., 1., 10., "vad_without_asr")
        rows = ar.SpeechRows([],dict(intervals=[issue]))
        self.assertTrue(ar.adjudicate(rows,10.).review["intervals"])
        rows.review["acoustic_events"] = [dict(bounds=[10.,11.], category="digital_silence",
                                               status="nonessential_confirmed")]
        result = ar.adjudicate(rows,10.)
        self.assertFalse(ar.blocks_dubbing(dict(asr_review=result.review),automatic=True))
        self.assertFalse(result.review["obligations"][0]["requires_dubbing"])

    def test_pause_between_two_anchored_words_requires_two_models_and_captions(self):
        from pipeline.speech_obligation import boundary
        pair = [dict(word="come", start=1., end=1.3), dict(word="here", start=1.7,end=2.)]
        read = [dict(pair[0],end=1.4,probability=.97),dict(pair[1],start=1.6,probability=.95)]
        caps = [dict(word=w["word"],source_video_s=w["start"]) for w in pair]
        cases = [("small",read),("large",read)]
        self.assertIsNone(boundary([1.3,1.7],pair,cases[:1],caps))
        self.assertIsNone(boundary([1.3,1.7],pair,cases,[]))
        self.assertIsNotNone(boundary([1.3,1.7],pair,cases,caps))
        extra = dict(word="not",start=1.45,end=1.47,probability=.2)
        self.assertIsNone(boundary([1.3,1.7],pair,cases+[("third",[extra])],caps))

    def test_two_word_prefix_restored_without_moving_existing_tail(self):
        from pipeline.speech_obligation import prefix
        def row(w,s,e):
            return dict(word=w,start=s,end=e,probability=.95)
        words = [row("bring",1.,1.3),row("it",1.3,1.5),row("back",1.5,2.)]
        caps = [dict(word=w["word"],source_video_s=w["start"]) for w in words]
        reads = [("one",words),("two",words)]
        self.assertIsNone(prefix([.8,1.49],words[2:],reads[:1],caps))
        self.assertIsNone(prefix([.8,1.49],words[2:],reads,[]))
        self.assertEqual([w["word"] for w in prefix([.8,1.49],words[2:],reads,caps)],["bring","it"])
        self.assertIsNone(prefix([.8,1.49],words[2:],reads+[("other",[row("not",1.,1.3)])],caps))

    def test_single_prefix_requires_aligned_zipformer_and_two_decoders(self):
        from pipeline.speech_obligation import prefix
        before = dict(word="bring",start=1.,end=1.3,probability=.73)
        tail = dict(word="it",start=1.3,end=1.6,probability=.97)
        cues = [dict(word=w["word"],source_video_s=w["start"]) for w in [before,tail]]
        reads = [("one",[before,tail]), ("two",[before,tail])]
        def recover(z, models=reads):
            return prefix([.8,1.3],[tail],models,cues,zip_words=z)
        self.assertIsNone(recover([]))
        self.assertIsNone(recover([before],reads[:1]))
        self.assertIsNone(recover([dict(before,start=.4)]))
        self.assertIsNone(recover([before],reads+[("other",[dict(before,word="not")])]))
        self.assertEqual(recover([before])[0]["word"],"bring")

    def test_overlapping_gap_hypothesis_is_evidence_on_the_existing_event(self):
        def gap(lo,hi,text,pending):
            signal = ar.SpeechRows([dict(start=lo,end=hi,text=text)],dict(vad_spans=[[10.,13.]]))
            return ar.untracked_phrases(signal,10.,13.,pending)[0]
        first = gap(1.,2.6,"What happened?",[])
        second = gap(.96,1.2,"No!",[first])
        third = gap(2.7,2.9,"Wait!",[first,second])
        rows = ar.SpeechRows([],dict(intervals=[first,second,third]))
        result = ar.adjudicate(rows,10.)
        merged, separate = result.review["intervals"]
        self.assertEqual(first["event_id"],merged["event_id"])
        self.assertEqual(merged["residual_spans"],[[10.96,12.6]])
        self.assertIn(second["event_id"],merged["prior_event_ids"])
        self.assertIn("No!",merged["alternatives"])
        self.assertEqual(separate["event_id"],third["event_id"])
        self.assertIs(ar.adjudicate(result,10.),result)
