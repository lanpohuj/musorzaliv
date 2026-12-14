from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

from pipeline import dub_recovery, dub_timing, production_operations as ops, twitch_editor as editor
from pipeline.twitch_workflow import Job, Jobs
from pipeline.speech_integrity import source_hash


class IndependentAudioTests(TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        folder = Path(self.tmp.name)
        self.job = Job(folder, folder)
        (folder / "source").write_bytes(b"fixture")
        (folder / "clip").mkdir()
        self.clip = dict(id="clip", title="clip", selected=True, start=10, end=20, source_sha256=source_hash(folder/"source"),
                         asr_review=dict(intervals=[dict(source_start=17, source_end=18, reason="vad_without_asr")]),
                         translation_blocks=[], turns=[])
        for i, text in enumerate(("Привет!", "До завтра!")):
            self.clip["translation_blocks"].append(dict(id=str(i), start=i*2, end=i*2+1, source_start=i*2,
                source_text="hello", adapted_text=text, coverage_status="equivalent", timing_status="ready"))
            self.clip["turns"].append(dict(translation_id=str(i), start=i*2, end=i*2+1, role="streamer",
                english="hello", russian=text, emotion="neutral"))
        self.state = dict(id=self.job.id, source="source", voices=dict(streamer="voice"), clips=[self.clip],
                          dubbing=True, overlay_mode="subtitles_only", studio_finalize=True)
        self.issues = [dict(id="clip", reason="unknown")]
        self.speech = Mock(provenance=Mock(return_value="speech"))
        editor.write_json(self.job.record, self.state)

    def reconcile(self):
        rows = ops.reconcile(self.state, self.issues, set(), now=10)
        self.state["production_operations"] = rows
        return next(r for r in rows.values() if r.get("segment_id") == "0" and r["stage"] == "dub")

    def take(self, turn, voice, work, fish, *args, **kwargs):
        path = work / (turn["translation_id"]*20+".wav")
        path.write_bytes(b"verified")
        spoken = dict(turn, heard_words=[dict(word=turn["russian"])])
        editor.write_json(path.with_suffix(".json"), dict(wav_sha256=source_hash(path), turn=spoken))
        return path, spoken, []

    def test_due_independent_blocks_resume_through_preview(self):
        op = self.reconcile()
        self.assertEqual((op["status"], op["next_action"]), ("queued", "prepare_confirmed_audio"))
        self.assertEqual(op["lifecycle"], "TTS_QUEUED")
        self.assertGreater(op["estimated_cost"], 0)
        for row in self.state["production_operations"].values():
            if row["stage"] == "source_speech":
                row.update(next_retry_at=99)
        self.state.update(status="paused", production_status="recovery_queued")
        editor.write_json(self.job.record, self.state)
        jobs = Jobs(self.job.folder.parent, self.job.folder)
        with patch.object(jobs, "submit_job") as submit, patch.object(jobs, "get", return_value=self.job), \
                patch.object(Path, "glob", return_value=[self.job.record]):
            jobs.resume_due(now=11)
            submit.assert_called_once_with(self.job, "assemble")
        self.assertEqual(self.job.read()["auto_stage"], "preview")
        with patch.object(editor, "dub_turn", side_effect=self.take), patch.object(Job, "local_speech", self.speech):
            self.job.preview()
        self.assertEqual(len(self.job.read()["clips"][0]["block_audio"]), 2)

    def test_failure_is_local_and_verified_sibling_is_reused_after_restart(self):
        def dispatch(turn, *args, **kwargs):
            if turn["translation_id"] == "0":
                raise editor.FishSynthesisUncertain()
            return self.take(turn, *args, **kwargs)
        with patch.object(editor, "dub_turn", side_effect=dispatch) as render:
            self.job.prepare_confirmed_audio(self.state, self.clip, self.speech, cache_only=False)
            self.assertEqual(self.clip["block_audio"]["1"]["status"], "verified")
            op = self.reconcile()
            self.assertEqual(op["terminal_reason"], "uncertain_charge")
            restarted = Job(self.job.folder, self.job.folder)
            restarted.prepare_confirmed_audio(self.state, self.clip, self.speech, cache_only=False)
            self.assertEqual(render.call_count, 2)

    def test_paid_model_fallback_after_local_pass_with_unrelated_source_issue(self):
        paid = []
        def dispatch(turn, voice, work, fish, *args, **kwargs):
            if turn["translation_id"] == "0":
                if fish.model == editor.FISH_MODEL:
                    raise editor.DubVerificationError("bad reading")
                if kwargs.get("cache_only"):
                    raise dub_recovery.CachedTakeUnavailable()
            if not kwargs.get("cache_only"):
                paid.append((voice, fish.model))
            return self.take(turn, voice, work, fish, *args, **kwargs)
        with patch.object(editor, "dub_turn", side_effect=dispatch):
            self.job.prepare_confirmed_audio(self.state, self.clip, self.speech, cache_only=True)
            self.assertFalse(paid)
            self.assertEqual(self.reconcile()["status"], "queued")
            self.job.prepare_confirmed_audio(self.state, self.clip, self.speech, cache_only=False)
            self.assertEqual(paid[-1], ("voice", editor.FISH_RECOVERY_MODELS[0]))
            self.assertEqual(self.reconcile()["lifecycle"], "TTS_VERIFIED")
            self.assertTrue(self.reconcile()["attempts"])

    def test_short_single_word_reserve_has_exact_text_and_same_budget_policy(self):
        turn = dict(russian="Сегодня")
        def dispatch(line, *, cache_only=False, tts_model=None, **kwargs):
            self.assertEqual(line, turn)
            if tts_model:
                if cache_only:
                    raise dub_recovery.CachedTakeUnavailable()
                return "verified"
            raise editor.DubVerificationError("long", timing_status=dub_timing.TIMING_REVIEW)
        self.assertEqual(dub_recovery.recover_take(turn, "today", dispatch, {}, Mock(),
                         fallback_models=("reserve",), allow_paid_fallback=True), "verified")

    def test_missing_translation_requeues_once_and_waits_for_new_evidence(self):
        block = self.clip["translation_blocks"][0]
        block.update(coverage_status="missing", adapted_text="")
        dub = self.reconcile()
        self.assertEqual(dub["status"], "waiting_dependency")
        key, = dub["dependencies"]
        op = self.state["production_operations"][key]
        self.assertEqual(op["next_action"], "audit_existing_translation_with_context")
        self.state.update(recovery_operations=[key], executed_recovery={key: op["next_action"]})
        self.reconcile()
        self.assertEqual(self.state["production_operations"][key]["status"], "blocked")
        self.state.update(recovery_operations=[], executed_recovery={})
        block.update(source_text="new evidence")
        self.reconcile()
        self.assertEqual(self.state["production_operations"][key]["status"], "queued")

    def test_source_dependency_and_cancelled_selection_do_not_dispatch(self):
        self.clip["asr_review"]["intervals"][0].update(source_start=10, source_end=10.2)
        self.assertEqual(self.reconcile()["status"], "waiting_dependency")
        self.clip["selected"] = False
        self.assertEqual(self.reconcile()["status"], "cancelled")
        self.assertIsNone(ops.next_scheduled(self.state["production_operations"]))

    def test_paid_exhaustion_does_not_repeat_on_unrelated_cache_write(self):
        with patch.object(editor, "dub_turn", side_effect=editor.DubVerificationError("mismatch")) as render:
            self.job.prepare_confirmed_audio(self.state, self.clip, self.speech, cache_only=False)
            self.assertEqual(self.reconcile()["status"], "blocked")
            calls = render.call_count
            raw = self.job.folder / "fish-raw"
            raw.mkdir()
            (raw/"unrelated.wav").touch()
            self.job.prepare_confirmed_audio(self.state, self.clip, self.speech, cache_only=False)
            self.assertEqual(render.call_count, calls)

    def test_unreached_handlers_do_not_requeue_each_other(self):
        self.clip["translation_blocks"][1].update(coverage_status="missing", adapted_text="")
        self.reconcile()
        for _ in range(2):
            queued = [r for r in self.state["production_operations"].values()
                      if r.get("handler") and r["status"] == "queued"]
            self.state["recovery_operations"] = [queued[0]["operation_id"]]
            self.reconcile()
        self.assertFalse([r for r in self.state["production_operations"].values()
                          if r.get("handler") and r["status"] == "queued"])

    def test_audited_name_precedes_new_model_dispatch(self):
        sent = []
        def render(line, **options):
            if options.get("cache_only"):
                raise dub_recovery.CachedTakeUnavailable()
            sent.append(line["russian"])
            if "Анна" in line["russian"]:
                return "verified"
            raise editor.DubVerificationError("bad name")
        self.assertEqual(dub_recovery.recover_take(dict(russian="Anna не ушла"), "Anna did not leave",
            render, {}, lambda **kw: None, audited_repair=lambda error: "Анна не ушла",
            fallback_models=("reserve",)), "verified")
        self.assertEqual(sent, ["Anna не ушла", "Анна не ушла"])

    def test_phonetic_audit_preserves_display_and_reuses_take(self):
        saved = {}
        paid = []
        def render(line, **options):
            if not options.get("cache_only"):
                paid.append(line["russian"])
            if options.get("pronunciation_text") == "Анна не ушла":
                return line["russian"]
            raise editor.DubVerificationError("bad name")
        for _ in range(2):
            result = dub_recovery.recover_take(dict(russian="Anna не ушла"), "Anna did not leave",
                render, saved, lambda **kw: None, audited_repair=lambda error: dict(
                    display_text="Anna не ушла", tts_text="Анна не ушла"), fallback_models=("reserve",))
            self.assertEqual(result,"Anna не ушла")
        self.assertEqual(len(paid),2)
