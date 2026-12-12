import unittest

from pipeline import translation_coverage as tc


class TranslationCoverageTests(unittest.TestCase):
    def test_contextual_entity_paraphrase_requires_explicit_independent_equivalence(self):
        original = "За крепежом можно зайти в «Зориван»."
        revised = "За крепежом можно зайти в магазин."
        block = dict(id="a", source_text="For fasteners you can stop by Zorivan.",
                     adapted_text=original, translated_text=original)

        def review(status):
            def call(stage, rows, context, schema):
                if stage == "evidence-grounded-dub-repair":
                    return schema(lines=[dict(id="a", text=revised, repair_type="REPHRASE_WITH_SAME_MEANING",
                                              explanation="Confirmed incidental store reference.")])
                self.assertEqual(stage, "audit-neutral-source-reference")
                return schema(lines=[dict(id="a", status=status, source_quote="Zorivan", reason="Context.")])
            return tc.evidence_grounded_repair(block, call, issue="ASR_UNCERTAIN", available_seconds=4,
                                               previous="", following="", readings=[],
                                               strategy="contextual_entity_rephrase")

        self.assertEqual(review("equivalent"), revised)
        self.assertIsNone(review("wording_only"))
        self.assertIsNone(review("changed"))

    def test_numbered_hook_keeps_the_label_attached_to_its_spoken_tip(self):
        transcript = [dict(start=0., end=.44, text="3."),
                      dict(start=.80, end=3.2, text="Keep calling Halifax.")]
        block, = tc.source_blocks("clip", transcript)
        self.assertEqual(block["source_text"], "3. Keep calling Halifax.")
        self.assertEqual(block["source_rows"], [0, 1])
        self.assertIsNone(tc.surface_issue(dict(block, adapted_text="Третье. Продолжай звонить Галифаксу.")))
        self.assertIsNotNone(tc.surface_issue(dict(block, adapted_text="Второе. Продолжай звонить Галифаксу.")))

    def test_uncertain_diarization_does_not_split_an_unfinished_sentence(self):
        from pipeline import translation_coverage as coverage

        rows = [dict(start=40.04, end=43.68, text="I'll show you how to get this outfit in", speaker="streamer"),
                dict(start=43.68, end=44.9, text="free roam.", speaker="unknown")]
        block, = coverage.source_blocks("manual-clip", rows)
        self.assertEqual(block["source_text"], "I'll show you how to get this outfit in free roam.")
        self.assertEqual(block["source_rows"], [0, 1])
        self.assertEqual(block["source_speaker"], "streamer")
        rows[1]["speaker"] = "guest"
        self.assertEqual(len(coverage.source_blocks("manual-clip", rows)), 2)

    def test_contiguous_controller_sentence_survives_asr_row_and_duration_boundary(self):
        rows = [
            dict(start=7.86, end=13.76, text="In this game you press R2 to put a coffee table together with your sweetie, press L2 to feel"),
            dict(start=13.76, end=18.62, text="a pregnant mommy's tummy, and press X to go pick up flowers for your girlfriend."),
        ]
        expected = " ".join(row["text"] for row in rows)
        blocks = tc.source_blocks("clip", rows)
        self.assertEqual([b["source_text"] for b in blocks], [expected])
        self.assertEqual(blocks[0]["source_rows"], [0, 1])
        words = expected.split()
        long_row = dict(start=7.86, end=21.46, text=expected,
                        words=[dict(start=7.86+i*.4, end=8.26+i*.4, word=w) for i,w in enumerate(words)])
        self.assertEqual([b["source_text"] for b in tc.source_blocks("clip", [long_row])], [expected])

    def test_empty_translation_cannot_be_published_as_verified(self):
        clip = dict(start=0, end=9)
        tc.publish(clip, [])
        self.assertFalse(clip["scripted"])

    def test_source_ids_survive_repeated_timestamps_and_include_the_last_line(self):
        rows = [dict(start=0., end=2., text="I thought he was hilarious.", speaker="streamer"),
                dict(start=0., end=1., text="And I do not like her.", speaker="guest"),
                dict(start=96., end=98., text="That is why I stopped playing.")]
        blocks = tc.source_blocks("clip", rows)
        self.assertEqual(len({b["id"] for b in blocks}), 3)
        self.assertEqual(blocks[-1]["source_text"], rows[-1]["text"])
        self.assertEqual(blocks[1]["speaker"], "guest")
        self.assertEqual([b["id"] for b in blocks], [b["id"] for b in tc.source_blocks("clip", rows)])

    def test_unanchored_or_cross_block_omission_is_a_suspicion(self):
        block = {"id": "a", "source_text": "I don't like her."}
        finding = tc.Verdict(id="a", status="changed", source_quote="And that was fun", reason="and")
        self.assertEqual(tc.coverage(block, finding)["coverage_status"], "suspected")
        self.assertFalse(tc.coverage(block, finding)["grounded"])

    def test_truncated_batch_and_duplicate_id_are_not_complete(self):
        response = tc.FullBatch(lines=[
            tc.FullLine(id="a", text="Первая фраза", speaker="streamer", emotion="neutral"),
            tc.FullLine(id="a", text="Дубль", speaker="streamer", emotion="neutral"),
            tc.FullLine(id="b", text="Вторая фраза", speaker="streamer", emotion="neutral"),
        ])
        self.assertEqual(set(tc.unique_lines(response.lines, {"a", "b", "c"})), {"b"})

    def test_semantic_repair_hits_only_the_block_that_lost_negation(self):
        rows = [
            dict(start=0., end=3., text="I don't like her."),
            dict(start=3., end=6., text="You cannot get rid of her."),
            dict(start=6., end=8., text="And that's why I stopped."),
        ]
        blocks = tc.source_blocks("clip", rows)
        ids = [b["id"] for b in blocks]
        russian = dict(zip(ids, ["Она мне не нравится.", "От неё можно избавиться.",
                                 "Поэтому я перестал играть."]))
        calls = []

        def provider(stage, batch, context, schema):
            calls.append((stage, [row["id"] for row in batch]))
            if stage in {"full", "semantic-repair"}:
                return schema(lines=[tc.FullLine(id=row["id"], text=(
                    "От неё нельзя избавиться." if stage == "semantic-repair" else russian[row["id"]]),
                    speaker="streamer", emotion="neutral") for row in batch])
            if stage == "adapt":
                return schema(lines=[tc.TextLine(id=row["id"], text=row["russian"]) for row in batch])
            return schema(lines=[tc.Verdict(id=row["id"],
                status=("changed" if row["russian"] == "От неё можно избавиться." else
                        "wording_only" if row["id"] == ids[-1] else "equivalent"),
                source_quote="cannot get rid" if row["id"] == ids[1] else "",
                reason="Утрачено отрицание" if row["id"] == ids[1] else "") for row in batch])

        tc.process(blocks, [], provider)
        clip = dict(start=714.22, end=722.22)
        tc.publish(clip, blocks)
        self.assertEqual(clip["translation_status"], "verified")
        self.assertEqual([(stage, group) for stage, group in calls if stage.endswith("repair")],
                         [("semantic-repair", [ids[1]]), ("audit-repair", [ids[1]])])
        self.assertEqual(blocks[1]["first_translation"], russian[ids[1]])
        self.assertEqual(clip["turns"][1]["russian"], "От неё нельзя избавиться.")
        self.assertEqual(clip["turns"][1]["source_span"]["start"], 717.22)
        tc.process(tc.source_blocks("clip", rows), blocks,
                   lambda *args: self.fail("Verified blocks should not request more translation"))

    def test_uncertain_optional_adaptation_can_audit_the_saved_full_translation(self):
        from pipeline.river_analysis_state import RiverUncertain

        blocks = tc.source_blocks("clip", [dict(start=0., end=3., text="I do not like her.")])
        pending = dict(token="test", request_id="fixture", http_status=429)
        missed = []
        calls = []

        def provider(stage, rows, context, schema):
            calls.append(stage)
            if stage == "full":
                return schema(lines=[dict(id=rows[0]["id"], text="Она мне не нравится.",
                                          speaker="streamer", emotion="neutral")])
            if stage == "adapt":
                raise RiverUncertain(pending)
            self.assertEqual(rows[0]["russian"], "Она мне не нравится.")
            return schema(lines=[dict(id=rows[0]["id"], status="equivalent", source_quote="", reason="")])

        tc.process(blocks, [], provider, defer_optional=missed.append)
        self.assertEqual(calls, ["full", "adapt", "audit"])
        self.assertEqual(missed[0].pending, pending)
        self.assertEqual(blocks[0]["coverage_status"], "equivalent")
        self.assertEqual(blocks[0]["adaptation_request_id"], "fixture")

    def test_trailing_response_gap_stays_missing_and_prevents_a_complete_script(self):
        source = [dict(start=i, end=i+1.3, text=f"Sentence {i}.") for i in range(0, 126, 2)]
        blocks = tc.source_blocks("long", source)
        self.assertGreater(len(blocks), 55)
        last = blocks[-1]["id"]
        recovered = []

        def provider(stage, batch, context, schema):
            if stage == "missing-repair":
                recovered.extend(row["id"] for row in batch)
                return schema(lines=[])
            if stage == "full":
                self.assertLessEqual(len(batch), 6)
                return schema(lines=[tc.FullLine(id=r["id"], text=f"Реплика {r['source'].split()[1]}", speaker="streamer", emotion="neutral")
                                     for r in batch if r["id"] != last])
            if stage == "adapt":
                return schema(lines=[])
            return schema(lines=[tc.Verdict(id=r["id"], status="equivalent", source_quote="", reason="")
                                 for r in batch])

        tc.process(blocks, [], provider)
        clip = dict(start=0, end=126)
        tc.publish(clip, blocks)
        self.assertEqual(recovered, [last])
        self.assertEqual(clip["translation_status"], tc.NEEDS_REVIEW)
        self.assertEqual(clip["translation_missing"], 1)
        self.assertEqual(clip["translation_suspicions"], 0)
        self.assertEqual(len(clip["turns"]), len(source)-1)

    def test_interrupted_targeted_repair_resumes_the_same_request(self):
        from pipeline.river_analysis_state import RiverAnalysisStop

        source = [dict(start=0., end=5., text="You cannot get rid of her.")]
        wrong = "От неё можно избавиться."
        correct = "От неё нельзя избавиться."
        for interrupted in ("missing-repair", "audit-full", "semantic-repair", "audit-repair"):
            with self.subTest(interrupted=interrupted):
                blocks = tc.source_blocks("clip", source)
                attempts = []

                def provider(stage, rows, context, schema):
                    row = rows[0]
                    if stage == interrupted:
                        attempts.append((rows, context))
                        if len(attempts) == 1:
                            raise RiverAnalysisStop("operator confirmation required")
                    if stage == "full" and interrupted == "missing-repair":
                        return schema(lines=[])
                    if stage in {"full", "missing-repair", "semantic-repair"}:
                        text = wrong if stage == "full" else correct
                        return schema(lines=[tc.FullLine(id=row["id"], text=text,
                                                         speaker="streamer", emotion="neutral")])
                    if stage == "adapt":
                        text = "Ты можешь от неё избавиться." if interrupted != "missing-repair" else correct
                        return schema(lines=[tc.TextLine(id=row["id"], text=text)])
                    equivalent = row["russian"] == correct
                    return schema(lines=[tc.Verdict(id=row["id"], status="equivalent" if equivalent else "changed",
                                                   source_quote="cannot get rid", reason="Утрачено отрицание")])

                with self.assertRaises(RiverAnalysisStop):
                    tc.process(blocks, [], provider)
                clip = dict(start=0., end=5.)
                tc.publish(clip, blocks)
                self.assertFalse(clip["scripted"])
                resumed = tc.source_blocks("clip", source)
                tc.process(resumed, clip["translation_blocks"], provider)
                self.assertEqual(len(attempts), 2)
                self.assertEqual(attempts[0], attempts[1])
                tc.publish(clip, resumed)
                self.assertTrue(clip["scripted"])
                self.assertEqual(clip["turns"][0]["russian"], correct)

    def test_two_sentences_can_share_one_russian_turn_and_nearby_context(self):
        source = [
            dict(start=1., end=2., text="I am stuck,"),
            dict(start=2., end=3., text="and I can't leave."),
            dict(start=3., end=4., text="Honestly, I’m done."),
        ]
        blocks = tc.source_blocks("clip", source)
        self.assertEqual([b["source_rows"] for b in blocks], [[0, 1], [2]])

        def provider(stage, batch, context, schema):
            rows = [("Я в ловушке и уйти не могу." if i == 0 else "С меня хватит.") for i in range(len(batch))]
            if stage == "full":
                return schema(lines=[tc.FullLine(id=r["id"], text=t, speaker="streamer", emotion="neutral")
                                     for r,t in zip(batch, rows, strict=True)])
            if stage == "adapt":
                return schema(lines=[])
            return schema(lines=[tc.Verdict(id=r["id"], status="equivalent", source_quote="", reason="")

                                 for r in batch])
        tc.process(blocks, [], provider)
        clip = dict(start=0, end=5)
        tc.publish(clip, blocks)
        self.assertTrue(clip["scripted"])
        self.assertEqual(clip["turns"][0]["russian"], "Я в ловушке и уйти не могу.")

    def test_overlap_and_bad_offset_are_not_ready_for_tts(self):
        blocks = tc.source_blocks("clip", [
            dict(start=1., end=4., text="First.", speaker="streamer"),
            dict(start=2., end=3., text="Other.", speaker="guest"),
            dict(start=5., end=6., text="Unknown."),
            dict(start=7., end=8., text="Wrong time.", speaker="streamer"),
        ])
        for b in blocks:
            b.update(coverage_status="equivalent", translated_text="Реплика", adapted_text="Реплика", emotion="neutral")
        blocks[-1].update(start=11, end=12)
        tc.timing(blocks, 15)
        self.assertEqual([b["timing_status"] for b in blocks], ["overlap", "overlap", "ready", "misaligned"])
        self.assertFalse(tc.ready(blocks))

    def test_unknown_source_uses_default_voice_only_after_semantic_qa(self):
        blocks = tc.source_blocks("clip", [dict(start=0., end=2., text="Let's go.")])
        block = blocks[0]
        block.update(translated_text="Поехали.", adapted_text="Поехали.", emotion="excited", coverage_status="equivalent")
        clip = dict(start=0., end=2.)
        tc.publish(clip, blocks)
        self.assertTrue(clip["scripted"])
        self.assertEqual(block["speaker"], "unknown")
        self.assertEqual(clip["turns"][0]["role"], "streamer")
        self.assertEqual(clip["turns"][0]["voice_assignment"], "default")
        block["coverage_status"] = "suspected"
        tc.publish(clip, blocks)
        self.assertFalse(clip["scripted"])

    def test_manual_confirmation_is_tied_to_exact_current_text(self):
        from pipeline.twitch_web import TranslationEdit

        blocks = tc.source_blocks("clip", [dict(start=1., end=3., text="I don't like her.")])
        blocks[0].update(coverage_status="suspected", translated_text="Она мне нравится.",
                         adapted_text="Она мне нравится.", speaker="streamer", emotion="neutral")
        clip = dict(start=100., end=110., translation_blocks=blocks, preview_key="old")
        params = dict(id=blocks[0]["id"], start=1., end=3., speaker="streamer")
        tc.apply_edits(clip, [TranslationEdit(**params, text="Она мне не нравится.", confirmed=True)])
        self.assertEqual(clip["translation_status"], "verified")
        self.assertIsNone(clip["preview_key"])
        self.assertEqual(clip["translation_blocks"][0]["translated_text"], "Она мне нравится.")
        tc.apply_edits(clip, [TranslationEdit(**params, text="Она мне нравится.")])
        self.assertEqual(clip["translation_status"], tc.NEEDS_REVIEW)

    def test_new_stage_caches_survive_reload_and_story_map_survives_partial_failure(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        from pipeline import twitch_editor as editor
        from pipeline.twitch_workflow import Jobs, Job

        class Provider(editor.EditingModel):
            def __init__(self):
                self.calls = []

            def translation_stage(self, stage, rows, context, schema):
                self.calls.append(stage)
                if stage == "full":
                    return schema(lines=[tc.FullLine(id=r["id"], text="Полный текст.", speaker="streamer",
                                                     emotion="neutral") for r in rows]), {"input": 1, "output": 1}
                return schema(lines=[]), {"input": 1, "output": 1}

        with TemporaryDirectory() as directory:
            root = Path(directory)
            job = Jobs(root/"jobs", root/"output").create("", "fixture")
            job.update(story_map={"parts": [{"start": 0, "end": 6}], "edits": ["keep"]})
            clip = dict(id="first", start=0., end=6., source_sha256="source")
            rows = [dict(start=0., end=3., text="An incomplete example.")]
            original = job.read()["story_map"]
            p = Provider()
            with patch.object(editor, "analysis_config", return_value=("Fixture", "fixture", True)):
                with self.assertRaises(tc.ReviewRequired):
                    job._translate_blocks(clip, "identity", rows, p, None)
                self.assertEqual(p.calls, ["full", "adapt", "audit", "audit-missing"])
                job.update(clips=[clip])
                resumed = Job(job.folder, root/"output")
                reloaded = resumed.read()["clips"][0]
                with self.assertRaises(tc.ReviewRequired):
                    resumed._translate_blocks(reloaded, "identity", rows, p, None)
                self.assertEqual(p.calls, ["full", "adapt", "audit", "audit-missing"])
                self.assertEqual(resumed.read()["story_map"], original)
                self.assertEqual(reloaded["translation_status"], tc.NEEDS_REVIEW)

    def test_semantic_audit_cannot_accept_the_untranslated_english_from_real_response(self):
        verdict = tc.Verdict(id="a", status="equivalent", source_quote="", reason="")
        source = "Trevor was hilarious but you are forced into this"
        defective = {"source_text": source, "adapted_text": "Тревор смешной, но выforced into this"}
        self.assertEqual(tc.coverage(defective, verdict)["structural_kind"], "english")
        self.assertEqual(tc.coverage({"source_text": source,
            "adapted_text": "Тревор был уморительным, а тут тебе навязывают это"}, verdict)["coverage_status"], "equivalent")
        self.assertEqual(tc.coverage({"source_text": "entire 100 hours of this game",
            "adapted_text": "все сто часов игры"}, verdict)["coverage_status"], "equivalent")
        self.assertEqual(tc.coverage({"source_text": "entire 100 hours of this game",
            "adapted_text": "всю игру"}, verdict)["structural_kind"], "number")

    def test_existing_voice_audio_reused_when_another_blocks_text_changes(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from types import SimpleNamespace
        from unittest.mock import Mock, patch
        from pipeline import twitch_editor as editor, twitch_media as media

        with TemporaryDirectory() as directory:
            work = Path(directory)
            wave = work / "test.wav"
            media.ffmpeg("-f", "lavfi", "-i", "sine=d=0.5", str(wave))
            fish = Mock(model="voice-fixture")
            fish.synthesize.return_value = wave.read_bytes()
            speech = Mock()
            speech.provenance.return_value = {"model":"fixture"}
            model = SimpleNamespace(model="translation-fixture")

            def verify(path, turn, length, speech, build):
                return ([{"words": [{"word": turn["russian"], "start": .1, "end": .2}]}], [], None)

            def turn(id, text):
                return {"translation_id":id, "start":0., "end":1., "russian":text,
                        "emotion":"neutral", "english":"test"}

            with patch.object(editor, "verified_dub_words", side_effect=verify):
                editor.dub_turn(turn("a","Первая"), "voice", work, fish, model, speech, build_captions=False)
                editor.dub_turn(turn("b","Вторая"), "voice", work, fish, model, speech, build_captions=False)
                editor.dub_turn(turn("a","Первая"), "voice", work, fish, model, speech, build_captions=False)
                editor.dub_turn(turn("b","Исправлена"), "voice", work, fish, model, speech, build_captions=False)
            self.assertEqual([c.args[1] for c in fish.synthesize.call_args_list], ["Первая", "Вторая", "Исправлена"])

    def test_alternate_fish_take_has_its_own_reusable_evidence(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import Mock, patch
        from pipeline import twitch_editor as editor, twitch_media as media

        with TemporaryDirectory() as directory:
            work = Path(directory)
            wave = work / "test.wav"
            media.ffmpeg("-f", "lavfi", "-i", "sine=d=0.5", str(wave))
            fish = Mock(model="voice-fixture")
            fish.synthesize.return_value = wave.read_bytes()
            speech = Mock()
            speech.provenance.return_value = {"model": "fixture"}
            turn = dict(start=0., end=1., russian="Пример", emotion="neutral")
            heard = [{"words": [dict(word="Пример", start=.1, end=.2)]}]
            with patch.object(editor, "verified_dub_words", return_value=(heard, [], None)):
                normal = editor.dub_turn(turn, "voice", work, fish, None, speech, build_captions=False)
                alternate = editor.dub_turn(turn, "voice", work, fish, None, speech,
                                           build_captions=False, alternate_take=True)
                resumed = editor.dub_turn(turn, "voice", work, fish, None, speech,
                                         build_captions=False, alternate_take=True)
            self.assertNotEqual(normal[0], alternate[0])
            self.assertEqual(resumed[0], alternate[0])
            self.assertEqual(fish.synthesize.call_count, 2)

    def test_resuming_prefers_a_verified_alternate_when_primary_failed(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import Mock, patch
        from pipeline import twitch_editor as editor, twitch_media as media

        with TemporaryDirectory() as directory:
            work = Path(directory)
            fixture = work/"source.wav"
            media.ffmpeg("-f", "lavfi", "-i", "sine=d=0.5", str(fixture))
            fish = Mock(model="fixture")
            fish.synthesize.return_value = fixture.read_bytes()
            speech = Mock()
            speech.provenance.return_value = {"model": "fixture"}
            turn = dict(start=0., end=1., russian="Пример", emotion="neutral")
            evidence = ([{"words": [dict(word="Пример", start=.1, end=.2)]}], [], None)
            error = editor.DubVerificationError("Primary take failed")
            with patch.object(editor, "verified_dub_words", side_effect=[error, evidence]) as verify:
                with self.assertRaises(editor.DubVerificationError):
                    editor.dub_turn(turn, "voice", work, fish, None, speech, build_captions=False)
                alternate = editor.dub_turn(turn, "voice", work, fish, None, speech,
                                            build_captions=False, alternate_take=True)
                resumed = editor.dub_turn(turn, "voice", work, fish, None, speech, build_captions=False)
            self.assertEqual(resumed[0], alternate[0])
            self.assertEqual(verify.call_count, 2)
            self.assertEqual(fish.synthesize.call_count, 2)

    def test_audio_only_verification_accepts_rdr_spelling_and_tokenization_without_losing_meaning(self):
        from pipeline.speech_integrity import same_unsubtitled_speech
        self.assertTrue(same_unsubtitled_speech("Из РДР 2, ты с ней неразлучен.",
                                               "Из RDR два, ты с ней не разлучен."))
        self.assertFalse(same_unsubtitled_speech("Из РДР 2, ты с ней неразлучен.",
                                                "Из RDR два, ты с ней разлучен."))

    def test_sparse_audit_includes_already_verified_immediate_neighbors(self):
        source = [
            dict(start=0., end=1., text="They thought it would work."),
            dict(start=1., end=2., text="And it just has."),
            dict(start=2., end=3., text="Not. Here's why."),
        ]
        blocks = tc.source_blocks("clip", source)
        russian = ["Они думали, это сработает.", "А получилось…", "Не получилось. И вот почему."]
        for i, block in enumerate(blocks):
            block.update(translated_text=russian[i], adapted_text=russian[i], speaker="streamer",
                         emotion="neutral", adaptation_done=True,
                         coverage_status="suspected" if i == 1 else "equivalent")

        def provider(stage, batch, context, schema):
            self.assertEqual(stage, "audit")
            self.assertEqual([row["id"] for row in batch], [blocks[1]["id"]])
            adjacent = context["neighbors_by_id"][blocks[1]["id"]]
            self.assertEqual(adjacent["previous"], source[0]["text"])
            self.assertEqual(adjacent["following"], source[2]["text"])
            self.assertEqual(adjacent["following_russian"], russian[2])
            return schema(lines=[tc.Verdict(id=blocks[1]["id"], status="equivalent", source_quote="", reason="")])

        tc.process(tc.source_blocks("clip", source), blocks, provider)

    def test_source_attested_game_title_is_not_untranslated_dialogue(self):
        verdict = tc.Verdict(id="a", status="equivalent", source_quote="", reason="")
        source = "I played Pillars of the Earth, but you are forced into this."
        name = {"source_text": source, "adapted_text": "Я играл в «Pillars of the Earth», но тут тебя вынуждают."}
        self.assertEqual(tc.coverage(name, verdict)["coverage_status"], "equivalent")
        copied = {**name, "adapted_text": name["adapted_text"] + " А дальше «you are forced into this»."}
        self.assertEqual(tc.coverage(copied, verdict)["structural_kind"], "english")
        invented = {**name, "source_text": "I played a different game."}
        self.assertEqual(tc.coverage(invented, verdict)["structural_kind"], "english")

    def test_unconfirmed_edits_and_absent_verdict_are_not_validator_suspicions(self):
        from pipeline.twitch_web import TranslationEdit
        blocks = tc.source_blocks("clip", [dict(start=1, end=2, text="I don't like her.")])
        blocks[0].update(coverage_status="equivalent", translated_text="Она мне не нравится.",
                         adapted_text="Она мне не нравится.", speaker="streamer", emotion="neutral")
        clip = dict(start=100, end=105, translation_blocks=blocks)
        tc.apply_edits(clip, [TranslationEdit(id=blocks[0]["id"], text="Она мне не по душе.",
                                              start=1, end=2, speaker="streamer")])
        self.assertEqual(clip["translation_status"], tc.NEEDS_REVIEW)
        self.assertEqual(clip["translation_pending"], 1)
        self.assertEqual(clip["translation_suspicions"], 0)
        self.assertEqual(tc.coverage(clip["translation_blocks"][0], None)["coverage_status"], "pending_review")

        old = clip["translation_blocks"][0]
        old["coverage_status"] = "suspected"
        tc.refresh_review_counts(clip)
        self.assertEqual(clip["translation_pending"], 1)
        self.assertEqual(clip["translation_suspicions"], 0)


class SpokenNumberCoverageTests(unittest.TestCase):
    def test_chapter_ordinals_and_whisper_grouping_keep_numbers(self):
        examples = [
            ("Do not finish Chapter 1.", "Не заканчивайте первую главу."),
            ("before Chapter 1 finishes", "до завершения первой главы"),
            ("put $5 ,000 into savings and move into Chapter 2", "положите 5000 долларов перед второй главой"),
            ("put $10,000 into savings", "положите 10 000 долларов в сбережения"),
            ("put $5,000 into savings", "положите пять тысяч долларов в сбережения"),
            ("came out with a $4 ,000 bag", "вынес сумку с четырьмя тысячами долларов"),
            ("you have 25 minutes", "у вас двадцать пять минут"),
            ("a 20 minute police chase", "двадцатиминутная погоня с полицией"),
        ]
        for source, russian in examples:
            with self.subTest(source=source):
                self.assertIsNone(tc.surface_issue(dict(source_text=source, adapted_text=russian)))

    def test_wrong_ordinal_amount_and_cardinal_are_rejected(self):
        examples = [
            ("finish Chapter 2", "закончите первую главу"),
            ("put $5 ,000 into savings", "положите 500 долларов в сбережения"),
            ("I need 1 dollar", "Мне нужен первый доллар"),
            ("put $5 into savings", "положите пять тысяч долларов в сбережения"),
            ("came out with a $4 ,000 bag", "вынес сумку с тремя тысячами долларов"),
        ]
        for source, russian in examples:
            with self.subTest(source=source):
                self.assertEqual(tc.surface_issue(dict(source_text=source, adapted_text=russian))["structural_kind"], "number")

    def test_incomplete_batch_audit_retries_only_the_omitted_block(self):
        source = [dict(start=0., end=3., text="Good morning."),
                  dict(start=4., end=7., text="Keep going.")]
        blocks = tc.source_blocks("audit-retry", source)
        retried = []

        def provider(stage, rows, context, schema):
            if stage == "full":
                return schema(lines=[dict(id=row["id"], text=text, speaker="streamer", emotion="neutral")
                                     for row, text in zip(rows, ("Доброе утро.", "Продолжайте."))])
            if stage == "adapt":
                return schema(lines=[])
            if stage == "audit":
                rows = rows[:1]
            if stage == "audit-missing":
                retried.extend(row["id"] for row in rows)
            return schema(lines=[dict(id=row["id"], status="equivalent", source_quote="", reason="") for row in rows])

        tc.process(blocks, [], provider)
        self.assertEqual(retried, [blocks[1]["id"]])
        self.assertTrue(tc.ready(blocks))

    def test_merged_delivery_repair_requires_all_original_verified_units(self):
        blocks = [dict(id="a", source_text="Guess what?", translated_text="Угадайте, что?",
                       coverage_status="equivalent"),
                  dict(id="b", source_text="They cannot hear you.", translated_text="Они не могут вас услышать.",
                       coverage_status="human_verified")]
        delivery = dict(semantic_ids=["a", "b"], russian="Угадайте, что? Они не могут вас услышать.")
        merged = tc.delivery_repair_block(delivery, blocks)
        self.assertEqual(merged["source_text"], "Guess what? They cannot hear you.")
        self.assertEqual(merged["adapted_text"], delivery["russian"])
        self.assertIsNone(tc.delivery_repair_block(delivery, blocks[:1]))
        blocks[1]["coverage_status"] = "suspected"
        self.assertIsNone(tc.delivery_repair_block(delivery, blocks))

    def test_retiming_reuses_verified_text_only_for_identical_source_words(self):
        saved = [dict(id="old", source_text="The gun is on the map.", source_start=1.0, source_end=4.0,
                      translated_text="Оружие на карте.", adapted_text="На карте есть оружие.",
                      coverage_status="equivalent", emotion="neutral", speaker="streamer"),
                 dict(id="old-2", source_text="Do not fire.", source_start=5.0, source_end=6.0,
                      translated_text="Не стреляй.", adapted_text="Не стреляй.",
                      coverage_status="equivalent", emotion="neutral", speaker="streamer")]
        newer = tc.source_blocks("trimmed", [dict(start=1.02, end=3.97, text="The gun is on the map."),
                                             dict(start=5.0, end=6.0, text="Do fire.")])
        reused = tc.reuse_trimmed_translation(newer, saved)
        self.assertEqual([block["id"] for block in reused], [newer[0]["id"]])
        self.assertEqual(reused[0]["source_start"], 1.02)
        self.assertEqual(reused[0]["adapted_text"], "На карте есть оружие.")

    def test_recovered_row_does_not_rename_unchanged_verified_blocks(self):
        a = dict(start=2., end=3., text="Do not fire.")
        b = dict(start=4., end=5., text="Call the police.")
        initial = tc.source_blocks("clip", [a, b])
        for block in initial:
            block["coverage_status"] = "equivalent"
        recovered = tc.source_blocks("clip", [dict(start=.5, end=1., text="Yes."), a, b],
                                     previous_blocks=initial)
        self.assertEqual([x["id"] for x in recovered[1:]], [x["id"] for x in initial])
        self.assertEqual([x["source_rows"] for x in recovered[1:]], [[1], [2]])
