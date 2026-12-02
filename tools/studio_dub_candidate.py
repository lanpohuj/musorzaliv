"""Build one reviewed dub replacement in an isolated copy of a Studio job.

The replacement WAV comes from a previously auditioned take using the same voice.
Inputs stay read-only. Export uses Studio's ordinary QA and versioned manifest.
"""
import argparse
import json
from pathlib import Path
import shutil
import wave

from dotenv import load_dotenv

from pipeline import dub_timing, twitch_editor as editor, twitch_media as media
from pipeline.overlay import layers
from pipeline.speech_integrity import source_hash
from pipeline.twitch_workflow import CLIP_ID, JOB_ID, Jobs


def replace_pcm(original, take, target, begin, end, *, lead_seconds=0):
    with wave.open(str(original), "rb") as old, wave.open(str(take), "rb") as new:
        if (old.getframerate(),old.getnchannels(),old.getsampwidth()) != (media.RATE,1,2) or (
                new.getframerate(),new.getnchannels(),new.getsampwidth()) != (media.RATE,1,2):
            raise media.EditError("Ожидается моно PCM 48 кГц, 16 бит.")
        start = round(begin * media.RATE)
        length = round(end * media.RATE)-start
        lead = round(lead_seconds*media.RATE)
        if not 0 <= start < start+length <= old.getnframes() or not 0 <= lead <= length-new.getnframes() or not new.getnframes():
            raise media.EditError("Новая реплика не помещается в предыдущий звуковой интервал.")
        with wave.open(str(target), "wb") as result:
            result.setparams(old.getparams())
            result.writeframes(old.readframes(start))
            result.writeframes(bytes(2*lead))
            result.writeframes(new.readframes(new.getnframes()))
            result.writeframes(bytes(2*(length-lead-new.getnframes())))
            old.setpos(start+length)
            result.writeframes(old.readframes(old.getnframes()-start-length))


def candidate(job, clip_id, turn_id, wav, russian, voice_id):
    state = job.read()
    clip = next((row for row in state["clips"] if row["id"] == clip_id and row["selected"]),None)
    cached = job.prepared_media(state,clip) if clip else None
    if not cached or not cached[1] or clip.get("dub_gaps"):
        raise media.EditError("Нужен готовый клип с проверенной русской дорожкой.")
    prepared, voice = cached
    before = prepared["timeline"]
    matching = [i for i,row in enumerate(before) if row.get("translation_id") == turn_id
                and len(row.get("semantic_ids", [turn_id])) == 1]
    if len(matching) != 1:
        raise media.EditError("Выберите одну проверенную, несклеенную реплику по ID.")
    i = matching[0]
    old = before[i]
    if state["voices"].get(old["role"]) != voice_id:
        raise media.EditError("ID голоса образца должен совпадать с голосом говорящего.")
    if not 0 < len(russian) <= 400 or any(mark in russian for mark in "[]"):
        raise media.EditError("Введите утверждённый русский текст без служебных ремарок.")

    class AuditionTake:
        model = old["tts_model"]

        def synthesize(self, reference, text, tone):
            if reference != voice_id or text != russian:
                raise media.EditError("Сведения об образце изменились.")
            return wav.read_bytes()

    work = job.folder / clip_id
    revision = editor.stable_id([turn_id,russian,source_hash(wav),voice_id])
    take_work = work / ("candidate-" + revision)
    take_work.mkdir(exist_ok=True)
    line = {key:old[key] for key in ("translation_id","start","end","role","voice_assignment",
                                    "english","emotion","source_span") if key in old}
    line.update(russian=russian,full_russian_translation=old.get("full_russian_translation",old["russian"]))
    caption_enabled = layers(prepared["overlay_mode"])[0]
    # Match the normal verification policy for the saved overlay mode. Both
    # paths retain the recognized word anchors for later visual editing.
    take, updated, cues = editor.dub_turn(line,voice_id,take_work,AuditionTake(),None,job.local_speech,
                                         build_captions=caption_enabled)
    shift = old["output_slot_start"]-old["start"]
    first,last = updated["heard_words"][0],updated["heard_words"][-1]
    after = [*before[:i],updated,*before[i+1:]]
    dialogue = dict(prepared["dialogue"])
    previous_gaps = dub_timing.uncovered_speech(dialogue["source_speech"],before)
    gaps = dub_timing.uncovered_speech(dialogue["source_speech"],after)
    lead = 0.
    if any(gap not in previous_gaps for gap in gaps):
        old_tail = old["start"]+old["heard_words"][-1]["end"]
        new_tail = updated["start"]+last["end"]
        available = max(0., old["end"]-updated["end"]-1/media.RATE)
        lead = min(available,max(0.,old_tail-new_tail))
        updated.update(start=updated["start"]+lead,end=updated["end"]+lead)
        cues = [dict(cue,start=cue["start"]+lead,end=cue["end"]+lead) for cue in cues]
        gaps = dub_timing.uncovered_speech(dialogue["source_speech"],after)
    if any(gap not in previous_gaps for gap in gaps):
        raise media.EditError("После замены появился разрыв в дубляже.")
    dialogue["audition_gaps"] = gaps
    updated.update(output_slot_start=updated["start"]+shift,output_audio_end=updated["end"]+shift,
                   output_speech_start=updated["start"]+shift+first["start"],
                   output_speech_end=updated["start"]+shift+last["end"],
                   output_captions=[dict(cue,start=cue["start"]+shift,end=cue["end"]+shift)
                                    for cue in cues] if caption_enabled else [],
                   coverage_status="human_verified",timing_status="ready")
    audio = work / f"voice-{revision}.wav"
    temporary = audio.with_suffix(".partial.wav")
    try:
        replace_pcm(voice,take,temporary,old["start"],old["end"],lead_seconds=lead)
        temporary.replace(audio)
    finally:
        temporary.unlink(missing_ok=True)
    all_cues = [cue for cue in prepared["cues"] if
                cue["end"] <= old["start"] or old["end"] <= cue["start"]]
    if caption_enabled:
        all_cues = sorted([*all_cues,*cues],key=lambda cue:cue["start"])
    words_before = job.prepared_caption_words(clip,prepared)
    words_after = job.caption_words(after)
    if clip.get("caption_edits"):
        edits = []
        for edit in clip["caption_edits"]:
            base = words_before[edit["index"]]
            matches = [j for j,word in enumerate(words_after) if word == base]
            if len(matches) != 1:
                raise media.EditError("Замена затронула ручную правку субтитров. Сначала согласуйте её отдельно.")
            edits.append(dict(edit,index=matches[0]))
        media.corrected_caption_words(words_after,edits,clip["end"]-clip["start"],strict=True)
        clip["caption_edits"] = edits
    clip["narration_revision"] = revision
    identity = job.preview_identity(state,clip)
    prepared.update(key=identity,media_key=job.media_identity(state,clip),timeline=after,cues=all_cues,
                    timed_words=words_after,voice_file=audio.name,voice_sha256=source_hash(audio),dialogue=dialogue)
    # The copied preview is stale; the new export and draft WAV are independent.
    clip.update(preview_key=None,spoken=after)
    editor.write_json(work/"prepared.json",prepared)
    job.update(clips=state["clips"])
    job.export(focus=[clip_id])
    row = editor.read_json(job.output/"manifest.json")["clips"][clip_id]
    if row["render_identity"] != identity:
        raise media.EditError("Новый MP4 не прошёл штатную проверку Studio.")
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("jobs","exports","candidate-root","wav"):
        parser.add_argument("--"+name,type=Path,required=True)
    for name in ("job","clip","turn","voice","approved-russian"):
        parser.add_argument("--"+name,required=True)
    args = parser.parse_args()
    if not JOB_ID.fullmatch(args.job) or not CLIP_ID.fullmatch(args.clip) or not editor.VOICE_ID.fullmatch(args.voice):
        parser.error("Некорректный ID задачи, клипа или голоса.")
    load_dotenv(".env",interpolate=False)
    root = args.candidate_root.resolve()
    job_dir = (args.jobs/args.job).resolve()
    export_dir = (args.exports/f"twitch-{args.job}").resolve()
    if any(root.is_relative_to(source) for source in (job_dir,export_dir)):
        parser.error("Выберите отдельную папку кандидата вне задачи и её экспортов.")
    root.mkdir(parents=True,exist_ok=False)
    shutil.copytree(job_dir,root/"jobs"/args.job)
    shutil.copytree(export_dir,root/"exports"/export_dir.name)
    job = Jobs(root/"jobs",root/"exports").get(args.job)
    try:
        row = candidate(job,args.clip,args.turn,args.wav.resolve(),args.approved_russian.strip(),args.voice)
    except media.EditError as error:
        parser.exit(1,str(error)+"\n")
    print(json.dumps({"file":str(job.output/row["file"]),"qa":row["qa_status"]},ensure_ascii=False))


if __name__ == "__main__":
    main()
