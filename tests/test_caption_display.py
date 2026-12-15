import re
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from pipeline import twitch_media as media
from pipeline.studio_appearance import Appearance
from pipeline.twitch_workflow import Job


def visible_events(path, style):
    rows = [line.split(",", 9) for line in path.read_text().splitlines() if line.startswith("Dialogue:")]
    return [(row[1], row[2], re.sub(r"\{[^{}]*\}", "", row[9])) for row in rows if row[3] == style]


class CaptionDisplayTests(TestCase):
    def test_normalizer_examples_unicode_and_idempotence(self):
        from pipeline.caption_display import normalize_caption_display_text as clean

        examples = (
            ("Перевод $5,000", "Перевод 5 000 долларов"), ("$2500", "2500 долларов"),
            ("$1,250.50", "1 250 запятая 50 долларов"),
            ("Четвёртое:", "Четвёртое"), ("Привет, мир!", "Привет мир"), ("Что?!", "Что"),
            ("20%", "20 процентов"), ("27\u202f000 долларов.", "27 000 долларов"),
            ("ГТА-6", "ГТА 6"), ("«Лусия», (ты где?)", "Лусия ты где"),
            ("Я… —\tда?!", "Я да"), ("слово。слово", "слово слово"),
            ("— …?!", ""), ("1,05%", "1 запятая 05 процентов"), ("−20", "минус 20"),
        )
        for raw, expected in examples:
            with self.subTest(raw=raw):
                self.assertEqual(clean(raw), expected)
                self.assertEqual(clean(expected), expected)

    def test_ass_uses_manual_display_text_and_preserves_intervals_and_cleans_title(self):
        raw = [dict(text="Четвёртое:",start=0.,end=.24),
               dict(text="Что?!",start=.24,end=.5), dict(text="20%",start=.5,end=.8)]
        corrected = media.corrected_caption_words(raw, [dict(index=1,base=raw[1],
                    text="«Лусия»!",start=.24,end=.5)], 1., strict=True)
        style = Appearance().model_dump()
        style["captions"].update(enabled=True, words=1)
        with TemporaryDirectory() as tmp:
            ass = Path(tmp)/"captions.ass"
            media.write_ass(ass, [], timed_words=corrected, appearance=style, duration=1., title="Что?!")
            self.assertEqual(visible_events(ass,"Subtitle"), [
                ("0:00:00.00","0:00:00.24","ЧЕТВЁРТОЕ"),
                ("0:00:00.24","0:00:00.50","ЛУСИЯ"),
                ("0:00:00.50","0:00:00.80","20\u00a0ПРОЦЕНТОВ")])
            self.assertTrue(any("ЧТО" == row[2] for row in visible_events(ass,"HookTitle")))
        self.assertEqual([row["text"] for row in raw], ["Четвёртое:", "Что?!", "20%"])
        self.assertEqual([row["text"] for row in corrected], ["Четвёртое:", "«Лусия»!", "20%"])

    def test_render_identity_invalidates_captions_without_invalidating_media_or_title_only(self):
        clip = dict(start=0.,end=1.,turns=[])
        state = {"overlay_mode":"subtitles_and_title"}
        self.assertNotEqual(Job.preview_identity(state,clip), Job.preview_identity(state,clip,caption_display=False))
        state["overlay_mode"] = "title_only"
        self.assertEqual(Job.preview_identity(state,clip), Job.preview_identity(state,clip,caption_display=False))

    def test_canvas_and_ass_keep_compound_caption_in_one_timed_anchor(self):
        import json
        import shutil
        import subprocess
        from pipeline.caption_display import normalize_caption_display_text

        if not shutil.which("node"):
            self.skipTest("Node is required for Canvas parity")
        root = Path(__file__).resolve().parents[1]
        words = [
            dict(text="«Ёлка»!", start=0., end=.24),
            dict(text="20%", start=.24, end=.5),
            dict(text="…", start=.5, end=.6),
            dict(text="ГТА-6", start=.6, end=.8),
            dict(text="От 1,05 до $27,000.", start=.8, end=1.2),
        ]
        js = """
const fs = require("node:fs");
const vm = require("node:vm");
const context = vm.createContext({words: JSON.parse(process.argv[2])});
const code = fs.readFileSync(process.argv[1],"utf8");
console.log(JSON.stringify(vm.runInContext(code + `
  ({clean: words.map(w => normalizeCaptionDisplayText(w.text)),
    events: words.map(w => {
      const e = studioTimedCaption(words, 3, null, w.start, true);
      return e && [e.start, e.end, e.group[e.index].text];
    })})`,context)));
"""
        result = json.loads(subprocess.check_output(
            ["node", "-e", js, str(root/"web_twitch/live_preview.js"), json.dumps(words)], text=True))
        self.assertEqual(result["clean"], [normalize_caption_display_text(w["text"]) for w in words])
        self.assertEqual(result["events"], [[0.,.24,"Ёлка"], [.24,.5,"20 процентов"], None,
                                           [.6,.8,"ГТА 6"], [.8,1.2,"От 1 запятая 05 до 27 000 долларов"]])

    def test_phrase_and_legacy_paths_have_no_visible_punctuation_or_empty_events(self):
        from pipeline.subtitles import SubtitleGenerator

        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"captions.ass"
            media.write_ass(path, [dict(text="Привет, мир!", start=0., end=.5),
                                   dict(text="?!",start=.5,end=.7)])
            self.assertEqual(visible_events(path,"Subtitle"), [("0:00:00.00","0:00:00.50","ПРИВЕТ МИР")])
            clip = dict(start=0.,end=1.,duration=1.,title="Название?",words=[dict(word="20%",start=0.,end=.5)])
            SubtitleGenerator({}).generate_ass(clip,str(path))
            self.assertTrue(any("20 ПРОЦЕНТОВ" in e[2] for e in visible_events(path,"Subtitle")))

    def test_ffmpeg_preview_and_export_keep_caption_and_reuse_aac_packets(self):
        from unittest.mock import patch

        with TemporaryDirectory() as tmp:
            work = Path(tmp)
            source, old, preview, final = (work/name for name in ("source.mp4","old.mp4","preview.mp4","final.mp4"))
            media.ffmpeg("-f","lavfi","-i","color=black:s=640x360:d=1:r=30",
                         "-f","lavfi","-i","sine=frequency=420:duration=1", "-c:v","libx264","-c:a","aac",str(source))
            style = Appearance().model_dump()
            style["captions"].update(enabled=True,words=1,animated=False)
            clip = dict(start=0.,end=1.,camera_mode="off")
            times = [dict(text="Четвёртое:",start=0.,end=.4),dict(text="20%",start=.4,end=1.)]
            render = dict(appearance=style, timed_words=times, title="Заголовок?!")
            with patch.object(media,"normalize_caption_display_text",side_effect=lambda text: text):
                media.render(source,clip,True,work,old,**render)
            media.render(source,clip,True,work,preview,preview=True,**render)
            preview_captions = visible_events(work/"captions.ass","Subtitle")
            media.render(source,clip,True,work,final,audio_copy=old,**render)
            self.assertEqual(visible_events(work/"captions.ass","Subtitle"),preview_captions)
            self.assertEqual([r[2] for r in preview_captions],["ЧЕТВЁРТОЕ","20\u00a0ПРОЦЕНТОВ"])
            self.assertTrue(media.verify_caption_pixels(final,work))
            def audio_hash(path):
                return media.ffmpeg("-i",str(path),"-map","0:a:0","-c","copy","-f","hash","-hash","sha256","-")
            self.assertEqual(audio_hash(old),audio_hash(final))
