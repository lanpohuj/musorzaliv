import json
from pathlib import Path
import shutil
import subprocess
import time
from unittest.mock import patch
from uuid import uuid4
import sys
from tempfile import TemporaryDirectory
import unittest

from fastapi.testclient import TestClient

from pipeline import dub_acoustics, twitch_media as media, twitch_editor as editor
from pipeline.twitch_river import RIVER_MODEL
from pipeline.twitch_workflow import Job, Jobs
from pipeline.twitch_web import create_app


@unittest.skipUnless(sys.platform == "darwin" and shutil.which("say") and shutil.which("swift"),
                     "Requires macOS Vision and local speech")
class StudioRecoveryMediaTests(unittest.TestCase):
    def test_uploaded_fixture_recovers_dub_with_ocr_and_exports_via_assemble(self):
        self._exercise_dub_route(source_gap=False)

    def test_source_gap_recovery_reaches_same_verified_russian_mp4(self):
        self._exercise_dub_route(source_gap=True)

    def _exercise_dub_route(self, *, source_gap):
        if not dub_acoustics.model_path() or not editor.cached_dub_verifier():
            self.skipTest("Local acoustic models are unavailable")
        voices = subprocess.check_output(["say", "-v", "?"], text=True)
        if not {"Milena", "Samantha"} <= {line.split()[0] for line in voices.splitlines() if line.split()}:
            self.skipTest("Local voice fixtures are unavailable")
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / 'new.mp4'
            english = root / 'source.aiff'
            canonical = 'Victor Zorin'
            english_text = 'Victor Zorin did not take twelve dollars from us.'
            written = 'Victor Zorin не брал у нас двенадцать долларов.'
            spoken = 'Виктор Зорин не брал у нас двенадцать долларов.'
            wrong = 'Виктор Зорин брал у нас двенадцать долларов.'
            subprocess.run(['say','-v','Samantha','-r','130','-o',str(english),english_text],check=True)
            media.ffmpeg('-f','lavfi','-i','color=c=0x325880:s=960x540:r=30:d=7','-i',str(english),
                         '-vf','drawtext=text=VICTOR ZORIN:fontsize=76:fontcolor=white:x=(w-tw)/2:y=(h-th)/2',
                         '-af','adelay=1200,apad','-t','7','-c:v','libx264','-c:a','aac',str(source))
            audios={}
            for name,text in [('wrong',wrong),('checked',spoken)]:
             aiff=root/f'{name}.aiff'
             subprocess.run(['say','-v','Milena','-r','185','-o',str(aiff),text],check=True)
             audios[name]=aiff.read_bytes()

            class FishFixture:
                model='s3-pro'
                calls=[]
                def synthesize(self,_voice,text,_tone):
                    self.calls.append(text)
                    return audios['checked' if 'Зорин' in text else 'wrong']
                def close(self):
                    pass

            class RiverFixture:
                def close(self):
                    pass
                def translation_stage(self,stage, rows, context, schema):
                    if stage.startswith('audit'):
                        lines=[dict(id=r['id'],status='equivalent',source_quote='',reason='') for r in rows]
                    elif stage=='evidence-grounded-dub-repair':
                        assert any(x['canonical_name'] == canonical for x in context.get('source_frame_labels', []))
                        lines=[dict(id=r['id'],text=r['russian'],repair_type='CORRECT_PRONUNCIATION',
                                    canonical_name=canonical,spoken_form='Виктор Зорин',explanation='fixture pronunciation')
                               for r in rows]
                    else:
                        lines=[dict(id=r['id'],text=written,speaker='streamer',emotion='neutral') for r in rows]
                    return schema(lines=lines),{'input':0,'output':0}

            manager=Jobs(root/'jobs',root/'exports')
            original_review = Job._reviewed_speech
            def reviewed(job, speech, folder, has_audio, start, end, language, vad, **kwargs):
                transcript = original_review(job, speech, folder, has_audio, start, end, language, vad, **kwargs)
                if source_gap and start == 0. and end == 7. and language is None:
                    transcript.review = dict(transcript.review, status="uncertain", intervals=[
                        dict(source_start=6.6, source_end=6.85, reason="vad_without_asr")])
                return transcript
            try:
                with (patch.object(Job,'create_editor',return_value=RiverFixture()),
                      patch.object(Job,'_reviewed_speech', reviewed),
                      patch.object(editor,'analysis_config',return_value=('River',RIVER_MODEL,True)),
                      patch.object(editor,'FishVoices',FishFixture),
                      patch.object(Jobs,'reusable_voices',return_value={'streamer':'fixture','guest':'fixture'}),
                      TestClient(create_app(manager),base_url='http://localhost') as client):
                    headers={'x-twitch-token':client.get('/api/status').json()['token']}
                    def ok(response):
                        assert response.status_code==200,response.text
                        return response.json()
                    created=ok(client.post('/api/jobs',headers=headers,json={'automatic_mode':'manual','overlay_mode':'subtitles_only','dubbing':True}))
                    endpoint='/api/jobs/'+created['id']
                    ok(client.put(endpoint+'/asset/source?name=new.mp4',headers=headers,content=source.read_bytes()))
                    def wait(statuses, *, include_blocked=False):
                        end=time.monotonic()+240
                        state = {}
                        while time.monotonic()<end:
                            state=ok(client.get(endpoint))
                            if (state['status'] in statuses
                                    or include_blocked and state.get('auto_stage') == 'blocked'):
                                return state
                            time.sleep(.2)
                        raise RuntimeError(f'Studio timed out: {state.get("status")}, '
                                           f'{state.get("progress")}, {state.get("auto_issues")}')
                    state=wait({'source_ready','failed'})
                    assert state['status']=='source_ready',state.get('error')
                    duration=state['source_info']['duration']
                    annotation=dict(source_id=editor.source_hash(source),duration=duration,reviewed=True,annotator='',
                                    events=[dict(id=str(uuid4()),start=0,end=duration,strength='good',independent_story=True,
                                                 hook='Виктор у ворот',payoff='Проверка игровых имён',notes='')])
                    ok(client.post(endpoint+'/manual-annotations',headers=headers,json={'annotation':annotation}))
                    ok(client.post(endpoint+'/action',headers=headers,json={'action':'assemble'}))
                    state=wait({'done','failed'} if source_gap else {'done','review','paused','failed'},
                               include_blocked=source_gap)
                    assert state['status']=='done', (state.get('error'), state.get('auto_issues'))
                    folders=list((root/'jobs').glob('*/source-frame-labels-v1.json'))
                    assert folders
                    assert len(FishFixture.calls) == 2
                    assert 'human_verified' not in json.dumps(state)
                    if source_gap:
                        attempts = [attempt for row in state["production_operations"].values()
                                    if row["stage"] == "source_speech" for attempt in row.get("attempts", [])]
                        assert any(row["result"] == "nonessential_confirmed" and row["executed"]
                                   for row in attempts), attempts
                    reports = list((root/'jobs').glob('*/*/dub-recovery.json'))
                    assert any('LOW_CONFIDENCE' in report.read_text() or '"CLASSIFY"' in report.read_text() for report in reports)
                    item,=state['exports']
                    assert item['qa_status']=='passed' and item['current']
                    video=Path(state['output'])/item['file']
                    media.ffmpeg('-xerror','-i',str(video),'-map','0:v:0','-map','0:a:0','-f','null','-')
                    assert client.get(endpoint+'/exports/'+item['file'],headers={'Range':'bytes=0-31'}).status_code==206
                    first_export = editor.source_hash(video)
                    ok(client.post(endpoint+'/action',headers=headers,json={'action':'assemble'}))
                    assert wait({'done','review','paused','failed'})['status'] == 'done'
                    assert editor.source_hash(video) == first_export
                    assert len(FishFixture.calls) == 2
            finally:
                manager.close()
                manager.worker.shutdown(wait=True)
