---
name: asr-coverage
description: Debug Whisper/faster-whisper recognition, missing words, speech segmentation, speaker overlap, source-to-translation coverage, model fallbacks and ASR cache validity in MUSORZALIV.
---
# ASR workflow
1. Determine whether path uses `pipeline/transcriber.py`, `pipeline/twitch_editor.py::LocalSpeech`, or both; log actual model/device/language/VAD/audio preprocessing.
2. Establish short human reference transcripts in English/Russian with timestamps, including names, profanity, overlapping speech, whispering and loud gameplay.
3. Measure WER/CER and missed speech regions. Compare original audio against processed WAV; do not assume enhancement always helps. Test VAD enabled/disabled, chunk overlap and model sizes on real footage.
4. Preserve word timestamps and source provenance; version caches by source hash, model, language, VAD and audio filters. Add tests for stale ASR caches.
5. Inspect partial turn coverage: script nonempty is not enough. Assert that recognizable speech spans are accounted for, even when segments overlap.
6. Include exact input/output word and segment counts and a diagnostic timeline. If ASR uncertain, mark needs review; never silently fabricate or drop words.
