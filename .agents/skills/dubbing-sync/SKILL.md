---
name: dubbing-sync
description: Fix missing translated dialogue, Fish Audio TTS shortening, source-to-Russian alignment, wrong speaker voices, turn overlap, cumulative delay and dubbing audio drift in MUSORZALIV Twitch Studio.
---
# Dub workflow
1. Trace `Script` -> `align_turns_to_speech` -> `checked_turns` -> `dub_turn` -> `voice_track` -> `render`. Compare all original audible speech intervals with output Russian text and synthesized sound.
2. Reject incomplete translation. Require line-by-line provenance (source span, English text, Russian text, voice, TTS duration, output placement).
3. Treat `model.shorten` as a potential content-loss operation. Prefer human-approved concise phrasing, pause redistribution, modest tempo and adaptive timing. Require semantic coverage checks before accepting shortened output.
4. Align to actual TTS audio, not text-length proxies. Measure first/last spoken sound in each turn, gaps, overlaps and cumulative drift through the clip.
5. Test unknown/overlapping voices explicitly; do not silently map `unknown` to streamer without product policy.
6. Regression tests: missing middle dialogue, slow TTS, word repeated, speaker switch, an ad at boundary, 90-second clip and ASR fallback.
7. Verify with an actual played-back MP4 and a machine-readable sync report, not mock-only tests.
