# MUSORZALIV — Codex repository instructions

## Product contract
Build a dependable video-to-shorts editor that ingests permitted YouTube/Twitch VOD or local recordings and finds all independently strong, coherent highlights rather than filling a fixed quota. For Twitch, include accurate English ASR, complete Russian translation/dubbing, word/phrase-synced captions, and verified 9:16 exports. Never promise virality; optimize measurable editorial quality.

Read `docs/PRODUCT_CONTRACT.md` and `docs/CODEX_PROMPTS_RU.md` before major changes.

## Distinguish runtime paths
- Legacy YouTube/CS2: `main.py`, `pipeline/downloader.py`, `transcriber.py`, `segmenter.py`, `analyzer_qwen.py`, `ranker.py`, `renderer.py`, `subtitles.py`.
- Twitch Studio: `pipeline/twitch_web.py`, `twitch_workflow.py`, `twitch_editor.py`, `twitch_river.py`, `twitch_media.py`, `twitch_live.py`.
- Do not assume a fix in one path fixes the other. Trace the concrete UI/CLI entrypoint and selected provider first.
- The `trygta/` tree is a separate utility; avoid changing it during editor repairs.

## Mandatory engineering loop
1. State which path is executing and list input/output artifacts and timestamp reference systems.
2. Reproduce the reported symptom with a small fixture or an instrumented sample. Keep a baseline result and log path.
3. Identify root cause with file/line references. Separate confirmed bugs from hypotheses.
4. Add a failing regression test first, then implement the minimal robust fix.
5. Run focused tests and `python -m unittest discover -s tests -v` in the environment with dependencies. If that environment is absent, say precisely what was not run.
6. When FFmpeg/ASR/TTS/rendering changes, also run real-media integration tests; mocks alone do not establish correct sync or accuracy.
7. Report observed before/after metrics and remaining limitations. Do not declare success based only on a green mocked unit test.

## Mandatory correctness invariants
- End-to-end timestamps must be explicit: source_video_s, window_relative_s, clip_relative_s, output_s. Do not conflate them. Apply speed, cuts, ads, and padding consistently.
- A spoken source span may not silently disappear from the localization or captions. Flag uncovered speech, overlapping turns, low-confidence recognition, and inaudible fragments.
- Preserve transcript provenance (ASR model, device, language, VAD, audio filters, source fingerprint) in cache keys and debug output.
- Preserve semantic meaning when TTS is too long. Do not automatically delete content to fit a hard slot without a measurable coverage check or explicit user decision.
- Separate candidate discovery (high recall) from editorial ranking (high precision). No hardcoded 5/8-candidate cap for 'find all strong highlights'. Allow zero valid clips.
- Never use fabricated scores, fabricated evidence, or LLM output as a substitute for measured test labels.
- All finished files need ffprobe metadata and audio/video/subtitle spot checks. Preserve original media; render to temporary paths and atomically publish after validation.
- No secrets in source, tests, logs, or prompts. Never edit `.env` or upload source video to external providers without authorization. Use mocked providers in automated tests.
- Do not install dependencies or apply sweeping rewrites without explaining the benefit and compatibility impact.

## Deliverable every change
- Root cause and source links.
- Exact files changed.
- Reproduction and test commands with actual results.
- Quality measurement before vs after (or explicitly 'not measured').
- Risks, cost/latency change, cache invalidation, and rollback path.
