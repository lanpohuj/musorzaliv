---
name: media-pipeline-audit
description: Trace actual YouTube/Twitch/local-video runtime paths, stage boundaries, timestamps, caches, API providers and data loss in MUSORZALIV before a code change. Use for repository audits or 'which pipeline does this source use?' troubleshooting.
---
# Audit workflow
1. Read root `AGENTS.md` and `docs/PRODUCT_CONTRACT.md`.
2. Trace entrypoint from exact user action through download, source probe, audio extraction, scan, ASR, candidate detection, selection, translation, dubbing, captions and rendering.
3. Make a stage table: module/function, input/output schema, timestamp origin, cache key, failure behavior and tests.
4. Inspect both legacy and Twitch Studio paths; mark which is actually in use. Do not infer from README alone.
5. Check shared-state concurrency, temporary file lifetime, cache validity, missed exceptions and silent fallbacks. Specifically inspect `review_highlight` around `twitch_workflow.py:156-203`.
6. Report confirmed defects separately from hypotheses, prioritized P0-P2, with exact file/line evidence. Propose minimal testable changes; do not declare the product fixed.
