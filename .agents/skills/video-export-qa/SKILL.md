---
name: video-export-qa
description: Verify FFmpeg video export, captions/ASS timing, ad insertion, crop, audio ducking, output duration, 9:16 formatting, sync and media corruption for MUSORZALIV.
---
# Export QA workflow
1. Trace time maps across `pipeline/twitch_media.py::render`, `write_ass`, `voice_track`, and legacy `pipeline/renderer.py` / `subtitles.py`.
2. Use `ffprobe` for stream duration, codecs, dimensions, fps, channels and start timestamps. Verify decode errors with `ffmpeg -v error -i <output> -f null -` on a test output.
3. Generate a controlled synthetic fixture with a visible timecode and audible pulse; compare source, dub, captions and post-ad positions. Verify speed changes multiply/divide timestamps consistently.
4. Render 3 samples: no-ad, mid-roll at a legal pause, and long 90-second clip. Compare preview and export; no missing captions at a boundary.
5. Inspect image framing for facecam/gameplay manually and use safe margins for TikTok and Shorts. Flag black/frozen frames, clipping and loudness artifacts.
6. Add an automated regression and publish a before/after media QA checklist. Do not modify originals or claim visual quality only from ffprobe metadata.
