---
name: highlight-evaluation
description: Diagnose why MUSORZALIV misses entertaining moments, selects weak Twitch/YouTube clips, over-deduplicates, or enforces quotas. Use when improving highlight recall, ranking, boundary quality, and video-based editor evaluation.
---
# High-recall editorial workflow
1. Obtain real test VOD and human-highlight annotations (or identify their absence). Keep baseline outputs.
2. Instrument every stage: windows scanned, events proposed/rejected (including reason and score), candidates merged, shortlisted, model rank choices, final clips. Use source timestamps consistently.
3. Separate discovery (favor recall) from curation (favor precision). Test short visual gags, quiet jokes, reactions, and no-highlight footage. Avoid a generic hardcoded clip count.
4. Examine `Scan.events` max 6, 150/110 scan windows, model sampling, score thresholds, `dynamic_vod_targets`, shortlist caps and overlap/deduplication. Verify every relevant filter with tests.
5. Do not guess that loudness/chat spikes mean viral interest. Use them as weak signals and require observable cause/payoff.
6. Evaluate annotated clips with deterministic interval matching; compare P/R, boundary error and duplicate rate before/after. Do not say 'viral accuracy' unless supported by actual held-out outcome data.
7. Produce evidence table of missed gold events and false positives. Change one dominant failure mode at a time.
