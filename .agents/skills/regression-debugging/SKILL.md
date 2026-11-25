---
name: regression-debugging
description: Reproduce a MUSORZALIV bug, add focused Python unit/integration regression tests, fix root cause, and provide reproducible command/output evidence. Use for any requested bug fix.
---
# Engineering method
1. Read `AGENTS.md`. Determine real entrypoint and establish symptoms, expected/actual behavior, data set, environment and baseline.
2. Identify failing invariant. Write a regression test that fails on the old code and passes on the fix. Mock external cloud calls, not your own pipeline logic.
3. Implement the smallest correct fix, with schema validation, explicit failures and safe cache invalidation.
4. Run focused unit tests, existing suite, and a local media fixture if relevant; record concrete results. Do not claim tests were run when tools were unavailable.
5. Inspect changes for silent exception handlers, deleted semantic content, timestamp mix-ups, concurrency races and config compatibility.
6. End with: root cause, changed lines, command results, before/after behavior, open risks and follow-up evidence needed.
