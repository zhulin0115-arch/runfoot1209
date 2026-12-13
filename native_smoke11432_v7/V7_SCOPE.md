# v7 — native step-order diagnostics and narrowly guarded compatibility

User continued at 2026-12-13T12:44:46Z after explicitly authorizing direct GPU
execution as needed. ONE additional task, one 4090D24GB, at most300seconds from
submission including initialization/save, zero training, zero automatic retries.
Original11432 retained. No policy promotion, no GitHub main changes.

This is a plumbing smoke, NOT a quality/stability evaluation.16envs,2x50steps.
Capture the actually installed native step source and its hash in console events.
Source order remains fail-closed. Only observation calls under exactly recognized
recorder guards may be excluded, and only if the actual recorder has zero active
terms. Unknown/active recorder states do not justify excluding any call.
Keep original per-step command/observation count and pre-reset telemetry checks.
The recorder hypothesis is NOT confirmed until the native source is captured.

164CPUtests, including16new rejection/diagnostic cases. CPU tests are not native
compatibility proof. Published v6 is preserved byte-for-byte in its own directory.
Earlier package documents describe historical versions where marked; this file
describes v7's delta and runtime scope.