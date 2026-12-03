# Predicted frame-time vocabulary and fixture contract

`python/posetrak/sync/predicted_support.py` is the wire-independent stage-0 vocabulary and reference evaluator. It is not imported by `TimeMap`, a database reader, or any consumer. This note fixes meanings for fixtures and later cross-language implementations.

## Frame support and refusals

A usable frame estimate has a finite candidate shared time and exactly one support kind:

- `observed`: accepted optical evidence supports this frame's time.
- `predicted`: no direct evidence exists for this frame, but the estimate is inside a tested camera/mode/reference envelope.
- `unqualified`: a finite candidate exists outside the tested envelope. It may be surfaced to ordinary tracking with visible status; strict consumers can refuse it.

Hard failures are not frame states. They return a `ConfigRefusal` with a reason and refuse the config/run (for example: source mapping absent or ambiguous, PTS-domain mismatch, unresolved/incompatible epoch, coarse-only model, contradictory model, or no candidate clock). `qualification_status` is not a second field: qualification is derived from `support_kind` (`observed`/`predicted` are qualified under their definitions; `unqualified` is not). `invalid` is reserved for config/run refusal and is never a frame support value.

Interpolation records nearest-anchor distance and full bracketing gap; both tested limits are inclusive. Extrapolation is one-sided and needs a separately tested endpoint limit. No endpoint holdout means unqualified extrapolation. PTS resets and chapter boundaries establish new clock domains. Ordinary occlusion does not invalidate a model and can be predicted through when tested support permits it; contradictory evidence that invalidates a model refuses that config/run.

## Pair-relative support

A camera's individual envelope never implies a camera-pair relative envelope. Pair timing has a separately validated joint-overlap envelope: joint-overlap anchors must bracket the pair query, and their full bracketing gap must be no greater than the pair-specific tested maximum (inclusive). The pair gap limit is independent of each camera's distance/gap limits. The pair result is qualified only when this joint-overlap test passes and both camera frame estimates are themselves qualified. If the joint envelope or bracketing evidence is absent, the relative candidate can be retained as `unqualified` with `pair_envelope_missing`; if the tested pair gap is exceeded, use `pair_envelope_exceeded`. Pair offset sign is `camera_b_time - camera_a_time`; positive means B is later.

## Legacy behavior, mapping and uncertainty

Legacy observed-only maps retain their previous meaning: frames in observed-supported intervals remain `observed`; unsupported frames do not acquire predicted timestamps through this vocabulary. A legacy sequence without a verified source mapping can retain build-time timing, but cannot be overridden by a run config. Zero or multiple source-video matches are never guessed.

Physical and systematic uncertainty are the explicit state `unknown`, not null-as-zero or a numeric confidence bound. Empirical held-out residuals are consistency summaries, not per-frame physical error bars. Golden fixtures under `python/tests/data/predicted_time/` are language-neutral inputs and expected outputs. Python and C++ ports must match all discrete fields exactly and numeric seconds within **1e-9 s absolute tolerance**; the fixture suite is self-consistency validation, not evidence that the envelope is physically accurate.

The current tested-evidence examples are intentionally not approval to use an 18 s prediction allowance. Interpolation needs held-out bracketed-gap evidence; extrapolation needs endpoint holdouts. Pair-relative prediction additionally needs held-out joint-overlap evidence. The fixtures include an exact inclusive boundary and a case where both camera envelopes pass but the pair envelope fails. No current fixture result establishes physical accuracy or authorizes a production prediction limit.
