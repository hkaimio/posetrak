# Predicted wand timing

**Status:** `posetrak.time-map.v2`, predicted compilation, and run-pinned sequence re-timing are implemented on the feature branch. The sync/time-map stack is feature-branch-only, so its wire format evolves directly to v2. This note is normative for frame-time support and the staged implementation.

## Goal and evidence

Every source frame with a valid clock model gets a shared-timeline candidate time, a support label, and distance to the nearest observed anchor. Missing wand observations do not erase time. A hard config/run problem (unresolvable source, epoch, PTS domain, or contradictory clock) refuses that config/run; it is not a frame support state.

The compiler derives limits per camera and PTS domain from held-out frame residuals measured from clock-fit training anchors, never from the held-out windows being evaluated. A held-out frame is eligible only when at least two shape-accepted LED banks agree within 1 ms; this eligibility does not use the common residual to the fitted clock. The maximum absolute common residual is then compared with the existing 1 ms observed-tier criterion. Interpolation and endpoint extrapolation use separate limits. The interpolation limits come from the tested distance to a training anchor and the full gap between the two training anchors. The duration of a held-out analysis window does not cap that gap. Endpoint limits use the longest passing distance on each side of the training anchors. The compiled clock is the training-only row-clock fit with the selected shared epoch translation. Runtime prediction uses the same training anchor geometry as the held-out test. Validation frames with optical support retain their observed label. These checks measure image-model consistency, not physical exposure timing. Physical and systematic uncertainty remain `unknown`.

## Frame-time contract

The wire carries a candidate affine clock mapping plus half-open support intervals. Each interval carries one support kind (`observed`, `predicted`, `unqualified`), its model, ordered observed-anchor PTS, and the tested distance/gap limits. Queries derive nearest-anchor distance and bracketing gap from those anchors. Limits are inclusive. Physical and systematic uncertainty remain unknown.

- `observed`: accepted optical evidence supports the frame.
- `predicted`: no direct observation exists, and the frame is inside the tested camera/mode/reference envelope.
- `unqualified`: a candidate time exists, but the frame lies outside tested support.

Qualification is derived from support kind; there is no duplicate status field. `invalid` is not a frame state. A model/config contradiction or missing source/epoch/domain refuses the config/run. Ordinary occlusion does not.

Interpolation uses both nearest-anchor distance and full bracketing gap. Extrapolation needs its own endpoint holdout and limit. A per-camera envelope does not qualify a relative camera-pair estimate: pair timing also needs joint-overlap anchors bracketing the query and its own tested maximum bracket gap.

The top-level wire schema is `posetrak.time-map.v2`. Observed-only timing is represented by v2 with `observed` intervals; there is one reader. Predicted and unqualified times are used by the tracker by default with their labels. Strict consumers such as extrinsics calibration filter by support kind.

## Implementation plan

| Increment | Work | Why it is needed |
|---|---|---|
| 0: contract | Vocabulary, reference evaluator, language-neutral golden cases | Fixes shared Python/C++ meaning before changing readers. |
| 1: v2 readers and storage | Python/C++ validation and queries, stored observed maps, normalized IO, transfer/cleanup | Makes every existing sync path use one explicit, versioned contract. |
| 2: predicted compilation | Fit clocks and produce whole-take candidate times with support labels | Adds time through occlusions without claiming unsupported accuracy. |
| 3: run-pinned retiming | Resolve source frame identity, pin the selected config on each run, retime before sorting/filter windows | Applies the chosen timeline consistently without rewriting old observations. |
| 4: trial refinement | Add trial-effective config history and refine across the full trial, preferably during tracking decode | Adds evidence where a trial needs it and preserves reproducibility. |
| 5: status display | Show observed/predicted/unqualified spans and exclusions | Lets operators and strict consumers understand the evidence used. |
| 6: extend the envelope | Run controlled held-out occlusion tests, including pair-overlap tests | Extends support where harder controlled tests pass. |

Every stage preserves manual/clapper sync already present on `main`. Every-stage validation includes source and PTS-domain identity because a clock applied to the wrong frame stream is unusable. Transfer/cleanup tests are required at increment 1 because sync configs are stored and copied as database data. Pair envelopes are independent because two individually supported cameras can still lack joint evidence.

## Storage and run behavior

- v2 maps are immutable; the currently branch-only observed maps are rewritten to v2 rather than supported by a second reader.
- Hard source/epoch/domain contradictions refuse config/run selection. Frames in a domain with a clock model can be unqualified estimates; frames with no candidate clock have no time.
- A tracking run records the config it used. A future trial-effective pointer selects a config for new runs; changing it never changes completed runs.
- Sequence timestamps and their build-time sync config remain provenance. A different run config can retime a row only through an exact, verified source-frame mapping, before time sorting and filter-step partitioning.
- The `track run` and `track run-persons` commands may select an immutable same-capture timing config with `--sync-config`. Policy recording-map replacement and legacy-anchor retiming are refused. A sequence without verified sync_observation_spaces bindings can use its build-time timing only. Unusable frame estimates follow the existing reader rule: they are counted in timing diagnostics and omitted from the observation/candidate stream.
- Predicted and unqualified candidates retain their support labels in reader results and timing diagnostics. Default run ranges are derived from re-timed observations/candidates when the selected config differs from the sequence's build-time config.
- Predicted timing is on by default. Selection may retain the existing acknowledgement flags, timestamp and optional note; no user identity or audit log is needed.

These rules keep earlier sequences and runs reproducible while allowing later evidence to improve new runs.

## Deferred

- Predicted-time compiler, whole-take qualification, and controlled long-gap captures: increment 2 and 6.
- Trial pointer/history, shared-decode refinement and atomic publication: increments 3 and 4.
- Per-frame reliability UI: increment 5; the format still carries the labels now.
- User identity, acknowledgement principal, audit log, re-acknowledgement inheritance, opt-in rollout, and a second compatibility reader: not needed and not planned.
- Physical timing uncertainty/covariance: no independent measurement supports it.

See [whole-take timing measurements](wand-whole-take-timing-design.md), [query API notes](wand-timing-api-refinements.md), and [sequence/run binding](wand-sync-binding-design.md) for focused background. This note controls where they overlap.
