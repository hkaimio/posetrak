# Optical timing API refinements

> **Scope:** this note remains background for frame-query API details and does not define a pair API. Predicted support, reader compatibility and trial/run binding are authoritative in [wand-predicted-timing-design.md](wand-predicted-timing-design.md). Where this note describes the current observed-only implementation, read it as implementation status rather than the target whole-take design.

This note proposes refinements to the existing single-frame timing queries. It does not propose or define a pair-query API. A consumer that needs to compare cameras composes the current forward and inverse queries. No implementation, wire format, or reader behavior is changed by this design note.

## Current API and users

A policy time map converts a camera's canonical presentation timestamp (PTS) into shared, beacon-relative seconds. `time_for_frame` / C++ `TimeMap::estimate_frame` evaluates a frame at the map's declared reference location. `time_for_observation` / `estimate_observation` applies a calibrated location-specific shift and refuses when that location lacks compatible calibration. The inverse `frame_at_time` / `estimate_at_time` selects a native frame at or around a shared time, within supported contiguous intervals. It does not bridge gaps, extrapolate, choose among ambiguous PTS domains, or infer frame numbers from nominal FPS.

The Python `TimeMap.frame_at_time(video_id, shared_time, *, selection, reference, policy)` already has an optional `reference` parameter. The worker-bound `BoundFrameClock.frame_at_time(shared_seconds, selection)` currently exposes only frame-reference selection. Native C++ `TimeMap::estimate_at_time(video_id, time, selection, optional<ImageLocation>, policy)` already accepts an optional location. The public JSON adapters also have a location/reference argument. This asymmetry should be checked carefully before adding another abstraction: first establish that both implementations apply identical strict location rules, then expose a typed location through `BoundFrameClock` and any public typed C++ wrapper.

Relevant users:

- **UI/scrubber:** may need to ask which frame corresponds to a displayed shared instant at a particular image row, especially when comparing rolling-shutter cameras.
- **Extrinsics calibration:** can compose existing calls to find frames for a common instant; it may benefit from row-aware inverse selection when the calibration observation reference is row-specific.
- **UKF tracker:** does not currently query a time map while filtering. `ObservationSequence::get_in_range()` selects observations by timestamps fixed when the sequence is built using its `sync_config_id`; production tracking stamps a whole frame once. A location-aware inverse is therefore not needed by the current tracker. Do not turn it into per-keypoint timestamps without a separate asynchronous-state/measurement design.

## Location-aware inverse query

The inverse must select the frame for the requested image location's time. It must not invert at the middle row and then choose a nearby frame as though that were row-equivalent. For a verified affine row-time shift, if a frame's reference time is `t_ref` and the calibrated location adds `delta(row, column)`, evaluating that location gives `t_location = t_ref + delta`. Therefore, for a desired location time `T`, the inverse searches the reference map at `T - delta` for that location and domain. The ordinary reference-row inverse remains unchanged when no location is supplied.

The location uses native distorted pixel coordinates and the map's image size, coordinate transform, temporal calibration and reference identity. A row-only request fixes X at the model's reference X; it is valid only if the verified column coefficient is zero. Otherwise the caller must provide a full point. Missing or unverified row/column calibration, incompatible coordinate transforms, out-of-image locations, or an unverified integration-centre request must refuse explicitly. A fitted image-response/readout parameter is not automatically physical shutter calibration.

Proposed typed signatures, reusing existing address/location values and selection rules:

```python
TimeMap.frame_at_time(
    video_id: str,
    shared_time: float,
    *,
    selection: SelectionMode = SelectionMode.NEAREST,
    reference: ImageLocation | None = None,
    policy: TimingPolicy | None = None,
) -> TimeEstimate

BoundFrameClock.frame_at_time(
    shared_seconds: float,
    selection: SelectionMode = SelectionMode.NEAREST,
    *,
    location: ImageLocation | None = None,
) -> TimeEstimate
```

```cpp
TimeEstimate TimeMap::estimate_at_time(
    std::string const& video_id, double shared_time,
    SelectionMode selection = SelectionMode::Nearest,
    std::optional<ImageLocation> const& location = std::nullopt,
    TimingPolicy const* policy = nullptr) const;
```

The C++ core already has the last form; work is primarily conformance review and typed exposure at consumer boundaries, not a second query implementation. Python `TimeMap` already accepts a `reference`; `BoundFrameClock` should route its optional `location` through that path and translate the selected canonical address back to the verified producer address exactly as it does today.

Tests should compare Python and C++ for reference-row and top/middle/bottom locations, non-zero row and column coefficients, coordinate transforms, variable cadence, non-zero PTS origins, nearest ties and at-or-before selection. They must prove the sign: a positive location shift means inverse lookup at `T - shift`. Test source/target domain ambiguity, holes, unsupported frames, gaps, range edges, unknown references, and refusal for uncalibrated locations and non-zero column-time with row-only input. Preserve the current no-gap-bridging and no-extrapolation rules. Migration cost is small to moderate: no stored map or database migration should be needed if existing calibration semantics suffice; Python typed wrapper and parity tests are the main changes. Any new reference kind or wire capability would require coordinated Python/C++ negotiation and old-reader refusal.

## Composing existing calls across cameras

There is no built-in pair API. A consumer finds the camera-B frame for camera-A's time by composing the supported calls:

1. Resolve the exact canonical `FrameAddress` for camera A and call A's `time_for_frame(address)`; if the desired comparison is at a calibrated row or point, call `time_for_observation(address, location)` instead.
2. Pass that usable `time_s` to camera B's `frame_at_time(time_s, selection="nearest")` (or the strict location-aware inverse after the refinement above).
3. Evaluate the returned B address with B's matching forward query. Define the signed offset as `B_time_s - A_time_s`: positive means B's evaluated reference is later than A's. The inverse result also reports its signed difference from the requested time where available; it should agree with this explicit forward evaluation under the same reference and selection.

For example, if A frame 120 evaluates to 10.000 s and B's nearest frame evaluates to 10.004 s, the selected-frame offset is +0.004 s: B is 4 ms later. This is an estimated capture-time difference between the selected frames, not synchronization error or a physical accuracy guarantee. With a 30 fps B stream, the nearest sample may be about 16.7 ms from the requested time; the signed offset reveals that sampling quantization.

Refuse the composition when A's frame/address is invalid or unsupported; B's inverse lands outside a supported interval, inside a gap, or outside the queried PTS domain; B has overlapping domains with an ambiguous answer; or the cameras do not share compatible emission epoch and relative reference semantics. For row-specific comparison, both forward and inverse sides must evaluate the same declared location/reference contract. Different reference kinds, incompatible reference IDs, and incompatible epochs cannot produce a meaningful offset. Absolute UTC alignment is not required for a shared relative timeline. Unknown uncertainty remains unknown: subtraction does not create a covariance, sigma, or error bound, and no zero may be substituted.

`ConsumerRequirements` is the existing job-level gate for required capabilities and optional `reference_kind`, `reference_id`, and `epoch_id`. It composes by rejecting a job whose maps do not meet those declared shared requirements; it does not add pair semantics, certify physical uncertainty, or make a weak query stronger. Any future uncertainty requirement must be a separately supported typed policy. The current wire option `require_qualified_uncertainty` is unsupported and is rejected by both readers. Do not encode it as an ignored option or interpret `covariance=null`, `systematic_status="unknown"`, or evaluated variance null as zero.

## Self-describing estimates and uncertainty

Existing `TimeEstimate` results already carry usability/reason, canonical frame address, accepted/candidate time, support kind, model/policy/qualification identity, reference kind and ID/location, epoch identity, calibration status, evidence, and a structured uncertainty object. They preserve unknown covariance and systematic terms rather than filling them with zero. The exact fields are defined in the typed Python values and corresponding C++ `TimeEstimateData` wire conversion; keep these aligned.

Potential additions should be limited to fields needed to interpret a result without reconstructing hidden query context: query/reference location identity when a caller supplies a location; an explicit evaluated support segment/domain; and, only if separately designed, a typed distinction between an understood-but-unqualified uncertainty request and a capability the reader does not support. Do not duplicate fields already reliably present, silently reinterpret current fields, or claim a physical synchronization error from image residuals. `ConsumerRequirements` remains the place to require shared capabilities/reference/epoch at job construction; uncertainty qualification remains unimplemented until it has a complete cross-camera covariance and systematic-error contract.

## Stationary extrinsics: observed frames or frame-aligned support

The current stored contract is observed-only: frames outside validated optical support are unsupported and the production reader drops them. Extrinsics calibration has a different question: does each brief stationary stop contain a representative instant that can be matched across cameras? Two designs are possible.

**(a) Store `frame-aligned` support.** Add a distinct support class for frames between observed timing anchors, carrying an explicit prediction envelope, immutable parent-clock and anchor identities, interpolation/extrapolation limits, and invalidation rules. Native readers could admit more frames and poses from predicted intervals. This changes the wire/capability and consumer contract, requires coordinated Python/C++ schema/migration/transfer/gate work, and risks making plausible predicted times look equivalent to measured support. It still would be conditional image-model evidence, not certified physical shutter accuracy. The measured per-camera envelopes of roughly 2.3–5.9 ms at 120 fps show that even a quarter-frame (about 2.1 ms) ceiling would reject some cameras; relaxing to a full frame is a separate operator decision.

**(b) Keep observed-only storage and add a consumer-side stop-intersection helper.** The helper uses only observed frames and the measured per-camera clock bound. It erodes each stationary run by the bound at both ends and admits a representative shared instant only if it remains inside every contributing camera's stationary interior and each run meets the existing approximately 0.15 s minimum. This provides stop-level matching without changing the stored timing meaning or admitting synthetic pose timestamps. It does not make additional frames available to the generic tracker; if a stop has no observed common interior, it reports that stop unusable. Cost is a focused extrinsics helper and tests against existing time-map queries and stationary-run data, rather than a wire/capability migration.

The retained captures show substantial candidate stationary material but do not yet establish a fully qualified three-camera joint clock or physical error bound. Marker-window summaries for 009 show 5 three-camera overlaps of at least 1 s (9.077 s total after the illustrative 100 ms erosion); 010 shows 4 (7.533 s); 011 shows 5 (15.033 s). The 100 ms alignment erosion is only a sensitivity experiment, not a calibrated clock bound. In the conditional one-second optical probe, 009 resolved one unique clock among four bank/camera groups, 010 resolved four of four, and 011 had no eligible two-window case. These are not success rates for a finished acquisition algorithm. Separately, the existing stationarity method's one-frame-interval sampling yardstick is about 0.15 s; an illustrative 5.924 ms per-camera envelope yields a roughly 0.162 s minimum run after erosion. Use only a bound that the eventual qualification actually measures; do not treat 100 ms as that bound.

Recommend **(b)** as the first extrinsics integration because the current evidence does not justify widening generic reader support, and it directly tests whether short stationary stops suffice. This is a recommendation, not an operator decision. If observed common interiors prove inadequate after real clock bounds and the short-window acquisition is qualified, reconsider (a) with explicit prediction semantics and a measured ceiling. Do not count the sum of disjoint stops as one continuous support interval.

## Qualified uncertainty remains a separate future contract

No option in this note qualifies physical timing uncertainty. A future contract needs validated clock parameter covariance, cross-camera/shared-reference correlations, systematic terms, and readout/exposure calibration for the stated locations, all bound to source, mode, epoch and validity interval. Residual percentiles are image-model consistency evidence, not covariance or an independently verified physical error bound. A consumer requiring qualified uncertainty must refuse until that portable contract and capability negotiation are implemented.

## Decisions still needed before implementation

1. Whether any API refinement beyond exposing the already-supported strict location-aware inverse through typed consumer wrappers is needed.
2. Whether stationary extrinsics should first use the observed-only consumer helper (recommended) or later consider a `frame-aligned` support capability, and what measured envelope would be acceptable.
3. What evidence and schema/API capability would be required for qualified cross-camera physical uncertainty.

This note intentionally leaves these decisions open and defines no pair API.
