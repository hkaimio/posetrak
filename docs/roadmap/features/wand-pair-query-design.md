# Relative frame-pair queries and frame-aligned timing

**Decision proposal only.** This document adds no API, wire field, support class or
reader behavior. The implemented admission path stores observed-only maps and
retains unknown uncertainty. The changes below require agreement across both
Python and C++ readers before implementation.

## Problem and existing contract

A camera records frames on its own presentation timeline. A timed LED wand gives
an affine mapping from that timeline to a shared beacon-relative timeline. The
mapping's reference is a declared native image location, normally the middle row.
It is image-derived: neither a small image residual nor a fitted rolling-shutter
response independently certifies the physical exposure instant.

`time_for_frame` / C++ `estimate_frame` return the time at that declared reference.
`frame_at_time` / `estimate_at_time` invert the map over usable contiguous support.
`time_for_observation` / `estimate_observation` are strict location-specific
queries: unavailable readout calibration is refused unless an existing, explicit
approximation policy is requested. Production tracking timestamps a whole frame
once; a pair query must not bring back per-point tracker timestamp adjustments.

A useful additional query answers: for this exact frame of A, which frame of B
is closest in shared time, and how much later or earlier was B's stated reference?
The answer is an estimated capture-time difference, **not synchronization error**.
Two accurately timed unsynchronized cameras can still have frame centres several
milliseconds apart. Different frame rates and variable frame cadence are normal;
frame numbers must never be reconstructed from nominal FPS.

## Pair semantics

Inputs are an exact source `FrameAddress`, an explicit target **video** identity
(not an ambiguous camera with multiple chapters), a selection mode, and optional
native image locations for each side. A row-only location fixes X at the model's
reference X and is valid only with a verified zero column-time coefficient;
otherwise require an explicit point. Locations use native distorted pixel
coordinates, including image size and coordinate convention.

1. Evaluate A at its declared reference, or the requested strictly calibrated
   location. If unusable, return a source-side refusal without searching B.
2. Require compatible emission group, run/epoch and relative reference semantics.
   An unknown absolute wall-clock origin is acceptable; incompatible beacon epochs
   are not. Image-derived versus independently calibrated references remain visible.
3. Invert B at its requested reference using the existing inverse-selection rules.
   Nearest ties choose the earlier frame, including the existing numerical tie
   convention; `at_or_before` keeps its present meaning. The request must lie inside
   one usable contiguous time span. Do not bridge a support gap, extrapolate an edge,
   or search farther away for a nicer supported frame. Overlapping PTS domains
   that give more than one answer are ambiguous, not an arbitrary first match.
4. Return both exact addresses, both evaluated times/locations/support kinds,
   reference and epoch identities, and
   `signed_offset_s = target_time_s - source_time_s`. Positive means B is later.

For row-specific evaluation, apply B's inverse at B's row, not at its middle row
and then silently choose a different frame. Within a domain with a verified affine
row-time shift this means subtracting that shift from the inverse target. Reuse the
existing strict observation/inverse evaluators where possible and preserve their
bounds and refusals.

The fitted `effective_image_response.readout_ms` is not automatically a verified
physical readout calibration. The initial recommendation permits clock-reference
rows and the existing strict calibrated-location path. A separate opt-in
image-model-row reference could expose unverified fitted row timing, but needs its
own named semantics, provenance, validation and operator approval. Do not enable
`allow_reference_approximation` as an implementation shortcut.

### Proposed typed interfaces

```python
class UncertaintyRequirement(Enum):
    ALLOW_UNKNOWN = "allow_unknown"
    REQUIRE_QUALIFIED = "require_qualified"

@dataclass(frozen=True)
class PairRequirements:
    consumer: ConsumerRequirements
    uncertainty: UncertaintyRequirement = UncertaintyRequirement.ALLOW_UNKNOWN
    tier: TimingTier = TimingTier.OBSERVED_ONLY

TimeMap.pair_for_frame(
    source: FrameAddress,
    target_video_id: str,
    *,
    source_location: ImageLocation | None = None,
    target_location: ImageLocation | None = None,
    selection: SelectionMode = SelectionMode.NEAREST,
    requirements: PairRequirements,
) -> PairEstimate
```

```cpp
PairEstimate TimeMap::estimate_pair(
    FrameAddress const& source, std::string const& target_video,
    SelectionMode selection,
    std::optional<ImageLocation> const& source_location,
    std::optional<ImageLocation> const& target_location,
    PairRequirements const& requirements) const;
```

`PairEstimate` owns source and optional target estimates, optional signed offset,
relative uncertainty, and a typed refusal with a source/target/compatibility side.
A serialized adapter, if needed, gets a versioned pair-result envelope; it must
not become the per-frame typed measurement loop. Worker-owned inverse caches stay
worker-owned, keyed by target video, policy and target location.

`ConsumerRequirements` continues to enforce capability, reference and epoch
requirements. Pair requirements compose with it rather than weakening it. A
caller cannot accept a different reference by omitting a row argument.

### Error and uncertainty behavior

| Condition | Proposed behavior |
|---|---|
| Invalid address, unknown video, unsupported source interval | Unusable result carrying the original reason and source side |
| Unsupported target gap or outside inverse span | Unusable result; no substituted neighbouring span |
| Ambiguous target time domain | Unusable ambiguous result with no chosen B frame |
| Uncalibrated requested row/location | Unusable location-calibration refusal |
| Incompatible reference or emission epoch | Typed compatibility refusal; no offset |
| Unsupported API/policy/capability | Explicit unsupported-feature error, not fallback |
| Both estimates usable, uncertainty unknown | Usable only for an allow-unknown consumer; uncertainty fields remain null/unknown |
| Qualified uncertainty requested but absent | Explicit `uncertainty_not_qualified` refusal once that request is implemented |

Today the JSON option `require_qualified_uncertainty` is unsupported by both
readers and is explicitly rejected. The proposed enum must not be advertised as
working before both implementations exist. A new reader that understands the
request can distinguish unsupported feature from understood-but-unqualified data.

Subtracting two estimates does not make uncertainty known. Do not fill sigma,
covariance or a physical error bound with zero; do not assume independent cameras
or cancellation of a shared beacon error. Even a numerically zero offset carries
unknown physical uncertainty under the present evidence.

A future qualified result needs versioned validation evidence for the clock
parameter covariance, cross-camera/shared-reference correlations, systematic
terms, and the relevant readout/exposure calibration at the stated locations.
It must bind those measurements to the source, mode, epoch and validity interval.
Residual percentiles alone are not covariance or an independently verified
physical bound. If correlations or necessary systematic terms remain unknown,
`REQUIRE_QUALIFIED` still refuses. The exact serialization of joint covariance and
calibration provenance is a separate reviewed uncertainty contract.

## Frame-aligned support for stationary-pose work

Observed-only support answers whether optical phase actually supports a frame.
A stationary calibration stop can sometimes be placed safely on the shared
clock outside those frames using a separately validated prediction bound. This
is a different contract: call it `frame-aligned`, never `observed-supported`.

The proposed interval carries an absolute **image-model prediction envelope** in
seconds, the immutable parent clock identity, validation/anchor identities, and
interpolation versus extrapolation limits. It does not claim calibrated physical
systematic uncertainty. The ceiling should be a stated fraction of the native
frame period, approved per profile, not a percentage chosen to pass a take.
Prototype measured per-camera envelopes around 2.3–5.9 ms at 120 fps illustrate
why a quarter-frame ceiling would refuse some cameras; a one-frame ceiling is a
separate decision, not an automatic relaxation of the one-millisecond optical tier.

Required validity conditions:

- Same authenticated source, camera mode, native PTS domain, emission epoch,
  relative reference and unchanged parent affine clock.
- Coarse evidence separates the tested fine-ring aliases. Circular phase residuals
  alone cannot establish the correct coarse cycle.
- Explicit clean fitting anchors: adequate duration/samples, no contradictory
  anchor frames, and held-out evidence covering the requested prediction distance.
- A measured envelope and maximum tested distance for interpolation and
  extrapolation separately. No untested extrapolation or growth model is invented.
- No contradiction at the queried interval, no chapter/domain crossing, and an
  explicit invalidation rule if source, geometry, mode or anchors change.
- A consumer that asks for this tier and its acceptable envelope; observed-only
  and sub-frame consumers keep refusing it.

For a pair of conditional envelopes, a conservative relative image-model interval
is `offset +/- (bound_A + bound_B)` without assuming independence. Label it as
conditional image-model evidence, not as qualified physical covariance. A pair
containing this class must identify both support kinds and cannot masquerade as
a sub-millisecond observed pair.

A stationary-stop consumer erodes each camera's stationary run on both sides by
that camera's measured bound, then requires a representative instant inside the
common interior with the method's minimum stationary run. At 120 fps the existing
box-calibration stride-six/three-sample yardstick is about 0.15 s; an envelope of
5.924 ms gives an illustrative minimum of about 0.162 s. This is an admission
calculation, not a new hard-coded 0.5-second or thirty-frame requirement. Motion
and stop guards remain separate evidence from clock qualification.

### Compatibility and migration

The reference-row-only pair wrapper can be added without altering stored timing
maps: its inputs are existing estimates. Advertise pair-operation availability at
the API boundary; old readers reject an unsupported operation. It must not force
an observed-only document to claim a new storage capability unnecessarily.

`frame-aligned` changes stored support semantics. Prefer a versioned wire/body
extension plus a required capability such as `frame-aligned-support-v1`, updated
in Python and C++ together. Old readers must refuse the document before consuming
intervals. Do not encode it as observed, set approximation flags, or repurpose
unqualified interpolation in the old schema. Existing observed-only records need
no conversion. A new qualification creates a new immutable document/configuration;
old candidates and selections remain historical records.

A qualified-uncertainty extension also needs explicit capability negotiation and
validated, portable calibration/correlation metadata. Database migration and
transfer/cleanup closure must preserve any new referenced evidence; adding an
optional unchecked JSON field is insufficient.

## Options and recommendation

| Option | Cost / limitation |
|---|---|
| Keep composing single-frame and inverse queries in each caller | No migration, but duplicates sign, compatibility and uncertainty logic |
| Typed reference-row pair wrapper, strict existing calibrated-location path | Small API/test change; no stored-map conversion; arbitrary uncalibrated rows still refuse |
| General image-model-row pair query | Useful for experiments, but requires an explicitly unverified reference contract and validation |
| Add frame-aligned intervals and qualified uncertainty together | Largest Python/C++/storage migration and validation burden; combines independent decisions |

Recommend the typed reference-row wrapper first after approval. Design but stage
frame-aligned support separately, with an explicitly selected bound and measured
validity envelope. Keep physical uncertainty qualification independent. This
provides a useful pair API without claiming stronger time or coverage evidence.

## Required gates before implementation is released

- Python/C++ golden results for signed offsets, swapped cameras, nearest ties,
  `at_or_before`, heterogeneous/VFR cadence, nonzero PTS origins and multiple domains.
- Both source and target unsupported cases, holes, edges, incompatible references,
  incompatible epochs and malformed/foreign frame addresses. No gap bridging.
- Native row calibration sign tests at top/middle/bottom, column-time cases,
  uncalibrated-row refusal and exposure/integration-reference differences.
- Unknown uncertainty remains unknown in every path; qualified requests refuse
  incomplete covariance/systematics, including apparently zero offsets.
- Withheld-window tests beyond every proposed distance/bound, contradictory and
  missing anchors, wrong coarse aliases, mode/geometry changes and moving segments.
- Old-reader refusal for new support/capability bodies; observed-only regressions
  unchanged. Native typed and serialized adapters must agree.
- Save/load/export/import/cleanup preserve all evidence references; no automatic
  selection on migration, failure or import.

The operator decisions are the initial pair reference scope, the frame-alignment
ceiling and validity policy, and the uncertainty contract/capability versioning.
No implementation of those decisions is included in this proposal.
