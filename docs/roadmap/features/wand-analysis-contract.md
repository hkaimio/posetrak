<!-- SPDX-FileCopyrightText: 2026 Harri Kaimio -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Multi-bank wand analysis admission

`posetrak.sync.from_wand_analysis` validates a standalone
`sync-device.wand-decode-result.v1` bundle without importing the optional decoder,
opening videos or writing a session. Its compiler returns
`posetrak.wand-sync-candidate.v1`, which is diagnostic and non-selectable.
Qualification, interpolation and configuration selection are separate operations.

## Inputs

`validate_wand_bundle(request, result, *, sources, indexes, evidence)` accepts the
original decoder request/result and three video-keyed mappings:

- `sources`: independently resolved host `sha256`, `camera_id`, `chapter_index`,
  `mode_id`, mode description and native `camera_model`.
- `indexes`: numeric arrays `ordinals`, integer `pts`, `domains`, and rational
  `time_base_numerators` / `time_base_denominators` for the complete native stream.
- `evidence`: the producer's per-domain numeric arrays, including exact selected
  ordinals, times, training roles, bank shape/reliability masks, raw residuals and
  support codes.

The function returns canonical Posetrak ledgers after verifying complete ordinal
order, increasing PTS inside each domain, domain boundaries, source bindings and
index fingerprints. Source media hashing, artifact authentication and safe file
loading remain host responsibilities. A producer name is provenance, not proof
that arbitrary supplied arrays came from a particular video. Consumers must not
build host `sources` from untrusted result claims and call that independent
source verification.

Known algorithm versions are admitted explicitly. The validator preserves the
documented OpenCV distortion-vector normalization. Every selected evidence frame
must exist exactly once, belong to one selected window and retain its fitting or
held-out role. Summary ranges/counts and raw held-out metrics are checked against
the numeric evidence. Fine results require the producer's full nine-hypothesis
coarse-cycle test, minimum symbol evidence and fine-validation thresholds.
These checks detect malformed or internally inconsistent evidence; they do not
rerun optical decoding or authenticate an adversarial producer.

## Candidate compilation

`compile_wand_candidate(..., capture_id=..., epoch_shift_s=0)` revalidates inputs
and returns a deterministic candidate. Identity includes result, host bindings,
compiler version, one group epoch shift and raw index/evidence payload hashes.
Array payload hashes bind dtype/shape/order as supplied; artifact writers should
retain the same arrays rather than rewriting them into a different encoding and
expecting the same candidate identity.

Each qualified-by-the-decoder domain contributes one affine optical model.
Its reference kind is `wand-image-row-model`, with a native location at image
centre and the original row convention retained in reference metadata. All bank
contributors and physical orders remain explicit. The effective response is
saved as `effective_image_response`, not as a verified `temporal_calibration`.
Unknown covariance and physical systematic uncertainty remain unknown.

The embedded wire schema is **`posetrak.time-map.v2`**, with capabilities
`frame-ledger-v1`, `support-intervals-v2` and `spatial-reference-v1`. This is the same
time-map contract used by the existing `sync-device.capture-analysis-result.v3`
neutral import path: v3 names that envelope, not the embedded time-map wire.
The new candidate uses its own `posetrak.wand-sync-candidate.v1` diagnostic
envelope; it is not relabeled as the older neutral result.

Existing wire validation accepts named reference kinds and preserves opaque
reference/model metadata. Python and C++ frame queries therefore need no new
reader capability for this representation. The existing capabilities remain
`frame-ledger-v1`, `support-intervals-v2` and `spatial-reference-v1`. This does not
authorize pixel integration-centre queries: image-derived row/exposure fits have
not become calibrated readout metadata. A policy-aware reader that ignores the
additional contributor/response metadata still sees the opaque
`wand-image-row-model` kind, its image-centre location, an
`image-derived-unverified` calibration status and unknown uncertainty. That is
enough to report an unverified image-reference time, not a calibrated optical
exposure time. Legacy readers still lack policy timing capabilities and must
continue to refuse it.

Reliable observed ranges get `observed` intervals. Other frames in a domain with a
usable clock model get `unqualified` candidate times, preserving the distinction
between time availability and evidence strength. Strict consumers can filter those
intervals. A domain without a usable clock model has no timing intervals; source,
epoch and PTS contradictions refuse the config rather than creating an invalid frame
state. No clock continuity is fabricated across a native reset or chapter gap. One
optional epoch shift applies to every camera, preserving relative offsets.

The embedded `time_map` is valid wire data for testing, not an approved sync
configuration. No database importer or selection API is wired to this candidate
schema. A later admission operation must establish capture connectivity,
relative-reference qualification, coverage policy and current source identities.
It must not mutate the original diagnostic result into a physical calibration
claim.

## Decoder consistency constants

`ALGORITHM_CHECKS["rigid-wand-row-clock-v2"]` selects an immutable group of
producer-derived checks. These constants and defaults must stay in step with the
decoder. A future algorithm version adds its own group rather than changing the
meaning of the existing version's values. They check saved evidence and metadata;
they do not rerun LED localization, PRBS acquisition, response fitting or image
decoding, and they do not establish physical synchronization accuracy.

| Module constant | Value | Consistency check |
|---|---|---|
| `V2_COARSE_AGREEMENT_MIN` | 0.95 | Minimum declared best coarse-cycle agreement |
| `V2_COARSE_MARGIN_MIN` | 0.05 | Minimum best/runner-up agreement difference |
| `V2_COARSE_SYMBOLS_MIN` | 24 | Minimum declared distinct coarse symbols |
| `V2_COARSE_SHIFTS_MS` | -48, -36, -24, -12, 0, 12, 24, 36, 48 | Complete declared neighboring-cycle search |
| `V2_COARSE_HYPOTHESIS_COUNT` | 9 | Number of distinct coarse-cycle hypotheses |
| `V2_HELD_OUT_FRAMES_MIN` | 30 | Minimum shape-qualified held-out frame count |
| `V2_HELD_OUT_SPAN_MIN_S` | 3.0 s | Minimum span of those held-out frames |
| `V2_HELD_OUT_P95_MAX_MS` | 1.0 ms | Maximum raw held-out absolute-residual p95 |
| `V2_PHASE_GATE_MS` | 6.0 ms | Half-period range and circular unwrapping boundary |
| `V2_PHASE_TOLERANCE_MS` | 0.000001 ms | Floating-point tolerance on the saved phase range |
| `V2_RING_PERIOD_MS` | 12.0 ms | Period used to summarize saved phase residuals |
| `V2_OBSERVED_GATE_MS` | 1.0 ms | Reliable-phase limit, bank-disagreement limit and over-limit count |
| `V2_READOUT_RANGE_MS` | 0.0â€“12.0 ms | Allowed effective image-derived readout metadata |
| `V2_EXPOSURE_RANGE_MS` | 0.5â€“11.5 ms | Allowed effective image-derived exposure metadata |
| `V2_DEFAULT_OPTIONS` | Immutable mapping below | Request defaults must equal the producer's resolved result options |
| `V2_SCAN_INTERVAL_MAX_S` | 1.0 s | Positive scan cadence upper bound |
| `V2_WINDOW_MIN_S` | 4.0 s | Selected-window option lower bound |
| `V2_TRAINING_FRACTION_RANGE` | 0.3â€“0.75 | Allowed fitting/held-out split option |
| `V2_PATCH_SIZE_MIN` | 3 pixels | Minimum odd sampling-patch size |

The defaults in `V2_DEFAULT_OPTIONS` are:

| Option | Value | Meaning |
|---|---:|---|
| `scan_interval_s` | 0.25 | Sparse discovery cadence |
| `window_s` | 6.0 | Selected-window duration |
| `training_fraction` | 0.6 | Fitting portion of each native PTS domain |
| `training_windows` | 3 | Maximum fitting-window count |
| `validation_windows` | 2 | Maximum held-out window count |
| `min_cores` | 3 | Minimum reliable LED-core count for discovery |
| `patch_size` | 7 | Odd LED sampling-patch side length |
| `use_roi` | true | Use native-region extraction |

## Unknown uncertainty and consumer limitations

Frame queries return usable relative image-reference times on observed support,
but preserve `covariance=null`, `systematic_status="unknown"` and
`evaluated_clock_variance_s2=null`. Query evaluation must not turn missing
covariance into zero. Python/C++ tests cover two-camera frame-pair inputs: a
numerical difference can be computed, while both inputs still explicitly lack
a qualified uncertainty bound.

There is currently no built-in relative-offset/pair-query API and no policy or
consumer-requirement field for qualified uncertainty. Both readers reject an
attempted `require_qualified_uncertainty` policy option as unsupported. This is
an explicit refusal of a requirement the reader cannot enforce; it is not an
implemented uncertainty-qualified query policy. A consumer requiring qualified
uncertainty must not interpret ordinary query usability as that qualification.
Adding the actual policy/consumer contract requires a separate coordinated
Python/C++ design and validation. The compiler does not add such wire semantics
or select the diagnostic candidate.

Shared validation helpers come from `sync.wire`. Their semantic rejections raise
`SyncLoadError`, a `ValueError` subclass, with the usual `$:` path prefix. Existing
`ValueError`/message-substring callers remain compatible. Structural exceptions
wrapped as `Malformed wand bundle: ...` retain the compiler's existing wrapper.

## Validation

Focused regressions cover malformed source/index/domain/role bindings, fabricated
support and held-out summaries, weak coarse evidence, joint-bank identity,
ambiguous fits, missing selected frames and native clock resets. Normalized model
and interval bodies round-trip without losing contributor metadata. The optional
native conformance test uses `POSETRAK_TIME_MAP_CONFORMANCE` to compare all query
fields with the C++ reader. The six recorded moving-wand outputs are also admitted
and compiled outside the unit suite, without media decoding or session writes.

When running the complete Python suite directly, also configure the existing
native-test executables: `POSETRAK_TIME_MAP_CONSUMER`, `POSETRAK_MARKER_READER`,
`POSETRAK_TRANSFER_READER` and `POSETRAK_TRACKER`. They must point to the matching
build's `time-map-consumer`, `marker-pipeline-reader`, `transfer-reader` and tracker
CLI. Use that build's runtime dependency environment as well (including DLL
search paths on Windows). Meson supplies these paths to its registered tests;
a standalone `pytest python/tests/` invocation does not inherit Meson's per-test
environment. Missing mandatory native fixtures are failures, not algorithm
regressions or tests that should be silently skipped.

## Opt-in stop coverage profile

The `rigid-wand-row-clock-v2` checks name `stop-aware-v2` in
`ALGORITHM_CHECKS.coverage_profiles`. Its request adds `coverage_profile` and a
nonnegative integer `coverage_extra_frames` (default 960). Unknown profiles and
option keys are rejected; the original default option contract is unchanged.
The compiler does not import the decoder or reproduce its discovery heuristic.

Additional windows must identify `coverage_profile: stop-aware-v2`,
`purpose: stop-coverage` and role `validation`. They pass the same domain,
non-overlap and exact native-frame membership checks as ordinary windows. Their
native-frame count must agree with `coverage_selection.extra_frames` and fit the
request budget; base counts and profile/budget metadata must agree as well.
Window membership uses canonical native-index timestamps and exact half-open
bounds, including a last-frame endpoint encoded with `nextafter`.

All extra evidence remains subject to the unchanged raw held-out validation and
per-frame reliability checks. Compilation still emits observed support only,
retains unselected/no-phase/contradiction reasons and produces diagnostic,
non-selectable candidates. Profile admission adds no interpolation, frame-level
alignment qualification, persistence or selection authority.


## Native per-video components

`posetrak.analysis.reusable_wand` exposes `NativeWandFrames`,
`NativeWandMarkers` and `analyze_reusable_wand_video`. Decoder imports occur only
when these optional components are invoked. Missing or incompatible decoder APIs
raise an actionable installation error. The accepted API supplies
`rigid-wand-row-clock-v2` and the `stop-aware-v2` request option.

Frames come from host `VideoFrames` or an injected host-native iterator, with exact
integer PTS, rational time base, native dimensions, presentation ordinals and PTS
domains translated to decoder packets. Images remain borrowed until advance;
early close and cancellation close the active iterator. The complete scan provides
the index, without another indexing decode. `DecoderConfiguration` owns codec and
OpenCV thread limits; the capture runner allocates these across workers.

The worker-owned marker provider preserves duplicate IDs for consumer rejection,
supports native full-frame/ROI detection and uses the standalone detector policy.
Full-frame coverage may serve an ROI request, but a partial ROI cannot masquerade
as full-frame or a different ROI. Cache keys include source SHA256, native frame,
detector policy, transform and searched region. The independent
`posetrak.wand-marker-cache.v2` format has explicit coverage provenance, entry and
encoded-byte limits, bounded reads, atomic replacement and incompatible-cache
refusal. It does not read or modify legacy stationary caches.

These per-video components remain independently reusable. The capture runner below
owns source authentication before/after passes, one worker per video, sibling
cancellation and all-or-nothing result publication. They do not persist or select
synchronization configurations. Capture-level failure, killed-run, performance,
fine-clock equivalence and stationary-video regression gates remain necessary.

## Capture-wide native entry point

`posetrak.analysis.wand_capture.analyze_reusable_wand_capture` accepts a complete
wand decode request, independently resolved host `sources` (source SHA256,
camera/chapter, native mode and camera model), capture identity and a new output
directory. The corresponding offline module CLI accepts `--request`, `--sources`,
`--capture-id`, `--output`, optional `--cache`, `--workers` and `--resource-cap`.
It neither opens a session database nor persists or selects synchronization.

Each active video has its own spawned process, native reader and ROI marker
provider. The aggregate cap is divided across workers; codec/OpenCV limits are
typed and inherited BLAS/OpenMP pools are bounded to one thread. One complete
native decode feeds both scan and exact index; selected windows use the second
pass. Every source is authenticated before/after passes and again before capture
publication. Cancellation closes borrowed iterators. A failed/exited worker stops
siblings cooperatively, then forcibly if a synchronous computation does not stop
within two seconds. Workers also stop when their owning parent disappears.

Only the parent assembles and validates the complete all-camera result. The
compiler binds `posetrak.pyav-native-order.v1` explicitly, separately from the
standalone producer; this changes ledger provenance and candidate identities.
Runtime/cache metrics also belong to the analysis fingerprint. Compare scientific
content with execution/timing metadata removed, and compare exact candidates only
after explicitly normalizing those declared provenance fields to the standalone
inputs. Do not present normalized identities as the actual host candidate IDs.

The compiler candidate remains `diagnostic_only` and `selectable=False`. A sibling
temporary directory holds incomplete scratch. Only a successful all-camera
compilation followed by final source checks renames it to the requested output.
Cancellation/failure leaves no published directory and removes assembled result
and candidate files from failed scratch; individual worker diagnostics may remain.
A forcibly killed parent can leave scratch, but never a partially renamed final
capture. Marker caches are separately atomic, bounded observations, not published
analysis or selected configurations. Existing destinations are refused.
