# Policy time maps

`posetrak.sync.time_map.TimeMap` is the source-independent clock-query API.
`posetrak.time-map.v2` maps native presentation timestamps to shared seconds;
an evidence-derived positive rate need not be close to one. Reported FPS is
never used by this reader. The optical acquisition fitter currently has a
near-unit-rate envelope; a reader supporting slow-motion scales does not
automatically qualify that fitter for them.

Python clock values and results are frozen typed records; native values publish
owned const data through typed handles. `TimeMap(document)`
validates the wire input once and retains an immutable snapshot; `document` and
`TimeEstimate.to_dict()` are explicit serialization boundaries. `videos` returns
read-only typed metadata. Finite clocks that collapse successive supported mapped
times raise `SyncLoadError` during parsing. Inverse-query scratch belongs to one
worker evaluator, which can be rebound to the same snapshot without reparsing.
The [interface table](optical-sync-integration.md#consumer-interface) distinguishes
implemented clock and job APIs from the proposed repository and streaming interfaces.

`posetrak.db.timed_observations.build_sync_job` loads a policy once and verifies
producer/sequence/camera/reference bindings before returning `SyncJobContext`.
`read_labelled_observations(connection, query, job)` proves that context through
a body-labelled DB reader and returns immutable frames and a `TimingReport`.
The window is applied to mapped time after lookup. No DataFrame or visualization
loader is migrated, and SQL-window restriction remains separate work.

## Addresses and queries

A canonical frame ledger binds encoded-file SHA-256, stream, decoder/index
policy, image transform, native integer PTS/time base and continuity domain to
each ordinal. Its content digest is its index-space ID. PTS resets form separate
domains. Repeated PTS inside a domain are unsupported rather than guessed.

`FrameAddress(video_id, ordinal, index_space_id, pts, time_base, pts_segment)`
can name a canonical frame or a qualified foreign-decoder translation.
`validate_translation` joins actual, unique native PTS per domain, producing an
explicit foreign-to-canonical row map. It handles dropped prefix/interior frames;
equal frame counts or guessed constant offsets do not prove a match. Missing,
repeated or ambiguous timestamps require additional evidence and are rejected.

```python
from posetrak.sync.time_map import TimeMap, ImageLocation

timeline = TimeMap(document)
address = timeline.address(video_id, canonical_ordinal)
frame_time = timeline.time_for_frame(address)
pixel_time = timeline.time_for_observation(address, ImageLocation(u, v))
selection = timeline.frame_at_time(video_id, shared_seconds, selection="nearest")
```

Results include usability/reason, canonical address, candidate time, support kind,
nearest-anchor distance, bracketing gap and tested limits, model/reference/policy
identities and uncertainty. Unqualified candidates remain usable by default; strict
consumers filter them by support kind. Policy overrides get a distinct
query identity unless the caller supplies one. Unknown options/capabilities fail
closed. Unknown covariance stays null; evaluated clock variance is not total
physical synchronization variance.

Inverse queries support nearest (ties earlier) and at-or-before. They search
mapped native frames, merge adjacent usable support with the same reference and
PTS domain, and reject holes, out-of-range times and overlapping clock epochs.
They never round an inverse affine map across a true coverage gap.

An optical frame time currently refers to the beacon's effective response. Pixel
queries require compatible temporal calibration and native coordinates, or an
explicit coordinate transform. Relative row/column readout, scan direction and
footprint readout spread are represented. An integration interval additionally
requires verified exposure duration and a verified integration-centre reference.
An explicit reference approximation is flagged; it cannot satisfy a requirement
for a known integration interval. The existing recordings do not provide such a
physical calibration.

## Storage and producer provenance

Session schema 78 distinguishes `legacy-anchors` from `policy-time-map-v2`.
`posetrak.db.time_maps.import_time_map` creates a new configuration transactionally;
`import_analysis_time_map` compiles neutral analysis-result v3 through
`posetrak.sync.from_analysis`; it also accepts existing capability-bearing v2
envelopes. Neither path imports the decoder or application package. The
[wire contract](time-map-contract.md) specifies structural and semantic validation.
Both bind outcomes to capture-video/camera IDs and verify source hashes
by default ([file verification](../roadmap/features/video-ingest-index/design.md#verification-of-a-file-on-this-computer)). They do not select or replace a previous configuration.

Models, support intervals, policies, immutable ledgers and qualified translations
have separate tables. Cameras with no usable model remain explicit outcomes.
Missing/corrupt policy cannot be interpreted as a legacy configuration. The schema
migration is transactional and leaves existing configs as legacy anchors.

Before using stored pose observations, register the actual producer's index
space with `register_observation_space`. Validate a foreign decoder using its
actual PTS rows first; supplying a string and provenance note is not a substitute
for doing that validation. Registration is immutable per sequence/video and
checks the sequence/capture association.

The C++ `TimeMap` uses the same JSON contract and structured queries. `Camera`
requires explicit index-space provenance for policy frame-to-time queries. New consumers use bound clocks; ordinal-only camera timing methods are legacy compatibility APIs.
`SessionReader` loads normalized policy storage during camera setup. A single
`SyncJobContext` verifies the selected producers and common reference, and all
four readers reuse its snapshot. They replace stored observation timestamps,
retain modeled predicted and unqualified times with their labels, and filter frames
with no candidate clock before creating tracker measurements. Window filtering follows mapped times, not stale
database timestamps. All labelled points, anonymous candidates and relative pairs
from a frame use the same qualified beacon-effective frame reference. This is a
deliberate convention: the current tracker propagates and updates one state per
frame, not one per pixel exposure. Dot assignment uses its frame-context time;
it must not restore a per-point timestamp override without an asynchronous-state
and pair-measurement design. Frame-grouped keypoint choice follows this convention
without requiring a reference-approximation policy flag.

Strict pixel-time queries remain available for diagnostics. Without compatible
readout calibration they still return `temporal_calibration_required`; frame-level
tracker ingestion does not claim calibrated pixel exposure centres. Known clock
covariance and unknown timing terms remain in the selected immutable configuration;
unknown variance is not replaced with zero. The sequence/run's sync-config binding
identifies that stored reference and qualification. No new physical uncertainty is
invented or propagated into measurement noise.

Each typed reader returns a `TimingReport`. Its rejection counts are grouped
by camera, video and reason. They count frames, not keypoints or relative pairs.
Mapped frames excluded by a requested window have a separate count. If a labelled
read fails because every frame was rejected, `ObservationReadError` carries the
report. Existing CLI callers can emit the report through a transitional stderr
adapter. These are per-read diagnostics; a frame can occur in several reports.

A multi-chapter camera needs a chapter-aware tracker address;
the older camera-wide DB interface rejects it rather than merging ordinal zero.

## Compatibility and activation

`load_sync_table` preserves policy semantics. Its policy adapter rejects ordinal-
only producers; canonical selection requires the ledger ID. Legacy manual anchor
maps retain their previous behavior. `LegacyTimeMapAdapter` exposes their unknown
quality through the structured API without inventing optical evidence.

Existing OpenCV detection/finalisation, calibration, scrubber and legacy export
boundaries reject policy configurations until their decoder provenance is wired
through. Automatic legacy config selection excludes policy maps. A typed policy
envelope is rejected by legacy JSON importers/readers. Old binaries cannot be made
safe just by adding SQLite tables: do not hand them these configs.

Automatic policy selection requires validated native frame identities in
detection, cached crops, previews and finalisation. The existing observed-only v1 experiment path remains separate. The
legacy C++ FPS extrapolation defect is not changed by this implementation.

## Verification

`testdata/time-map-conformance.json` is shared by Python tests and the standalone
native `time-map-conformance` executable. Meson runs the native golden checker.
It covers selection, support boundaries, unknown uncertainty, non-unit and signed/
VFR clocks, resets, ambiguity, translations, spatial queries and malformed data.

Set `POSETRAK_TIME_MAP_CONSUMER` to the built `time-map-consumer` executable to run
`python/tests/db/test_time_map_cpp_consumer.py`. These disposable-session tests
exercise actual DB camera loading and candidate input, including unverified
producers, forbidden gaps, stale timestamps, foreign ordinals, frame-level
labelled/candidate/pair timing and strict diagnostic pixel queries. Other tests cover migration rollback and existing legacy behavior.
The dot-assignment suite checks the frame-context timestamp convention.
Meson registers these DB-consumer cases with the built executable path when its
selected Python has pytest and NumPy. Posetrak is imported from the source checkout;
a separately installed Posetrak package is not required. Configure from the project
environment to include the test, otherwise Meson reports that it was omitted.
Run `python scripts/test_optical_sync.py --decoder-source <sync-device>/host`
to test both the core-only environment and the installed-decoder boundary.

Physical shutter/optical calibration, prediction beyond the qualified bracketed
gap envelope and statistical timing covariance remain separate qualifications.

The ordinal camera compatibility methods carry native deprecation attributes or
Python deprecation markers. New callers bind a verified producer through
SyncJobContext.bind_video and use BoundFrameClock; compatibility results remain
unchanged.


## Native wire boundary source gate

The native test binary scans clock and reader implementations and their headers,
including newly added time_map, sync_ and session_reader files. It rejects
nlohmann/JSON node operations outside an explicit boundary-file allowlist:
core/time_map.cpp and its header, core/sync_job_wire.cpp, camera archive
implementation/header, db/session_reader.cpp, db/sync_repository.cpp, and the OpenPose and legacy sync
input implementation/headers. The allowlist and each reason live in
cpp/tests/test_timing_source_boundary.cpp.

The mixed boundary files also have scoped checks: the typed clock section and
helpers, ReaderTiming, each of the four read implementations, Camera::frame_time,
and OpenPose's timing block cannot construct or serialize JSON. A source rename
or missing checked function fails instead of silently dropping coverage.
Mutation checks inject wire operations into otherwise typed code and verify that
the detector rejects them. This test runs with the unfiltered native suite through
Meson; it complements the Python query test that disables JSON operations.

Trial timing history and the current trial pointer live in separate tables.
The schema migration adds both tables without making a selection for existing trials.
A refined map identifies its parent in provenance using parent_sync_config_id.
Setting a trial configuration requires a same-capture path to the capture selection.
The API appends a history entry and moves the pointer within one transaction.
A portable trial transfer carries history and its referenced configurations.
The destination makes its own effective selection.
