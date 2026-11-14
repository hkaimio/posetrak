# Chapter boundary evidence contract

The sync-device producer owns beacon decoding, independent cold-locks on each
side, exposure/readout uncertainty, empirical cadence qualification and gap
hypothesis construction. Posetrak imports evidence, verifies its native identities
and compiles conservative policy. It never decodes beacon pixels in this path.
This contract and its generated vectors do not establish real optical accuracy.

## Version and identity

Wire schema: `sync-device.chapter-boundary-evidence.v1`, published in
`python/posetrak/sync/schemas/chapter-boundary-evidence-v1.schema.json`.
`posetrak.sync.from_analysis.compile_chapter_boundary` is the import boundary.
The caller supplies the expected canonical SHA-256, profile and verifier versions.
Fingerprint rules match existing analysis contracts: sorted keys, compact JSON,
ASCII escaping, no NaN/infinity, no digest member inside the hashed object.
A fingerprint establishes content identity, not authenticity or physical truth.
Unknown fields/versions are refused, including a producer `status` decision.

| Field | Meaning |
|---|---|
| schema | Exact wire version above |
| recording_id, index_space_id | Immutable ordered source/map ownership |
| left_position, right_position | Adjacent chapter positions, right = left + 1 |
| evidence_kind | optical or none; only optical can support a bridge |
| verifier_version, profile_version | Expected empirical qualifier and validated cadence/reference profile |
| uncertainty_kind | bounded or unknown, including systematic/exposure/readout terms |
| left_endpoint, right_endpoint | Actual final-left/first-right native frame and optical time bounds |
| locks_qualified | Producer qualified both independent cold-lock windows; a good residual alone is insufficient |
| cadence_verified | Producer has an independently validated cadence/schedule for the hypotheses |
| native_compatible | Producer's stream/metadata/last-first-image compatibility check; not continuity proof |
| hypotheses | Distinct contiguous, missing and overlap alternatives; optional cadence alternative |

Qualification version/reference/epoch keys use printable ASCII without whitespace.
Source video identities may contain Unicode. Integers are exact signed 64-bit;
booleans and floating values are not frame ordinals or missing counts. Rational
endpoint time bases use the canonical reduced Fraction spelling.

Each endpoint contains source_video_id, source_sha256, ledger_id, ordinal, pts,
time_base, pts_segment, image_sha256, interval_s, reference_key and
emission_epoch_key. The native fields must identify the actual boundary-adjacent
frame in the recording's complete ledger. Image digest records the producer's
last/first comparison input; Posetrak verifies its form and source binding, not
its pixel content. The source digest pins the original media. Ingestion/relink
is responsible for actual byte validation; DB-only consumers never reopen media.

The producer records reference and emission epoch independently at each endpoint.
Only equal known keys become a common compiled reference/epoch. Disagreement or
unknown identity cannot be repaired by aligning offsets. `interval_s` is a closed
conservative interval in shared seconds, or explicit null. Bounds must cover all
uncertainty, including systematic terms and correlations. Subtraction of marginal
bounds is conservative even with correlation; it may lose power, not gain false
precision. Missing uncertainty is never zero. Native PTS remain chapter-qualified.

Each hypothesis contains kind, interval_s, missing_min and missing_max. Intervals
are conservative closed possible endpoint gaps; null leaves the alternative
unbounded/feasible. The missing alternative starts at one missing sample, so a
producer cannot omit exactly-one-loss. Forward cadence intervals have positive
lower bounds. Missing-count bounds for other alternatives are zero. Constructing
complete physically valid alternatives is the producer/profile's responsibility;
Posetrak checks their structure and feasibility, not optical fits.

## Conservative compilation

Only qualified optical locks in a known common reference/epoch with bounded
uncertainty produce a conservative gap interval; otherwise compiled gap bounds
are null, even when candidate endpoint numbers are present. Compute the qualified
gap interval [right.lower-left.upper, right.upper-left.lower]. Reject
nonfinite subtraction. Retain unknown bounds as null. Without optical evidence,
compatible native metadata, qualified locks, known common reference/epoch, bounded
uncertainty and verified cadence, the bridge is unsupported.

Intersect the gap with every alternative. Support requires exactly one feasible
alternative, contiguous, whose interval contains the entire gap bound. Multiple
alternatives, an unbounded alternative or partial coverage cannot grant support.
A uniquely feasible missing or overlap alternative remains an unsupported bridge,
with its reason/count bounds retained. No guessed FPS offset, synthetic frame,
compressed gap or interpolation override is introduced.

Python and C++ validate independently and execute committed conformance vectors
for support, loss, overlap, ambiguity, unknown bounds, changed epochs, malformed
identities and prohibited producer decisions. C++ receives a prevalidated native
RecordingIndex and source-hash snapshot. The persisted proof compiler version is
part of proof identity, separately from the producer verifier/profile versions.

## Persistence and release boundary

BoundaryRepository writes normalized decision columns plus an immutable input
body. The body omits recording/map ownership, adjacent positions, evidence kind,
verifier/profile and uncertainty-kind fields; they are rehydrated from SQL when
checking the original wire fingerprint. Common reference/epoch and gap/count
bounds are compiled summaries, not repeated authoritative fields in the body.
Independent endpoint references/time bounds and hypotheses remain producer inputs.

Loads revalidate the native endpoints, regenerate the decision and compare every
normalized column and proof digest. Transfer includes and validates the proof
body; skipping it or supplying conflicting contents refuses the operation.
Updates/deletes are prohibited, and failed two-row writes roll back atomically.
A new decision creates a new proof. Policy selection remains separate and immutable.

The importer/compiler does not select a synchronization configuration, connect a
recording to producers/finalisers/clocks, change review readers or enable chaptered
jobs. Those routes remain refused until their integration and end-to-end gates
pass. Real chapter captures and empirical producer qualification remain separate
from these software contract tests.
