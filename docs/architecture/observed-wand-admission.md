# Wand timing qualification, storage and selection

The decoder publishes an immutable diagnostic candidate. Qualification is a
separate, versioned record referencing that candidate. It never rewrites candidate
admission, clock parameters, observed-support gates or Python/C++ timing semantics.
Every candidate frame carries a time and one of three support labels: `observed`,
`predicted` or `unqualified`. Locally contradictory frames remain unqualified.

## Measurement rejection versus clock rejection

A missing or rejected optical measurement is not, by itself, a claim that a camera
clock is invalid. Qualification records each camera and native PTS domain:

- **Clean:** an already validated fine clock, with no contradictory observation
  requiring an exception. Missing/unselected/no-usable-phase frames can receive
  predicted support only inside the measured held-out envelope; otherwise their
  candidate time remains unqualified.
- **Local rejection:** contradictory measurements are excluded and a stored
  removal/refit check supports the remaining clock, independent PRBS acquisitions
  support its epoch, and the held-out camera comparisons remain connected.
- **Insufficient calibration:** no recoverable calibration/fine clock. The camera
  cannot contribute to a selected required-camera group.
- **Unresolved clock/epoch contradiction:** ambiguous or coarse-only timing,
  unstable/wrong-cycle recalibration, incompatible epoch/reference, or insufficient
  validation evidence. Explicit reasons distinguish missing proof from an observed
  contradiction. The domain remains blocked.

All required cameras must be usable. A held-out comparison graph must connect at
least three requested cameras; a clique is not required. Edges retain the existing
requirements: at least thirty matched held-out observed frames spanning three
seconds, with raw pair differences within the sum of the unchanged 1 ms per-side
observed gates. Overlapping camera time domains, absent common observed support,
unknown epoch compatibility, coarse-only domains and disconnected graphs refuse.
The graph must remain connected for both the original evidence and the diagnostic
removal/refit evidence; per-camera fine summaries alone cannot replace this check.

The current qualification has three outcomes:

- `ready`: no unresolved issue and no local contradictory-observation exception.
- `partial`: the required clocks are usable, the comparison graph is connected,
  common observed support exists, and locally contradictory exclusions were
  validated. Selection needs an additional acknowledgement of unsupported intervals.
- `needs-attention`: anything blocking those requirements. It cannot be selected,
  regardless of acknowledgements.

`ready` does not mean every frame in an entire video has a direct measurement.
Coverage gaps can carry a predicted candidate time inside explicit per-camera
limits. `partial` highlights validated local contradictions rather than silently
making those observations usable. Qualification reports counts and longest runs
for each support kind, the largest span without an observed anchor, and each
predicted interval's distance/gap limits and evidence label. Only unqualified
intervals are listed as exclusions. Common comparison spans still use held-out
observed frames and end at observed frame centres; prediction does not create
graph edges or extend those spans.

Prediction limits use the maximum absolute held-out optical residual against the
existing 1 ms observed-tier criterion. Interpolation requires both nearest-anchor
distance and bracket-gap limits; a held-out gap wider than the six-second analysis
window is not used as blind-gap evidence. Before/after extrapolation is tested
separately from held-out endpoint samples and is capped at the largest distance
actually supported, never beyond the approximately 18-second endpoint-refit
evidence. Missing endpoint evidence means no extrapolation support. These are
image-model consistency limits, not physical timing uncertainty.

## Producer-computed clock validation

A contradictory domain requires an authenticated `clock-validation.json` sidecar
and `video-NNN/clock-validation-evidence.npz` arrays. If absent, qualification names
these missing fields and refuses the local exception. It never launches an
optimizer, PRBS search or video decoder to manufacture missing proof.

The optional `posetrak.analysis.wand_validation` producer can augment a copy of a
completed bundle from its numeric traces, without reopening videos. It atomically
publishes a new bundle directory, retains the original candidate/result/index/
measurement bytes, and refuses existing destinations. The original bundle and
stored configuration are not modified. The default capture analysis does not yet
schedule this extra producer automatically.

The sidecar schema is `posetrak.wand-clock-validation.v1`. It binds the candidate,
request, original result, host sources, complete native indexes, original numeric
evidence and authenticated trace-file digests. It contains the diagnostic refit
result, separate refit arrays, frozen exclusion addresses and independent coarse
acquisitions for the original temporal blocks and modeled faces.

Two explicit producer methods are supported:

- `drop-original-contradictory-training-frames-v1`: remove all original code-2
  fitting frames across every face.
- `drop-contradiction-neighborhood-training-frames-v1`: additionally remove fitting
  observations within 0.25 s of those frames. This is a separately identified
  stress/validation method, not an observed-support gate change.

The exclusion decision uses original fitting roles and original rejection codes.
Held-out contradictions cannot decide which fitting samples are removed. Held-out
addresses, timestamps, roles and source/window identities cannot change. Every
excluded fitting frame must be absent from the refit's shape/reliability evidence.
The unchanged compiler validates the diagnostic refit against the same original
request, sources, indexes, reference and algorithm checks. Its map is not selected
or substituted for the original map.

For a local exception, the original and diagnostic refit must remain fine-decoded,
with at least thirty originally observed fitting frames that stay observed after
refit over at least three seconds. The maximum unwrapped centre-row clock change
over the native domain, plus half the absolute change in fitted full-image
readout, must fit within the existing 1 ms observed tier. A 12 ms alias is never
folded away. Ambiguous/unstable candidates are recorded even when their fine clock
is refused. This is a model-stability criterion, not physical uncertainty.

Independent cold PRBS acquisitions use original raw traces without selecting faces
or frames by agreement with the new clock. Confident locks retain the existing
acquisition thresholds: >=24 symbols, agreement >=0.9 and margin >=0.1. Every
confident lock must agree with the original clock across its block within the
existing 8 ms full-code bank-join criterion, without modulo-12 folding. At least
one confident fitting-block and one held-out-block lock are needed for the domain.
Unqualified searches remain explicit and cannot be counted as agreement.
An explicit epoch contradiction in a bank still blocks the domain.

This numerical evidence is producer output, not a cryptographic or independent
physical verification of the sensor. Sidecar hashes prevent stale/swapped
artifacts from being reused; they do not turn an image fit into calibrated truth.
The relative reference remains image-derived/unverified. Covariance and physical
systematic uncertainty remain unknown, never zero.

## Persistence and selection

`store_wand_candidate` authenticates bundle files, source hashes and current
capture/camera/mode/intrinsics bindings. It calls validated transactional
`import_time_map`. The normalized repository remains the only timing-map storage;
there is no duplicated map JSON column. Storing never selects; callers that have
just stored a result may call `select_ready_timing`, which selects a ready one
when the capture has no selection.

Session schema remains 78. No SQL migration, wire capability or reader change is
needed. Existing `sync_wand_analyses` rows hold the versioned manifest and
qualification, and `capture_sync_selections` remains an opt-in pointer that legacy
automatic selection/readers do not consult. New records use
`posetrak.wand-analysis-manifest.v2` and `posetrak.wand-qualification.v2` with policy
`interval-tested-prediction-v2`. Loaders continue to accept legacy records.

`load_wand_analysis` returns qualification and the excluded interval list for
inspection. `select_wand_candidate` takes a ready record as it is. A `partial`
record requires `accept_unknown_uncertainty=True` and
`accept_excluded_intervals=True`, the latter explicitly acknowledging that the listed frames
remain unsupported. A partial selection always returns a receipt containing the
configuration ID, qualification ID, status and full excluded interval list. Ready
selection retains its configuration-ID return unless `return_details=True` is
requested. Needs-attention records always refuse.

Selection re-qualifies from stored proof and rechecks every required source hash
(for videos under [file verification](../roadmap/features/video-ingest-index/design.md#verification-of-a-file-on-this-computer)),
complete capture membership, camera/mode metadata, exact analyzed intrinsics and
all artifact identities. No numeric decoder work is run. A mismatch in any camera
or a missing acknowledgement leaves the previous selection untouched. Loading a
normalized configuration or transferring an admitted record is media-free; a new
selection requires current media and artifacts.

## Requalification and legacy history

An old `needs-attention` record is historical. It is never rewritten or implicitly
promoted when the policy changes. `requalify_wand_candidate(session, old_id, bundle)`
requires the exact same immutable candidate. It appends a new normalized config
and qualification, embedding the prior qualification snapshot in the new manifest
as portable provenance. The old row, old timing map and active pointer stay
unchanged. A later explicit selection applies the two-acknowledgement rule.

A legacy ready record remains loadable/selectable if current revalidation is
still ready; its stored record is not rewritten. Legacy partial/attention records
cannot acquire selection authority merely because a new policy exists.

## Transfer and cleanup

The manifest table participates in the schema-driven transfer closure. Active
selection pointers are intentionally nonportable: a transfer between sessions
never selects or overwrites a destination selection. Public transfer preserves manifest,
qualification, prior qualification snapshot, references, contributors and unknown
uncertainty. Missing/conflicting dependencies refuse atomically.

`delete_wand_analysis` refuses configurations with consumers and requires explicit
clearing of selected pointers. It removes unused config/companion rows
transactionally, retaining externally owned bundle files and shared immutable
ledgers/translations. Unrelated configurations are preserved.

The [timing API refinements](../roadmap/features/wand-timing-api-refinements.md) remain
design-only. Frame-aligned prediction, physical uncertainty qualification and
production consumer/UI integration are not implemented by this qualification rule.
