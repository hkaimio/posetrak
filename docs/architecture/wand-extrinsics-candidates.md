# Wand-video extrinsics candidates

`posetrak extrinsics wand-video` estimates an extrinsics candidate from stationary
intervals in a capture whose videos share a pinned synchronization configuration.
The command reads video media and the selected clock but never links the result to
the capture. Review and application are separate operations.

## Commands

Run a dry analysis first:

```powershell
posetrak --session session.db --registry registry.db extrinsics wand-video `
  --capture <capture-id> --sync-config <sync-config-id> --marker-body <body-id>
```

The command requires one video per selected camera, at least three selected cameras,
mode-compatible intrinsics, and a typed policy time map belonging to the capture.
By default all capture cameras are selected. Repeat `--camera <label>` to choose a
subset explicitly. `--workers` bounds concurrent video-scan workers (default 4,
maximum 24); one or more stationary scan workers run for one video at a time.
`--minimum-poses` sets the stop floor (default and minimum 10). Ten are required
so the primary, alternate, and half-train checks each retain at least four fit
stops and a held-out set.
Optional independently measured baselines can be passed as repeatable
`--tape-baseline CAMERA_A/CAMERA_B=METRES` values. They are diagnostics only;
the service never assumes a particular room layout or uses the values to tune a
solve.

After inspecting the diagnostics, `--store` writes a new detached candidate:

```powershell
posetrak --session session.db --registry registry.db extrinsics wand-video `
  --capture <capture-id> --sync-config <sync-config-id> --marker-body <body-id> --store
```

Applying it is explicit:

```powershell
posetrak --session session.db extrinsics apply <candidate-id>
```

Candidates based on mode-level or otherwise provisional intrinsics require
`--allow-provisional`. The command records that confirmation. Application refuses
to replace a different extrinsics calibration already linked to the capture.

## Analysis and refusal gates

The service scans each selected video using every sixth native frame, a six-pixel
successive-sample centroid-motion limit, and at least three samples per stationary
run. It maps run edges through the pinned typed clock, shrinks the intervals by the
selected clock guard, intersects them across all requested cameras, and selects a
representative instant. Clock support can be `observed`, `predicted`, or
`unqualified` when a usable clock model exists; the support mix is recorded. A
15 ms guard is used when no tested per-camera bound is available and is explicitly
marked provisional. Unsupported frames with no clock model cannot contribute.

Selected native frames are fetched by ledger PTS and checked for exact PTS equality.
Marker detections are averaged across the sampled stationary run when at least two
samples fall within the guarded intersection. A single exact representative-frame
solve is also run; the candidate uses the variant with lower primary held-out rigid
shape p95. The report retains both results and their frame counts.

The initial solve gates are deliberately structural: three or more cameras, ten or
more usable stops, at least three camera observations per stop, a connected camera
overlap graph, at least three fit stops per camera, image-space movement in both
axes, and a marker body with three-dimensional spread. The world gauge defaults to
the first selected camera; target geometry supplies scale. Internally, the target
is translated 10 m above the generic solver's implicit floor preference before
the solve, then the result is canonicalized back to the selected camera origin.
This is a numerical gauge aid and does not change the output frame. Free marker
corners get separate solver identities at each stop because the wand moves between
stops. The service refuses
missing or mismatched source identities, missing exact frames, unsupported clock
domains, insufficient stops, disconnected camera sets, weak geometry, and solver
failure before writing anything.

Diagnostics include per-stop inclusion/exclusion and support mix, fit/held-out stop
ids, per-camera held-out reprojection counts and p95, held-out rigid shape error,
split stability, timeline-shift sensitivity, signed tape-baseline differences,
intrinsics identity/provisional status, source video paths and frame ranges, and
the gauge. Tape comparisons are diagnostic only and are never used to tune the
solve. These checks measure internal consistency; provisional intrinsics, an
unmeasured timing guard, or approximate tape references do not establish physical
accuracy.

## Storage and provenance

The camera transforms live in `extrinsic_calibrations` and `extrinsic_entries`.
`wand_extrinsic_candidates` stores the source capture, pinned sync configuration,
marker-body revision, full diagnostics, provisional status, and application
confirmation. The transform rows and provenance row are inserted in one SQLite
transaction. Candidate creation does not set `captures.extrinsic_calibration_id`.
`extrinsics apply` performs that link in a separate transaction. Transfer and
cleanup closure includes the companion table so candidate metadata travels with
the pose rows.

## Ground-aligned candidates

`extrinsics wand-video` also reports shared stationary intervals that last at
least three seconds and cover at least two cameras. Proposals are listed
earliest first and include clock-support mix, pair spread, and the
nearest stationary-run sample and marker IDs per camera. The operator must pass
`--ground-stop <index-or-time>` to confirm that a proposal was the floor stop; no
proposal is implicitly selected. The floor stop is not an
observation of the bundle adjustment: confirming it does not change the
solved camera positions relative to each other.

The wand pose of a proposal comes from every scanned frame of its interval, not
from one frame, which can miss a marker that the interval shows many times. Per
camera, marker and corner it is the mean of the positions within 3 px of their
median; a corner is left out unless at least three frames show it and more than
half of them lie there. This discards frames in which the wand was still being
settled, and corners that the detector places in two ways.

The solved reference-stop pose is composed into a ground frame after the camera
solve. Ground geometry is read from an immutable marker-body YAML revision's
`ground_reference` record. `extrinsics set-floor-offset` creates such a
revision with the measured T-junction
point and axes in body coordinates, the join-to-floor distance, uncertainty, and
method. It never edits the old body
revision. Without a confirmed stop or valid measured reference, the stored
candidate remains explicitly in the camera-origin gauge.

After composing the ground frame, the solve poses and the other proposals that fit
the rigid wand are checked against the floor. A pose with a corner more than 5 cm
below it means the chosen stop was probably raised; the candidate is still produced
and carries a warning (`ground_frame.floor_check`). A stop that cannot be judged
(the camera solve did not use it, fewer than two markers triangulate, or the
corners do not fit the wand) is listed with its reason in
`floor_check.not_checked`, and the dialog and the command line print the list: the
absence of a warning says nothing about those stops.

Ground diagnostics preserve the selected stop, body revision, transform, floor
offset and uncertainty, rigid corner residuals, per-marker reconstructed plane
normal deviations, camera center heights, optical-axis tilt and propagated
height uncertainty. That initial uncertainty combines only the measured floor
offset and reference-stop rigid-fit residual; it excludes camera-solve,
intrinsics, and body-survey uncertainty, so it is not a complete camera-height
uncertainty. `--ground-stop` is an operator attestation that the whole
wand was flat on the floor: video can detect non-rigid deformation or inconsistent
marker planes, but cannot distinguish a rigid wand tilted as a whole from a level
wand without an independent gravity or floor-plane reference. The camera-origin
candidate and the existing `--allow-provisional` application guard remain intact.

## Current limits

The initial gate has no operator-approved numerical reprojection or tape threshold.
Review the diagnostics before applying a candidate. Intrinsics copied from a
camera mode are provisional because per-unit equivalence is not established. A
future release should replace the fallback 15 ms allowance with a measured bound,
add surveyed world-gauge inputs if required, and set acceptance thresholds from
repeat captures.
