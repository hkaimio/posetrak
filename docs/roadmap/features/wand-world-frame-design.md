# Ground-aligned world frame from a wand

This note designs a ground-aligned coordinate frame for wand-based extrinsics. The existing solve estimates camera poses in a camera-origin gauge. A selected stationary wand stop can orient and translate that solved rig into a useful room frame without changing the camera-to-camera solve.

## Frame definition from the current T wand

The current candidate target is `t-wand-20261119-G2-candidate` and its body frame is the center of ArUco marker 51. The marker-body corner order defines marker 51's local X/Y plane and +Z normal. The LED-bank geometry in the target model shows:

- Banks 1 and 4 form the long leg of the T and run approximately along body +X.
- Banks 2 and 3 form the crossbar and run approximately along body +Z.
- Their centers meet near body X = -0.36 m, Z = +0.02 m. The join and axes are approximate because the model was estimated from video with provisional intrinsics.
- The T's plane is approximately body X/Z. Its normal is body −Y for the right-handed axis choice below.

Define the ground frame as follows:

- Ground +X follows the leg, from the T join toward the end with increasing body X.
- Ground +Y follows the hat, from the join toward increasing body Z.
- Ground +Z is up, the normal to the T plane, approximately body −Y.
- This is right-handed: ground X × ground Y = ground Z.
- The origin is the vertical projection of the T join onto the floor. Define the join from the closest-point intersection of the fitted centerlines of the four LED banks, not from a single marker corner.

The physical wand needs a surveyed signed offset from that join reference point to the floor contact plane along ground +Z. Also measure any offset between the LED centerline plane, marker-body origin, and the actual contact surface. Store these values, their method, uncertainty, units, and the target/body revision with the immutable wand-body revision or a linked immutable ground-reference calibration record. Do not infer the floor offset from the provisional video geometry. Propagate its uncertainty into the reported ground-frame translation and camera heights.

When the wand lies flat, the observed body pose supplies orientation. The measured floor offset supplies the vertical translation. The reference stop adds no point or pose to bundle adjustment: it is used only after the camera solve, to compute a gauge transform. That prevents the ground convention from pulling the camera solution toward one selected stop.

### Flatness and model checks

At the reference stop, compare the estimated orientations of all visible marker faces with the fixed target geometry and compare their reconstructed corners with the rigid model. Report per-marker plane-normal angular deviations, corner residuals, and the inferred T-plane nonplanarity. Compare each stationary frame within the run to expose flex or movement. A stop with inconsistent faces, excessive motion, or inadequate visibility is not silently treated as a level reference; the operator must select another stop or use room anchors. The note defines diagnostics but does not set an accuracy threshold.

## Finding and confirming the reference stop

Recommended first release: require an explicit floor-reference step at the start of an extrinsics take. The operator places the wand flat, holds it still for a few seconds, and makes it visible to at least two cameras. The scan proposes the suitable stationary intervals, earliest first, lists its time range and participating cameras, and shows the selected images and quality diagnostics in setup for confirmation. It refuses if no common interval meets the existing stationarity, clock-guard, marker-identity, and two-camera requirements. If several intervals qualify, the earliest is shown first; do not guess when the operator has not confirmed one.

The existing stationary-run scan can identify candidates by requiring a run long enough to yield a shared guarded instant, then listing common intersections in time order. The product requirement should be a minimum multi-second hold rather than reusing the 0.15 s extrinsics-stop floor. The exact floor should be chosen from observed frame cadence, timing guard, and marker visibility in reference captures, and displayed as a clear refusal reason when unmet.

Alternatives:

1. **Operator selects a stop from the list.** This uses the same per-camera stop table, thumbnails, and explicit confirmation. It is the reliable fallback when the first stop is occluded or moving.
2. **A distinctive firmware marker pattern.** A unique pause or LED code could label the interval without relying on take order. It requires a firmware protocol revision and a decoder binding from the marker event to the video interval. Consider it only if operator confirmation proves too error-prone.
3. **Protocol only, no confirmation.** This is simplest to operate but can assign a moving or elevated stop as ground. Do not use this as the initial product behavior.

If no confirmed ground stop exists, retain the current camera-origin gauge or use surveyed room anchors. Do not report a camera-origin candidate as ground-aligned.

## Transform composition and candidate data

Use the convention `T_A_from_B` to map coordinates expressed in frame B into frame A. Let `T_Gauge_from_Body` be the solved reference-stop pose in the current camera-origin gauge and `T_Ground_from_Body` the body pose implied by the measured ground axes and floor offset. Then:

`T_Ground_from_Gauge = T_Ground_from_Body * inverse(T_Gauge_from_Body)`

For each solved camera pose:

`T_Camera_from_Ground = T_Camera_from_Gauge * inverse(T_Ground_from_Gauge)`

Store the reference stop identity, participating camera frames, selected body pose, target/body revision, surveyed offset and uncertainty, gauge transform, resulting camera transforms, flatness diagnostics, and operator confirmation with the detached candidate. Applying remains explicit and produces a new calibration revision.

Manual room anchors remain supported. They define a `T_Room_from_Gauge` by the existing anchor fit. If both methods are available, report their relative transform and disagreement; never average them without a documented uncertainty model. A room frame can be aligned to the wand ground frame through at least three non-collinear common anchors, yielding `T_Room_from_Ground`. Keep the anchor-defined room frame available when the floor-reference protocol cannot be met.

Report camera center heights in ground coordinates and each camera optical-axis tilt relative to the ground horizontal plane. Also report the ground-reference plane residuals and the reference wand's rigid-shape checks. Make uncertainty from body geometry, floor offset, reference-pose fit, and camera solve visible in the candidate diagnostics.

## Intrinsics from wand footage: feasibility and limits

The current wand has four planar 141 mm ArUco faces on a rigid, non-coplanar T. It can provide useful calibration observations, but the current extrinsics service is not an intrinsic-calibration solver: it uses supplied per-camera intrinsics and estimates free wand points per stop. Simply enabling focal-length or radial-distortion variables would let those variables trade off against camera-to-wand distance, pose, and imperfect target geometry. The target itself was reconstructed using provisional intrinsics, creating a circular dependency. A superficially lower training residual would not demonstrate better intrinsics.

The current T offers different face normals, which helps separate orientation effects from distance, but the 013 trial was designed for extrinsics and short stationary stops. It does not guarantee that every camera sees each face over enough orientations, image locations, and distances. The existing solve also does not constrain every stop to one shared rigid body pose with fixed calibrated target corners, which is the necessary structure for a meaningful joint refinement. Therefore a quick per-camera focal-length plus one radial-term optimization in this solve is not a valid low-cost feasibility test; it is deferred rather than reported as an intrinsic result.

A proper follow-up should first use known calibration as a cross-check, then test joint calibration against held-out stops and independent baselines. For each camera, collect at least 15–30 well-spread views as an initial experiment (not an acceptance threshold): vary all visible face normals, use near and far distances, cover the image center, edges, and corners, and include a dedicated close-range intrinsics pass. Record one camera mode and image geometry per calibration. Compare held-out reprojection, tape baselines, and per-stop consistency before and after refinement; do not select a model on training residual alone.

The current ArUco squares provide only four detected corners per face. Larger planar faces, ChArUco-style internal corners for subpixel localization, longer marker baselines, and measured wand rigidity would improve leverage. The observed approximately 6 mm held-out shape error in prior prototype work means model flex and geometry uncertainty must be separated from lens distortion. To break circularity, either calibrate a metrologically measured target independently or jointly estimate intrinsics and rigid target geometry from a deliberately diverse dataset with independent dimensional checks and held-out validation.

## Decisions and staged implementation

Implementation status (increment 4, November 2026): a first CLI/service path now
scans and ranks common stationary intervals with a 3 s minimum and 2-camera
coverage, requires `--ground-stop` to confirm the floor interval, keeps the
confirmed frame out of the camera solve, and composes a ground transform only
when the marker-body revision contains measured join/axis/floor-offset metadata.
That metadata is stored in a new immutable marker-body YAML revision using
`extrinsics wand-set-floor-offset`; the original revision is unchanged. Ground
candidate diagnostics include the transform, measurement provenance, per-marker
corner residuals and plane-normal deviations, plus camera height and tilt. If the
offset or confirmation is missing, candidates remain camera-origin and say so.
The candidate table and apply workflow do not change.

The first implementation still needs a real measured floor offset and an
independent level/height comparison before it can be used as a physical ground
reference. The operator confirmation is required because video cannot determine
whether a rigid wand is globally tilted relative to gravity. The first capture
protocol is in `doc/capture-protocol-wand-extrinsics.md`.

Operator decisions still needed:

- Which physical point is the T join and how will its floor offset be measured and uncertainty recorded?
- What floor-reference hold duration and minimum camera coverage are practical for the operator?
- Should confirmation be required every time, or may a later workflow trust a clearly marked protocol event?
- Should room anchors remain a supported alternative in the first ground-frame release? Recommendation: yes.
- What height and tilt uncertainty is useful for the intended room setup?

Suggested sequence:

1. Measure the join definition, floor offset, and rigidity; version these with the wand model.
2. Add ground-stop candidate reporting and diagnostics, retaining camera-gauge output and requiring explicit operator confirmation.
3. Add the gauge-to-ground transform to detached candidates and verify with independent level/height measurements and anchor comparisons.
4. Add camera height/tilt and uncertainty presentation in the calibration setup area, with safe explicit apply.
5. Only after the ground-frame workflow is validated, design a separate rigid-target joint-intrinsics experiment.

The first setup UI is implemented in the extrinsics status dialog. Independent
physical validation remains before ground-frame measurements should be used as
survey-grade room coordinates.

## Minimal setup-app panel

The wand workflow belongs in the Posetrak setup application, in
`ExtrinsicsStatusDialog` beside the existing “Calibrate from box video” action.
It does not belong in the pose extraction window or the main tracker viewer.
The dialog is capture-scoped (and shows a capture selector only when its caller
provides multiple captures); its sync selector is the capture's explicit
`capture_sync_selections` value. The body selector lists immutable marker-body
revisions and labels whether each has a validated measured floor-reference
record.

The implemented panel uses the existing Qt form, table, progress label and `QThread` worker
patterns. Before a run, missing capture, selected sync config, or body revision
is shown inline and the Run button stays disabled. Run uses a worker-owned
read-only database connection and calls `analyze_wand_capture`; it streams stage
progress, supports cooperative cancellation at scan/decode/solver checkpoints,
and does not write to the database. Service refusal text is shown verbatim.

The result area shows per-camera held-out reprojection, pair baselines and
optional entered tape baselines, the rigid-shape statistic, per-stop residuals,
support classes, per-camera excluded frame ranges/reasons, provisional
intrinsics/guard flags and the ground-frame status. A stop may be excluded only with a non-empty reason;
the panel reruns the service with that exclusion and requires the floor stop to
be confirmed again. Ground-stop proposals, earliest first, show their interval, camera
coverage, support and decoded-frame thumbnails. The operator explicitly confirms
one proposal before rerunning the solve with that stop as an ordinary pose.

Only the Store action writes a detached candidate through
`store_wand_candidate`. Apply is enabled only for a stored candidate and opens a
confirmation showing the provisional flags; applying calls
`apply_wand_candidate` and preserves its `allow_provisional` refusal rule. Closing
the dialog does not store or apply anything. Synthetic offscreen screenshots
cover the empty, running, refused, proposal, reviewed, excluded/re-solved and
apply-confirmation states; UI state transitions are covered by widget tests.

## Camera positions from a few wand positions

A take recorded for timing often rests the wand in only a few places. The solve above holds
wand positions out to check itself and needs ten or more, so `posetrak.calibration.wand_positions`
offers a second route for that case, over a range of shared time given by the user:

- One resting position that every ticked camera sees is the world frame and the scale: its
  corners are fixed points, placed with the body's `ground_reference` (wand lying flat, Z up).
- The corners of the other resting positions, and of every marker other than the wand's that
  stays in place, are free points of the ordinary bundle adjustment (`run_calibration`).
- The other wand positions are triangulated afterwards; their tilt and height above the floor
  show whether the first one lay flat. Over 2 degrees or 20 mm is warned about.

The result is stored directly as a calibration (`method` `wand-positions`, provisional because
the lens calibrations are unverified). Nothing is held out, so the reprojection errors are
fit errors and do not measure accuracy. On a six-camera 4K take with three positions and
eight scene markers the camera centres agreed with an independently adjusted calibration to
about 3-5 cm, 6-12 cm for the one camera whose lens calibration is known to be off.

The standard wand (`posetrak/data/wand/`) holds the optical target and the matching marker
body with its floor offset; both dialogs offer it without an import.
