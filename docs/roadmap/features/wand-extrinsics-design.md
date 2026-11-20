# Wand extrinsics calibration

Wand extrinsics establishes camera poses from stationary stops in a synchronized capture. It is the first required use of wand timing. A typical stop lasts about 0.7 s. A frame of relative timing tolerance is sufficient when every chosen image still falls within that stop.

## Entry point and reuse

Add a service in the calibration layer with no setup-app dependencies. Expose it as `posetrak extrinsics wand-video` alongside the existing `box-video` command. The setup app can call the same service.

Generalize the stationary scan in `python/app/setup/box_video.py` so it returns runs, native frame identities, and detections as well as the representative frames needed by its box caller. Reuse the detector, camera projection, `run_calibration` solver, and free marker groups. Each stop contributes one free group of identified wand corners. Use the existing world gauge and scale conventions. A known marker length or trusted body geometry establishes metric scale. Optional tape checks remain independent of the fit. Keep a surveyed or otherwise explicit world-frame input separate from the choice of camera gauge.

Reuse the marker-body format and the linked wand target revision. The marker body supplies corner identity, order, length and position, and orientation where available. The target supplies timing LED identities and evidence provenance. Add a stop intersection helper, a job adapter that assembles corner groups at verified frame identities, and candidate diagnostics and persistence. The existing box path keeps its own selection behavior.

## Inputs and preflight

- Capture and explicitly selected wand timing config. Pin its ID once per solve. Use the selected capture config for the first release. A separately requested trial refinement is unnecessary for stationary-stop calibration.
- Source videos or stored native marker corner observations. Both must bind to the same camera, source fingerprint, native frame ledger, coordinate transform and image mode. Skip an unavailable camera only when the requested subset and its resulting connectivity are explicit.
- Current, immutable marker body and linked wand target revision, with provenance covering dictionary, corner order, measured side lengths, geometry units, coordinate frame and source characterization. Reject identity or geometry revision mismatches. Prefer marker corners for the solve. LED detections support timing.
- Intrinsics for each physical camera and recorded mode, including resolution, crop and distortion convention. A compatible per-mode provisional calibration can support an exploratory candidate. Label that camera and the overall candidate provisional. Missing or incompatible intrinsics refuse that camera.
- Optional tape baselines with camera pair, measurement reference, distance and uncertainty. Record whether the references are optical center estimates or external camera body points.

## Stop selection

1. Scan each camera independently using the box-method starting settings of stride six and at least three successive samples. At 120 fps that is roughly 0.15 s of samples. Use native times to check duration if cadence varies. Compare consistently identified corners and reject motion within the run as well as jumps between samples. Start with the existing six-pixel motion setting and validate it against the wand, including rotation with little centroid movement. Missing detections, identity changes, PTS resets and exposure intervals with unreliable observations break runs. Keep the first and last confirmed sample, with no extension over an unobserved edge.
2. Bind native observations through the typed clock. Accept `observed`, `predicted`, and `unqualified` estimates only when the frame has a usable clock model; callers choose accepted support classes explicitly, with all three accepted by default for this consumer. A camera with no usable model at a stop can be omitted. Invalid/contradicted clock domains, PTS resets and non-monotonic mappings still refuse. Report support class per selected frame and distinguish missing timing from missing marker observations. Split intervals at clock-domain boundaries.
3. Shrink each camera interval on both sides by its timing guard. Derive an empirical guard from the maximum coherent held-out residual over applicable evidence for the same camera, mode and clock domain. Include frame sampling or nearest-frame selection tolerance where it is not already measured explicitly. Tested anchor distances and bracketing gaps qualify where evidence applies. They are durations of support and cannot be used as error magnitudes. Include independently measured physical or systematic uncertainty if available. With no physical bound, retain the prototype 15 ms guard as an explicitly provisional engineering allowance, increasing it if empirical or frame selection bounds require it. Keep unknown uncertainty visible. Do not treat the empirical residual as a physical guarantee.
4. Intersect trimmed intervals across contributing cameras. Choose the midpoint of the surviving overlap, then select each camera's nearest eligible native frame. Require the actual mapped frame timestamps to be inside their trimmed runs and within one local native frame period of the representative instant. Record the maximum pair spread and verify that selected images are stationary and have the required identified corners. If the midpoint cannot be realized, try another common instant in the same overlap before dropping the stop. Count a physical stop once, even when multiple camera subsets overlap.
5. Require at least three cameras per used stop. Permit a changing three-camera subset in a four-camera solve. As a proposed initial floor, require six distinct usable poses, at least four fit poses and two held-out poses, with each calibrated camera present in at least three fit poses and at least one held-out pose. Validate the floor on reference and production captures before making it a release threshold. Require a connected overlap graph, adequate shared noncollinear points, and variation in depth, image position and orientation. A stop count alone cannot establish conditioning.

Refuse with the missing camera, time range and reason when the geometry or timing is insufficient. Distinguish an empty guarded intersection, too few observable cameras, unsupported timing, too little overlap or pose diversity, an incompatible source or intrinsics binding, and a failed numerical solve. Show eligible poses and exclusion counts even when refusing.

## Candidate and review checks

Store a new candidate in the existing extrinsics calibration and entry tables. Keep candidate diagnostics and pinned input identities attached through the existing provenance mechanism or a small companion metadata record if the existing fields are insufficient. Applying the candidate to the capture is a separate explicit action.

- Report held-out reprojection per camera in native pixels with per-camera counts, median and 95th percentile. Hold out whole stops. For each held-out camera test, estimate pose or triangulate using other cameras before projecting into that camera. Report held-out rigid-body edge or shape errors in millimeters with no target dimensions fitted on the held-out observations.
- Refit on two disjoint pose halves and compare baselines and rotations after aligning their gauge. Report sensitivity to shifting a camera timeline by plus and minus one native frame and by half a second. Show both the change in eligible stops and the residual change on comparable poses. One-frame stability must be established without silently replacing the evaluated pose set. A half-second shift should often break stop intersections or worsen agreement. A long stationary interval can mask a shift and should be reported.
- Compare against tape baselines when supplied, with signed differences and measurement uncertainty. Include the camera subset, shared time, per-camera native ordinal and PTS, timing support and guard, marker IDs, usage or exclusion reason, and fit or holdout role for each stop.
- Record timing config, target and body identities, intrinsics IDs, provisional flags, coverage, and the solved coordinate gauge. Keep internal image consistency, tape agreement, and independently measured calibration accuracy distinguishable. Refuse failed inputs or insufficient geometry. Leave a provisional candidate explicitly labelled when a valid solve uses provisional inputs.

The four-camera reference capture 013 and its 01/03/04 subset are useful replay fixtures. The prototype found approximate tape agreement of 1–5%, held-out rigid shape error around 3 mm and held-out reprojection p95 of 4.5–10 px with provisional intrinsics. These are baseline measurements for regression and investigation. They do not define production acceptance thresholds.

## Delivery and gates

### Implemented: stationary scan and stop selection

The scan now retains each sampled native frame ordinal and its marker detections in
stationary runs. The box-video caller continues to consume the midpoint frame through
its compatibility API, preserving its selection behavior. The wand stop selector maps run boundaries and representative instants with the typed
capture clock. It accepts `observed`, `predicted` and `unqualified` estimates by
default when the typed clock supplies a usable model; the caller can restrict this set
explicitly. Intermediate scan samples establish visual stationarity. Unsupported
intervals, invalid domains, PTS resets and mismatched source intervals are excluded
with a reason. A per-camera empirical timing guard is used when supplied; otherwise
the selector labels and applies the provisional 15 ms guard. The intersection result
includes the chosen native frame address, pairwise time spread and per-stop support
mix. Summary support counts are reported per camera subset.

The selector is a tested service, not yet connected to a wand calibration command.
On the retained 013 G2/I1 scan, the current v2 candidate was recompiled from the
unchanged request, result, source, frame-index and evidence artifacts. Comparing the
prototype beacon-time coordinate with typed clock estimates on the same native frame
edges yields a median offset of 0 ms for every camera (maximum absolute difference
below 1.2e-10 ms). Thus the apparent 0.20 s mismatch was not a camera-specific clock
offset: at 520.445 s the selector interval matches the raw prototype intersection
520.445-520.616 s, while the old prototype merge incorrectly discarded that interval
and reported the next one at 520.646-520.766 s.

| Camera subset | Legacy prototype output | Raw prototype intersections | Typed selector stops | Support counts (obs / pred / unqualified) | Raw intersections not selected |
|---|---:|---:|---:|---|---:|
| 01/02/03/04 | 47 | 50 | 28 | 44 / 13 / 55 (112 selected camera frames) | 22 |
| 01/03/04 | 55 | 59 | 35 | 48 / 16 / 41 (105 selected camera frames) | 24 |

All selected intervals match raw prototype intersections after accounting for the
prototype's 50 ms extension at the last sample; none are selector-only. The 22 / 24
prototype intersections not selected fall below the selector's 100 ms minimum when
that unsupported extension is removed. This resolves the apparent 0.20 s discrepancy:
it came from the prototype merge dropping an interval, not a clock offset. The typed
selector's 28-stop four-camera and 35-stop 01/03/04 sets were then assembled and
solved in scratch using exact selected native PTS. No live database was opened or
modified.

The solve fixes the camera-1 world gauge and scale from the characterized 0.141 m
anchor marker; every other marker corner is a free per-stop marker group in the
existing `run_calibration` bundle adjustment. Timing class is reported per selected
frame. Four-camera selected frames comprise observed 44, predicted 13 and unqualified
55. The three-camera subset comprises observed 48, predicted 16 and unqualified 41.
The 3-camera selector returned 35 stops; exact-image detection admitted 34 and rejected
one stop because its representative image did not contain the target marker.

| Solve | Stops used | Camera baselines (m) | Held-out reprojection p95 (px, camera order) | Held-out rigid-shape p95 |
|---|---:|---|---|---:|
| Four-camera primary | 28 | 01/02 2.639; 01/03 3.644; 01/04 1.360; 02/03 4.628; 02/04 1.846; 03/04 4.699 | 3.98 / 4.01 / 4.43 / 2.33 | 6.27 mm |
| Four-camera alternate split | 28 | 01/02 2.638; 01/03 3.617; 01/04 1.355; 02/03 4.614; 02/04 1.854; 03/04 4.677 | 2.55 / 2.13 / 1.58 / 2.18 | 6.19 mm |
| Four-camera half-train | 28 | 01/02 2.637; 01/03 3.621; 01/04 1.356; 02/03 4.615; 02/04 1.852; 03/04 4.679 | 3.79 / 2.40 / 2.49 / 2.36 | 6.67 mm |
| 01/03/04 primary | 34 | 01/03 3.650; 01/04 1.360; 03/04 4.705 | 1.76 / 12.24 / 5.39 | 4.59 mm |
| 01/03/04 alternate split | 34 | 01/03 3.646; 01/04 1.367; 03/04 4.704 | 2.20 / 2.50 / 2.17 | 5.84 mm |
| 01/03/04 half-train | 34 | 01/03 3.617; 01/04 1.329; 03/04 4.655 | 3.07 / 18.05 / 7.56 | 5.92 mm |

The primary four-camera baselines are within +1.52%, -4.74%, +2.84%, +1.42% and
+4.42% of the available tape references for 01/04, 01/02, 02/03, 02/04 and 03/04
respectively. In the three-camera primary split, one held-out stop (pose 21) dominates
the high camera-03 residual: 12.29 px on camera 03 and 6.54 px on camera 04; the
alternate split trains on this pose and its held-out p95 values are 2.20 / 2.50 / 2.17
px. The available data identifies this as a stop-specific outlier, but cannot separate
image detection error, residual wand motion/flex, or model uncertainty. With all four
cameras, the same three splits remain much closer (held-out p95 at most 4.43 px) and
the baselines vary by less than 0.7% across splits. The older prototype's held-out
rigid-shape p95 was 3.81 mm in four-camera and 3.60 mm in three-camera results; the
new one-frame-per-stop selection gives 6.19–6.67 mm and 4.59–5.92 mm respectively.
These are consistency checks, not independent physical accuracy: the camera intrinsics
remain provisional model-level Hero13 Linear values, and tape references are
approximate. The 15 ms timing guard remains provisional, not a physical timing
guarantee.

| Work | Verification before proceeding |
|---|---|
| Extract stationary-run and stop-intersection logic | Implemented and tested: box midpoint selection remains unchanged; typed model-backed observed/predicted/unqualified timing, explicit support filtering, guard erosion, native representative frames and changing camera subsets are covered. The 013 replay explains the earlier apparent offset and documents the short-stop difference caused by the prototype's 50 ms endpoint extension. |
| Assemble and solve a wand calibration job | Implemented as a capture-level service and `extrinsics wand-video` CLI, including exact native PTS, stop-unique free points, explicit camera-origin gauge, structural refusal gates, whole-stop split checks, optional tape references and detached storage. Four-camera and 01/03/04 013 replays run through the CLI; see `docs/architecture/wand-extrinsics-candidates.md` for current results and limits. |
| Store and review candidates | Implemented with atomic pose/provenance storage, transfer closure, provisional labelling, refusal without partial rows, and explicit `extrinsics apply`; apply tests cover provisional confirmation and existing-link safety. Stored marker observations remain outside this increment. |
| Validate with operator data | Calibrate intrinsics for each camera unit and record roughly 12–20 deliberately varied stops of at least 0.7 s, aiming for all cameras in most stops and three or more in every useful stop. Include near and far positions, image-edge coverage, varied orientation and interleaved occlusions. Measure several tape baselines with stated references. Set release thresholds from repeat captures. |

## Implemented service and candidate workflow

The calibration service is `posetrak.calibration.wand_extrinsics`. It accepts a
capture, a pinned policy time map, a marker-body revision, and an optional camera
subset. The video adapter scans stationary runs, intersects them through the typed
clock, fetches selected frames by native PTS, verifies exact PTS, detects identified
marker corners, and solves both single-frame and within-stop averaged corner inputs.
The averaged or single-frame result with the lower primary held-out rigid-shape p95
is selected. Whole-stop primary, alternate, and half-train splits report held-out
reprojection and rigid-shape metrics, baselines, support mix, tape deltas, and
timeline-shift stop sensitivity.

The first implementation uses a camera-origin gauge at the first selected camera;
the characterized wand body supplies metric scale. Structural refusal gates cover
minimum camera and stop counts, at least three cameras per stop, overlap-graph
connectivity, per-camera fit-stop counts, image-space span, non-planar marker-body
geometry, exact source/frame identity, and solver completion. Numerical quality
values are reported for review; this version does not invent release thresholds
for reprojection or tape agreement.

`posetrak extrinsics wand-video` is dry by default. `--store` appends an unapplied
candidate with camera transforms and provenance in one transaction.
`posetrak extrinsics apply <candidate>` links it to the source capture in a
separate explicit transaction. A provisional candidate requires
`--allow-provisional`, and the confirmation is persisted. The candidate metadata
companion table is documented, versioned, included in transfer closure, and does
not cause imported candidates to be applied.

The detailed command syntax, gates, diagnostic meanings, provisional limits, and
storage behavior are documented in
[`docs/architecture/wand-extrinsics-candidates.md`](../../architecture/wand-extrinsics-candidates.md).
The 013 replay and its scratch timing-map preparation are recorded in the
implementation report; they are not physical-accuracy qualification.

## Operator decisions

- Confirm the minimum accepted pose count, camera participation, and required geometry diversity after reviewing 013 and a repeat capture.
- Decide whether provisional intrinsics candidates may be explicitly applied or remain review-only.
- Agree on the world-frame convention for the first release and whether known room anchors are needed to place it.
- Decide what independent timing or survey measurement is needed to retire the provisional 15 ms guard and define production accuracy thresholds.
- Confirm the minimal setup-app step. It should select the capture, timing config and wand body, show eligible stops and exclusions per camera, display the candidate quality and provisional flags, then offer an explicit apply action after review.
