# Subject calibration: from a new session to a tracking-ready subject

How a person (and the same way, later, an object) is calibrated once per session: body dimensions and
the pose model's keypoint offsets from a calibration trial without any markers, then, if the person
wears reflective dots, the dot placements on the same trial. One flow, one window, one source of truth
on screen. Screens: [design-mockup.html](design-mockup.html) (open in a browser; bracketed numbers
such as [2] refer to it). Experiment scripts: `python/tools/prototypes/subject_calibration/`; their
numbers are in the appendix.

## 0. In short

- A session gets a **calibration trial** per subject: T-pose, a slow full turn, knee bends, arm and
  elbow movement, 30-40 s, every camera seeing the whole body. The application checks the trial before
  anything is fitted and says what is missing.
- **Body first, markerless.** Keypoints are triangulated frame by frame (no tracking run): 60 s of six
  cameras take about 2 s instead of 11-14 min for a UKF run, and give the same bone lengths (the UKF's
  Mahalanobis gate removed 0.7 % of the observations and moved no length by more than 0.5 mm). Medians
  and a reprojection gate are what make it robust, not the filter.
- **A keypoint is an observation of a point near a joint, not the joint.** Even the SOMA-77
  joint-centre model moves 20-70 mm with the view direction (within one camera, so not a calibration
  error) and the distance between two keypoints changes 10-30 mm with the joint angle. Each keypoint
  therefore gets an offset in its bone's frame, fitted with the dimensions, and a spread by view
  direction, measured on the trial and given to the tracker as its noise.
- **Markers second, on the calibrated body.** Dot placements are fitted on a pose computed from the
  trial's triangulated keypoints with the calibrated dimensions (again no UKF run), reviewed only
  where the fit is unsure, and refitted.
- **Joint fit (bundle adjustment): only with a robust loss, and as a refinement after the staged fit.**
  On real data a least-squares joint fit diverged even without injected errors (held-out error 42 px
  against 8-9 px staged). With a Cauchy loss it is as robust as the staged fit against 5-15 %
  swapped or shifted dots and left/right keypoint swaps, and about 15-20 % better on clean data
  (7.0 against 8.4 px), but wrong dot labels move its bone lengths by up to 11 mm, which the staged fit
  cannot do. Swapped labels hurt every method; they must be caught by the review, not by the fit.
- **Learn and score data come from the calibration trial itself, by cross-validation over time
  blocks.** No hand-picked ranges for calibration. A single score range of 5 s is uncertain by about
  ±4 points of slot accuracy; the spread over folds is shown instead. Learn and score ranges stay for
  scoring a take, as an advanced tool.
- **One source of truth on screen:** a single "Showing" selector for the subject view; cameras, dope
  sheet and side panel all draw from it, and each label carries a mark of where it comes from.

## 1. Requirements

| # | Requirement | Where |
|---|---|---|
| R1 | A calibration trial per session: T-pose at least, preferably other poses; markers clearly visible; all cameras see the person well. Used first for dimensions, then for markers | 2, 3.1 |
| R2 | The flow works without markers, which is the main use case; markers are an optional second stage of the same flow | 2 |
| R3 | Keypoints are not joint centres: an observation with an offset from the joint and a spread by view direction and pose, estimated on the calibration trial | 3.2, A.2 |
| R4 | Per-frame triangulation instead of the UKF for interactive speed; Mahalanobis-style filtering of bogus detections still available | 3.2, A.1 |
| R5 | What learn and score data are, with reasons and numbers | 3.4, A.4 |
| R6 | Joint fit of dimensions and marker offsets tested in practice against a staged fit, for robustness | 3.3, A.3 |
| R7 | Every view shows the same source at the same time, and each fact says where it comes from | 4 |

## 2. The flow

```
new session ─► capture: videos, timing, camera positions
                 │
                 ├─► calibration trial (one per subject, or shared)          [1]
                 │      │
                 │      ├─► 1 Check trial       coverage, poses, cameras      [2]
                 │      ├─► 2 Body              dimensions + keypoint model   [3]   ◄── markerless ends here
                 │      ├─► 3 Dots              detect dots, mask             [4]
                 │      ├─► 4 Markers           fit, check unsure, refit      [5]
                 │      └─► 5 Use               default skeleton of subject   [6]
                 │
                 └─► other trials: detect, track with the subject's skeleton
```

The steps live in one **Subject calibration** window, opened from the trial (or the subject) in the main
viewer. It is a stepper, not a wizard: each step shows its result and state, any step can be redone,
and a redone step marks the later ones as out of date. Markerless users stop after step 2 (step 5's
question is asked there). With markers, steps 3-5 follow on the same trial.

What the user does, markerless:

1. Records the calibration trial as the capture protocol says (3.1) and makes it a trial with the
   role "calibration" (New trial… has a role choice; a trial can also be marked afterwards).
2. Runs pose detection on it as on any trial (an existing pose run is reused).
3. Opens Subject calibration. Step 1 runs at once (seconds): the coverage and poses the trial
   contains, with a verdict. A failing check names what is missing ("no turn: the person faced one way
   for 77 % of the trial") and lets the user go on with a warning, since recording again is not always
   possible.
4. Step 2, "Measure": about 10 s for 40 s of trial. The table lists each dimension with its value, its
   spread, the default and the change; the keypoint model is summarised (largest offsets, view
   spread). Charts per bone over time stay available (the existing skeleton scaling dialog's useful
   part). Accept saves a new subject skeleton.
5. "Use this skeleton for <subject> in this session?" Yes by default. Run tracker then preselects it.

With markers, after step 2:

6. Step 3: Detect dots on the calibration trial (the existing Detect dots window, preset to the trial
   and subject). The mask comes from the calibration pose (3.2), not from a tracking run.
7. Step 4: "Fit markers" calibrates the placements on the calibration pose (2 s for the fit; grouping
   and assignment as today), proposes slots, refits, and lists only what is unsure, with the reason
   ("two slots fit", "one camera only", "disagrees with its neighbours"). The user decides those in the
   dot view (opened with the source "Calibration" selected), and each decision refits in the background.
   The cross-validated score is shown live. A robust joint refinement can be run at the end; it shows
   how much each dimension would change and is accepted separately.
8. Step 5: "Use this skeleton with its dot slots for <subject> in this session?" Yes by default.

A subject without a calibration trial keeps the current path: the default skeleton, or a skeleton
from another session, and marker calibration on a tracking run (kept, 5).

## 3. Algorithms and evidence

### 3.1 The calibration trial and its check

Contents, extending the routine of `capture-protocol.md` (T-pose, slow turn) with what the fits need:

| Part | Time | Needed for | Check (automatic) |
|---|---|---|---|
| T-pose | 3 s | start pose, arm lengths, a frame where every marker is seen | arms above 70° from hanging for 2 s or more |
| Slow full turn, arms a little out | 10 s | every keypoint and marker seen from every side: separates view-dependent keypoint offsets from camera error (A.2) | the body's heading covers all eight 45° sectors, at least 0.5 s each |
| Three slow knee bends | 6 s | knee and hip joint centres and the along-bone keypoint offsets of the leg; without bending these cannot be separated from the bone lengths | knee angle below 120° in at least two bends |
| Arm circles, elbow bends | 6 s | shoulder and elbow centres, forearm twist | elbow angle range over 60°, shoulder elevation range over 90° |
| Trunk bend and twist | 4 s | spine and pelvis keypoints | trunk flexion over 30° |
| (Hands: fists, spread fingers) | 4 s | finger lengths, when hands are tracked | hand keypoints seen by 3 cameras |

The check also counts, per camera, the share of trial frames where the whole person is detected, and
per keypoint the share of frames with three cameras or more. Thresholds are shown with the values, so
a user can judge a near miss.

Evidence (A.1, A.2): trial 1 of capture-025, used as the calibration trial so far, has the person
facing one sector for 77 % of the time and the knee between 167° and 174° throughout. With it, the
view dependence of a keypoint cannot be told from a camera's own error, and the along-bone offsets of
the knee keypoint cannot be told from the femur length. Trial 2 of the same capture (turns, knee bends
to 122°) separates both.

### 3.2 Body: dimensions and keypoint model (markerless)

**Triangulation.** Per frame and keypoint: DLT over the cameras whose detection passes the model's
confidence threshold, then the worst camera dropped while any camera reprojects worse than a gate
(50 px as today; 30 px for the offset study) and more than two remain. Vectorised over all frames:
2.1 s for 60 s × 6 cameras × 12 keypoints (A.1). Per-frame results are kept in memory, not stored.

**Gating.** The UKF's Mahalanobis gate is not needed here: on trial 1 it removed 0.7 % of observations
and changed no length by more than 0.5 mm, at 14 min for the run. Gross detector errors (left/right
swaps, another person) are removed by the reprojection gate and by medians; with 15 % of camera frames
given swapped left/right leg keypoints, the median lengths moved at most 3 mm, the mean lengths up to
48 mm (A.3). Where a tracking run of the trial exists, its inlier flags can still be used as an extra
filter (the scaling dialog's method), but the flow does not wait for one.

**Dimensions and keypoint offsets.** First the median distance between keypoint pairs (femur, shin,
upper arm, forearm, shoulder and hip width), which is what the scaling dialog shows today. These are
distances between keypoints, not between joints: on trial 1 the SOMA-77 femur is 396 mm and shin
398 mm against the skeleton's joint-to-joint 436/438 mm, partly because the skeleton's nominal SOMA
offsets put the ankle keypoint 10 cm from the ankle joint. Then a markerless bundle adjustment over a
subsample of frames (every 4th frame): per-frame poses, bone lengths and per-keypoint offsets in their
bones' frames, on the 2D keypoints, with a Cauchy loss and priors on the offsets from the pose model's
nominal offsets (`catalog/pose-models/soma77.marker-offsets.yaml`). The along-bone component of an
offset is only fitted where the trial bends the joint (3.1); elsewhere it keeps its prior and the
result says so. The staged medians start it, which is what made the joint fits in A.3 converge.

**Keypoint spread.** Leave-one-camera-out residuals of each keypoint, written in the body frame and
binned by the camera's azimuth around the person (8 bins), give a per-keypoint, per-bin systematic
shift and spread. On trial 2 the hip keypoint seen by one camera moves from -38 mm (lateral) when the
person faces it to +35 mm when the person faces away, and its median offset from the other cameras'
point is 24-51 mm depending on the bin (A.2). The tracker gets these as a noise model: the measurement
noise of a keypoint in a camera is the bin's spread for the current azimuth (a later step may also
subtract the bin's shift). Pose dependence (A.2: upper arm 268-296 mm across elbow angles, femur
384-402 mm across knee angles) is kept as spread in the first version; a pose-dependent offset is an
open question (7).

**Result.** A subject skeleton: the base skeleton with the fitted dimensions (the dimensions layer of
the composed skeleton) and the fitted keypoint offsets (the pose model's marker set layer), plus the
noise model, stored with what it was fitted on (proposed schema, 6). Shown: per dimension the value,
the spread over 5 s chunks, left/right difference, default and change; per keypoint the offset and
the worst view bin.

**Calibration pose.** For steps 3 and 4, a pose per frame of the trial with the calibrated skeleton:
per-frame inverse kinematics on the triangulated keypoints (the tracker's initialiser already does
triangulation and IK), smoothed. This replaces the markerless tracking run that marker calibration,
masks from pose and proposals need today. A tracking run can still be chosen instead.

### 3.3 Markers: staged fit, then a robust joint refinement

A.3 compares, on 10 s of trial 2 with frozen human dot labels (18 leg and pelvis slots, 167 tracklets,
a third held out):

| on held-out tracklets, px median | clean | 5 % swapped labels | 15 % swapped | 15 % shifted 20 px | 15 % L/R keypoints |
|---|---|---|---|---|---|
| staged, mean lengths, least squares offsets | 8.4 | 8.8 | 29.3 | 13.1 | 12.2 |
| staged, median lengths, offsets with outliers dropped | 9.0 | 9.1 | 15.9 | 13.6 | 11.3 |
| joint, least squares | 42.3 | 59.9 | 123.9 | 35.4 | 33.5 |
| joint, least squares after a residual gate | 8.3 | 9.1 | 17.3 | 14.0 | 10.8 |
| joint, Cauchy loss | **7.0** | **7.6** | **14.9** | **11.8** | **9.1** |

Largest change of a bone length against the method's own clean result: staged 0-3 mm in every
condition (dots cannot move it); joint Cauchy 2-11 mm (swapped labels pull lengths). Time: staged
0.1 s, joint 7-18 s for 300 frames of the legs; a whole body over 40 s is estimated at a few minutes,
a background job.

Conclusions for the design:

1. Placements are fitted **staged**: dimensions from the markerless step, then offsets on the
   calibration pose, each slot by itself, with outliers dropped (the existing refit already does this
   on rays). This is the default, fast enough to rerun after every decision.
2. The **joint refinement** is a separate action at the end ("Refine body and markers together"),
   always with a robust loss and starting from the staged result, gated by the staged residuals. It
   shows the change of every dimension and of every slot, and the cross-validated score before and
   after. It is accepted only if the score does not get worse; dimension changes over 1 % are listed
   for the user to accept or keep.
3. A least-squares joint fit is never offered.
4. **Swapped labels are the failure that matters:** at 15 % every method loses half its accuracy, and
   one slot moved 57 cm when most of its tracklets were mislabelled. What protects against them is the
   review (flags on decisions that disagree with the geometry, which `posetrak.markers.fit` already
   computes) and the per-slot cross-validated score, which shows a slot whose held-out error is out
   of line.

### 3.4 Learn and score data

A.4, same data, staged robust fit, scored by median reprojection error and by nearest-slot accuracy
(the slot whose predicted positions lie nearest to a tracklet, as a stand-in for proposal precision):

| split | px | slot accuracy |
|---|---|---|
| in-sample (all learn, all score) | 8.8 | 86 % |
| first half of the time learns, second scores / reverse | 10.0 / 8.6 | 95 % / 92 % |
| each tracklet cut in two, first halves learn / reverse | 9.8 / 8.6 | 88 % / 86 % |
| alternate 1 s blocks | 9.3 | 88 % |
| random half of the tracklets, 20 seeds (p10-p90) | 11.6 (9.5-13.1) | 89 % (85-92 %) |
| same, with half the data (p10-p90) | 10.2 (8.2-15.7) | 96 % (88-100 %) |

What this says:

- With a few parameters per slot fitted on thousands of sightings, learning on the scored data
  (in-sample) is only about 1 px optimistic here. The score's uncertainty from *which* tracklets are
  scored is larger: ±2 px and ±4 points of accuracy for 80-150 scored tracklets, twice that for half
  the data. A single hand-picked score range of a few seconds is therefore a noisy number, which is
  also what the user was asked to make without knowing why.
- Halves of tracklets leave both halves of the same dot in neighbouring frames: they score like
  in-sample. Random tracklet halves score neighbouring frames of other cameras of the same dot. Both
  are correlated with the learning data. Time blocks are the honest unit.

Recommendation:

- **Calibration:** all of the calibration trial is learning data for the placements in use. Its score
  is a k-fold cross-validation over time blocks (5 folds of 2 s blocks, interleaved so each fold has
  every pose part): each fold is fitted without its blocks and scored on them. Shown: median and
  p10-p90 over folds, per slot and overall. No ranges to make. With human decisions in the trial,
  each fold's fit uses only decisions outside its blocks, so independence holds by construction.
- **Tracking on a take:** the existing learn/score ranges, frozen truth and scores stay as the
  advanced tool for measuring a tracking run on footage that is not the calibration trial ("Check a
  take…"), with the independence rules as they are.

## 4. One source of truth on screen

What goes wrong today: with a tracking run chosen, the dope sheet shows the run's slot while the
camera rings show the proposal or decision ("elbow_med_L" on the lane, "unassigned" in the picture),
and tooltips from the detection window's area query leak into the dot view.

Design:

- The subject view has one **Showing** selector at the top, shared by the camera grid, the dope
  sheet, the side panel and the dot view [7]: *Calibration* (placements on the calibration pose, with
  decisions), *Proposals and decisions*, *Tracking run …*, *Truth set …*. Nothing else in the view
  chooses a source.
- A single per-tracklet view model resolves, for the chosen source, the slot, the kind of fact and
  the reason, and every view draws only from it. A view that cannot show a source says so in place
  (greyed with "not recorded by this run") instead of falling back to another.
- Every fact carries its origin as a short mark, the same in ring labels, lanes and the side panel:
  **D** detection, **P** proposal, **H** human decision, **R** tracking run, **C** calibration fit,
  **T** frozen truth. Colours follow the kind (human: solid; program: outline; run: purple), never the
  slot. Where the chosen source and the human decision differ, the lane and the ring both show a
  stripe and the side panel names both ("R: elbow_med_L · H: shoulder_L").
- Hover text is built from the same view model; tool-specific queries (the detection window's area
  query) live in their tool only.

## 5. Today's screens and commands: kept, changed, removed

| Today | In this design |
|---|---|
| Skeleton scaling dialog (from a tracking run) | Replaced by step 2. Its per-bone charts over time move into step 2's detail view; its triangulation and gate are the starting point of the library. Kept until step 2 exists |
| Tracker `scale` command (scale groups in the UKF state) | Not used by the flow (minutes per run, and it fits keypoint distances, not joints). Kept on the command line |
| Calibrate markers dialog (needs a tracking run) | Becomes step 4's first action on the calibration pose; the dialog stays for a subject without a calibration trial |
| Placements screen | Kept; opened from step 4 for detail. "Put back" renamed "Use previous" |
| Freeze range, Refit from truth, Scores windows | Out of the calibration flow (cross-validation replaces them there). Kept under "Check a take…" for scoring tracking runs |
| Learn/score ranges in the dot timeline | Same: only under "Check a take…". The calibration trial needs none |
| Dot view source selector | Replaced by the view-wide Showing selector (4) |
| "Accept all high confidence" | In step 4: "Accept all sure" acts on every sure tracklet of the trial and says how many |
| Use calibrated skeleton | Asked after step 2 and after step 4, default yes; Run tracker preselects the subject's default |
| Commands | `posetrak subject check-trial`, `subject calibrate-body`, `subject calibrate-markers`, `subject refine`, `subject calibration show/use` on the library the window uses; `markers calibrate/propose/refit/freeze/score` stay |

## 6. When it goes wrong

| Situation | What the user sees | What they can do |
|---|---|---|
| Trial lacks a part (no turn, no knee bend) | Step 1: the part in red with the measured value ("heading: 3 of 8 sectors") | Mark another trial, record again, or go on: step 2 keeps the affected offsets at their defaults and says so |
| A camera sees the person in few frames | Step 1: camera row in amber with the share | Exclude the camera for calibration (a tick box), or go on |
| A dimension is unstable | Step 2: spread over 5 s chunks above 15 mm, or left/right differing over 3 %, marked; chart opens on that bone | Accept, use the left/right mean, or type a value |
| Keypoints of one view are off (a camera's calibration) | Step 2: one camera's residual in every azimuth bin over twice the others' | Recalibrate extrinsics; the keypoint model would otherwise learn the camera's error |
| A slot seen by fewer than two cameras | Step 4: slot marked "unverified", kept at its catalog place | Add a decision in another camera, or leave it |
| A slot's held-out error out of line | Step 4: per-slot score in red, with its folds | Open its tracklets in the dot view (Showing: Calibration), look for a swapped label |
| A fit fails numerically (as calibrate's NaN costs for hand slots) | The slot or part named with the reason; the rest of the result kept | Untick the part, or decide its tracklets by hand |
| Joint refinement makes the score worse | Refinement not applied; both scores shown | Keep the staged result |

## 7. Open questions

1. **Pose-dependent keypoint offsets.** Upper-arm keypoint distance varies by 28 mm with the elbow
   angle. A fixed offset plus spread is the first version. Worth a pose-dependent offset (a few
   parameters per keypoint, keyed on the joint angle)? Recommended: measure the gain in tracking
   residuals first, after the noise model is in.
2. **Using the view bin's shift, not only its spread.** Subtracting the systematic shift corrects the
   detector, but it is learnt on one subject in one session. Recommended: spread only at first.
3. **One calibration trial for several subjects.** Recommended: allowed, each subject's steps run
   separately on the same trial.
4. **Calibration trial from an earlier session of the same person** (same marker suit). Recommended:
   dimensions and keypoint model can be reused; dot placements cannot (markers are re-attached).
5. **Should step 2 refuse a trial that fails the check?** Recommended: no, warn and fall back to
   defaults for what cannot be fitted.
6. **Objects.** A rigid object's calibration is its marker body (`marker-body calibrate`). Should
   the same window host it? Recommended: yes, later, steps 1, 3, 4 only.

## 8. Proposed schema (not part of this design's changes)

- `trials.role` (`NULL` or `calibration`).
- `subject_calibrations`: one row per calibration result: `id`, `subject_id` (`capture_subjects`),
  `trial_id`, `kind` (`body` or `markers`), `parent_id` (the body calibration a markers one builds on;
  a refinement's predecessor), `pose_detection_run_id`, `dot_detection_run_id` (markers), `skeleton_id`
  (the resulting skeleton), `placement_set_id` (markers), `method_json` (gates, loss, folds, frames
  used), `metrics_json` (per dimension value and spread; per slot fold scores), `created_at`,
  `accepted_at`.
- `subject_keypoint_models`: per body calibration and landmark: `parent_joint`, offset (3), and per
  azimuth bin (8) shift and spread. The tracker reads it through the skeleton's markers (offset) and a
  new noise table (spread).
- The subject's default skeleton per session (`placements.default_skeleton` already keeps one per
  subject) records which calibration made it.

## 9. Implementation cards

| # | Card | Content | Size | Test on a real capture |
|---|---|---|---|---|
| 1 | Calibration trial | `trials.role`, New trial role choice, `subject check-trial` and step 1 table | S | capture-025: trial 1 fails "turn" and "knee bend", trial 2 passes them |
| 2 | Body calibration library | triangulation and gate (vectorised), medians, markerless bundle adjustment with priors and Cauchy loss, keypoint spread by azimuth, `subject calibrate-body`, `subject_calibrations` and `subject_keypoint_models` | L | trial 2: lengths within 3 mm of the median method; 15 % injected L/R swaps move no length more than 3 mm; a 60 s trial in under 30 s |
| 3 | Calibration pose | per-frame IK on triangulated keypoints with the calibrated skeleton, smoothed; usable wherever a pose run is asked for (calibrate, propose, mask from pose) | M | trial 1: calibrate markers on it gives the slots of the tracking-run route within 2 cm |
| 4 | Subject calibration window, markerless | stepper, steps 1-2 and the use question; scaling dialog charts moved in | L | user test: from a new trial to a tracking run with the subject's skeleton without the scaling dialog |
| 5 | Tracker noise model | per-keypoint, per-azimuth-bin noise from `subject_keypoint_models` (C++) | M | trial 2 tracked with and without: outlier share and residuals compared |
| 6 | Markers in the window | steps 3-5: dots preset to the trial, fit on the calibration pose, unsure list with reasons, background refit, cross-validated score per slot | L | trial 2 with frozen truth A: the fold score agrees with a held-out score within its spread |
| 7 | Robust joint refinement | `subject refine`, change table, accept rules | M | A.3 reproduced through the library: Cauchy joint no worse than staged with 15 % swapped labels |
| 8 | One source of truth | Showing selector, per-tracklet view model, origin marks, hover text from the view model, leak fixed | M | every view agrees on 20 sampled tracklets for each source; a run's slot and a decision differing are shown in ring, lane and panel |
| 9 | Clean-up and guide | "Check a take…" grouping of ranges, freeze, refit and scores; renames; user guide page "Calibrating a subject" | S | guide followed by a user on a new session |

Order: 1, 2, 3, 4 give the markerless flow; 8 can go in parallel; 6, 7 the marker flow; 5 and 9 last.

## Appendix A. Experiments

Data: copies of a capture-025 session (six cameras, wand timing, SOMA-77 pose detection). Trial 1
(93.9-153.9 s): standing with arm movement. Trial 2 (252.9-305.9 s): moving with a two-handed object,
turns and knee bends, frozen human dot labels for 270-280 s. Times are single measurements on one
workstation, Python, no parallelism.

### A.1 Bone lengths: per-frame triangulation against the UKF-gated method (trial 1, 60 s)

`a_bone_lengths.py`. Medians in mm, spread p25-p75, "5 s" the range of the medians of twelve 5 s
chunks, L-R the left-right difference of the medians.

| bone | plain DLT | robust (drop worst camera) | UKF inliers + robust | 5 s chunks | L-R | default skeleton (joint to joint) |
|---|---|---|---|---|---|---|
| femur | 396.3 | 396.5 | 396.5 | 10.8 | -2.7 | 436 |
| shin | 397.1 | 398.1 | 398.1 | 19.3 | -8.3 | 438 |
| upper arm | 278.6 | 282.6 | 282.7 | 29.9 | -2.8 | 264 |
| forearm | 257.7 | 259.5 | 259.3 | 12.2 | +2.4 | 250 |
| shoulder width | 361.3 | 361.9 | 361.9 | 34.9 | | |
| hip width | 195.4 | 195.4 | 195.4 | 14.2 | | |

Time: loading 0.5 s; plain 0.46 s, robust 2.1 s, UKF-gated 2.1 s (plus the run: 14.2 min for this
60 s with the flat configuration; 11.5 min in a later run of the same trial). The UKF used 99.3 % of the
keypoint observations above threshold.

### A.2 Keypoint offsets by view direction and pose

`b_keypoint_offsets.py`. For each keypoint, frame and camera, the offset of that camera's ray from the
point triangulated by the other cameras (at least three), in a body frame (left, forward, up), binned by
the camera's azimuth around the person.

Trial 1: heading in one 45° sector for 77 % of frames; knee 167-174°; arms above 70° in 40 % of frames.
Median |offset| 22-37 mm (hips 24-25, knees 28-31, shoulders 22-23, elbow 38). Each azimuth bin is
mostly one camera, so view and camera are confounded.

Trial 2 (turns, knee 122-161°), left hip keypoint, per camera, median lateral/forward offset in mm by
the person's orientation to that camera:

| camera | facing it | side or diagonal | back to it |
|---|---|---|---|
| gopro13_04 | -38/-1 | -18/+24 (front-left), +39/-26 (back-right) | +35/-6 |
| gopro13_03 | -27/-1 | -11/+4 (front-left), +17/-10 (back-right) | +22/-3 |
| gopro13_01 | +2/-1 | +1/-21 (right) | +13/+1 |
| gopro11mini_01 | -23/+2 | -136/+53 (front-left) | |

Within one camera the keypoint moves 40-70 mm laterally between the person facing it and facing away,
so it is the detector, not the camera. Median |offset| per bin 18-51 mm.

Pose dependence (trial 2, median length in mm by joint-angle quintile): femur 402, 392, 385, 391, 384
from bent to straight knee; upper arm 275, 276, 268, 277, 296 from bent to straight elbow; forearm 246-264.

### A.3 Staged against joint fit with injected wrong detections

`c_staged_vs_joint.py`. Trial 2, 270-280 s at 30 frames/s (300 frames), legs and pelvis: 7 segments,
6 lengths, 2 hip centres, 18 dot slots; 6682 labelled sightings in 167 tracklets, 116 learn, 51 held
out. Keypoint sigma 10 px, dot sigma 3 px, Cauchy scale 1 sigma. Injected into the learning data only:
"swap" relabels whole tracklets to another slot of the same leg or the pelvis, "shift" moves whole
tracklets by 20 px, "L/R" exchanges the left and right leg keypoints in a share of camera frames.

| condition | method | femur L/R mm | shin L/R mm | slot move median/max mm | length change max mm | held-out px median/p90 | s |
|---|---|---|---|---|---|---|---|
| clean | staged mean/LSQ | 393/392 | 397/389 | | | 8.4/23.4 | 0.1 |
| clean | staged median/IRLS | 392/389 | 394/388 | | | 9.0/23.6 | 0.1 |
| clean | joint linear | 316/454 | 409/483 | | | 42.3/146.1 | 7.2 |
| clean | joint gated linear | 389/391 | 395/387 | | | 8.3/24.5 | 3.7 |
| clean | joint Cauchy | 394/389 | 386/389 | | | 7.0/25.0 | 8.3 |
| swap 5 % | staged mean/LSQ | 393/392 | 397/389 | 1.6/118 | 0.0 | 8.8/35.2 | 0.1 |
| swap 5 % | staged median/IRLS | 392/389 | 394/388 | 0.6/40 | 0.0 | 9.1/25.3 | 0.1 |
| swap 5 % | joint linear | 423/407 | 488/697 | 203/454 | 240 | 59.9/217.0 | 7.8 |
| swap 5 % | joint gated linear | 389/391 | 395/387 | 0.4/42 | 0.1 | 9.1/24.5 | 7.1 |
| swap 5 % | joint Cauchy | 394/390 | 394/389 | 3.4/38 | 10.9 | 7.6/25.6 | 10.0 |
| swap 15 % | staged mean/LSQ | 393/392 | 397/389 | 60.9/495 | 0.0 | 29.3/107.6 | 0.2 |
| swap 15 % | staged median/IRLS | 392/389 | 394/388 | 6.9/573 | 0.0 | 15.9/100.4 | 0.2 |
| swap 15 % | joint linear | 349/411 | 526/844 | 421/1009 | 1145 | 123.9/407.9 | 11.7 |
| swap 15 % | joint gated linear | 389/391 | 395/387 | 9.6/590 | 1.5 | 17.3/106.4 | 18.2 |
| swap 15 % | joint Cauchy | 394/389 | 395/389 | 7.9/572 | 11.5 | 14.9/88.6 | 14.4 |
| shift 15 % | staged mean/LSQ | 393/392 | 397/389 | 11.3/40 | 0.0 | 13.1/29.8 | 0.1 |
| shift 15 % | staged median/IRLS | 392/389 | 394/388 | 7.8/39 | 0.0 | 13.6/32.4 | 0.2 |
| shift 15 % | joint linear | 441/454 | 414/486 | 44.7/136 | 124 | 35.4/136.6 | 11.2 |
| shift 15 % | joint gated linear | 389/391 | 396/387 | 12.3/47 | 0.6 | 14.0/32.8 | 9.0 |
| shift 15 % | joint Cauchy | 393/390 | 385/388 | 9.7/50 | 3.3 | 11.8/28.3 | 13.3 |
| L/R 5 % | staged mean/LSQ | 395/392 | 394/403 | 8.8/30 | 14.6 | 9.3/29.2 | 0.1 |
| L/R 5 % | staged median/IRLS | 392/389 | 394/389 | 2.9/12 | 0.7 | 9.6/25.5 | 0.1 |
| L/R 5 % | joint linear | 401/453 | 488/518 | 134/640 | 210 | 66.7/228.2 | 11.4 |
| L/R 5 % | joint gated linear | 389/391 | 396/387 | 1.7/12 | 0.6 | 8.8/26.5 | 6.4 |
| L/R 5 % | joint Cauchy | 394/390 | 388/389 | 2.5/15 | 2.0 | 7.4/25.4 | 10.4 |
| L/R 15 % | staged mean/LSQ | 397/394 | 406/437 | 23.7/137 | 48.3 | 12.2/53.1 | 0.1 |
| L/R 15 % | staged median/IRLS | 393/389 | 394/391 | 6.7/84 | 2.4 | 11.3/54.9 | 0.1 |
| L/R 15 % | joint linear | 427/464 | 383/516 | 65.3/182 | 123 | 33.5/140.5 | 9.3 |
| L/R 15 % | joint gated linear | 389/391 | 396/388 | 4.2/60 | 2.4 | 10.8/66.3 | 7.0 |
| L/R 15 % | joint Cauchy | 394/390 | 387/390 | 8.3/82 | 1.3 | 9.1/47.4 | 10.5 |

Limits: no ground truth for lengths, so robustness is the change against each method's own clean
result plus the held-out error; the "clean" data has the detector's own errors, which is why the
linear joint fit fails without injection; the model is the prototype's (ball joints, keypoints on the
joints), not the tracker's skeleton; one 10 s stretch; the joint fit stops after 40 evaluations.

### A.4 Learn and score splits

`d_learn_score_split.py`. Same data as A.3, staged median/IRLS fit; the score is the median
reprojection error of the scored sightings and the nearest-slot accuracy over the scored tracklets
(among all 18 slots, by the median distance over the tracklet's sightings). Table in 3.4.
