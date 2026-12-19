# Subject calibration: from a new session to a tracking-ready subject

How a person (and the same way, later, an object) is calibrated once per session: body dimensions and
the pose model's keypoint offsets from a calibration trial without any markers, then, if the person
wears reflective dots, the dot placements on the same trial. One flow, one window, one source of truth
on screen. Screens: [design-mockup.html](design-mockup.html) (open in a browser; bracketed numbers
such as [2] refer to it). Experiment scripts: `python/tools/prototypes/subject_calibration/`; their
numbers are in the appendix.

## 0. In short

- A session gets a **calibration trial** per subject (or one shared by several): T-pose, a slow full
  turn, full squats, arm and elbow movement including large arm raises with the chest facing the
  cameras, 40-60 s, every camera seeing the whole body; roll-down,
  head and trunk turns and kicks are optional parts that refine the spine, neck and hip. The
  application checks the trial before anything is fitted and says what is missing.
- A subject who already has a calibrated skeleton (from this or an earlier session) can **use it
  instead of measuring**; the trial is still checked, and the markers are fitted on that skeleton.
- **Body first, markerless.** Keypoints are triangulated frame by frame (no tracking run): 60 s of six
  cameras take about 2 s instead of 11-14 min for a UKF run, and give the same bone lengths (the UKF's
  Mahalanobis gate removed 0.7 % of the observations and moved no length by more than 0.5 mm). Medians
  and a reprojection gate are what make it robust, not the filter.
- **A keypoint is an observation of a point near a joint, not the joint.** Even the SOMA-77
  joint-centre model moves 20-70 mm with the view direction (within one camera, so not a calibration
  error) and the distance between two keypoints changes 10-30 mm with the joint angle. Each keypoint
  therefore keeps the pose model's offset in its bone's frame and gets a shift and a spread by view
  direction, measured on the trial; the spread is given to the tracker as its noise.
- **Markers second, on the calibrated body.** Dot placements are fitted on a pose computed from the
  trial's triangulated keypoints with the calibrated dimensions (again no UKF run), reviewed only
  where the fit is unsure, and refitted.
- **No markerless bundle adjustment of the body.** Keypoints alone do not determine how a length is
  split between a bone and the offsets of its keypoints: on real data 5 % swapped left/right labels, or
  one camera fewer, move joint lengths by 50 mm or more, while the medians move a few mm (3.2).
- **Joint fit with markers only, with a robust loss, as a refinement after the staged fit.** Dots fix
  the segment frames, which is what makes the split determined. On real data a least-squares joint fit diverged even without injected errors (held-out error 42 px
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
                 │      ├─► 2 Body              measure, or use an existing   [3]   ◄── markerless ends here
                 │      │                       calibrated skeleton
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

**The calibration role.** A trial with the role `calibration` is more than a tag. The application:

- lists it in Subject calibration and offers "Calibrate subject…" on it in the capture page;
- keeps each step's state and result per **(trial, subject)**: a session can have several calibration
  trials, one per performer or one shared by several, and each subject's steps on a shared trial run
  and are accepted separately;
- when Run tracker is opened on another trial of the session, preselects for each subject the skeleton
  accepted from that subject's calibration trial (step 5);
- otherwise treats it as any trial: it can be tracked and scored.

A subject with more than one calibration trial in a session gets the skeleton of the last accepted
one by default; the capture page names which trial it came from.

What the user does, markerless:

1. Records the calibration trial as the capture protocol says (3.1) and makes it a trial with the
   role "calibration" (New trial… has a role choice; a trial can also be marked afterwards), for the
   subjects it shows.
2. Runs pose detection on it as on any trial (an existing pose run is reused).
3. Opens Subject calibration. Step 1 runs at once (seconds): the coverage and poses the trial
   contains, with a verdict. A failing check names what is missing ("no turn: the person faced one way
   for 77 % of the trial") and lets the user go on with a warning, since recording again is not always
   possible. Optional parts found in the trial (3.1) are listed as found, with what they add.
4. Step 2 offers two actions:
   - "Measure": about 10 s for 40 s of trial. The table lists each dimension with its value, its
     spread, the default and the change; the keypoint model is summarised (largest offsets, view
     spread). Charts per bone over time stay available (the existing skeleton scaling dialog's useful
     part). Accept saves a new subject skeleton.
     A skeleton with SOMA-77 body markers is saved with the `soma77-fingers` markers too, at the offsets
     of its hand21 markers; the tracker reads them only where a side has no hand-crop row. Using an
     earlier skeleton that lacks them saves a child of it that has them.
   - "Use <skeleton>", shown when the subject already has a calibrated skeleton, from this session or
     an earlier one (most recent first, with the session and date it was calibrated). It is taken as
     it is, including its keypoint model; the table shows its values against what this trial
     measures in a quick median pass, so a changed person or a wrong choice stands out. Steps 3-5 then
     start from that skeleton.

   For review, the result can be shown as an **overlay on the camera views**: the fitted skeleton
   projected into every camera over the trial, with the same projection overlays the viewer draws for
   a tracking run, driven by the calibration pose (3.2). A bone that is too long or short, or a
   keypoint offset in the wrong direction, shows as a skeleton that slips off the body at some
   poses. A body surface scaled from the dimensions can later replace the stick figure; no new 3D
   renderer is part of this design.
5. "Use this skeleton for <subject> in this session?" Yes by default. Run tracker then preselects it.

With markers, after step 2:

6. Step 3: Detect dots on the calibration trial (the existing Detect dots window, preset to the trial
   and subject). The mask comes from the calibration pose (3.2), not from a tracking run.
7. Step 4: "Fit markers" calibrates the placements on the calibration pose (2 s for the fit; grouping
   and assignment as today), proposes slots, refits, and lists only what is unsure, with the reason
   ("two slots fit", "one camera only", "disagrees with its neighbours"). The user decides those in the
   dot view (opened with the source "Calibration" selected), and each decision refits in the background.
   The cross-validated score is shown live. A robust joint refinement can be run at the end; it shows
   how much each dimension would change and is accepted separately. The camera overlay of step 2 also
   draws the fitted dot slots, so a slot off its dot is seen in the picture.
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
| Three slow full squats, the last one deep | 8 s | the view and pose dependence of the knee and hip keypoints; for the markers, knee and hip joint centres and the along-bone dot offsets, which cannot be separated from the bone lengths without bending. The deep squat (thighs level or lower) takes the hip and knee through their whole range | both knees below 120° in at least two bends. The depth of the deepest bend is shown, not required |
| Arm circles, elbow bends, and large arm raises: forward, then to the side, each above the head, with the chest facing at least two cameras | 10 s | shoulder and elbow centres, forearm twist; the functional shoulder centre, which is the centre of the sphere the upper arm moves on, measured in a thorax frame built from the chest and both clavicle dots, so all three must be seen at the same moments | elbow angle range over 60°, shoulder elevation range over 90°. Not tested: the raise reaching above the head, and the chest facing two cameras |
| Trunk bend and twist | 4 s | spine and pelvis keypoints | trunk flexion over 30° |
| (Hands: fists, spread fingers) | 4 s | finger lengths, when hands are tracked | hand keypoints seen by 3 cameras |

Two parts are required by the protocol and checked only in part:

- **The full squat and the large arm raises** are part of the required sequence, not optional. The
  squat's depth and the raises' height are what separate the hip, knee and shoulder joint centres from
  the bone lengths.
- **During the arm raises the chest stays facing at least two cameras**, so the chest and both clavicle
  dots are seen together while the upper arm moves. The functional shoulder centre is measured in a
  thorax frame built from three chest-area dots seen at the same moment. On a 60 s trial where the chest
  faced the cameras for only about 3 s, one side got 54 of the 60 moments it needs, no centre was
  found, and the shoulder width fell back to the body step's.

The check tests neither of these yet (the table's last column says what it does test). To test them it
would need: the lowest knee angle of the deepest bend (a threshold of about 90° or the thigh's angle from
level), the highest wrist or elbow above the shoulder during the raises, and, per camera, the share of
the arm-raise moments where the chest and both clavicle keypoints are seen by two cameras or more.

Optional parts, for a more detailed calibration. The check does not require them and never fails
for their absence; it lists those it finds ("found: roll-down, kicks"). When present, step 2's fit
and the keypoint model use their frames like any other; when absent, what they would fit keeps the
base skeleton's value and the result says so.

| Optional part | Time | Improves | Found when |
|---|---|---|---|
| Roll down and up, vertebra by vertebra | 6 s | the spine keypoints' pose dependence and the pelvis tilt range; with markers, the spine segment lengths, which a trunk bend of 30° barely fixes | trunk flexion over 70° with the knees straight |
| Head and upper-body turns, left and right | 4 s | the view and pose dependence of the head, neck and shoulder keypoints, which a turn of the whole body does not separate from the view | neck rotation over 60° and trunk-to-pelvis rotation over 30° each way |
| Kicks forward, back and to the side, each leg | 6 s | the hip keypoints' view and pose dependence in all three directions (knee bends move the femur in one plane only); with markers, the hip joint centres and the pelvis width | hip flexion over 60°, extension over 15° and abduction over 30° |

The check also counts, per camera, the share of trial frames where the whole person is detected, and
per keypoint the share of frames with three cameras or more. Thresholds are shown with the values, so
a user can judge a near miss.

It also reports, per camera, the median distance of the limb keypoints from where the triangulated
points project, and warns "check this camera's calibration" when a camera's median is more than twice
the median of the other cameras. A wrong focal length or a camera turned after the calibration shows
here (on capture-025, 88 px against 10 px). The warning fails nothing.

Evidence (A.1, A.2): trial 1 of capture-025, used as the calibration trial so far, has the person
facing one sector for 77 % of the time and the knee between 167° and 174° throughout. With it, the
view dependence of a keypoint cannot be told from a camera's own error, and a dot offset along the
thigh cannot be told from the femur length. Trial 2 of the same capture (turns, knee bends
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

**Dimensions.** The median distance between keypoint pairs (femur, shin, upper arm, forearm, shoulder
and hip width, torso, neck and head), which is what the scaling dialog shows today. These are distances
between keypoints, not between joints: on trial 1 the SOMA-77 femur is 396 mm and shin 398 mm against the
skeleton's joint-to-joint 436/438 mm, partly because the skeleton's nominal SOMA offsets put the ankle
keypoint 10 cm from the ankle joint. Each median is turned into a joint length by scaling the base
skeleton until its rest pose, with the pose model's nominal keypoint offsets
(`catalog/pose-models/soma77.marker-offsets.yaml`), has that keypoint distance; the arm, knee and ankle
keypoints are the exceptions below.

**Shoulder centre, upper arm and elbow.** The arms are the exception: the shoulder width and the offsets
of the arm (`LeftArm`) and elbow (`LeftForeArm`) keypoints along their bones come from a functional fit of the clavicle chain over the trial (`posetrak/subject/shoulder.py`), stored beside the
dimensions (`metrics_json.shoulder_fit`). The clavicle root is fixed in the thorax frame at the
`LeftShoulder` keypoint, the shoulder joint lies on a sphere about it with its direction free per frame,
the arm keypoint on the upper arm, and the elbow joint at the elbow keypoint moved back along the
forearm by a fitted offset. With the root free as well, the clavicle length runs off to unbounded values:
10-15 mm of keypoint noise hides the 2-4 cm the shoulder rises with the arm. The elbow offset is
identified by the elbow's bend (the distance from the shoulder to the elbow keypoint changes with the
bend unless the offset is right), so it is fitted when the bend spans 40 degrees and is nominal otherwise;
a trial whose upper arms do not swing 45 degrees has no fit and gets the keypoint conversion below
(`calibrate-body --shoulder-centre keypoint` asks for it).

The nominal offsets of the default skeletons put the arm keypoint 4.1 cm proximal of the shoulder joint
and the elbow keypoint 2.3 cm proximal of the elbow joint. The fit puts both distal: the arm keypoint
1.5-3 cm, the elbow keypoint 0-1.4 cm. A trial with balls on both epicondyles and both styloids checks
this: the elbow keypoint sat 1.3-2.0 cm distal of the epicondyles' midpoint, the upper arm from the
fitted shoulder centre to that midpoint was 27.9/28.7 cm and the forearm between the two midpoints
26.7/28.7 cm. The fit gave 29.3/29.0 and 27.5/27.9 cm; the nominal offsets give 26.3/26.2 and 24.5/24.2 cm,
and the fit with the nominal elbow offset 31.4/31.5 cm upper arms. On a second trial of the same person
the fit gives 30.3/31.7 and 27.4/26.2 cm; the elbow offset moves 1.5 cm between its halves there, the
upper arm 0.5 cm, and upper arm plus forearm agree with the first trial within 1.1 cm.

**Straight-elbow medians.** The upper arm and forearm are converted, with the fitted keypoint offsets,
from their medians over the frames whose keypoint elbow angle is within 20 degrees of straight
(`STRAIGHT_ELBOW_DEG`; every frame when there are fewer than 240), not taken from the fit's upper arm. The
elbow keypoint does not stay at one place on the forearm. On capture-027's calibration trial, from a
straight elbow to one bent past 90 degrees, its distance from the arm keypoint fell from 28.8/29.0 to
28.0/27.3 cm and from the wrist keypoint from 27.2/27.0 to 25.2/25.4 cm; the chain fit over bins of the
bend puts it 3 cm distal of the joint at 20-45 degrees and 1-1.5 cm proximal past 45. Two thirds of the
frames bend the elbow more than 20 degrees, so the whole-trial medians and the fit's upper arm describe a
bent arm. Converted in the straight rest pose they gave a straight arm (arm keypoint to wrist keypoint)
of 55.0/54.7 cm against 55.3/55.6 measured on straight frames. With an arm hanging straight the tracker
lowered the shoulder to reach the wrist: the shoulder ball was predicted 2.6/1.5 cm below its dots there
and 0.2/-0.3 cm with the elbow bent. The straight-elbow medians give 29.5/29.5 cm upper arms (fit
29.3/29.0) and 27.9/28.4 cm forearms (27.5/27.9), a straight arm of 55.7/55.7 cm.

The width is the fit's as well, so that the upper arm starts where the skeleton's shoulder joint is:
33.6 and 34.2 cm on the two trials (halves within 0.2 and 2.4 cm), against 35.3 and 36.6 cm between the
arm keypoints. The keypoints sit on the deltoid, lateral of the joint with the arms down, where their
distance is widest (36.4 and 37.2 cm). A fixed centre over the still-shoulder frames gives 32.4-32.9 cm,
and 25-35 cm on 15 s windows. The width from lines through straight arms (37-41 cm) is not a reference:
the elbows were bent by 9-12 degrees (median, from the balls) while held "straight".

Without the fit (the keypoint conversion), the shoulder width takes the arm keypoints as the joint
centres, without the along-bone part of their nominal offset, which points sideways in the rest pose and
would add 8 cm. The limb lengths keep the nominal offsets, read from the default skeleton, so calibrating
from an already calibrated skeleton gives the same lengths.

**Sideways offsets of the trunk, head and legs.** In the rest pose, the midline keypoints (`Hips` to `Jaw`)
lose their sideways offset and each eye and leg pair loses the mean of its two, so the pair is a mirror
image sideways (`BodyModel.centre_sideways_offsets`); the written skeleton takes the same offsets, and the
catalog's are centred the same way. Calibrated on a reference run, all of them, both legs alike, sat
1.4-3.3 cm (mean 2.7) toward the subject's right of their joints, and a skeleton posed on the keypoints
stood that far to the subject's left of the body. On capture-027 the ball pairs (sacrum, ASIS, knees,
malleoli) sat 2-4 cm to the subject's right of the posed joints, while the ankle keypoint sat within 1 cm
sideways of the malleoli's midpoint. Centred, the ankle joint of the calibration pose moved from
+3.8/+1.7 cm (subject's left of the malleoli's midpoint) to +0.7/-1.0 cm, and the forward error from the
toe-out turning that sideways offset (+1.5/-1.5 cm) to +1.2/-0.1 cm. The left-right differences, and so
the hip width, do not change; no length changes.

**Knee and ankle.** The femur and shin take the knee keypoint (`LeftShin`) and the ankle keypoint
(`LeftFoot`) as the knee and ankle joint centres: in the rest pose each keeps only the sideways part of
its nominal offset, and the keypoints on the foot and toes move with the ankle joint
(`BodyModel.place_leg_joints_at_keypoints`); the written skeleton takes the same offsets. The nominal
offsets have the knee keypoint 5.7 cm and the ankle keypoint 9-10 cm above their joints. On a trial with
balls on both malleoli and both sides of each knee, and tape measurements standing (outer ankle bone 8.5 cm,
knee joint line 52 cm above the floor):

| cm, L / R | nominal offsets | keypoints as joints | balls / tape |
|---|---|---|---|
| shin | 46.5 / 45.1 | 42.4 / 42.8 | 40.9 / 41.3 between the balls' midpoints |
| femur | 48.1 / 48.8 | 42.3 / 42.3 | |
| knee joint standing, median | 47.0 / 48.7 | 52.8 / 55.1 | 52 (joint line); balls 49.8 / 50.9 |
| ankle joint standing, median | 0.7 / 4.1 | 10.5 / 12.4 | 8.5 (outer ankle bone); balls 9.7 / 10.0 |
| knee joint in seiza, median | -1.4 / -0.3 | 4.3 / 4.0 | knee balls 3.5 / 6.0 |

The ankle keypoint sat 0.2-0.5 cm (median) along the shin from the malleoli's midpoint, and its distance
from the knee keypoint stayed at 41-43 cm over 50 degrees of ankle flexion, where a keypoint 10 cm from
the joint on the foot would change it by several centimetres. The knee keypoint sat 2 cm above the
knee balls' midpoint, which stood 1-2 cm below the taped joint line; a chain fit of hip, knee and
ankle keypoints over the knee's bend puts the knee's flexion centre 1.6-2.4 cm above the keypoint. Both
are within the 2 cm the knee keypoint's place is known to, so it is taken as the joint.

**Elbow angle from keypoints.** The SOMA-77 elbow angle (arm, elbow, wrist keypoints) reads a straight
arm as bent: where the balls give 174 degrees or more, the keypoints give a median of 172-173 (p10 166-169).
Per frame the keypoint angle scatters by +-7 degrees around the balls' (p10-p90), and it follows them with a
slope of 0.7, reading bent arms straighter. The elbow keypoint lies 1.7-2.0 cm and the wrist keypoint
2.0-2.3 cm off the joint axes. A constant correction of 3 degrees cannot select straight frames through
that scatter, so straight-arm lines cannot be corrected from the keypoints; the chain fit does not need
straight arms.

**No markerless bundle adjustment.** A fit of per-frame poses, bone lengths and per-keypoint offsets to the
2D keypoints, with a Cauchy loss and priors on the offsets, recovers a synthetic skeleton within 2.3 mm,
but not a real one. On a 53 s trial its joint lengths differ from the medians' by -14 to +57 mm, and
against its own clean result they move 58 mm with 5 % of camera frames given swapped left/right keypoints,
7-43 mm with one camera left out and up to 86 mm on 10 s of the trial (medians: 1.3 mm, 2-7 mm and 8 mm).
The keypoints move 20-70 mm with the view, so the split between a bone length and the offsets of its
keypoints follows the noise. A joint refinement is only used with markers (3.3), where dots fix the
segment frames.

**Keypoint spread.** Leave-one-camera-out residuals of each keypoint, written in the body frame and
binned by the camera's azimuth around the person (8 bins), give a per-keypoint, per-bin systematic
shift and spread. On trial 2 the hip keypoint seen by one camera moves from -38 mm (lateral) when the
person faces it to +35 mm when the person faces away, and its median offset from the other cameras'
point is 24-51 mm depending on the bin (A.2). The tracker gets these as a noise model: the measurement
noise of a keypoint in a camera is the bin's spread for the current azimuth (a later step may also
subtract the bin's shift). Pose dependence (A.2: upper arm 268-296 mm across elbow angles, femur
384-402 mm across knee angles) is kept as spread in the first version; a pose-dependent offset, and
how markers give the ground truth to learn it, is open question 1 (7).

**Result.** A subject skeleton: the base skeleton with the fitted dimensions (the dimensions layer of
the composed skeleton), its keypoint offsets unchanged except that the arm and elbow keypoints sit at the
fitted places along their bones (without a fit: the arm keypoints lose their along-bone part), plus the
noise model, stored with what it was
fitted on (proposed schema, 8). Shown: per dimension the value, the spread over 5 s chunks, the
uncertainty of the median, left/right difference, default and change; per keypoint the offset and the
worst view bin.

**Which dimensions are unstable.** The uncertainty of a dimension is the 95 % half-width of its median,
2 x 1.25 x sd / sqrt(n) over the medians of the n 5 s chunks. It is flagged above 15 mm, or when fewer
than 4 chunks (20 s) exist, or when the two sides differ by more than 3 %. Separately, a dimension is
**out of proportion** when its ratio to the default skeleton's departs more than 20 % from the median
ratio of the other dimensions: one person's functional shoulder width and torso are 14-19 % under it on
two trials (long arms, a narrow girdle against the default's 37.5 cm). The range of the chunk medians
is not used: it is the extreme of a dozen values of ordinary pose and view noise, 10-51 mm on two 53-60 s
trials where the half-width is 2-10 mm. Neither sees an error that is constant over a trial; two trials of
one person differ by up to 23 mm in a keypoint distance.

**Finger segments.** Where the sequence has hand-crop keypoints, each digit's three segments are scaled
too (`posetrak/subject/hands.py`): the distance between neighbouring hand21 keypoints, the median over the
frames in which the digit is nearly straight (its ends at least 0.9 of the sum of its segments apart), as
joint distances, with the digit's markers at the joint centres. A bent or hidden digit is where the
keypoint model places joints badly; on a 60 s trial 900-1200 of 1800 frames qualified per digit, the two
hands agreed within 2 mm and the qualifying threshold changed a median by at most 2 mm. A digit with under
100 such frames keeps the skeleton's lengths. The palm (wrist to the digit's base) is not scaled. The
template thumb is the part that needs it: its CMC to MCP bone is 5.8 cm against 4.0 cm measured.

**Calibration pose.** For steps 3 and 4, a pose per frame of the trial with the calibrated skeleton:
per-frame inverse kinematics on the triangulated keypoints (the tracker's initialiser already does
triangulation and IK), smoothed. This replaces the markerless tracking run that marker calibration,
masks from pose and proposals need today. A tracking run can still be chosen instead.

It is made by `posetrak subject calibration-pose` and stored as a `tracking_runs` row (`posetrak_version`
'calibration pose', no tracker configuration), so those readers need no second path. Each frame is fitted
starting from the one before and held near it: fitted on their own, frames flip a twist that the keypoints
fix through a few centimetres only (hand, straight leg, foot) by up to 180 degrees. Frames without all
limb keypoints are `tracking_lost`. The reprojection gate matters: on one trial a camera about 100 px off
moved an ungated triangulation by 38 mm, and a tracking run, whose outlier gate accepted that camera,
by about 50 mm.

### 3.3 Markers: staged fit, then a robust joint refinement

The joint refinement exists for markers only: dots fix the segment frames, so lengths and offsets are
determined, which keypoints alone do not do (3.2).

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
  is a k-fold cross-validation over time blocks (5 folds, each one contiguous fifth of the trial):
  each fold is fitted without its block and scored on it. Shown: median and p10-p90 over folds, per
  slot and overall. No ranges to make. With human decisions in the trial, each fold's fit uses only
  decisions outside its block, so independence holds by construction.
- Short interleaved blocks are optimistic, because the poses just before and after a block are learnt.
  On a 53 s trial with frozen truth over 10 s of it, 5 folds of 1, 2, 5 and 10 s blocks scored 12.4,
  12.7, 13.6 and 14.7 px (p10-p90 of the 10 s folds 11.7-16.6 px), and the frozen truth held out whole
  scored 16.2 px. Only the contiguous folds agree with the held-out score within their spread; they
  are also what a take the calibration has not seen looks like. A fold may then miss a pose part
  entirely: a slot seen only there is scored from a fit without it, which is the honest answer.
- **Tracking on a take:** the existing learn/score ranges, frozen truth and scores stay as the
  advanced tool for measuring a tracking run on footage that is not the calibration trial ("Check a
  take…"), with the independence rules as they are.

An accepted body result can be written to a file for character tools
([dimensions-file.md](dimensions-file.md)).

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
| Placements screen | Kept; opened from step 4 for detail. Done: "Put back" is "Use previous set" |
| Freeze range, Refit from truth, Scores windows | Out of the calibration flow (cross-validation replaces them there). Not done: they stay in the dot view's "Placements ▾" menu with the Placements screen; a "Check a take…" menu is not made, because the Placements screen does not belong in it and the menu would only rename one button |
| Learn/score ranges in the dot timeline | Not done: they stay in the dot timeline, where the user's decisions on a take are scored; the calibration window uses none of them |
| Dot view source selector | Done: replaced by the view-wide Showing selector (4) |
| "Accept all high confidence" | Not done: the dot view's button is "Accept all high confidence" and acts on the selected camera only, as today. A trial-wide "Accept all sure" in step 4 needs a new action over all cameras; the fit already counts sure proposals as labels ("Learnt from … sure proposals"), so accepting them is not needed to fit |
| Use calibrated skeleton | Done: asked after step 2 and after step 4 (and by "Use it" in step 5), default yes; Run tracker preselects the subject's default. A skeleton calibrated earlier is offered in step 2 as "Use <skeleton>" |
| Commands | `posetrak subject check-trial`, `subject calibrate-body`, `subject calibrate-markers`, `subject refine`, `subject calibration show/use` on the library the window uses (the window and the library are done); `markers calibrate/propose/refit/freeze/score` stay |

## 6. When it goes wrong

| Situation | What the user sees | What they can do |
|---|---|---|
| Trial lacks a part (no turn, no knee bend) | Step 1: the part in red with the measured value ("heading: 3 of 8 sectors") | Mark another trial, record again, or go on: step 2 keeps the affected offsets at their defaults and says so |
| A camera sees the person in few frames | Step 1: camera row in amber with the share | Exclude the camera for calibration (a tick box), or go on |
| A dimension is unstable | Step 2: median uncertain by more than 15 mm (3.2), or left/right differing over 3 %, marked; chart opens on that bone | Accept, use the left/right mean, or type a value |
| Keypoints of one view are off (a camera's calibration) | Step 2: one camera's residual in every azimuth bin over twice the others' | Recalibrate extrinsics; the keypoint model would otherwise learn the camera's error |
| A slot seen by fewer than two cameras | Step 4: slot marked "unverified", kept at its catalog place | Add a decision in another camera, or leave it |
| A fitted slot lies past an end of its bone, far from its mirror slot, or within 4 cm of another slot (two slots on one marker: a ball at the elbow filling the upper-arm slot too) | Step 4: the slot with the reason ("on another slot's marker: its own was not found"), kept at its catalog place and left out of the skeleton (`calibrate.check_placements`, after the window fit and after the refit); a catalog slot never found is written there too. A pair far from mirror images whose two sides are both well seen (1000 samples in 3 windows or cameras) keeps its fitted places and is only listed ("check it"): a skeleton beside the dots by a few cm doubles into the mirror gap. A slot a human decision names keeps its fitted place whatever the reason | Accept or place it by hand in the Placements screen, decide one of its tracklets in the dot view, or leave it |
| A slot's held-out error out of line | Step 4: per-slot score in red, with its folds | Open its tracklets in the dot view (Showing: Calibration), look for a swapped label |
| A fit fails numerically (as calibrate's NaN costs for hand slots) | The slot or part named with the reason; the rest of the result kept | Untick the part, or decide its tracklets by hand |
| Joint refinement makes the score worse | Refinement not applied; both scores shown | Keep the staged result |

## 7. Open questions and decisions

Open:

1. **Pose-dependent keypoint offsets.** Upper-arm keypoint distance varies by 28 mm with the elbow
   angle. A fixed offset plus spread is the first version; a pose-dependent offset (a few parameters
   per keypoint, keyed on the joint angle) comes after the noise model, once its gain in tracking
   residuals is measured. Learning it needs joint centres that do not come from the pose detector,
   and markers give them: in a marker session the fitted dot placements fix each bone's frame per
   frame, so the joint centres follow from the dots alone, and the keypoint's offset from its joint
   centre can be collected against the joint angle over the whole session, not only the calibration
   trial. One subject in one session gives that subject's curve; learnt over several marker sessions
   and subjects it becomes a property of the detector, stored with the pose model (beside its
   nominal offsets) and used in markerless sessions too, with the per-subject fit adjusting only its
   constant part. The same data measures the view-bin shift of question 3.
2. **Shoulder width and upper arm from keypoints.** The median is turned into a joint length in the base
   skeleton's rest pose (arms out), where the nominal arm keypoint (`LeftArm` on `upper_arm.L`, 41 mm
   along the upper arm from the shoulder joint) shortens the keypoint shoulder width by 82 mm; with the
   arms down by about 50 mm. A trial spent mostly with the arms down therefore gives a shoulder joint
   width some 3 cm too wide (446 mm against about 414) and an upper arm about 2 cm off. Converting in the
   trial's own poses was tried and moved two trials of one person up to 46 mm apart, so the rest pose is
   kept. The shoulder joint centre comes from a functional fit (arm circles, dots) in card 6; a tape
   measure of biacromial width would check it.
3. **Using the view bin's shift, not only its spread.** Subtracting the systematic shift corrects the
   detector, but it is learnt on one subject in one session. Recommended: spread only at first; the
   shift, like the pose-dependent offset, once it is learnt over several marker sessions.

Decided:

4. **One calibration trial for several subjects** is allowed; each subject's steps run separately on
   the same trial (2, the calibration role).
5. **A calibrated skeleton from an earlier session of the same person** can be used in step 2
   instead of measuring (2): dimensions and keypoint model are reused; dot placements are not
   (markers are re-attached), so steps 3-4 run on the trial.
6. **Step 2 does not refuse a trial that fails the check:** it warns and falls back to defaults for
   what cannot be fitted.
7. **Objects:** the same window hosts a rigid object's calibration (its marker body, `marker-body
   calibrate`) later, with steps 1, 3 and 4 only.

## 8. Proposed schema (not part of this design's changes)

- `trials.role` (`NULL` or `calibration`).
- `subject_calibrations`: one row per step result of one subject on one calibration trial, so every
  result belongs to a (trial, subject) pair and a shared trial holds separate rows per subject: `id`,
  `subject_id` (`capture_subjects`), `trial_id`, `kind` (`check`, `body` or `markers`), `parent_id`
  (the body result a markers one builds on; a refinement's predecessor), `source_calibration_id` (for
  a body result that uses an existing skeleton instead of measuring: the calibration it was taken
  from, possibly of another session; `NULL` when measured), `pose_detection_run_id`,
  `dot_detection_run_id` (markers), `skeleton_id` (the resulting skeleton), `placement_set_id`
  (markers), `method_json` (gates, loss, folds, frames used, optional parts found), `metrics_json`
  (check: per part measured value and verdict; body: per dimension value and spread; markers: per
  slot fold scores), `created_at`, `accepted_at`. The window's step state for a (trial, subject) is
  read from these rows: the newest row of each kind, out of date when an earlier kind has a newer
  accepted row.
- `subject_keypoint_models`: per body calibration and landmark: `parent_joint`, offset (3), and per
  azimuth bin (8) shift and spread. The tracker reads it through the skeleton's markers (offset) and a
  new noise table (spread).
- The subject's default skeleton (`capture_persons.default_skeleton_id`, already one per person)
  records which calibration made it; Run tracker reads it to preselect the skeleton.
- Calibrated skeletons are registry `skeletons` rows with `person_label` set to the person's name,
  so a skeleton of an earlier session is found by that label (the user can also pick any registry
  skeleton). The keypoint model travels with it: `subject_keypoint_models` rows are copied to the
  new body result, so a session stays readable on its own.

## 9. Implementation cards

| # | Card | Content | Size | Test on a real capture |
|---|---|---|---|---|
| 1 | Calibration trial | `trials.role` and what it drives (listing in Subject calibration, per (trial, subject) state, Run tracker preselection), New trial role choice, `subject check-trial` and step 1 table with the optional parts listed as found, check results stored per (trial, subject) | S | capture-025: trial 1 fails "turn" and "knee bend", trial 2 passes them; two subjects on one trial keep separate check results |
| 2 | Body calibration library | triangulation and gate (vectorised), medians, keypoint spread by azimuth, `subject calibrate-body` (measure, or `--use <skeleton>` with the quick comparison), `subject_calibrations` and `subject_keypoint_models` | L | 15 % injected L/R swaps move no length more than 3 mm; a 60 s trial in under 30 s; a skeleton used from another session reproduces its keypoint model |
| 3 | Calibration pose | per-frame IK on triangulated keypoints with the calibrated skeleton, smoothed; usable wherever a pose run is asked for (calibrate, propose, mask from pose) | M | trial 1: calibrate markers on it gives the slots of the tracking-run route within 2 cm |
| 4 | Subject calibration window, markerless | stepper per (trial, subject), steps 1-2 with "Measure" and "Use <skeleton>", the use question; scaling dialog charts moved in; skeleton overlay on the camera views from the calibration pose, with the viewer's existing projection overlays | L | user test: from a new trial to a tracking run with the subject's skeleton without the scaling dialog; a second session uses the first session's skeleton in one click |
| 5 | Tracker noise model | per-keypoint, per-azimuth-bin noise from `subject_keypoint_models` (C++) | M | trial 2 tracked with and without: outlier share and residuals compared |
| 6 | Markers in the window | steps 3-5 on the skeleton from step 2 (measured or used): dots preset to the trial, fit on the calibration pose, unsure list with reasons, background refit, cross-validated score per slot, dot slots in the camera overlay | L | trial 2 with frozen truth A: the fold score agrees with a held-out score within its spread |
| 7 | Robust joint refinement (markers only; the markerless body has none, 3.2) | `subject refine`, change table, accept rules | M | A.3 reproduced through the library: Cauchy joint no worse than staged with 15 % swapped labels |
| 8 | One source of truth | Showing selector, per-tracklet view model, origin marks, hover text from the view model, leak fixed | M | every view agrees on 20 sampled tracklets for each source; a run's slot and a decision differing are shown in ring, lane and panel |
| 9 | Clean-up and guide | Done: the renames that applied, user guide page "Calibrating a subject" with the protocol's required and optional parts, the protocol's full squat and arm raises. Left (section 5): the "Check a take…" grouping and a trial-wide "Accept all sure" | S | guide followed by a user on a new session |

Order: 1, 2, 3, 4 give the markerless flow; 8 can go in parallel; 6, 7 the marker flow; 5 and 9 last.
Learning pose-dependent offsets from marker sessions (open question 1) follows card 5 and is not
carded yet.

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
