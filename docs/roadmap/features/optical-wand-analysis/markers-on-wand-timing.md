# Marker and reflective dot capture on wand timing

Status: design accepted. Built: cards 1 to 6. "What fails today" describes the application before
the cards.

Coded-marker (ArUco) detection works on a wand-timed capture. Reflective dots do not: detection
refuses them, and the steps after detection (finalisation, adding dots to a person, the review
tools) refuse or ignore them too. The proposal feeds the existing dot pipeline from the
wand-timed frame source. It adds no second detector, no new table and no schema change. One
C++ change is needed for the mask gate of dot assignment.

## Requirements before the merge to main

- Reflective dot and marker capture work on wand-timed captures (this document).
- **A camera calibration made in one capture can be used in other captures.** Production use needs
  it. The cards here do not provide it, and the first recording does without it: it is one capture.

The limit on calibration reuse is in the application and in how wand calibrations are stored. A
capture refers to a calibration (`captures.extrinsic_calibration_id`), and several captures may
refer to the same one. What is missing:

- No screen or command gives an existing capture an existing calibration. The exception,
  `posetrak capture create --extrinsics ID`, links one when it creates the capture; videos then
  added with `capture add-video` get no camera mode or intrinsics, and a wand-timed marker job needs
  the mode's image size (read, not run).
- A wand result is tied to its source capture (`wand_extrinsic_candidates.capture_id`) and can be
  applied to that capture only. Its record, with fit and range, is deleted with that capture.
- The confirmation of unverified lens calibration is stored once, on the wand result, not for each
  capture that uses it.
- Exporting only a capture that uses a calibration calculated from another one is untested.

The [capture page design](../capture-page/design.md) covers this in its implementation parts 7
(calibration record with name and source, list, use and replace functions, export) and 9
(calibration panel with the question whether cameras have moved). Part 9 also needs parts 5 and 6.
A command-line form of "use", if wanted, can call the function of part 7.

## Recording and validation plan

### What the recording must contain

One recording that can be processed twice, on wand timing and on manual sync points, with the
same videos, intrinsics and extrinsics.

**One long recording: one file per camera, one capture.** It holds the wand position stops and then
all the marker takes; each take becomes a trial, a time range of that capture. Today a wand camera
calibration can be applied only to the capture it was calculated from, so takes recorded as
separate captures could not use the stops of another one (see the requirements above).

Order of the recording:

1. Start the wand (timing preset) and all cameras, in either order. Neither is stopped until the
   end.
2. Wand flat and still on the floor for at least 5 s, seen by at least three cameras.
3. 15 to 25 position stops of about 1 s, rotating the wand between them, each seen by at least
   three cameras (see the [wand capture protocol](../../../user-guide/wand-capture-protocol.md)).
4. Wand set down in its resting place for the takes, then a manual sync event.
5. The marker takes, one after another, each framed by manual sync events.
6. A last manual sync event, the wand untouched for at least 20 s, then stop.

Cameras:

- At least three cameras see the wand; six around the subject for full-body dot coverage
  (see the [marker capture protocol](../marker-based-mocap/capture-protocol.md)).
- Cameras fixed from the extrinsics take to the end of the marker takes. Intrinsics exist for each
  camera and mode.
- Same mode on all cameras, 4K at 120 fps, linear lens, stabilization, HDR and tone mapping off.
  Ring light on every camera that must see dots. Wand decoding at 60 fps is not verified.
- Fixed shutter. The wand decoder models effective exposures of 0.5 to 11.5 ms; 1/240 s is the
  tested reference. Shorter exposures help the dots but are not verified for decoding the dim
  coarse LEDs.
- **One file per camera for the whole recording**: no stop and restart, no automatic file split.
  A wand-timed marker job refuses a capture that holds two files of one camera unless the join
  between them is verified, and none has been. No camera is moved or touched between the stops and
  the last take.

Wand:

- One continuous run over the whole recording. The timing preset runs until it is stopped, and the
  decoder finds its place in the code from any stretch of the run, so the cameras need not see the
  start.
- A restart begins the code again from zero and does not continue the previous run. A button press
  stops a running wand, and the wand stops itself if it cannot keep its timing: see that it still
  blinks at the end.
- **End the recording within 69 minutes of starting the wand.** The code repeats after 131,071
  symbols of 32 ms (4,194 s), and each camera's time is found within one repetition, with nothing
  that joins cameras across the end of one. A recording that spans it is expected to fail the timing
  check between cameras (from the code, not tried).
- Before the first take, after the last, and as much of the time between as possible: standing
  still, fully visible to every camera, tags readable, for at least 20 s at a time.
- Placed away from the subject's volume: lit LEDs are small bright spots that the dot detector may
  report as candidates (expected from how it works, not tested).

Manual sync events:

- A sharp event visible in every camera (a light switching on, or a clap) near the start and near
  the end of each take, at least 60 s apart, and a third in the middle of at least one take as a
  check on both timings.

Subjects:

- A person wearing the dot set: T-pose 3 s, slow full turn 10 s, the take, T-pose 3 s.
  Photographs of the marker placement from four sides.
- A rigid prop with ArUco markers and dots that has a marker body definition, moved through the
  volume.
- Prop tag IDs differ from every wand tag ID. The wand uses `DICT_4X4_1000`, which contains the
  `DICT_4X4_50` patterns under the same IDs.
- The subject keeps moving: the dot background is built from frames of the detection range, so a
  dot that stays in one place is treated as background.
- Take length 90 to 120 s.

Before the real recording, two checks:

- A 30 to 60 s clip with the final settings: dots clear in every dot camera, wand tags and LEDs
  visible at the chosen shutter. Decoding it before the session, where possible, is the only check
  of the shutter choice.
- **One recording of the full planned length on every camera**, to see that none splits it. A short
  clip cannot show this.

The durations and the 60 s event spacing are recommendations, not measured limits.

### Length of one recording

| What is known | Source |
|---|---|
| A camera in this project split a recording after a first file of 11.37 GB | file sizes of a chapter-transition test; its camera model and mode were not checked |
| Three GoPro cameras at 4K and 120 fps wrote 59 to 74 Mbit/s | [native decode measurements](../../../architecture/native-marker-decode-performance.md) |
| At those rates 11.37 GB is about 20 to 25 minutes | calculated from the two rows above, not observed |
| The split size or duration of the other camera models | unknown |

Suggestion: plan at most 15 minutes, and rely on the full-length check rather than on these
figures. The same check shows whether batteries and temperature last.

A long recording also costs processing time. A file without a stored frame list is decoded
completely once (files side by side, so the slowest file sets the time); with one, a range is read
from the key frame before it. On wand timing, coded-marker detection today processes every frame of the file
whatever range is asked for: at about 35 ms per 4K frame, a 15 minute recording is about an hour
per camera, one camera after another. Card 1 limits detection to the trial's range.

### Processing position stops and several takes today

1. One capture with all videos; wand timing analysis over the whole capture.
2. Camera positions from the stop part only: `posetrak extrinsics wand-video` with `--from-time`
   and `--to-time`, or "Solve range" in the dialog. Apply the result to the capture. Applying is
   refused if the capture already refers to another calibration, so do not import or calculate one
   for it first.
3. One trial per take, each with its own detection runs, sequences and tracking runs. Coded-marker
   detection works today (whole file, see above); dots need the cards.

An earlier recording of this form (position stops followed by motion, one file per camera) exists.
These steps were checked in the code, not rerun on it for this document.

### Fallback

The same recording can be processed on manual sync points with today's code, so nothing recorded
is lost if the work below is not finished. The review and calibration tools take the newest sync
configuration of a capture, whichever the detection used, so make the manual configuration the
newest one of the working copy.

### Comparison between the two timings

Everything runs on a scratch copy of the session.

1. Wand analysis, then manual sync points from the start and end events. The timestamp given to
   the start event is the wand time of that frame in one reference camera, so that both timelines
   share an origin. Whether the application can create manual sync points on a capture that
   already has a wand configuration is untried.
2. Timing check: per camera, wand time minus manual time over all frames. Expected: within one
   frame period (8.3 ms), including at the middle event, which neither configuration was fitted to.
3. Detection check: **the candidates of a frame must be identical under both timings.** A
   comparison tool (card 4) runs the dot detector through both frame sources over the same
   per-camera frame range with the same settings and compares, per camera and frame time stamp in
   the file, the candidate count, positions and tracklet ids. The same frame range matters because
   the background is the median of frames sampled from it. Coded-marker corners are compared the
   same way. Any difference is a defect.
4. Tracking check: prop and person tracked under both timings with the same skeleton and tracker
   configuration. Compare root position and joint angles at equal times, and the number of used
   observations per camera.

Detection as used for the tracking check (the wand-timed command works after card 1):

```bash
posetrak -s COPY.db detect run --type dots --capture CAPTURE --sync WAND_CONFIG \
    --start T0 --end T1 --dots-camera CAM_A --dots-camera CAM_B --dot-background-mode blacklist
posetrak -s COPY.db detect run --type dots --capture CAPTURE --sync MANUAL_CONFIG \
    --start T0 --end T1 --dots-camera CAM_A --dots-camera CAM_B --dot-background-mode blacklist
```

### Regression references on existing captures

Copies only. Each is measured with the unchanged code first, then with the change.

| Reference | Check | Pass |
|---|---|---|
| Full-body marker prop capture, falls trial (14 s, 4 cameras), dot detection | candidate rows | byte-identical |
| Same trial, marker tracker following automatic proposals | precision and recall against ground truth (recorded: 92.4 / 85.6) | identical |
| Same trial, marker tracker following review decisions | same (recorded: 100.0 / 98.7) | identical, except steps affected by card 5, listed |
| Sword (coded markers and dots) of the same session | candidate rows, tracked states | identical |
| Ball capture (single dot, imported tracks) | sequence rows, tracked states | identical |

Video jobs needed: dot detection on the trial slices, one at a time, in an assigned slot. Whether
the sword and ball references have stored runs that can be repeated is unchecked.

## What fails today

"Run" means reproduced on a synthetic three-camera wand-timed session (generated videos with
coded markers, no real capture); "read" means found in the code only; "not rerun" means built and
covered by earlier work, not exercised in this audit.

### Detection

| Path | On wand timing | Basis |
|---|---|---|
| Coded markers, one file per camera; frame step | works | run |
| Coded markers, recording with several files | supported | not rerun |
| `--parallel` | accepted, but runs one camera after another | run (completes), read |
| Coded markers plus dots | **refused**: "Policy marker jobs require native full-frame ArUco detection; optional dot/mask/cache paths need qualified producer identity" | run |
| Dots only: raw, background subtraction, blacklist | **refused**, same message | run |
| Per-camera threshold, blacklist fraction, saturation | unreachable (refused above) | read |
| Frames processed | every frame of the file, not the requested time range | read |
| Detection dialog in the application | coded markers of an object; no dot options on either timing | read |
| `detect stale` / refresh | applies to mask-sourced pose runs only; a marker run is refused on either timing (run); refreshing a pose run is refused on wand timing (read) | run, read |

### Finalisation

| Path | On wand timing | Basis |
|---|---|---|
| Object sequence, coded markers | works | run |
| Object sequence from a run holding dot rows | **silently drops the dots** (reachable once detection accepts them) | run |
| Dot-only object (ball) | would be refused: needs marker ids and a producer for every camera | read |
| `--dot-mask-seg-run` | refused: "cannot reuse unqualified ordinal-only masks" | run |
| `finalise-object --object` (split a shared run) | refused ("legacy detections cannot be promoted") **after** creating the derived run; a second attempt says the object already has one, so the object stays stuck | run |
| `sequence add-dots` (dots worn on a person) | **refused**: `unverified_frame_index_space` | run |
| `detect import-2d` | refused: `unverified_frame_index_space` | run |
| Person pose sequence | supported | not rerun |

### Assignment, review and calibration tools

| Path | On wand timing | Basis |
|---|---|---|
| Proposals, review window, placement calibration and refit, tracker evaluation, marker body solve from several cameras | **refused** at the timing loader they share ("Calibration OpenCV producer requires...") | run on the loader, callers read |
| The same tools when the capture also has a newer manual configuration | **silently use the manual one**, whatever the detection run used | run on the loader |
| Review decisions to tracker rules (`--dot-edits-trial`) | no timing dependency found; untried | read |

### Tracking, review and export

| Path | On wand timing | Basis |
|---|---|---|
| Tracker reading a sequence with dot rows | accepts it. Dot assignment itself was not exercised: the synthetic skeleton has no dot markers | run |
| `track run --strict-mask` / `dot_seg_mask_enabled` | **refused** | run |
| Tracker program called directly with `--seg-run-id` | no such refusal: when one tracker step holds two frames of a camera, the dots of the second are judged with the mask of the first (choice C). Manual sync does the same | read |
| Mask terms of the windowed keypoint choice | unaffected (reads each candidate's own frame) | read |
| Several subjects together (`track run-persons`) | untried | |
| Object sequence review in the application, one file per camera | **refused** ("Object sequence view OpenCV decoder requires...") | run |
| `trial export-video` | refused | run |
| Session export, `--scope full` | carries detection runs, dot rows and tracking runs | run (export; import not rerun) |
| Session export of a capture at its default scope | carries no detection runs; use `--scope full` | run |

Person masks and person pose detection on wand timing are prerequisites of the person workflow;
both are built and were not rerun here.

## Design

### Why dots are refused: producer identity

A wand time belongs to a decoded frame of a particular file, so a stored observation must say
which numbering its frame number uses. Coded-marker jobs establish this before writing anything:

- the whole file is hashed and indexed, and compared with the frame ledger of the timing
  configuration (hash, every frame's presentation time stamp, stream, image transform, image size);
- one `detection_video_spaces` row per run and video records ledger, index space, transform,
  coordinate domain, size, decoder and producer version and index digest, while the run is still
  running and has no detections;
- finalisation copies that identity to the sequence (`sync_observation_spaces`), and the tracker
  refuses a sequence without it.

The dot path has none of this because its loop reads frames through a second decoder that numbers
them from time stamps and nominal frame rate, checks nothing against the file, and builds its
background the same way. Its finaliser, add-dots and masks assume that numbering.

A dot run becomes as traceable as a marker run when its frames come from the verified source. The
producer row is per run and video, so it already covers dot rows from the same frames. **No schema
change.** The run's `config_json` records `dot_detection` (as on the manual path) and the decoder
configuration (as marker runs on wand timing do).

Identical to the manual path: blob detector, background rule, tracklet linker, all thresholds and
per-camera overrides, blob format, writers, tables, tracker assignment. Different: where frames
come from, and where their times come from. That both sources deliver identical pixels is expected
(the same colour conversion and rotation) and is checked by the comparison, not assumed.

### Choices

**A. One detection loop.**

1. Recommended: the existing per-camera loop takes its frames (index and image) from the caller.
   The manual path passes the current reader, the wand path the verified source. Coded markers and
   dots share one pass on both.
2. Copy the dot steps into the wand-timed loop. A smaller first change, two paths to keep alike.

**B. Which frames are processed.**

1. Recommended: the frames whose wand time lies in the requested range, as person detection does;
   the background is sampled from these. Comparable with the manual path, and shorter. Changes
   coded-marker runs too, which today store rows for the whole file.
2. Keep the whole file. The background then includes the setup phase and differs from the manual
   path's.

**C. Which mask is used to judge a dot.** Dot assignment can use segmentation masks: a dot far
outside a person's mask is not given to that person. A mask belongs to one video frame.

The tracker works in steps, short equal slices of time, and handles together everything seen within
one slice. A slice usually holds one frame from each camera, but it can hold two frames of the same
camera: cameras do not take their pictures at exactly the same moments as each other or as the
slices, and with fewer steps per second than the cameras' frame rate it happens regularly. Today the
tracker loads one mask per camera per step, that of the first frame, and judges the dots of both
frames with it. The dots of the second frame are then compared with where the person was one frame
earlier, and a fast limb can fall outside. This is why the application refuses the mask gate on
wand timing.

1. Recommended: judge each dot with the mask of the frame the dot was seen in (a C++ change), and
   remove the refusal. Manual sync has the same fault, so its results change too, but only in steps
   that hold two frames of one camera. How many steps that is has not been measured.
2. Use only one frame per camera in each step and ignore the dots of the other. Loses observations.
3. Keep the refusal. The best recorded person-marker runs use the mask gate, so person results on
   wand timing would be weaker by an unmeasured amount.

**D. Timing in the tools.**

1. Recommended: the tools ask for the timing of the detection run they work on, instead of the
   capture's newest configuration. Removes the silent substitution on both timings.
2. Only add a wand branch to "newest configuration". Keeps the substitution.

**E. Adding dots to a person sequence.** The dots run's producer for each copied camera must equal
the sequence's registered one (same ledger, index space and transform); times come from the
sequence's timing. A camera the sequence has no registration for is refused by name. The existing
rules for replacing dots stay.

**F. Dot-only objects.** A run without coded markers decodes its dot cameras only, and still records
a producer for every camera of the timing configuration: the tracker and the other readers admit a
sequence only with the record of each camera. Finalisation accepts a run without marker ids when it
holds dots.

**G. Review decoding.** The review window finds a frame by its number counted from the first frame
of the file. For one file with evenly spaced time stamps this equals the verified numbering, wherever
the time stamps start. The window checks that against the frame ledger when it opens, and that every
frame has a shared time, and refuses the capture otherwise, instead of building a second decoder.

The detector's file reader differs in one case. In a file whose first frame comes one frame period
after zero (one phone model does this), a detection that starts in the middle of the file numbers its
frames one higher than their position, because it numbers by time stamp there. `compare_detection_runs
numbering` reports such files, and its row comparison matches rows by time stamp.

Out of this work: dot controls in the application (absent on both timings), and dots on recordings
with several files (tracklet ids restart per file; stays refused).

## Cards

Each at most about 300 changed lines including tests, in order. Line counts are estimates.

Needed to process the first capture:

| # | Card | Content | Lines |
|---|---|---|---|
| 1 | detection: dots on wand timing | choices A and B; refusal narrowed to recordings with several files; run settings recorded; synthetic test that both sources give identical rows | 280 |
| 2 | db: dots in wand-timed object sequences | finalisation copies dot rows with the frame clock; choice F; a run's dots are never dropped silently | 200 |
| 3 | db: add dots to a wand-timed sequence | choice E | 150 |
| 4 | tools: compare dot and marker runs | comparison of two frame sources and runs by file time stamp; before and after on the regression references; check of choice G | 180 |
| 5 | tracker: mask of each dot's own frame | choice C (C++), the Python refusal removed | 250 |
| 6 | markers: tools use the run's timing | choices D and G for proposals, review, calibration, refit and evaluation | 220 |

Cards 1 and 2 suffice for tracking a prop. Cards 3, 5 and 6 are needed for a person wearing dots
at the quality recorded on manual sync.

Can wait:

| # | Card | Content | Lines |
|---|---|---|---|
| 7 | db: split a shared run on wand timing | copy producer rows to the derived run; create nothing that cannot be finalised. Until then detect each object separately | 120 |
| 8 | ui: object sequence review, one file per camera | the loader the person view already uses | 120 |
| 9 | db: dot mask at finalisation | accept segmentations numbered by verified frames | 120 |
| 10 | detection: parallel cameras on wand timing | one process per camera | 200 |
| 11 | marker body solve on a chosen timing | with card 6's loader and the verified frames | 150 |
| 12 | `detect import-2d` and `trial export-video` | each needs its own frame-numbering design | not estimated |

C++: card 5 only. Schema: none.

Detection time on wand timing: after card 1, coded-marker detection costs about 8 minutes per
camera for a 2 minute take (35 ms per 4K frame), one camera after another until card 10, plus
decoding up to the take's position in the file. Dot-only cost on this path has not been measured.

## Open questions

| # | Question | Suggestion |
|---|---|---|
| 1 | Process only the requested time range (choice B), also for coded markers? | Yes |
| 2 | Which subject must work first, the prop or the person? | Prop: cards 1, 2, 4; then person: 3, 5, 6 |
| 3 | May the first capture be processed on manual sync while the cards are built? | Yes; it also gives the comparison baseline |
| 4 | Which existing captures are regression references? | The full-body marker prop capture and the ball capture; name others that matter |
| 5 | Pass limits for the tracking comparison | Median root position difference under 10 mm, joint angles under 2 degrees, marker precision and recall within 2 points. Proposed values with nothing measured behind them |
| 6 | Dots on recordings with several files | Keep refused until a capture needs it |
| 7 | Several coded props in one take | Detect each separately until card 7 |
| 8 | Mask gate (choice C): the fix also changes manual-sync results, in the steps that hold two frames of one camera. Acceptable? | Yes; report how many steps changed on the references |

## Follow-up design: fast dots and rolling shutter

Not part of the cards above. Nothing here is built or measured. It concerns small fast markers,
such as dots on a sword blade.

### The problem

- A camera reads its image row by row (rolling shutter), so rows are exposed at different moments.
  The wand-timed frame time is that of the centre row at the middle of its exposure. A dot higher or
  lower in the picture was seen earlier or later, by up to half the readout time.
- The tracker takes everything seen within one step and treats it as seen at the middle of the
  step. A frame can be off from that by up to half a step (4.2 ms at 120 steps per second).

The position error is speed times time error: at an assumed 10 m/s for a blade tip, 4 ms is 40 mm.
The readout time of the cameras used here has not been verified.

For vertical motion (more exactly, motion across the sensor rows; a rotated recording turns that
direction) the streak also changes length, because the dot moves while the rows are exposed one
after another: about `v * exposure / (1 - v * t_row)`, with `v` the speed across the rows in pixels
per second, positive in the readout direction, and `t_row` the time between two rows. With 8 ms
readout over 2160 rows and 5,000 px/s the change is about 2 %, small beside the time offset of the
rows. Giving each end of the streak the time of its own row accounts for it.

### What exists

| Piece | State | Basis |
|---|---|---|
| Time of an image position | `time_for_observation` exists in Python and C++. It corrects for the position only if the clock model carries a readout calibration, and no product code writes one | read |
| Readout and exposure estimate | the wand decoder fits an effective readout (within 0 to 12 ms) and exposure (0.5 to 11.5 ms) per camera and keeps them with the clock (`effective_image_response`), marked as without independent sensor calibration. They are not used as a calibration | read |
| Time used by the tracker | one per frame (`time_for_frame`); nothing that reads observations calls `time_for_observation` | read |
| Measurement model | all observations of a step are predicted from one state; an observation's own time is not used | read |
| Streak per frame | stored: centre, long and short axis, axis direction without sign, tracklet id. The ends are not stored but follow: centre plus and minus direction times half of (long minus short axis), in distorted pixels | read |
| Streak in the tracker, noise | a longer streak gets a larger position noise | read |
| Streak in the tracker, velocity | built, off by default: a second measurement, streak length divided by the exposure share of a frame period, which is estimated per camera from resolved motion. It compares with the previous step's state, so it assumes one frame of the camera per step. Its first real comparison was worse than without it (79.1 % against 80.5 % of steps tracked; 83.5 % against 84.2 % with a higher outlier threshold), cause not established ([streak velocity design](../marker-based-mocap/streak-velocity-design.md)) | read |

The state already holds velocities, and process noise grows with the length of a step.

### Three options

1. **Move the dot to the step time** before the filter sees it:
   `p + v_image * (step time - dot time)`. The image velocity comes from the neighbouring frames of
   the tracklet, or from streak length over exposure with the tracklet giving the direction.
2. **Shorter filter steps around fast motion**, so that each dot is close to its step time, with the
   streak used within the time span of its exposure.
3. **Each measurement carries its own time**, and the measurement model predicts the marker at that
   time from the state velocity. A streak is two measurements, the marker's positions at the start
   and the end of the exposure, each with the time of its own row.

| | 1. Move the dot | 2. Shorter steps | 3. Time per measurement |
|---|---|---|---|
| Row time offset | yes, with per-position times | only to the step length | yes |
| Streak gives velocity | only to move the dot | needs a new velocity measurement; the built one assumes one frame per step | yes, directly from the two ends |
| Filter change | none | variable step length; assignment, smoother and outputs per step | measurement model and assignment gate |
| Computing cost | negligible | grows with the number of steps | see below |
| Main weakness | assumes constant image velocity over the shift; neighbouring frames are used twice, so errors the filter treats as independent are linked; a wrong tracklet link shifts wrongly; no tracklet and no streak, no shift | time stays quantised; each short step sees few cameras, weakening assignment and outlier rejection; needs a rule for "fast" | largest change in the part where a second measurement per marker and camera has caused faults before |

Notes on option 3:

- Computing the skeleton pose once per distinct dot time and sigma point is too costly with a
  different time for every dot. Two evaluations per sigma point give each marker's velocity; the
  prediction is then `position + velocity * (dot time - step time)`. Offsets stay within half a step
  plus half the readout, and at an assumed 100 m/s2 over 5 ms the constant-velocity error is about
  1 mm.
- Feed a streak as its midpoint and its end-to-end vector. This carries the same information as the
  two ends, and the two have unrelated noise when both ends are equally uncertain.
- Which end came first is not visible in the blob. The predicted velocity decides; near a reversal
  it can be wrong, but the streak is then short.
- The same model serves keypoints and marker corners.

### What every option needs

- Readout time per camera and mode, verified, written into the time map as its readout calibration.
  The decoder's estimate is a candidate source of unknown accuracy.
- For any use of streak length, the exposure time: the camera setting, a calibration, the decoder's
  estimate, or the tracker's running estimate.
- The tracker reading the time of each dot's position instead of its frame's.
- These apply to wand timing. Manual sync points give no time per position.

### Suggestion

1. Measure first, on a wand-timed take with fast swings of a dotted prop, high and low in the
   picture, shutter setting noted. In a tracked run, divide the reprojection error along the motion
   by the image speed to get an apparent time error, and plot it against image row and against
   frame time minus step time. This shows whether the effect matters, and the slope over rows is an
   independent estimate of the readout time.
2. If it matters: readout calibration, then option 3 for dots. Option 1 only if a result is needed
   before the C++ work. Option 2 is not suggested.
