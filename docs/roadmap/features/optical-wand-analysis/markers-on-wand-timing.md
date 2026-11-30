# Marker and reflective dot capture on wand timing

Status: proposal for review. Nothing described under "Design" is built.

Coded-marker (ArUco) detection works on a wand-timed capture. Reflective dots do not: detection
refuses them, and the steps after detection (finalisation, adding dots to a person, the review
tools) refuse or ignore them too. The proposal feeds the existing dot pipeline from the
wand-timed frame source. It adds no second detector, no new table and no schema change. One
C++ change is needed for the mask gate of dot assignment.

## Recording and validation plan

### What the recording must contain

One recording that can be processed twice, on wand timing and on manual sync points, with the
same videos, intrinsics and extrinsics.

**One long recording: one file per camera, one capture.** It holds the wand position stops and then
all the marker takes; each take becomes a trial, a time range of that capture. A wand camera
calibration can be applied only to the capture it was calculated from, so takes recorded as
separate captures could not use the stops of another one.

Order of the recording:

1. Start all cameras, then the wand (timing preset). Neither is stopped until the end.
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

- One continuous run over the whole recording; a restart begins a new run that does not continue
  the previous one.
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

A long recording also costs processing time. A file is read, and decoded from its start up to the
last frame wanted. On wand timing, coded-marker detection today processes every frame of the file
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
| Tracker program called directly with `--seg-run-id` | no such refusal: a step holding two frames of a camera tests the second against the first one's mask. The same can happen on manual sync | read |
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

**C. Mask gate of dot assignment.**

1. Recommended: the tracker looks up the mask of each candidate's own frame (C++), and the refusal
   goes. This also corrects the manual path in steps holding two frames of a camera; results change
   only in those steps. How often that happens has not been measured.
2. Keep one frame per camera and step and drop the others. Loses observations.
3. Keep the refusal. The best recorded person-marker runs use the gate, so person results on wand
   timing would be weaker by an unmeasured amount.

**D. Timing in the tools.**

1. Recommended: the tools ask for the timing of the detection run they work on, instead of the
   capture's newest configuration. Removes the silent substitution on both timings.
2. Only add a wand branch to "newest configuration". Keeps the substitution.

**E. Adding dots to a person sequence.** The dots run's producer for each copied camera must equal
the sequence's registered one (same ledger, index space and transform); times come from the
sequence's timing. A camera the sequence has no registration for is refused by name. The existing
rules for replacing dots stay.

**F. Dot-only objects.** Finalisation requires producers for the cameras that have rows rather than
for every camera of the configuration, and accepts a run without marker ids when it holds dots.
Recordings with several files keep the current requirement.

**G. Review decoding.** The review window addresses frames as the manual path does. For one file
with evenly spaced time stamps starting at zero this equals the verified numbering. Recommended:
check that against the frame ledger when the window opens and refuse otherwise, instead of building
a second decoder. Verify on a file of each camera model.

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
| 5 | tracker: mask of each candidate's frame | choice C (C++), the Python refusal removed | 250 |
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
| 8 | Mask gate (choice C): is a result change on manual sync, in steps with two frames of a camera, acceptable? | Yes; report how many steps changed on the references |
| 9 | Should takes recorded as separate captures be able to share one wand calibration? | Not needed for the first capture. Later, one command and the matching control of the capture page, below |

### Question 9: what separate captures would need

A wand result is applied to its source capture only, and the screens and commands that link a
calibration to an existing capture link one they have just calculated or imported. The exception,
`posetrak capture create --extrinsics ID`, links an existing calibration when it creates the
capture; videos then added with `capture add-video` get no camera mode or intrinsics, and a
wand-timed marker job needs the mode's image size, so this is not a usable route (read, not run).

Suggested command, about 100 changed lines with tests:

```bash
posetrak -s SESSION.db extrinsics use --capture CAPTURE --calibration CALIBRATION
```

It refuses a calibration of another session and a capture that already refers to a different one,
asks for the same explicit confirmation as `extrinsics apply` for a provisional result, and states
that the cameras must not have moved, which nothing checks. Its tests include a session export of
only the second capture, which is untested today. The capture page design already plans "use an
existing calibration"; the command and that control should share one database function.
