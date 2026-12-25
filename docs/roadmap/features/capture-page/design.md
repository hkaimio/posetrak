# Capture page as three steps

**Status:** parts 1–7, 9 and 13 of section 8 are built; the rest is proposed.

The screens were reviewed as a browser mockup, which is not part of the repository. State
letters (A–V and Y; there is no D) and the numbers in parentheses refer to its screens and
their elements; the table of states in section 2 says what each state is.

## 1. Purpose

The capture page and the New Capture wizard that this design starts from show tool names
(sync, solutions, extrinsics) in no work order, give the camera pictures a fraction of the
height, and do not fit a 1366 × 768 screen. The work on a capture is three steps, each with a state and one next
action: **timing**, **camera positions** (use a calibration or calculate one),
**trials**.

## 2. Page layout

From top to bottom, right of the session tree:

| Item | Content | Height |
|---|---|---|
| To-do lines (2, 3, 4, 5) | one line for each thing still to do, in the order to do it: videos, timing, camera positions; the reason and the buttons beside it; "All ready" when nothing is left. "Details" opens the state, the facts and every other action of the three | one line each |
| Calibration panel (15, 16) | the session's calibrations and every way to calculate a new one; open after "Set camera positions…" or "Change…" | present or absent |
| File check line (14) | under "Details", only while video files lack a hash; a failed check is a to-do line | present or absent |
| Camera pictures (6, 7) | grid; name and frame number on each; a badge only for an exception; how much of the capture the camera recorded (18) | all remaining height |
| Floor (19) | the wand pauses that can define the floor, in place of the calibration panel | present or absent |
| Time line (8) | Play, one time slider, stretches where the wand is seen, trials, segmentations, chosen range | fixed |
| Range row (9) | "Start here" and "End here", each next to its value, which can also be typed; both stay visible when set; "New trial…", "New segmentation…", "New calibration…" | fixed |
| Divider (10) | present when the section below is open; drag to resize | fixed |
| Persons (11), objects (12), segmentations (17); Advanced (13) | closed by default, one of the two sections open at a time; "Add person…" and "Add object…" are offered while closed too | one line closed |

Below, "Timing step", "Camera positions step" and "message bar" mean the to-do line of that subject and its row under
"Details". "Details…" of the Timing step is "All timings…" there, and that of the Camera positions step is "Check…".

Rules:

- At most one primary (filled) button on the page: the next thing to do.
- The chosen range serves every use. "New trial…" needs a start and an end; it opens a
  short dialog with the name filled in, without a reason and without a timing choice, in
  which the range can also be segmented first, and then opens the new trial. "New
  segmentation…" (masks of persons and objects) and "New calibration…" (camera positions)
  start from the chosen range, or from the whole take when none is chosen.
- State is carried by words and a symbol, never by colour alone. Amber means the user may
  need to act; red only that something failed or cannot be used. Estimated timing is
  neither: every frame is timed and processed. Information such as job progress is neutral.
- A camera that has a video but no timing is a thing to do, with its reason, and the page is not "All ready". It
  blocks nothing: the capture's other cameras stay usable for trials and tracking. The same holds for missing camera
  positions. A camera of which no video will come does not count.
- A timing that is being made takes the place of the timing lines, whichever program of the computer makes it. The page
  looks once a second at two small files: the state the capture daemon keeps per capture, and what the reading of whole
  videos writes down. A program that was killed leaves its file, so a file counts only while its writer holds a lock.
  The lock of the daemon is one per session: that of the whole computer is also held by the daemon of another session.
  The page never makes the writer fail: Windows refuses to replace a file that is being read, so the writer tries
  again, and in the end writes the file in place.
- A refusal names what failed per camera and what to do. Numbers are behind "Details…".
- A method or button that cannot be used stays visible and says why.
- Without timing there is no shared time slider, so each picture keeps its own slider. With
  timing there is one slider; arrow keys still step the focused camera by one frame.
- A timing the page cannot read (the time map of a chaptered recording, or a format that
  only development builds wrote) is named in the message bar; the pictures stay, each with
  its own slider, and the Timing step offers to find the timing again.
- The page opens at the first time at which every camera has a picture, or, if there is
  none, at the first time with the most pictures.
- The open section and its height are remembered per user. It cannot be made lower than
  its boxes with their buttons; the lists scroll inside them.
- Trial page: one primary button that moves along Detect people → Confirm persons → Track →
  Export BVH.

### States

| State | What it shows | Primary action |
|---|---|---|
| A, B | New capture wizard: videos; persons and objects (built) | Next, Create capture |
| C | no timing (video files may still be being checked) | Find timing from wand |
| E | job running | none; Stop |
| F | timing in use, no calibration | Wand video (new calibration) |
| G | a calculation has finished | Use for this capture |
| H | calibration in use lacks a camera | New calibration |
| I | calculation failed for a camera | Choose range |
| J | ready | choose a range |
| K | range chosen | New trial |
| L | new trial | Detect people |
| M, N | persons, objects and segmentations open; Advanced open | unchanged |
| O | timing set manually, calibration imported | choose a range |
| P | changing the calibration in use | none; Use asks first |
| Q | naming the new trial, optionally segmenting its range first | Create trial |
| R | floor of a calibration | Save as new calibration |
| S | replacing the calibration in use | Replace |
| T | reusing another capture's calibration, no stage markers | Not moved: use it |
| U | the stage marker check finds that a camera has likely moved | New calibration from stage markers |
| V | cameras started far apart | none |
| Y | the stage marker check finds the cameras where expected | choose a range |

Picture sizes with four cameras for the whole design, measured in the browser on the
mockup, not on Qt widgets. The page this design starts from shows them about
150 × 87 px at 1366 × 768. With parts 1–6 built they measure in Qt:

| Screen | Plain | With a message bar | Section below open, with a message bar |
|---|---|---|---|
| 1366 × 768 | about 391 × 220 | about 350 × 197 | about 233 × 131 |
| 1920 × 1080 | about 668 × 376 | about 633 × 356 | about 480 × 270 |

The mockup's figures, for the whole design:

| Screen | Plain | With a message bar | Section below open | Calibration panel open | Floor open |
|---|---|---|---|---|---|
| 1366 × 768 | about 357 × 201 | 280–300 × 158–167 | 225–235 × 126–131 | about 208 × 117 | about 201 × 113 |
| 1920 × 1080 | about 635 × 357 | 570–590 × 320–331 | 500–510 × 282–287 | about 485 × 273 | about 478 × 269 |

### What each camera recorded

Cameras started one after another cover different parts of the capture. With a slider under
each picture this can be read from the slider; with one time slider each picture carries a
bar for the whole capture, filled where its camera recorded, with a mark at the shown time
(18; every timed state, and V for cameras started far apart). A picture outside its
camera's recording says when the camera starts or when it ended. The per-camera sliders are
replaced only together with the bar.

The bar sits next to the picture it describes, takes no height, adds nothing to the time
line, which already carries wand stretches, trials, segmentations and the chosen range, and
does not grow with the number of cameras. A click on it goes to that time. The span is that
of the first and last frame with a shared time (from the time map, or from the manual sync
points).

## 3. Camera calibrations

Camera positions do not belong to one capture. A calibration is handled like a trial: it
is calculated from a time range of a capture (or imported), kept in the session, and any
capture of the session can refer to it. With cameras that are left running between
captures, one calibration serves many of them.

Step 2 therefore means **use an existing calibration or make a new one**. A new
calibration is saved in the session as a calibration; using it for the capture is the one
confirmation. Whether cameras have moved since a calibration was made is not recorded, so
the panel shows which capture it was calculated from.

### Using a calibration from another capture

A capture refers to the existing calibration; no copy and no new calibration is made.

- Without saved stage markers the application cannot tell whether the cameras have moved,
  so using the calibration asks one question that names the capture it was calculated from
  and the date (T).
- With saved stage markers it does not ask. The application checks on its own. Until that
  check exists, the question is asked also where stage markers are saved.

### The stage marker check

For the selected capture, the application compares where the saved stage markers appear in
each camera with where the capture's calibration expects them, and tells the user when a
camera has likely moved (U). Without a finding, step 2 says so and nothing else happens
(Y).

- It runs when a capture is selected that has a calibration, saved stage markers in the
  calibration's world frame, and no stored result for that calibration and those markers;
  again when either changes, and on request from "Details…".
- It reads one frame per camera, at the time the page opens on, in the background; it waits
  while another video job runs. Step 2 says that it is running.
- Per camera it measures the median distance in pixels. A camera above 5 px is marked as
  likely moved: that is the limit the control points window uses for its errors, and it is
  not validated for this purpose, so the distance is always shown.
- The result is stored with the capture's use of the calibration. The capture keeps the
  calibration whatever the result.
- A new calibration from the stage markers is made only when the user asks for it.

| | The check | New calibration from stage markers |
|---|---|---|
| Camera positions | those of the capture's calibration, unchanged | calculated anew |
| Started by | the application | the user |
| Needs | in a camera, at least one saved marker in the calibration's world frame | enough saved markers in each camera to place it |
| Result | per camera, how far the markers appear from where expected | a new calibration in the session |

Limits: a camera that sees no saved marker is not checked, and "Details…" says so; a marker
that was moved looks like a moved camera, which only several cameras disagreeing about the
same marker can suggest; one frame is checked, so a camera moved later in the capture is not
noticed; markers must be in the same world frame as the calibration
(`scene_marker_bodies.source_extrinsic_calibration_id` names the one they were solved with,
and a calibration with a changed floor is another frame).

Nothing does this check today. The control points window shows the error of a loaded
calibration only against control points placed manually with world positions, not against
saved stage markers.

### Floor

The floor screens belong to the camera positions step (R): "Set floor…" in the step or in
the calibration list opens them where the calibration panel is, and a click on a wand pause
shows it on the pictures. Which pauses are offered, how they are classified, the geometry
and the figures follow [Choosing floor moments](../wand-floor-stops/design.md). On this
page, its dialog section is the floor panel, and "Store with this floor" is "Save as new
calibration": changing the floor never edits a calibration. Results stored without floor
data have to be calculated again. A calibration without a floor shows "No floor" in amber,
because the export assumes that Z is up.

### Replacing

"Use" on a capture that has a calibration asks first (S). The question names both
calibrations, the tracking runs of this capture made with the one in use (they keep it, so
old and new results are in different world frames), says that stage markers saved from it
stay in its frame, and asks again for the consent that an unverified lens calibration
needs. Every method uses the same question.

### What the data model supports today

- `extrinsic_calibrations` rows belong to the session and hold what a calibration needs to
  stand on its own: method, time, an optional name, the capture and range it was calculated
  from (the id and a copy of the label, which names the capture where it is no longer in the
  database), whether it has a floor and whether its lens calibrations are unverified.
  `extrinsic_entries` hold one position per camera and that camera's fit error. A value a
  method does not know stays empty and is shown as unknown. `posetrak/db/calibrations.py`
  writes, lists, names and applies them.
- `captures.extrinsic_calibration_id` refers to one calibration; several captures may
  refer to the same one. The panel and `posetrak extrinsics use` give any capture of the
  session any of its calibrations.
- `tracking_runs.extrinsic_calibration_id` stores the calibration each run used, and the
  viewers read that one. Replacing a capture's calibration leaves earlier runs with theirs.
- Deleting data never deletes a calibration: they are made for reuse. Deleting a capture
  writes the origin of its calibrations onto them, names them in the question and removes
  their wand solve records (`wand_extrinsic_candidates`): the floor of those results can no
  longer be chosen again, and the wand pauses, held-out checks other than the per-camera
  fit and the solve's timing and wand body are lost.
- An export of everything carries every calibration. An export of a selection carries the
  calibrations its captures and runs use, and those of its captures' wand results.
  Exporting a capture that uses a wand result of another capture also carries that other
  capture, because the solve record refers to it; a calibration of any other method travels
  without its source capture.

### What is missing

| Missing | Detail |
|---|---|
| Floor of other methods | only wand results record whether there is a floor; the others show "unknown" |
| Questions for a new capture | `capture create --extrinsics` gives a new capture a calibration without asking whether the cameras moved |
| Confirmation of unverified lens calibration | asked each time a screen or command gives a capture such a calibration; only the source capture of a wand result records the answer |
| Per-run choice | the tracker takes the capture's calibration at run time |
| Names in an imported session | importing into a session where the same calibration has another name is refused for a wand-timed transfer, as for other edited rows |

### Methods

All five are listed by name in the panel. The descriptions are what the code does today.

| Panel button | What it does | Needs | Today |
|---|---|---|---|
| Wand video | positions from the pauses of the wand in a range or the whole take; the floor from a pause with the wand lying flat; the result is stored unapplied | wand timing, a wand body definition | window; CLI `extrinsics wand-video`, `apply` |
| Box video | a box or other rigid marker body carried through the scene and set down; origin at its resting position; a result with large errors cannot be saved | timing; **today only manual timing** (below) | window; CLI `extrinsics box-video` |
| Control points and markers | one frame per camera: points placed manually, free or with global coordinates; detected ArUco markers as further points; a ChArUco board or marker rig as origin; sightings of one camera in another; optional feature matching | videos and lens calibrations; no timing | window "Calibrate…"; CLI `extrinsics anchor-rig` (rig only) |
| Stage markers | saved positions of markers fixed to the stage, loaded as anchors to place cameras that have moved | saved markers | "Load markers…" in the control points window; CLI `extrinsics reanchor` |
| Import file (TOML) | a Pose2Sim cameras file, cameras assigned manually | the file | window; CLI `extrinsics import` |

Stage markers are saved only from the control points window after a calculation there
(rig anchor and markers of known size, under a group name) or by the two commands above.
The wand and box windows save none. An indirect route exists in the code (load a wand or
box calibration in the control points window, lock the cameras, detect markers, solve,
save markers); it has not been tried.

### Why box video refuses a wand-timed capture

Synchronising with the wand and calibrating with another marker body is a valid way to
work, and nothing in the method needs manual timing. It was never connected to the other
kind of timing (`app/setup/box_video.py`):

1. It loads the capture's **first stored** timing, not the one in use, as manual sync
   points. A wand time map is refused at that load. A capture that has an older manual
   timing and a wand timing in use is calculated on the manual one, without a message (from
   the code, not tried).
2. It turns times into frames with those sync points, and reads frames numbered by
   presentation time × frame rate. On wand timing a frame is identified by its entry in
   the video's frame ledger.

What it takes, from reading the code (about 250 changed lines, one part):

- use the capture's timing in use; the wand time map offers the same two look-ups (frame at
  a time, time of a frame) as the sync points the code uses now;
- read each used frame by its exact ledger timestamp, as the wand calculation already
  does with the frames it selects after the same scan;
- give the scan range in shared time, and refuse a range or frame without a time with a
  message that names the camera;
- check the result against a real recording.

Until then a rig or box can be used on a wand-timed capture only frame by frame, in the
control points window.

### Missing capabilities, in order

1. **Box video on wand-timed captures** (part 8).
2. Saving stage markers directly from a wand or box calculation (no part yet).
3. Control points and detected markers as inputs of the wand calculation and of the box
   calculation (no part yet; not sized).

## 4. Persons, objects and segmentations

| Thing | Belongs to | Used by | In the application |
|---|---|---|---|
| Person (name, skeleton) | capture | all its trials | capture page and wizard |
| Object tracked with markers (name, marker body) | capture | all its trials | capture page and wizard; both can import the marker body it needs |
| Segmentation (masks of persons and objects) | capture (`seg_quality_runs.shot_id`; the trial it was opened from is only provenance) | any trial whose range it covers; one can serve several trials, overlapping or not | created from the trial page; listed on the capture page (open, rename, delete) and in the session tree |
| Marker detection of an object | a time range; the application offers it per trial | that trial's object data | "Run detection → Run for: object" on a trial, finalised automatically; the command line can run a range without a trial |

**A segmentation holds persons and objects.** Persons and objects of a capture share one
registry of mask labels (`capture_subjects`, kind person or object), and the segmentation
window offers every one of them as a target. Person detection from a segmentation makes
boxes for person labels only. A segmentation without a person label is refused for it, and
when the masks show none of the labelled persons the run completes without person
sequences and says that no person was found. The trial page creates a segmentation for a
capture that has persons or objects.

Consequences for the screens:

- The capture page lists segmentations beside persons and objects (built), draws their
  ranges on the time line (part 10), and starts one for the chosen range ("New
  segmentation…", part 12), whether the capture has persons, objects or both.
- The trial page offers two sources for finding people: a segmentation, preselected when
  one covers the trial (its person labels give the persons, so no confirmation step follows), or
  automatic person detection, after which persons are confirmed. A segmentation that covers
  only part of the trial is shown with the reason and not offered. Today the window offers
  it and only preselects a covering one.
- Coverage today comes from the range recorded on the segmentation, which can be smaller
  than what was painted and says nothing per camera. It has to be taken from the masks.
- Each object has its own "Detect markers…" on the trial page. Marker detection on a
  wand-timed trial has not been tried in the application, and the corner review view
  refuses wand timing.

### How marker and dot detections are stored

Marker detection is run per trial, as today.

| Detection | Stored | Source |
|---|---|---|
| Reflective dots | anonymously, one row per camera and frame with however many dots were found (`detection_keypoints`, region `dots`), by a marker run; a dots-only run needs no object. They are copied into a subject's observation sequence, and which marker each dot is gets decided during tracking | `app/pose/db_cache.py` (`DotCandidateWriter`), `posetrak/db/sequence_dots.py` |
| Coded markers | one row per camera and frame with a fixed slot for each marker id listed for the run; other tags seen in the frame are not kept | `app/pose/db_cache.py` (`MarkerKeypointWriter`) |
| What the wand timing analysis detects | with the analysis files; the session holds their manifest, not observation rows | `posetrak/db/wand_analysis.py` |

On a capture timed by a time map, dot detection needs one video file per camera
(`posetrak/detection/marker_pipeline.py`). What still does not work with dots there is
listed in [markers on wand timing](../optical-wand-analysis/markers-on-wand-timing.md).

No new storage is proposed. A change to marker or dot detection reuses this design and is
tested on real captures.

## 5. Where today's controls and information go

"Today" in these tables is the page and wizard that the design starts from. Rows marked
**Built** describe what is in place now; section 8 lists where the built parts differ.

**Kept** = same place and function. **Moved** = same function, new place. **Advanced** =
the closed Advanced section. **CLI** = command line only. **Removed** = gone, with the
reason. Windows opened from the page (wand sync, Solutions, extrinsics, manual sync,
calibration) are unchanged here; section 7 names the screens that replace them.

### 5.1 Capture page

| Today | Goes to | Where, or reason |
|---|---|---|
| "Timing config:" label and list (wand timings only) | Advanced, **Built** | "Timing shown on the pictures"; names instead of ids |
| Camera pictures in a grid; click focuses a camera | Kept, **Built** | takes all free height |
| Camera name on an empty picture | Moved, **Built** | name and frame on every picture |
| Slider under each picture | Moved / Advanced, **Built** | shown when there is no timing; with timing, replaced by the footage bar on the picture, and "One slider per camera" brings the sliders back |
| Line under each picture: camera, frame / last frame | Moved, **Built** | camera and frame on the picture; last frame in the tooltip |
| Same line: observed / predicted / unqualified | Moved, **Built** | per capture in the Timing step ("wand seen / estimated / quick / estimated, long gap"), per frame in the tooltip |
| Same line: "no frame", "loading", decode refusal, "not in the timing configuration", "no mask" | Moved, **Built** | text or badge on the picture |
| Play button, play speed line, keys Space, arrows, Shift+arrows, Home, End | Kept | time line; speed line only while playing |
| "Time:" slider and time readout | Kept | time line |
| Segmentation checkbox | Kept | time line, "Show masks"; hidden when the capture has no masks |
| "Segmentation not shown. …" line | Moved | line under the time line, only when it applies |
| "Loading timing…" and timing load refusal | Kept | picture area |
| "…made by an older version…" with "Create wand sync…" in place of the pictures | Moved, **Built** | message bar and Timing step; pictures stay, unsynchronised |
| "Cannot show this capture's timing. …" in place of the pictures | Moved, **Built** | message bar; pictures stay, unsynchronised |
| "No videos attached to this capture." | Kept | picture area |
| File check line, "Check files now", "Cancel check" | Moved, **Built** | one line under the step strip, only while files lack a hash |
| "Default tracker config:" name, "Edit…", "Change…" | Advanced, **Built** | "Default tracker settings" |
| Persons box: list, "Add…", "Rename…", "Default skeleton…", "Remove", their prompts | Moved, **Built** | persons section, "Add person…" also while closed |
| Objects box: list, "Add…" (name, marker body), "Rename…", "Remove" | Moved, **Built** | same section, "Add object…" also while closed |
| "Start: —", "End: —" | Moved | editable start and end values in the range row |
| "Mark Start", "Mark End" | Kept | "Start here (I)", "End here (O)" beside the values, always visible; also dragging on the time line |
| "Set up sync…" (manual timing) | Moved, **Built** | no timing: "Set manually…" in the Timing step; manual timing: "Edit manually…"; wand timing: Advanced, disabled with the reason |
| "Create wand sync…" | Moved, **Built** | Timing step: "Find timing from wand…" |
| "Solutions…" | Moved, **Built** | Timing step "Details…" and Advanced "Timing details…" |
| "Cameras…" (which camera recorded each video) | Advanced, **Built** | "Fix camera assignment…" |
| "Extrinsics…" button with its n/m status and tooltip | Moved, **Built** | Camera positions step: calibration name, cameras covered, fit, floor |
| Extrinsics window: "Calibrate from wand video…", "Calibrate…", "Calibrate from box video…", "Import TOML…" | Moved | calibration panel, by name: "Wand video", "Control points and markers", "Box video", "Import file (TOML)"; plus "Stage markers". **Built** |
| Extrinsics window: camera table with position and source | Kept, **Built** | behind "Details…" |
| "New trial…" and its disabled reasons | Kept | range row; the Trials step states why it is not possible |
| New trial window: name | Kept | short "New trial" dialog, filled in |
| New trial window: start, end | Moved | range row |
| New trial window: "Sync config" | Advanced | a trial uses the capture's timing in use; Advanced "Timing shown" selects another one that a trial can use |
| New trial window: "Reason" | Removed (CLI) | an optional traceability note that animation work does not need; `posetrak trial sync set --reason` still records one |
| New trial window: shared time range, per-camera support table, timeline, warnings | Moved | one neutral line at the time line; table behind "Details…" |
| New trial window: refusal text | Moved | range row; the range is limited to the capture's time span, so a range outside it cannot be entered by dragging |
| Session tree: "✓", "(no sync)", "(old timing)", grey | Moved, **Built** | "no timing", "timing cannot be read", "finding timing…", "no calibration", "positions 3/4", "✓" (timing and all positions) |
| Session tree: detection run named by detector and time | Moved, **Built** | "Detection 510.9–644.9 s", detector and time in the tooltip |
| Session tree: search, "Segmentation" folder, "Delete capture", other context menus; menus and toolbar; status bar; empty pane with "New capture…" | Kept | unchanged |

### 5.2 New Capture wizard

**Built**, all rows of this table (parts 2 and 3). One warning names every camera without a
lens calibration. The capture is written only on "Create capture"; cameras and modes made
in the camera windows stay after "Cancel". "Set manually…" is in the Timing step; calibrations are
in the panel of the Camera positions step.

The `posetrak-setup` command starts the main application and takes the same optional
session database path. The application does not ask for a session's location and notes,
does not show them when a session is opened, and has no control for choosing a registry
file. `posetrak --session NEW.db session create --location … --notes …` creates a
database with them to open in the application, `session show` prints them, and the
`POSETRAK_REGISTRY` environment variable names the registry.

| Today | Goes to | Where, or reason |
|---|---|---|
| Title, "Back", "Next", "Finish", "Cancel" | Kept | two pages; the last button reads "Create capture" |
| "Manage Cameras…" | Kept | videos page |
| Page "Shot & Videos": group title, "Label" | Kept | page "Videos", "Capture name" |
| "Add Videos…", remove button per video | Kept | |
| "Remove Shot" (never shown) | Removed | one capture per wizard run |
| Camera list per video, "[registry]" mark, "Create new camera…" | Kept | "recognised by serial number" stated when preselected |
| Mode list per video, match mark, "Create new mode…" | Kept | |
| "calib ✓ date" / "no calib" and tooltip | Kept | column "Lens calibration"; a missing one says that wand timing cannot use the camera and what to do |
| Probe line: resolution, rate, serial number, "Probing…", "Probe failed" | Kept | under the file name |
| Page errors ("Add at least one shot", database error) | Kept | worded with "capture" |
| Page "Camera Synchronisation": capture list, anchor tree, "Delete selected anchor", tree menu "Delete sync pair", reference and target lists, two scrubbers with "Go to…", "Mark sync pair at these frames", camera time bars, connection line, status line, time readout, "Export frames…", "Solve & apply sync", "LED sync…" | Removed from the wizard | the same editor opens from the capture page ("Set manually…") |
| "Add video…" on that page | Removed from the wizard | still in the editor behind "Set manually…" |
| Page "Extrinsic Calibration": "Calibrate…" | Removed from the wizard | calibration panel, "Control points and markers" |
| Same page: TOML file, "Browse TOML…", existing calibrations line, camera assignment table, "Import", status | Removed from the wizard | calibration panel, "Import file (TOML)"; existing calibrations are its list |
| Page "Persons": list and "Add…", "Rename…", "Default skeleton…", "Remove" | Moved | page "Persons and objects": name and skeleton in a row, remove button, "+ Add person" |
| (new on this page) | | objects: name and marker body in a row, "+ Add object", "Import marker body…" |
| Persons page tabs for several captures, "No capture was created yet." | Removed | one capture per wizard run |
| After "Finish": tree reload, file check starts | Kept | and the new capture's page opens |

## 6. What the screens need that the application cannot do today

| # | Need | Used by |
|---|---|---|
| 1 | **Built.** One function giving a capture's state: timing (none, unreadable, manual, wand, with support shares) and positions (no calibration, cameras covered, result waiting) | steps, message bar, tree |
| 2 | Support shares (**built**, from the stored intervals) and "wand seen" stretches without freezing the window; the time map is evaluated per frame on the UI thread and takes seconds on long captures | Timing step, time line |
| 3 | **Built.** Pictures with own sliders for a capture whose timing cannot be read | unreadable timing |
| 4 | A time line widget with a draggable range, trial and segmentation marks and wand stretches | range row |
| 5 | **Built.** Opening at the first time at which every camera has a frame | states F, J |
| 6 | Create a trial from the chosen range with only a name, for wand and manual timing, and open it | states K, Q |
| 7 | Next-step state of a trial from its detection runs, person data and tracking runs | state L |
| 8 | Jobs that belong to the application, not to a window or page, with per-camera progress, remaining time and Stop | state E (wand timing screen) |
| 9 | Using the first usable timing automatically and saying so. Today analysis never selects, and a capture without a selection shows its oldest timing, which must not be presented as in use | state F (wand timing screen) |
| 10 | A stored wand model, so that finding timing and calculating positions ask for no file | wand timing and camera positions screens |
| 11 | A name for a timing: its creation time is not stored | Advanced, Details |
| 12 | Calibration name, source capture and range, per-camera fit and floor stored with every calibration; schema change | panel, step 2 |
| 13 | Listing the session's calibrations with the cameras each covers; giving a capture an existing one; replacing with a question; export that keeps working | panel (F, P) |
| 14 | Per camera, why a calculation could not place it. The solver refuses a whole calculation with a message listing cameras, and a camera left out leaves no reason. Needs typed storage | states H, I |
| 15 | Opening the wand and box calculations, and the segmentation window, with the chosen range (today none takes a range; the segmentation window takes a trial) | range row |
| 16 | Segmentation coverage of a trial per camera, from the masks | trial page |
| 17 | **Built.** Importing a marker body from where an object is added | wizard, persons section |
| 18 | A lens calibration chosen per video; a mode has one default calibration | wizard, not proposed here |
| 19 | Box video on wand timing (section 3) | panel, state F |
| 20 | **Built.** Person detection from a segmentation leaving object labels out; a segmentation for a capture with only objects (section 4) | trial page, range row |
| 21 | **Built.** The recorded span of each camera on the shared time | pictures (V) |
| 22 | Checking the selected capture's calibration against saved stage markers in the background, storing the result with the capture's use of it, and reporting a camera that has likely moved | states U, Y |
| 23 | The tracking runs made with a calibration, named when it is replaced | state S |
| 24 | Floor data stored by every wand calculation, and a new calibration from a changed floor | state R |
| 25 | Segmenting the range of a trial being created, and returning to the trial | state Q |

## 7. Follow-on screens (placeholders)

These screens are placeholders. This design fixes their place on the page and their entry
button, not their content.

- **Wand timing screen:** finding timing inside the Timing step (E), the stored wand model,
  automatic use of the first usable timing, choosing between timings, "Details". Until
  then "Find timing from wand…" opens the Create wand sync window and "Details…" opens
  Solutions, and the user selects the timing there.
- **Camera positions screen:** parts 7, 9 and 16–18 below give the calibration list, the
  entry to every method, replacing, the check and the floor. Still to design: calculating
  inside the page, the result with "Use for this capture" (G), the checkbox for unverified
  lens calibration, and per-camera failure reasons (I). Until then each method button opens
  its current window.

## 8. Implementation

Each part is at most about 300 changed lines without tests, is done in order, and leaves
the application usable. Tests press the real controls.

| # | State | Part | Main files (`python/`) | Lines | After it |
|---|---|---|---|---|---|
| 1 | built | Persons, objects and segmentations, and Advanced, as closed sections with a divider; add buttons while closed; default tracker settings and camera assignment in Advanced; pictures take the height | `app/ui/content_panels.py` | 280 | page fits 1366 × 768; segmentations visible on the capture |
| 2 | built | Application wizard without the synchronisation and extrinsics pages; lens calibration warning; new capture opens | `app/ui/main_window.py`, `app/setup/page_shots.py` | 150 | timing and positions through the page buttons |
| 3 | built | Wizard page "Persons and objects" with rows and marker body import | `app/setup/page_persons.py` | 220 | objects added with the capture |
| 4 | built | Name and frame on the pictures, footage bar and one slider with timing, open at the first full time, pictures kept when timing cannot be read | `app/setup/multi_video_scrubber.py`, `camera_cell.py`, `policy_scrub.py` | 300 | larger, calmer pictures that show what each camera recorded |
| 5 | built | Capture state function and tree labels | new `posetrak/db/capture_status.py`, `app/ui/session_tree.py` | 200 | tree says what is missing |
| 6 | built | Step strip and message bar; they open today's windows; the toolbar buttons for timing, solutions, extrinsics and cameras go | new `app/ui/capture_steps.py`, `content_panels.py` | 300 | the three steps; range still by the mark buttons |
| 7 | built | Calibration record: new columns on `extrinsic_calibrations` (name, source capture and range, fit, floor) with migration and column documentation; every method writes them; list, use and replace functions, with the tracking runs a replacement affects; export | `posetrak/db/`, writers in `app/setup/` | 300 | calibrations carry their origin |
| 8 |  | Box video on wand-timed captures | `app/setup/box_video.py`, `box_video_dialog.py`, `posetrak/calibration/wand_extrinsics.py` | 250 | wand for timing, another marker body for calibration |
| 9 | built | Calibration panel: list, five methods by name with reasons, the question about moved cameras where no stage markers exist, the replacement question naming the runs | new `app/ui/calibration_panel.py` | 300 | one calibration serves several captures |
| 10 |  | Time line with range, trial and segmentation marks, wand stretches | new `app/ui/capture_timeline.py`, scrubbers | 300 | range by dragging or keys; the old window still creates the trial |
| 11 |  | Range row: "Start here" and "End here" with editable values; "New trial…" with the name-only dialog, opening the trial; old window removed | `content_panels.py`, `main_window.py` | 250 | two clicks and a name from range to trial |
| 12 |  | "New segmentation…" and "New calibration…" in the row, starting from the chosen range; segmenting first from the new trial dialog | segmentation panel, calibration windows, `content_panels.py` | 250 | one range for every use |
| 13 | built | Object labels left out of person detection from a segmentation; segmentation offered to captures with only objects | `posetrak/detection/box_sources.py`, `posetrak/db/manage_person.py`, `content_panels.py` | 100 | segmentations with objects are safe to use for people |
| 14 |  | Trial page: header, four-step bar, one primary button, neutral timing line; today's sections below, closed | `content_panels.py` | 280 | the first step on a trial |
| 15 |  | Trial page: source of the people with coverage; marker detection per object | `content_panels.py`, `app/pose/run_detection_dialog.py` | 280 | both routes and objects visible |
| 16 |  | Stage marker check of a capture's calibration, and its stored result (schema change, to be named with its migration) | new `posetrak/calibration/stage_check.py`, `posetrak/db/` | 220 | the check exists and keeps what it found |
| 17 |  | Floor panel in the camera positions step | new `app/ui/floor_panel.py` | 300 | floor chosen and changed on the page |
| 18 |  | The check runs by itself for the selected capture: background job, state in step 2, message and picture badge for a camera that has likely moved, details | `app/ui/capture_steps.py`, `content_panels.py` | 200 | a moved camera is reported without being asked |

Order: 6 needs 5; 9 needs 6 and 7, and offers box video on wand timing once 8 is in; 10
needs 4; 11 needs 10; 12 needs 9 and 11; 15 needs 13 and 14; 16 needs 7; 17 needs 9; 18 needs 6 and 16. Parts 1–4,
8 and 13 are independent of each other. The line counts are estimates from reading the
code.

As built, parts 1 to 3 differ from or add to their rows:

- The segmentations box lists name and range, with "Open…", "Rename…" and "Delete"; "New
  segmentation…" comes with part 12, and the names of the subjects are not listed.
- The wizard writes the capture only on "Create capture" and shows one lens warning for all
  affected cameras.
- The "Add object" window can import a marker body too.

As built, parts 4 to 6 differ from or add to their rows:

- A picture's tooltip words the support of its frame as "wand seen", "estimated" or
  "estimated, long gap". "Segmentation" keeps its label and place until part 10.
- The tree also says "no timing selected" for a wand timing that is only shown because no
  timing is selected; the Timing step then says "not selected" and offers "Details…" first.
  "finding timing…" needs jobs that belong to the application (need 8). The tooltip of a
  capture holds its whole label.
- A wand-timed capture keeps "Find again from wand…" on the strip beside "Details…", and
  every state of the Timing step has "Details…" or offers manual editing as the removed
  buttons did.
- A waiting result is reviewed and applied in Solutions ("Review result…"); the message of state G comes with that part.
- "Timing shown on the pictures" is in Advanced with the timings' ids until timings have
  names (need 11). The default tracker settings stand beside it.
- The range is still set with "Mark Start" and "Mark End"; "New trial…" below the pictures
  is the filled button once both are marked and a trial is the next thing. The Trials step
  offers only to open a trial.
- An open section takes at most a quarter of the page by default, so that the pictures
  keep their size on a low screen.
- With a font of 11 pt, long camera names, four file check lines and the section open at
  once, the page needs more than the height of a 1366 × 768 screen.

As built, parts 7 and 9 differ from or add to their rows:

- Step 2 has "Change…" ("Close" while the panel is open) and "Details…", which opens the
  calibration window with the camera positions in use. A capture without a calibration has
  the panel open and the filled button in it: "Wand video…" with wand timing, otherwise
  "Control points and markers…". "New calibration…" of the message about missing cameras
  opens the panel.
- The question about moved cameras is asked for every calibration that was not calculated
  from the capture, also where stage markers are saved, because the stage marker check
  (parts 16 and 18) does not exist. It is not asked for a calibration the user has just
  calculated or imported for the capture.
- "Box video" is offered with manual timing only, until part 8.
- A calibration that places none of the capture's cameras is listed with "Use" disabled.
- The list shows four calibrations and scrolls beyond that. With the panel open and four
  cameras the pictures measure in Qt about 220 × 124 at 1366 × 768 and 498 × 280 at
  1920 × 1080, with a message bar about 196 × 110 and 478 × 269.
- "Rename…" below the list names the selected calibration; an empty name returns to method,
  date and time.
- Every screen that gives a capture a calibration asks the same question before replacing:
  the panel, the wand, box video, control points and import windows, and Solutions. A new
  result that is not used stays in the session.

Not covered by any part: dot detection on a capture with wand timing (section 4).

Part 17 is the dialog section of the floor design, built on this page instead. It needs
that design's stored floor data, plane fit and new-candidate step first; its floor offset
form is independent, and its replacement confirmation is covered by parts 7 and 9.
## 9. Decisions

The numbers are those the questions had.

| # | Decision |
|---|---|
| 1 | Persons, objects and segmentations below the pictures, closed, the same layout on both screen sizes |
| 2 | With timing the per-camera sliders go, provided that what each camera recorded stays visible; arrow keys step one camera; Advanced brings the sliders back |
| 3 | The chosen range serves every use. "New trial…" asks the name, can segment the range first, and opens the trial; no reason, no timing choice |
| 4 | The message about a camera without position can be dismissed per capture; the step keeps the count |
| 5 | Fit error as a number, without a limit |
| 6 | "No floor" is an amber warning |
| 7 | The wizard has two pages |
| 8 | A missing lens calibration is warned about, with a pointer to "Manage cameras" |
| 9 | Detection runs made outside a trial are listed under the capture with a readable name; better still if such runs stop being made |
| 10 | `posetrak-setup` starts the main application, and its synchronisation and extrinsics pages are deleted, as a separate change |
| 11 | A calibration's default name is method, date and time; editable |
| 12 | Calibrations are listed in the calibration panel only |
| 13 | Using another capture's calibration asks whether the cameras moved, where no stage markers exist to check it |
| 14 | Calibrations covering only some cameras are offered, with the count |
| 15 | A segmentation covering part of a trial is not offered; the reason is shown, with "Extend" |
| 16 | Missing calibration capabilities in this order: box video on wand timing, stage markers from a wand or box result, control points in the wand calculation |
| 17 | Marker detection per trial |
| 19 | Each picture shows what its camera recorded with a bar |
| 20 | The capture keeps the existing calibration and the check result is stored; the application runs the check on its own for the selected capture and tells the user when a camera has likely moved |
| 21 | The check shows the distance and marks a camera above 5 px; the limit is not validated |
| 22 | With "segment first", the trial is created before the segmentation |
| 23 | No new storage for marker or dot detections; a change to their detection reuses the existing design and is tested on real captures |
| — | The floor screens are part of the camera positions step |
| — | Replacing a calibration asks for confirmation and names the affected tracking runs; commands take the confirmations as options |
| — | Deleting a capture keeps every calibration |
| — | An export keeps bringing the capture a wand result was solved from |

## 10. Open questions

None.
