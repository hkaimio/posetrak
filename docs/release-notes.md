# Release notes

What behaves differently after this update, for someone who used the previous version. Read
[Before you start](#before-you-start) first.

## Before you start

**Run `uv sync`** (or reinstall the package). The `posetrak-setup` command points at a new
entry point; an environment that is not updated fails to start it.

**Rebuild the tracker.** Use a `posetrak-tracker` built from the same version as the Python
applications. The command line, the application and the MCP server take the first of: the binary
you name (`--binary`, the "Tracker binary" field), `$POSETRAK_TRACKER` (set it before starting
the application), `optbuild/` in the repository, `~/.posetrak/posetrak-tracker`. Before, the copy
in `~/.posetrak/` came first. Without a build in `optbuild/`, an older installed copy is still
used. An old binary rejects a run whose timing configuration differs from the one its person or
object data was built on, and a binary too old to read reflective dots or keypoint candidates is
refused before it starts on data that has them. It also lacks the changes under
[Tracking](#tracking), and counts [camera numbers](#cameras) in tracker settings differently from
the applications. `posetrak-tracker --version` prints its commit and build time, and each
tracking run records which binary made it.

**Databases are upgraded when first opened, one way.** Older versions refuse an upgraded session
or registry.

- Before the upgrade, a copy of the file is saved beside it:
  `<name>.v<old version>-backup.db`, with a number added if that name is taken. An existing file
  is never overwritten.
- The command line prints where the copy is; the applications show it in a message.
- If the copy cannot be made, nothing is upgraded. The folder must be writable and have free
  space of about the size of the database. Copying a 620 MB session took under a second on a
  local disk; a slow or network disk takes longer.
- To go back, use the copy with the older version. Work done after the upgrade is not in it.
  Delete the copy when you no longer need it.
- `posetrak import` upgrades an older destination session (and registry, with
  `--sync-registry`) in the same way. A dry run upgrades nothing, and does not compare the
  rows against an older destination.

**A session directory can be moved or copied as a whole.** Opening the session finds the videos in its new
place; see [Copying a session](user-guide/copying-a-session.md). `video relocate` is needed only for videos outside
the directory, and `video relocate --by-hash` for those that opening could not confirm.

## Importing a session

- **The videos can be copied into the session's directory** when a capture folder is opened:
  `posetrak capture import FOLDER --copy`, or the check box in the **Open capture folder** window; off by
  default. See [Copying a session](user-guide/copying-a-session.md).
- **Open capture folder** waits for its **Open** button before it imports.
- `posetrak capture import` takes several folders, and a folder of capture folders.
- **`posetrak import` adds only what is new.** An item that is in the session already no longer stops
  the import, also for captures timed by a wand or a beacon. New trials, persons, runs and timings
  under it are added, and importing the same file twice adds nothing.
- **An item that differs is listed by name** and stays as it is in your session. `--use-source ID`
  takes the version of the source, `--use-source all` every one.
- A detection run, tracking run or timing that differs is never replaced or mixed. It is left out and
  named, with what depends on it, and the rest is imported. So is a new person whose mask number
  another person of the session has, and the segmentations that show that person.
- An item that you deleted comes back if the source has it.
- A dry run now does the import and undoes it, so it needs write access to the session.
- `posetrak capture import` takes a capture folder with a video that its `capture.json` does not list.

## Tracking

### Marked props

- **A skeleton generated from a marker body gives a reflective dot a facing direction only
  when the dot is on a marker's card** (within 10 mm of the marker's plane and 1.25 marker
  sides of its centre) or the body declares one (`same_face_as`, `normal`). Before, every dot
  took the nearest marker plane's, which hid dots on a blade or a shaft from most of the
  cameras that saw them. Generate the skeleton again to get the change.
- **A new tracker configuration, "(factory defaults, rigid objects with dots)"**:
  measurement noise 5 px, dot assignment gate 1, outlier threshold 20, everything else as the
  factory default. Choose it for a run that tracks only marked props. It is never preselected
  and the command line does not use it without `--config`.
- A tracker configuration can set, separately from the general values, the measurement noise,
  assignment gate and outlier limit of reflective dots for persons and for objects
  (`person_dot_*`, `object_dot_*`) and the measurement noise and outlier limit of an object's
  marker corners (`object_corner_*`), all in `posetrak config edit`. Unset ones take the
  general value, so existing configurations behave as before.

### Default settings

`posetrak track run` without `--config` now uses the trial's default configuration, else the
capture's, else the factory default, as the application does. Before, it used fixed values of
its own, so **the same command gives different results**:

| Setting | Before | Factory default now |
|---|---|---|
| Process noise | 0.1 | 0.3 |
| Velocity process noise | 0.5 | 1.0 |
| Measurement noise | 60 px | 25 px |
| Pose estimation noise | 0 px | 13 px |
| Outlier threshold | 4 | 6 |
| Relative observations | off | on |

The factory default also turns on spine pose regularisation, soft upper arm limits, noise
adaptation, a separate noise for edited keypoints and, in multi-person runs, cross-person
anchoring. For a skeleton with hand groups, it tracks the hands in separate stages
(hierarchical). `--use-relative-obs` can switch relative observations on, but not off.

**A person's reflective dots now have a measurement noise of 7 px in the factory defaults**
(`person_dot_noise_std`), where they took the general 25 px before. Keypoints and objects keep
25 px. In runs with both dots and keypoints the body now follows the dots more closely: on a
test capture the joints moved about 0.5 cm (median) towards a dots-only run, with slightly less
jitter. Databases made before this update keep their stored factory defaults; to use the new
value there, derive a configuration with `posetrak config edit --id <config>
--person-dot-noise-std 7`.

With `--config`, settings the stored configuration leaves empty are no longer filled with the
old command line values; the tracker's own fallbacks apply.

The Run Tracker window also chooses the hierarchical default for a skeleton with hand groups
when neither the trial nor the capture has a default of its own.

### Cameras

- A run loads only the cameras that have observations in it. A camera of the capture without a
  calibration or position no longer stops a run it does not take part in.
- All persons and objects of one run number the cameras alike.
- **Camera numbers in stored tracker settings** (velocity-mode cameras, cameras left out of the
  keypoint choice, per-camera dot noise) count the cameras that have observations in the run, in
  label order. Before, they counted all cameras of the capture. If a camera that sorts before a
  selected one has no observations, a stored number now means another camera: check these
  settings in older configurations. The same configuration can name different cameras in runs
  with different persons. `--velocity-cameras` and `--kp-skip-camera` take labels and are not
  affected.

### Results and limits

- When dots are limited to segmentation masks, each dot is now judged with the mask of the video
  frame it was seen in. Before, a step holding two frames of one camera judged both with the mask
  of the first, so results can differ in such steps.
- A tracker configuration, or another record named by id on the command line, is found by exact
  id, else exact name, else a unique id prefix. A name that is also the start of another name no
  longer fails as ambiguous.
- A hand stage that never tracks is no longer stored as complete. The run still finishes; the
  run panel says "Not tracked: …". The tracker log also reports a body that never tracked.
- Hands of SOMA-77 pose data can be tracked when the skeleton's wrist reference marker belongs
  to another pose model: a nearby observed marker on the same joint is used.
- The bundled default skeletons allow more spine flexion (45° per joint) and more upper arm
  twist (±90°) and movement across the body (45°). **Only newly created sessions and registries
  get them.** To add them to an existing one, run `posetrak --session X.db skeleton
  add-defaults` and choose the new "Default male" or "Default female" (the older one keeps the
  same name; the date tells them apart). Skeletons you scaled or edited keep their limits.
- When detection finds two boxes of one person in a frame, finalisation keeps the one that
  continues the neighbouring frames, else the more confident one. Before, the later one won, so
  finalised keypoints differ. The choice can still be wrong.
- BVH, glTF and USD exports take the frame rate from the tracked step times (for example 120
  steps per second on 119.88 fps video), not from the video. `--fps` still overrides it.

### Camera calibrations

- `posetrak registry export` and `registry import` carry cameras, modes and lens calibrations to
  another computer with their ids, and `registry merge` brings cameras that were registered on two
  computers to one id. Registering a camera that is probably in the registry already now warns. See
  [Moving cameras between computers](user-guide/moving-cameras.md).
- **One calibration serves several captures.** The capture page lists the session's calibrations
  with the capture each was calculated from, the cameras it places, the fit error and the floor.
  **Use** gives the capture one without copying it. It asks whether the cameras have moved (the
  application cannot check that) when the calibration was not calculated from the capture.
  **Rename…** names a calibration. See
  [Using one calibration for several captures](user-guide/extrinsics-calibration.md#using-one-calibration-for-several-captures).
- The ways to make a calibration are listed beside that list ("Set camera positions…" on the
  capture page opens both, or "Change…" under "Details"). "Check…" there shows the camera positions in use.
- **Replacing a capture's calibration asks first** and names the tracking runs made with the one
  in use; they keep it. Before, the control points, box video and import windows replaced it
  without asking, and a wand result could not replace another calibration.
- The command `posetrak extrinsics use` does the same, with `--cameras-not-moved`, `--replace`
  and `--allow-provisional` as confirmations. `extrinsics list` shows each calibration's name and
  source capture; its columns changed.
- **`extrinsics import --shot`, `box-video --write`, `anchor-rig --capture` and
  `reanchor --capture` take the same confirmations** and no longer replace a calibration
  silently. Without a needed option the command stores the calibration, leaves the capture
  unchanged, says so and exits with an error. Scripts that replace need `--replace`;
  `import --shot` also needs `--cameras-not-moved`, because a file does not say when its
  cameras were measured.
- A calibration records the fit error of each camera, and a new one the time of day as well as
  the date. Older calibrations other than wand results show their source capture, fit error and
  floor as unknown.

## Video files and detection

- The first detection run on a wand-timed capture no longer decodes every video from beginning to end before its first
  frame: it takes the frame list from the file without decoding when that is the list the timing was made with. A
  video for which it is not is decoded as before, now several at a time for pose detection too. The window and
  `detect run` say which video is checked, how far it is and about how long is left.
- The Run Detection window has a **Stop** button while a run works.
- SOMA-77 runs at half precision (FP16) on the GPU: pose detection is about a third faster, and its keypoints
  differ from full precision by a median of 0.05 px. The first run makes the FP16 model from the downloaded weights
  (about half a minute, 7 GB of memory, 1.7 GB on disk in the model folder). `detect run --pose-precision fp32`
  keeps full precision; runs on the CPU always use it. Run `uv sync`: the conversion needs the `onnx` package.
- The hand pass runs its hand detector once for all hand crops of a batch, through a copy of the downloaded detector
  made on the first run (in the model folder under `batched/`). Pose detection with segmentation boxes is about a
  third faster again (runs with YOLOX boxes keep one detector call per crop); hand boxes move by hundredths of a pixel, which moves some hand keypoints of low-confidence
  hands.
- The marker catalog expects the front shoulder markers (`clavicle_R`/`clavicle_L`) half way
  along the collarbone, not at its inner end.
- Reflective dots: `detect run --dot-mask-segmentation <segmentation>` builds the background of
  the fixed-light filter only from sampled frames in which the segmented subject does not cover the
  pixel, so that a subject standing still no longer loses their own markers to it. Without the
  option nothing changes. Not yet offered in the application.
- Reflective dots, background blacklist: a bright background now vetoes a candidate only where the
  frame still shows that brightness. Dots on a subject passing in front of lamps and windows are no
  longer lost; runs made before keep their rows, and a new run on the same video has at least as
  many candidates.
- Reflective dots: `detect run --dot-min-area` and `--dot-min-area-by-camera` set the smallest blob
  that is accepted.
- Reflective dots: `detect run --dot-max-area` and `--dot-max-area-by-camera`, and "Max. size" in the
  detection window, set the largest blob that is accepted (400 px² by default). Dots near a camera
  can be larger than that.
- New command `detect check`: tries dot settings on single frames without storing anything, lists
  the candidates and every rejected blob with the test it failed, says with `--point` why a dot is
  missed and which setting would let it pass, and with `--compare-run` counts the labelled dots of
  a run that other settings keep and lose.
- New command `markers carry`: copies the decisions and ranges of a dot review to a new detection
  run of the same capture, matching candidates by position, and lists per camera what was carried,
  divided, joined or lost. `--dry-run` only reports.
- Grouping dot tracklets of several cameras into physical markers (marker placement
  calibration) joins pairs best first and refuses a join that would leave a camera's tracklet off
  the group's common point, or put two tracklets of one camera in a group at the same time. Placements
  calibrated before can differ; each slot test also says how far off each camera is.
- Reflective dot detection on a wand-timed capture runs several videos at a time and needs much
  memory: on six 4K cameras it peaked at about 14 GB, and at about 21 GB with the background
  blacklist. The number of videos follows the processor count, not the free memory.
- Videos are shown and processed upright according to the rotation stated in an MP4 or MOV
  file.
- Refused with the reason: a mirrored or skewed picture, a rotation that is not a multiple of
  90°, a rotation in another container than MP4/MOV, and a calibration or camera mode whose
  width and height are those of the video exchanged.
- The application checks (hashes) video files in the background after they are added, and
  writes `verified-files.db` beside the registry so that unchanged files are not read again.
- Persons are detected only from segmentation labels that belong to a person. A segmentation
  without any person label is refused, and a mask label without a person is no longer detected.
- A new capture finds the default lens calibration of a camera mode also when the session
  already has a copy of the mode.

## Moving and deleting data

- `export` and `import` carry every row that belongs to what is selected at the chosen scope,
  including persons, objects, segmentations and stored video indexes (the frame cache only with
  `--include-cache`). Rows that cannot be carried, or that the destination keeps as it had them,
  are listed.
- Each destination database is written completely or not at all. A damaged table stops the
  export instead of producing a partial file; `--skip-tables` leaves it out. With
  `--sync-registry`, the registry is written separately from the session.
- Deleting in the session tree now also deletes what depends on the item. The question lists it,
  names the manual work that goes with it, and defaults to **No**. Anything that includes a
  detection or tracking run that is still running, or data of a chaptered recording, cannot be
  deleted.
- **Deleting a capture keeps its camera calibrations**, used or not, for other captures; the
  question names them. For a wand result the record of its solve is deleted with the capture:
  its floor can then no longer be chosen again, and the details of the solve (wand pauses,
  checks other than the fit error per camera) are lost.
- Exporting a capture that uses a wand result of another capture also exports that capture.
  An export of everything carries every calibration, also those no capture uses.

- **A capture moves between computers with all its work.** `posetrak capture export --capture N`
  writes everything about it (trials, calibrations, timings, detections, edits, tracking runs) to
  `capture.db` in its capture folder; `posetrak capture import FOLDER` takes it in, also again after
  work on both computers. What changed on both stays as it is here and is listed; `--use-folder ID`
  takes the folder's version. A missing or damaged video no longer stops the import of such a
  folder. See [Capture folder format](capture-folder-format.md#capturedb).
- **A new capture never goes into a folder that is already there.** The capture program numbers it after the
  highest `capture-NNN` folder in the destination, also when another session made that one, so numbers
  can skip.
- **New screens on the phone:** the list of captures, one capture, and the settings. **Arm for next capture** opens the
  page of the next capture, where you give its name and press START. After STOP you are on that capture's page, with its
  state, what to do, and the path of its folder on the computer. The list marks captures that need you with *To do*. While
  recording nothing about other captures is shown, and BOOKMARK and STOP stay on the screen, also with a long plan.
  A camera that is off is left out with one tap on **Record without …** and used again as easily. When a video is lost
  for good, **No video will come** ends the waiting for it. The list covers the session the capture program records into.
- **Choose the beacon or wand on the phone**, in Settings, from those surveyed for the session. The page of the next
  capture shows it, and warns when there is none. Every capture keeps the one it was recorded with, also when its timing
  is retried later.
- **Export capture** writes everything about a capture to `capture.db` in its folder, to open it in another session.
  It is on the capture's page in the application, under **Details**, and on the phone, and says when it was last done. No program writes
  that file by itself. A file with work from another session is not overwritten; import it first. To move a whole
  session, copy its directory ([Copying a session](user-guide/copying-a-session.md)).

## The application

### Starting and sessions

- Fixed: the application could end without a message while something was loading or running in the
  background, because a window closed earlier was destroyed by a background thread.
- The setup wizard is gone; `posetrak-setup [session.db]` starts the main application.
- Creating a session database asks for the session's **location and notes**. Session >
  Session details shows them with the recorded date and the number of captures, and changes
  them. It is not shown by itself when a session is opened. On the command line:
  `posetrak --session X.db session edit ID --location "…" --notes "…"`.
- **Choosing the registry.** The application uses the one given with `--registry PATH`, else
  the one named by `POSETRAK_REGISTRY` (new: before, the application ignored it), else the one
  you chose before, else the default `~/.posetrak/registry.db`. It asks at start only when
  there is no default registry either, or the remembered or default file cannot be opened: use
  the default, open an existing file or create one. The answer is remembered per user; Cancel
  ends the program and writes nothing.
- The status bar names the registry in use. File > Registry changes it, unless `--registry` or
  `POSETRAK_REGISTRY` set it. A session database picked as a registry is refused. The
  `posetrak` command does not read the choice made in the application.

### Screens

- **New capture** has two pages, videos and then persons and objects; nothing is written before
  "Create capture". Timing and camera positions are set on the capture page.
- The **capture page** shows what is still to do, a line for each thing, in the words of the phone page:
  a missing video, a camera without timing with the reason, missing camera positions. Nothing left: *All ready*.
  **Details** has the rest: folder and export, timing again or manual sync, all timings, camera positions. A timing that
  is being made in the background is shown with its progress, and the page takes the result by itself. The buttons
  "Set up sync…", "Extrinsics…" and "Cameras…" are replaced by these and the "Advanced" section ("Fix camera
  assignment…", "Default tracker settings"). Trials are opened from the session tree. Persons, objects and segmentations are sections that open on demand.
- The session tree says what a capture is missing. Menu entries that were always greyed out are
  gone; those actions are on the item's page. Right-clicking an item no longer switches to it.
- "Save assignments" is now **"Confirm persons"**, and Ctrl+S works.
- **Run Tracker** preselects the skeleton of the person's last run in the capture, else the
  person's default. Without either you must choose one before the run can start. A run can be
  cancelled, and closing the window during a run asks first.
- Numeric fields accept "." and "," as the decimal separator. Text they cannot use is refused
  instead of being read as another number. In a number box with arrows, clicking a button after
  typing refused text runs the action with the previous value.

## New: wand timing and camera positions

A capture can take its timing and camera positions from a recorded wand; see
[wand sync](user-guide/wand-sync.md) and [wand extrinsics](user-guide/wand-extrinsics.md).
Wand analysis needs the separate `sync-device` decoder package, which `uv sync` does not
install.

Coded-marker and reflective dot detection, adding dots to a person sequence
(`sequence add-dots`), dot proposals and review, and the mask filter for dots work on wand
timing. Dot detection needs one video file per camera.

Each camera is timed once. A camera whose video arrives later, or that failed, is added without reading
the other videos again (`posetrak sync analyze --capture N`, or `--camera LABEL` for one camera), and a
newer timing takes the place of one that was selected automatically, never of one you selected. See
[the guide](user-guide/wand-sync.md#concepts).

With a static timing beacon, timing is quick: three stretches of 6 seconds are read instead of the whole video.
`posetrak sync analyze --whole` reads whole videos, and `--again` times a camera again although it is timed. A
timing made by `sync analyze` or the application now takes the place of one that was selected automatically. This
needs a `sync-device` version with the quick analysis; with an older one whole videos are read as before.

When a quick timing fails for a camera, or fine timing contradicts it, the whole video of that camera is read by itself:
in the background, by the application or the capture daemon that has the session open, one video at a time, not on battery and not while a
capture is recorded. The status bar and the phone show how far it is; **Stop** in the status bar ends it until the session is opened again.

A timing now says in one sentence what to do about it, for example to survey the beacon again when its LEDs are
no longer where the survey put them. `sync analyze` without `--target` uses the capture computer's beacon
instead of the T-wand when no survey stored with the session fits, and selects a *Ready* result when the capture has no selected
timing. A refused beacon survey names the LEDs that are off and keeps its report; `--accept-led-error` accepts one
that is slightly over the limit.

`posetrak extrinsics set-floor` chooses the floor of a stored wand result again from one or more
of the times the wand lay still, without a new analysis. Results made before this update have to
be analysed again first.

A camera calibration calculated from a wand can be used by other captures of the session while
the cameras stay in place; see [Camera calibrations](#camera-calibrations).

The window behind **Wand video…** chooses the wand the capture was timed with, lists wands with their date, opens a
wand from its file, and says in one line whether the result is good and what to do if not. Confirming the floor or
excluding a stop no longer reads the videos again. See [the steps](user-guide/wand-extrinsics.md#steps).

A camera that the beacon could not time can be synced manually with a timed one, or left out:
**Other ways** in the camera's line on the capture page, or `posetrak sync link` and `posetrak sync leave-out`. See
[Manual sync of one camera](user-guide/synchronizing-videos.md#manual-sync-of-one-camera).

Manual timing is still available. The following do **not** work on a capture with wand timing:

- more than one video file per camera (long recordings split into chapters), for pose detection
  and wand analysis;
- box video calibration, `trial export-video`, `pose import` (OpenPose JSON), the pose preview
  window and the visualisation tools that read a session's timing;
- changing which camera a video belongs to: set the cameras before the wand analysis;
- marker body calibration from a capture (`marker-body calibrate`), `detect import-2d`, and
  dividing one marker detection run between several objects: detect each object separately;
- limiting dots to a segmentation mask when finalising an object;
- corner review and correction on objects, which are available only for chaptered recordings;
- confirming the persons of a detection run a second time: run detection again on the trial;
- refreshing stale detections (`detect stale --refresh`);
- segmentations painted before the capture had wand timing: paint them again.

## Command line: names and options

Commands and options were renamed so that one thing has one name. The old names are gone, not
kept beside the new ones: change scripts that use them.

| Old command | Now |
|---|---|
| `wand analyze`, `wand select`, `wand refine` | `sync analyze`, `sync select`, `sync refine` |
| `wand summary` | `sync show` |
| `wand readout show`, `keep`, `set` | `sync readout show`, `keep`, `set` |
| `wand beacon survey` | `beacon calibrate` |
| `wand beacon walkaround` | `beacon calibrate-video` |
| `wand scratch-copy` | removed; copy the session file while nothing has it open |
| `session import-yaml` | removed; `capture create --video ...`, or `capture import` for a capture folder |
| `sync import` | removed; `sync analyze`, or the sync editor of the application |
| `pose import` | removed; `detect run`, or `detect import-2d` for points tracked in another tool |
| `video proxy build` | removed; the viewer builds what it shows |
| `skeleton add-defaults` | removed; `config refresh-baseline` adds the default skeletons too |
| `camera import-session FILE` | `registry import FILE`, which now also reads a session database |
| `python -m posetrak.db.cli ...` | removed; `posetrak ...` |

| Old option | Now | Commands |
|---|---|---|
| `--database` | the global `--session` (`-s`), before the command, or `$POSETRAK_SESSION_DB` | the commands that were under `wand` |
| `--allow-live` | removed; the commands write to the session you give | the same commands, `trial sync set` |
| `--capture-id` | `--capture` | those of the same commands that had it |
| `--config-id` | `--sync-config` | `sync select`, `sync show`, `sync readout show`, `keep` |
| `--sync` | `--sync-config` | `detect run`, `check`, `import-2d` |
| `--shot` | `--capture` | `extrinsics import`, `sync list`, `pose list`, `capture add-video` |
| `--session ID` after the command | `--session-id`, needed only when the database has several sessions | `session add-camera`; `capture create`, `list`, `import`; `extrinsics import`, `list`, `anchor-rig`, `reanchor`, `scene-marker` |
| `--start`, `--end` | `--video-start`, `--video-end` (seconds into each video file) | `beacon calibrate` |
| `--tag-size` | `--marker-size` | `beacon calibrate`, `calibrate-video` |
| `--time-start`, `--time-end` | `--start`, `--end` | `marker-body calibrate`, `extrinsics box-video` |
| `--start-time`, `--end-time` | `--start`, `--end` | `track run`, `run-persons` (the tracker program keeps its own) |
| `--from-time`, `--to-time` | `--start`, `--end` | `extrinsics wand-video` |
| `--dot-run` | `--detection-run` | `markers propose`, `range`, `progress`, `import`, `calibrate` |
| `--dot-detection-run` | `--detection-run` | `track run`, `run-persons` |
| `--segmentation` | `--seg-run` | `detect run` |
| `--write` | `--store` | `extrinsics box-video`, `turned-camera` |

- **`capture person add --capture N --name NAME`** adds a person to an existing capture, as *Add person…*
  does; `capture object add` does the same for a prop.
- **`capture create` and `capture add-video` do what *New capture* and *Add videos* do.** Give the
  files with `--video [CAMERA=]PATH`: the camera, the camera mode, the lens and the frame range are
  read from the file and the registry, and a file that cannot be read is refused. `add-video` copies the
  file into the capture folder, if the capture has one; `--in-place` uses it where it is. The options
  `--camera-instance`, `--file`, `--first-frame`, `--last-frame` and `--fps` are gone, and
  `--extrinsics` is now the command `extrinsics use`. `capture create` also takes `--person` and
  `--object`.
- **Missing videos.** `capture missing` lists the cameras of a capture without a video, `capture
  find-videos` looks for them in a folder or on a card, `capture add-video --camera LABEL --file PATH` adds
  one and refuses a file of another take or camera (`--force` adds it all the same), and `capture
  skip-camera` says that none will come. In the application the capture page has a line and a window for the
  same, and *Add video…* of the manual timing window asks which camera the file is of. See
  [Missing videos](capture-folder-format.md#missing-videos).
- **Open capture folder…** in the File menu brings a capture folder, or every one in a chosen folder, into the
  open session, as `capture import` does.
- `sync` and `beacon` commands no longer ask for a copy of the session: they write to the one given.
- `trial show` works again; it failed for every trial. `extrinsics set-floor-offset` now keeps the
  new marker body in the session as well as in the registry.

## Other additions

- `posetrak extrinsics refine` refines a capture's cameras (rotation, centre, focal length) from the
  dots of a tracking run and stores a new calibration and lens calibrations; see the extrinsics user
  guide. Session databases are upgraded for it (a new table records each refinement).

- Camera modes can have names and capture settings (`camera-mode add --name/--settings`,
  `camera-mode set`).
- `posetrak video index` stores a verified frame list of video files.
- `posetrak-capture` controls cameras during capture (install with `uv sync --group capture`).
  - **`posetrak-capture serve DIRECTORY` keeps a session in one directory**: `session.db`, and the videos in
    `videos/capture-NNN/`. The directory is made if needed, and a session that is in it is continued. It is used
    instead of `session_db`, `offload_dir` and `wand_output_dir` of the configuration; without it those hold as
    before. The first line printed says which session is used. See
    [Recording a session](user-guide/recording-a-session.md).
  - A Hero11 is started and stopped over Bluetooth (`posetrak-capture pair LABEL` links it); its
    videos are copied manually. An Insta360 Ace Pro 2 is started and stopped through an ESP32 board
    on USB that acts as its remote (`method = "insta360_ble"` and `serial_port` in the camera's
    configuration).
  - A capture can be given a name and comments in the web UI. A capture whose copy stopped halfway
    is listed as missing videos, also after a restart, and "Copy the missing videos" finishes it.
    `delete_after_offload` deletes each recording from its camera once its copy has been checked
    and registered.
