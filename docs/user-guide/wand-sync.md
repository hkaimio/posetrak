# Optical synchronization with the wand — user guide

> **Status: outline.** The structure and the concepts are settled; the step-by-step workflow
> and the screen descriptions are completed once the setup screens have been used on real captures.

The wand is a hand-held T-shaped prop with four rows of programmable LEDs and several
ArUco markers. While it is recording in view of the cameras, the LEDs show a repeating code.
Posetrak reads that code from every camera's video and works out how the cameras' clocks
relate to each other, so that the cameras do not need to be started together or share a
hardware sync signal. The same video also gives camera positions (see
[Wand extrinsics](wand-extrinsics.md)).

## What you get

- A **sync configuration** for the capture: for each camera a clock model that maps video
  time to a shared timeline, with a quality label per stretch of video.
- Tracking uses it automatically when it is selected; every tracking run records which
  configuration it used.
- No claim is made about absolute time, and the result is checked against the video only,
  not against an independent clock.

## What you need

- The wand with a current marker/LED model (see [capture protocol](wand-capture-protocol.md)).
- Every camera recording the wand, in the same camera mode, at least at the start and the
  end of the capture; the wand running continuously while it is used.

## Concepts

- **How a frame's time is known,** as the screens show it: *wand seen* (the wand's LEDs were decoded
  nearby in time), *estimated* (the clock is carried across a gap within tested limits), *wand code
  only* (the camera's clock comes from the wand's code alone, to about ±5–10 ms), *estimated, long
  gap* (outside every tested limit; shown, never hidden), *quick* (between the short stretches that a
  quick timing reads, which is normal). A new trial only says whether its range can
  be used and which cameras have no timing in it; these shares are behind **Details**.
- **Timing level per camera:** *fine* (the wand's LED phases give the clock, within 1 ms where
  observed), *wand code only* (about ±5 ms near the code readings,
  growing with the clock drift towards the ends of a long capture), *none* (no timing; the camera
  is left out). The code is enough for most movement; fast movement, where the rolling shutter
  counts, needs fine. A timing can be selected when at least two cameras have one at some
  level; the dialog and the timing list name each camera's level. Camera positions from the
  wand use fine cameras only.
- **One timing per camera:** each camera is timed once, from its own video, and the capture's timing is put
  together from the cameras that are done. A video that arrives later adds its camera without reading the
  others again, and their clocks stay exactly as they were. After a stop or a failure the analysis goes on
  with the cameras that are missing, also on another computer. On the command line,
  `posetrak -s DB sync analyze --capture 40` times what is not timed yet, `--camera LABEL` only that camera.
- **Quick timing:** with a static target (a beacon), the capture computer, `sync analyze` and the Timing window do not read whole
  videos. They look for the beacon in a few single pictures and read three stretches of 6 seconds: the very start,
  the very end, and one in the middle that checks the clock made from the other two. Where the beacon is hidden,
  other stretches are tried, up to six. Every frame of the video still gets its time. The state says so: *Ready ·
  quick · 3 of 5 cameras*. A video shorter than about 36 seconds is read whole, and so is every video of a moving
  wand. In camera modes that have not been checked for jumping inside the video, the file is read once from start
  to end, with the same result.
- **When a quick timing is not enough:** the notes say *beacon not seen long enough for a quick timing* or name
  another problem. The whole video of that camera is then read by itself, while the session is open in the application
  or on the capture computer: *13_02: reading the whole video, 40 %* in the status bar and on the phone, and on the capture's page. You can go on working;
  it waits while a capture is recorded and while the computer runs on battery. Each video is tried once. To read it at once or once more:
  `posetrak -s DB sync analyze --capture 40 --whole --camera LABEL`, or **Time again…** on the capture page with
  **Read whole videos** ticked under Details in the Timing window, for all ticked cameras. A camera timed whole keeps that timing; a later quick analysis never replaces it. A whole
  timing takes the place of a quick one that was selected by itself, never of one you selected.
- **Time a camera again:** `sync analyze --again` reads the videos although they are timed, for example after an
  update of the decoder; with `--camera LABEL` only that camera's.
- **Cameras left out:** the capture computer times the cameras whose videos have arrived, and
  the state says how many: *Ready · 3 of 5 cameras*. The phone page and `posetrak sync show` name every
  camera that was left out and why: no video yet, its timing failed, its video is of another capture, or it
  does not agree with the others. When its video arrives, or after you have fixed the reason, press
  **Retry** on the phone page. With two cameras a disagreement does not show which of them is wrong; a
  third camera does.
- **A camera the beacon could not time:** sync it manually with a timed camera, or leave it out; see
  [Manual sync of one camera](synchronizing-videos.md#manual-sync-of-one-camera). The state then says
  *Ready · quick · 3 of 4 cameras, 1 manual sync*. Fine timing passes over such a camera.
- **Configuration states:** ready, partial, needs attention, and what each one allows.
- **What to do about a timing:** *What to do* in the output of `sync analyze` and `sync show` is one sentence
  on the most important problem. *The beacon's LEDs are not where its survey puts them* means that the LED strip
  or a marker has moved on the beacon since its survey: [survey it again](#setting-up-a-static-beacon), then
  time the capture again on the computer with `sync analyze`; **Retry** on the phone reads the survey that the
  capture was recorded with. When a camera sees the beacon and nothing shows why its code cannot be read, the
  sentence names what to check: that the beacon is on and runs the timing pattern, the focus, the distance, and the strip.
- **Selecting a configuration:** a *Ready* timing is selected by itself, after the capture computer's
  analysis, by `posetrak sync analyze` when the capture has no selected timing, and by `posetrak capture import`;
  the output says so. A newer one with more cameras takes over a
  timing that was selected by itself, never one you selected: then *A newer timing is available* is shown.
  *Ready, see notes* is selected by itself only when its one note is that its two cameras could not be
  compared or that a camera has no fine timing; *Needs a look* never is. To select one yourself: `posetrak -s DB sync select --capture 40`; for
  *Ready, see notes* the command names the two acknowledgements it needs.
- **Shared time does not start at zero:** it is read from the LED code, and counts seconds since the wand
  or beacon started its code. A one-minute capture filmed when the wand had been running for
  6½ minutes has shared times from about 394 s. The trial's start and end, the bookmark list and the run
  pages all show these seconds. The value is the same for every camera, and captures filmed without
  restarting the wand lie one after another on the same timeline. The code repeats after about
  69.9 minutes, and the count then starts again from zero. Only differences of shared times carry a
  meaning; for the position in one video use the per-camera times.
- **Several versions of one timing:** versions that only add cameras are the same timing. Detections and
  tracking runs made on an earlier one are used as they are, and a trial does not ask which to use.
- **Fine timing of a range:** with a beacon that stays still, the whole capture is timed quickly first, and a
  range is timed finely when it is worked on. Dot detection starts this beside its own work. Tracking, dot
  proposals and marker calibration wait for it, with *Fine timing… 3 of 5 cameras*; **Track now with quick
  timing** (**Go on with quick timing** in the other windows) ends the wait and uses what was measured so
  far. What has been read is kept and never read again.
- **Where the timing is fine:** the band under the time bar of the capture page has a line per camera: green
  where it is timed finely, blue where its whole video was read, thin orange where its timing is quick, a row of
  purple beads for a camera with a manual sync, and grey dashes for a camera without timing. Nothing is drawn where a camera has no video. Point at it for each camera's
  timing at that moment; the line below it says how the moment shown is timed. Right-click it for **Fine timing
  for this range**, which takes the marked range, or else the trial under the pointer. The band is not shown for a
  timing that cannot be made fine in ranges, such as one from a moving wand.
- **Fine timing of a trial:** right-click the trial in the tree and choose **Fine timing**. The status bar shows how
  far it is, with **Stop**, also when another page is open. One range is read at a time.
- **Bookmarks** are marks under the time bar. Point at one for its note, time and uncertainty; click it to go there.
- **Which timing a run was made with:** the *Timing* line of a tracking run. *Made with quick timing* with
  **Track again** means that tracking again would use a finer timing. Nothing is tracked again by itself.
  There is no such button when it would not help, as for a camera whose view of the beacon is hidden.
- **Per-trial history:** a trial may switch to a better configuration later; earlier tracking
  runs stay tied to the configuration they were run with.
- **What the numbers mean and do not mean:** offsets and residuals are internal consistency;
  physical timing uncertainty is reported as unknown unless it was measured.

## Static timing targets and the camera readout

Besides the hand-held wand, the LEDs can sit on a **static target**, a timing beacon: a board that
stays in one place for the whole capture, each row of 14 LEDs (a *bank*) with its own ArUco marker, facing
the cameras. Its target file says `"static": true`. A beacon that is not built to a drawing is
surveyed in each session, from the capture itself (see [Setting up a static
beacon](#setting-up-a-static-beacon)). The survey stores the target with the session, and an
analysis started without a target uses it when the capture shows its markers. Otherwise it uses the target the capture
was timed with before, also on another computer; for a capture that was never timed, the target of the
capture computer (`wand_request`, or the one chosen in the Settings of the phone page), which the capture daemon keeps beside the session, and without one the T-wand. Any other target file can
be chosen as the wand target (the dialog's **Wand target** field, or `--target` of
`posetrak sync analyze`).

Because the target does not move, the analysis fits where its LEDs are in each camera once and
keeps them there: a camera keeps its timing while a performer hides the marker, as long as the LEDs
stay in view, and a whole analysis reads every frame of the recording, not only a few windows. If the target
was moved during the recording, the frames around the move are left without timing; a target that
never stays still gets no timing. This needs a sync-device version with static-target support;
with an older one the analysis runs as for a moving wand.

A camera's rows are read out one after another, so each row is exposed at a slightly different
time. A moving wand crosses many rows, and the analysis fits that **readout** (the time from the
first row to the last) for every camera. A static target covers only a few rows, which cannot
show the readout. Left free, the fit lands anywhere between 0 and 6 ms, and the camera's clock moves
by readout error × (target row − middle row): up to about 1.7 ms for a target a third of the way
down the picture. The held-out check does not notice this.

A static analysis therefore takes the readout stored for each camera's **camera mode**. A camera
whose mode has no readout is left out: the dialog lists it with the reason and a warning above
the table, and the command line prints a warning and skips it. Store the readout once per mode,
in either of two ways:

- **Keep it from a moving-wand analysis.** Run a lit, moving wand capture with the same camera
  modes, then

  ```sh
  posetrak -s session.db sync readout show --sync-config CONFIG
  posetrak -s session.db sync readout keep --sync-config CONFIG
  ```

  `show` lists each mode's stored readout and the readouts the analysis fitted. `keep` keeps a
  mode's fit when its cameras reached a fine clock, each fit lies inside the decoder's range and
  the cameras of the mode agree within 2 ms. It keeps their median. Fits of one camera mode can
  differ by a few milliseconds between analyses. Look at them with `show` and keep the analysis
  you trust. Never keep an analysis of a static target.
- **Enter it manually**, for example from a bench measurement:

  ```sh
  posetrak -s session.db sync readout set --mode MODE --ms 7.6
  ```

Both commands write the session and, when the registry holds the mode, the registry. A mode
added to another session from the registry brings its readout along. `show` without
`--sync-config` lists the session's modes with their readouts and where each came from.

An error of 0.5 ms in the readout moves the clock of a camera whose target sits at 0.3 to 0.4 of
the picture height by 0.06 to 0.12 ms.

## Setting up a static beacon

**Build and place it.**

- One bank per face, each bound to its own ArUco marker of the target's dictionary (`DICT_4X4_1000`).
  Use marker ids that no other marker in the room uses, and measure the marker's printed side.
- Put the beacon above head height, or put each marker beside or above its LEDs: a camera that loses
  sight of the marker loses the beacon's pose, even while the LEDs stay visible.
- Keep every camera within about 55° of the normal of a face it should use. Two faces back to back
  serve cameras split between two sides of the room; a ring of cameras needs four faces, for
  example two such boards facing different ways.
- Lock the shutter (1/240 s, for example), or dim the LEDs, so that they do not saturate.

A beacon is surveyed in one of two ways. The **still survey** below uses the capture itself, but needs
at least two fixed cameras that see each bank at the same time. The **walkaround survey** further
below needs only one camera, walked around the beacon in a separate short video; use it when fewer
cameras face the beacon.

**Record a still moment.** At the start of each take, or in one take of the session, lay the
unlit T-wand (or another marker body whose geometry Posetrak knows) where every camera sees some of
its markers, together with the beacon, and keep it still for a second or two. Nothing else needs to be
still, but the less moves near the beacon, the cleaner the LED images are. The wand links the
cameras that see different faces, and sets the scale.

**Survey.**

```sh
posetrak -s session.db beacon calibrate --capture CAPTURE \
    --video-start 10.0 --video-end 11.5 --bank 1=70 --bank 2=71 --marker-size 0.14
```

- `--video-start` and `--video-end` are seconds from the start of each video file, inside the still moment.
- `--bank BANK=MARKER` once per bank: the bank's number in the beacon's firmware and the marker it is
  bound to. LED 0 is the end of the row on the marker's left, seen face on; `--reverse BANK` for a bank
  wired the other way.
- `--body` names another marker body file; `--id` the target's identity; `--output` writes the
  target elsewhere instead of storing it with the session.

The survey solves the cameras and the markers from the median marker corners of the moment, finds each
bank's LEDs in the picture of what blinked during it (the brightest minus the darkest value of each
pixel), and triangulates them. It writes the target into `session.wand-targets/` beside the session
(for `session.db`), with a report beside it. It prints the report: per bank the cameras that found
its LEDs, the LED reprojection rms per camera, the worst error as a share of the LED spacing, the
spacing (pitch), length and straightness of the row, and the marker sizes the solve fits when they are
left free, which should match the size you gave. It refuses, and writes only the report, when a bank's LEDs
are found by fewer than two cameras or reproject further than a quarter of the LED spacing in some
camera: the decoder follows each LED within 0.35 of a spacing of where the target puts it. Survey
only the banks the cameras see, or record another still moment.

**Or walk around it with one camera.** Without a capture to survey from, or with only one camera
per face, record a separate video:

- Put the beacon in its all-on mode (every LED lit, not blinking) where it will stand for the
  session. Survey again if it is moved.
- Use one camera in a mode whose intrinsics are calibrated (`posetrak calib list`), with
  stabilization and lens correction off. Lock a short shutter, 1/240 s or shorter, so that the LEDs
  do not bloom into one line and the markers stay sharp while you move.
- Walk slowly around the beacon at 1 to 2 m, holding the camera at the beacon's height and
  keeping the whole face, marker and LED row, in the picture. Pass straight in front of each face and
  cover it from at least 40° to either side: through a diffuser the LEDs seem to move as the view
  turns. LED views more than 60° off the marker's face are left out, and the report counts them; a face
  with too few other views is refused. A lap of 30 s or more is right, the view turning no faster
  than about 40° a second; at that pace neither motion blur nor the camera's rolling shutter shows in
  the result. At 120 frames/s and the default `--stride 5` a lap gives several hundred frames, far
  more than the eight a bank needs.
- Faces back to back are never seen together, so place two or more extra ArUco markers of the same
  dictionary nearby (on the floor or a stand, still for the whole video) that the camera sees
  together with each face's marker, and name them with `--anchor-markers`. A beacon whose faces the
  camera sees together needs none.
- Each LED row must run parallel to its marker's top edge (within 15°), above or below the marker, its
  LEDs within four marker sides of the marker's centre. Other markers may be nearer to the row than its own.
  The LEDs are found by their white cores, also inside a coloured diffuser.

```sh
posetrak -s session.db beacon calibrate-video --video walk.mp4 --intrinsics CALIBRATION \
    --bank 1=70 --bank 2=71 --marker-size 0.14 --anchor-markers 90,91
```

- `--bank`, `--marker-size`, `--reverse`, `--id` and `--output` are as for the still survey.
- `--anchor-markers ID[:SIZE],...`: the extra markers, with their side in metres if it differs from
  `--marker-size`.
- `--intrinsics`: the camera's intrinsics calibration in the mode that filmed the video, from the
  session or the registry. The video must be the size it was calibrated for.
- `--stride`, `--first-frame`, `--last-frame`: which frames are used; `--max-blur-px` skips frames
  whose marker edges are blurred wider than that (default 4 pixels; about 3 when sharp in 4K).
- `--workers`: processes that read the video, each a part of it (default one per core, at most 8).
  A 45 s 4K walkaround takes about 2 minutes with 8.

The command fits the camera position of every sharp frame and the markers' positions together, in the
frame of the marker of the lowest bank number, and triangulates every LED over the frames that found
its bank. It stores the same kind of target as the still survey, which analyses use the same way.
The report gives the frames sampled, used, blurred and without markers, the corner fit of each marker,
and per bank: the frames that found its LEDs and those in which they agree, the angle the views
span and how many distinct directions they come from, the LED reprojection rms, the worst error
as a share of the LED spacing, the share of frames the least consistent LED agrees in, and the
spacing, length and straightness of the row. A bank is refused, and only the report is written, when:

- *marker … is not linked to marker …*: no frame sees it together with the first bank's marker or an
  anchor that leads there. Add anchors and walk again.
- *LEDs found in … frame(s)* or *LEDs agree in … frame(s)*: the row was not found beside its marker:
  the beacon is not in all-on mode, the LEDs are clipped out of the picture, the frames are blurred
  (walk slower, shorten the exposure), the row does not run along its marker, or the bank is bound to
  the wrong marker.
- *seen from … direction(s)*: the views do not spread over at least 15°; walk further round.
- *LEDs lie … from marker …*: the row found is too far from its marker to be its bank; check `--bank`.
- *an LED agrees in …* or *LED reprojection error …*: the frames disagree about the LEDs:
  something moved during the video, a loose end of the LED strip, a wrong marker size or intrinsics, blurred
  frames, or bright reflections next to the row. Check the corner fit in the report, then record again.

**A survey slightly over the limit.** The refusal for *LED reprojection error* lists the LEDs over the limit, LED 0
first, each with its median error and its 95th percentile (the largest one in a still survey), in LED spacings. A
low median with a high 95th percentile means that the LED is mostly found in one place and now and then
elsewhere. The report file of a refused survey is kept, and the message names it. When no error is over 0.30 of
the spacing, the same command with `--accept-led-error` accepts the survey; the normal limit of 0.25 stays. On
rendered videos, a survey wrong by 0.30 at one end of the row gave the same time as a right one to within
0.05 ms. From 0.35, cameras close to the beacon did not read its code at all. The price of a worse survey is
therefore a camera without timing, not a wrong time. An error of the same size and direction on *all* LEDs loses the
code earlier, from about 0.2. The target records the acceptance with its numbers, and `sync analyze`, `sync show`
and the notes on the phone page repeat it for every timing made with it.

**Analyze.** Store the camera readouts (above) and start the analysis without a target. The command
line prints which target it chose and why. The **Timing** window says *Using beacon: …* or *Using wand: …*, with
**Change…** to take another one, and shows the same reason under **Details**:

- *Target: the bundled T-wand (the session has no surveyed beacon target).*
- *Looking for the markers of the session's surveyed beacon targets in the capture…* while it searches
  five frames of each video; **Start** waits for it.
- *Target chosen from the markers seen in the capture: stored target ID: 2 of its 2 markers (70, 71)
  seen.* or *… bundled T-wand target: no stored beacon target's markers seen (markers seen: …)*. A session that a
  capture daemon with a target records says *the capture daemon's target ID* instead of the T-wand.
- At the end the window says *The capture uses this timing.*, or offers **Use this timing…** when you had selected
  another one or this one has notes to accept.
- When none of its markers were seen, the window says so on its page.
- A target you typed or browsed to before the search ended is kept, and the line says which target
  the markers suggest.

A stored beacon counts as seen when at least two of its markers are seen (all of them if it has only one):
one marker alone may be a fixed room marker with the same id, so give beacon markers ids that no room marker
uses. A seen beacon wins over the T-wand even when the wand's markers are seen too,
because the wand rests in view of a surveyed beacon. Among several, the one with the most of its
markers seen wins, then the newest; the capture daemon's target is as old as its `wand_request` file. The analysis copies the target into its own record, so a stored
timing does not depend on the file. Survey again whenever the beacon has been moved or rebuilt; cameras may move freely.

## Names of runs and timings

Detection runs, tracking runs and timings carry a readable name, numbered per trial and kind:
`Dots 4`, `Pose 2`, `Person tracking 3`, `Wand sync 2`. Pickers show the name; the id is in the tooltip
and on the run page, and the command line accepts the id, the name (when it is unique) or an id prefix.
Rename with `posetrak detect rename`, `posetrak track rename` and `posetrak sync rename`, or with
*Rename…* in the session tree. A number is never reused after a run is deleted. Tracking runs that were
never named show `Person tracking <n>` in order of their start; nothing is stored until you rename one.

A timing imported again from the same analysis is not stored twice: the existing one is used. Older sessions
that already hold the same timing twice show it once, under the oldest entry; nothing is deleted, and runs
made on the hidden copy still belong to the timing.

A trial pins its timing when its first run is made: the timing of that run. A dialog that starts the first
run preselects the capture's selected timing, or the only timing the capture has; when several different
timings exist and none is selected it asks. The trial page and the run pages show the timing's name.

## Workflow

1. Capture: [capture protocol](wand-capture-protocol.md).
2. Analysis (automatic after ingestion if enabled, or on request): *to be written.*
3. Review the result and select a configuration: *to be written with the final screens.*
4. Track: *to be written.*
5. Later improvement for a trial (refinement): *to be written.*

## Command line

For automation and scripts the same functions are available as `posetrak sync ...`,
`posetrak trial sync set|show|history`, and the `--sync-config` option of the trackers.
*Reference to be generated from the command help.*

See also: [troubleshooting](wand-troubleshooting.md).
