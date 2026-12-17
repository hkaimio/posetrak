# Extrinsics calibration — user guide

Extrinsic calibration finds where every camera used in a capture actually
is — its position and orientation — in a shared, real-world coordinate
frame. Posetrak needs this both ways: to triangulate 2-D keypoint
detections into an initial 3-D estimate, and, during tracking, to project
the skeleton model's 3-D joint positions back into each camera's 2-D image
plane to compare against what was actually detected. Without extrinsics,
per-camera detections have no way to be related to each other or to one
shared 3-D scene.

There are existing external tools for this (Pose2Sim among them); if
you've already calibrated your camera setup that way, you don't need this guide —
just import the resulting TOML file ("Import file (TOML)…", below). This guide
covers Posetrak's own native calibration workflow: detecting markers or a
calibration rig directly in the capture's own video, with no separate
calibration session or extra software needed.

Extrinsics calibration must be redone every time a camera is moved in any
way. A calibration belongs to the session, and each capture (a set of videos
shot simultaneously) is given the one it uses; it is not shared
automatically. If you know the cameras haven't moved between captures, give
the new capture an existing calibration instead of recalibrating (see
[Using one calibration for several captures](#using-one-calibration-for-several-captures)).
But if there's any risk they moved anyway — for example,
if starting a camera means pressing a button on it — calibrate every
capture. This can be largely automated using scene markers, which
Posetrak can detect and re-anchor from automatically (see "Save markers
for reuse in later captures," below).

## Using one calibration for several captures

With cameras that stay in place, calibrate once and use the result in every
capture. Open the capture's calibration panel. The list shows each calibration's
name, the capture it was calculated from, how many of this capture's cameras it
places, its largest fit error and whether it has a floor; "unknown" means the
method did not record it. Press **Use**.

The application asks before it changes anything:

- for a calibration calculated from another capture: **have the cameras moved
  since then?** The application cannot tell; answer only if you know;
- when the capture already has a calibration: it names the capture's tracking
  runs made with that one. They keep it, so old and new results are in different
  world frames;
- for a calibration with an unverified lens calibration: your consent.

Nothing is copied; the capture refers to the calibration. A calibration that
places only some of the cameras can be used, and tracking then uses those.
**Rename…** replaces the default name (method, date and time).

On the command line, `posetrak extrinsics list` shows the calibrations and
`posetrak extrinsics use ID --capture ID` gives a capture one; it asks for
`--cameras-not-moved`, `--replace` and `--allow-provisional` where they apply.
The commands that import or calculate a calibration for a capture (`import
--shot`, `box-video --write`, `anchor-rig --capture`, `reanchor --capture`)
take the same options. Without a needed one they store the calibration, leave
the capture unchanged and print the command that assigns it.

Deleting a capture keeps its calibrations, used or not, and the question names
them. For a wand result the record of its solve is deleted with the capture, so
its floor can no longer be chosen again and the details of the solve are lost.
Exporting a capture that uses a wand result of another capture also exports that
other capture. An export of everything (no `--capture`, `--trial` or other
selection) carries every calibration.

## Concepts

A few terms this guide uses throughout:

- **Control point (CP)** — a point in the scene used to relate camera
  views to each other: when it's visible in two or more cameras, Posetrak
  can use it to match those views. You can place control points by hand
  (clicking the same physical detail in each camera view), or get them
  automatically from detected fiducial markers — each marker corner
  becomes its own CP. SIFT feature matching (see Solve, below) is a
  separate, fully automatic way of finding correspondences between
  cameras, useful for initializing poses, but it doesn't produce
  individually-manageable CPs in the Data table the way markers do. A CP
  can be *free* (just a correspondence that helps the solver, no known
  real-world position) or have a **world position** set, which also
  fixes scale and origin.
- **Fiducial marker** — a standardized pattern that Posetrak can detect
  automatically from the camera image. Posetrak currently supports ArUco
  markers and ChArUco boards (a chessboard grid with ArUco markers
  embedded, useful as a flat calibration target). A detected ArUco
  marker's 4 corners act as one control-point group; give the marker a
  real-world size and it also contributes a rigid pose once seen by 2+
  cameras.
- **Calibration rig** — several fiducial markers mounted on a rigid
  object at known, fixed positions relative to each other (ideally
  non-planar — see Prerequisites), with those positions captured in a
  small config file. Detecting a rig anywhere in frame anchors the whole
  world coordinate frame in one step, no per-marker sizing needed.
- **Anchoring** — the act of fixing the world coordinate frame's origin,
  scale, and orientation. This happens automatically when a rig or
  ChArUco board is detected, or manually by giving one or more control
  points a world position.
- **Scene markers** — fiducial markers that aren't part of a rig, saved
  under a name so a *later* capture in the same session (cameras possibly
  moved in between) can re-anchor from them without a physical rig
  present. See "Save markers…"/"Load markers…" below.
- **Camera-position observation** — one camera manually sighting roughly
  where another camera is, when both happen to see each other. A weak
  extra position constraint, not required for normal use.

## Prerequisites

- **Camera intrinsics already calibrated** for every camera used in the
  capture (Posetrak menu **Cameras → Manage cameras…**). Extrinsics
  calibration assumes intrinsics (focal length, distortion) are already
  known and correct.
- **The scene needs something with known geometry visible to enough
  cameras**: either your own recognizable control points (surveyed or
  hand-measured 3-D positions) or fiducial markers — markers are
  recommended, since they're detected and matched automatically instead
  of requiring you to click the same point precisely in every camera.
- **At least 4 points with known world coordinates**, to fix scale and
  origin. Prefer **non-planar** geometry (not all 4 in one flat plane) —
  a purely planar anchor (e.g. one flat ChArUco board) has a genuine pose
  ambiguity a solver can flip into two mirror-image solutions with
  similar reprojection error, seen in practice as cameras solving with
  the wrong sign of Z. A non-planar calibration rig sidesteps this
  ambiguity entirely, which is why it's the recommended anchor over a
  flat board where practical.

> 📷 **Screenshot 1:** a physical calibration rig (or ChArUco board) as
> it looks in a real capture — gives readers a concrete idea of what
> "non-planar rig" means before the abstract explanation above.

## Setting up the capture

Before opening extrinsics calibration:

1. Make sure the session's cameras are registered with intrinsics
   calibration (**Cameras → Manage cameras…**).
2. Load the capture's videos and, if using multiple cameras, set up sync
   (**Set manually…** in the capture page's Timing step) so frames line up
   across cameras.

## Calibration workflow

### 1. Open the calibration panel

Select the capture. While it has no calibration, the calibration panel is open
below the three steps of its page; with a calibration, press **Change…** in the
Camera positions step. The panel lists the session's calibrations and, beside
them, the ways to make a new one. A method that cannot be used says why:

- **Wand video…** — review a detached candidate from a synchronized wand
  capture, see [Calibrating from a wand video](#calibrating-from-a-wand-video);
- **Box video…** — solve all cameras from one video of a handheld box, see
  [Calibrating from a box video](#calibrating-from-a-box-video);
- **Control points and markers…** — the native workflow this guide covers;
- **Stage markers…** — the same window, for re-placing cameras from saved
  markers with **Load markers…**;
- **Import file (TOML)…** — an externally produced calibration.

**Details…** in the step shows the position of each camera in the calibration in
use.

> 📷 **Screenshot 2:** the capture page with the calibration panel open.

Click **Control points and markers…** to open the main calibration dialog: a
camera grid at the top, a sidebar on the right (Control Points / Calibration rig
setup / Markers / Solve), and two tabs below the camera grid (Cameras /
Data) for reviewing results and data points.

> 📷 **Screenshot 3:** the full calibration dialog on first open (camera
> grid, sidebar, empty Data table) — the "orientation" shot for the rest
> of the guide.

### 2. Establish the anchor

If you have a **calibration rig or a ChArUco board**, click **Calib
rig…** in the "Calibration rig setup" sidebar section. It has two tabs:

- **Physical Rig** — pick a rig already in this session's registry, or
  load one from a file ("From file…"). Either way, on OK it's
  immediately detected across every camera's current frame and the world
  frame is anchored if the rig is seen by enough cameras (see "Min
  cameras to anchor," below).
- **ChArUco Board** — dictionary, square/marker dimensions, etc. On OK,
  the board is detected and anchored the same way.

> 📷 **Screenshot 4:** the "Calib rig…" dialog, Physical Rig tab, with a
> rig selected from the registry table.

If nothing was detected in enough cameras, the anchor doesn't apply
automatically — check **"Min cameras to anchor"** (default 2; a rig
glimpsed by only one camera is often left-over clutter from an earlier
capture, so this is a deliberate guard, not a bug). Lower it if a single
camera genuinely is your only view of the rig, then click **Anchor Rig**
to retry.

If you don't have a physical rig or board, you can anchor manually
instead: add control points (**Control Points → Add**, then click/drag
in a camera view to place each one), select a placed point's row in the
Data table, and set its world **X/Y/Z** in the detail pane on the right,
then **Apply**. At least 4 such points (non-planar, see Prerequisites)
are needed to anchor without a rig or board.

If you previously saved a marker configuration from an earlier capture
(see "Save markers for reuse," below), you can instead click **Load
markers…** in the Markers section and pick it by name — this re-anchors
from those saved positions with no physical rig or board present at all.

> 📷 **Screenshot 5:** the "Load markers…" picker showing a couple of
> named configurations.

Loading a rig or marker configuration over something already anchored
from a different source asks for confirmation first, so you don't
silently lose an existing anchor by clicking the wrong button.

### 3. Add more data

Beyond the anchor itself, more data generally improves the solve:

- **Detect markers…** (Markers section) — bulk-detects ArUco markers
  across every camera at once. Give a detected marker a size (its row's
  **Size (m)** column in the Data table) to also recover its own rigid
  world pose once 2+ cameras have seen it — useful even without a rig,
  and this is what "Save markers…" later persists.
- **Manual control points** — add more free (no world position) or
  anchoring (world position set) control points the same way as above.
  Free points still help the solver even without a known position, as
  long as the same physical point is placed consistently across cameras.
- **Camera-position observations** — if two cameras can see each other,
  drag that camera's marker in the observing camera's view to its actual
  pixel position. A rough extra position constraint; not needed for a
  normal setup.

Per-camera **Detect ArUco / Detect ChArUco / Detect Rig** buttons on each
camera thumbnail redo detection for just that one camera — useful after
scrubbing it to a different frame, without repeating the bulk dialog.

### 4. Review your data

The **Data** tab lists every control point, marker, rig/board corner, and
camera-position observation currently contributing to (or available for)
the solve — one row each, with type, label, which cameras observe it,
world position (if anchored), source, and size.

> 📷 **Screenshot 6:** the Data table with a mix of row types (CP,
> Marker, Rig corner, Cam pos obs), one row selected.

Selecting a row highlights that point in every camera view (a lighter
fill, thicker ring), and opens a matching detail pane on the right:

- **CP** — world-position controls (the same X/Y/Z/Apply from step 2).
- **Marker** — Clear (removes just this marker).
- **Rig corner / Board corner** — Clear (removes the whole detected
  rig/board — not prunable corner-by-corner, since editing a genuine
  physical instrument's own geometry isn't a normal workflow).
- **Loaded marker corner** (from "Load markers…", no physical rig) —
  Remove Corner or Remove Marker, for pruning just one bad corner/marker
  from a loaded configuration without discarding the rest, plus Clear for
  everything.
- **Cam pos obs** — Remove (deletes just that one observation).

This is the place to go looking for "how do I get rid of just this one
bad point" — most problems found after a first solve attempt are fixed
here rather than by starting over.

### 5. Solve

Click **Match & Solve** in the Solve section. **SIFT matching** (checked
by default) helps initialize camera poses from shared image features
alongside your control points/markers; uncheck it to rely on control
points alone (needs at least 4 world-position CPs per camera).
**RANSAC** sets the pixel-error threshold used while initializing poses —
raise it if a camera with imperfect intrinsics or near-planar points
fails to initialize at all.

After solving, check the **Cameras** tab: do the reported positions look
physically plausible, and is the CP reprojection error small (a few
pixels, typically)?

> 📷 **Screenshot 7:** the Cameras tab after a solve, showing position
> and CP-error columns for several cameras.

### 6. If the result isn't good

- Reselect the offending points in the Data table and check they're
  correctly (and consistently) placed in every camera that observes
  them — a single mis-clicked point in one camera can pull a whole solve
  off.
- Add more control points, especially ones seen by whichever camera(s)
  are solving worst.
- If most cameras look right but one or two don't, use the **Lock**
  checkbox (Cameras tab) on the good ones so re-solving doesn't disturb
  them while you fix the rest, or **Excl** to drop a camera from the
  solve entirely while diagnosing it.
- If a camera's own intrinsics might be slightly off for this particular
  footage (e.g. a zoom lens that refocused between calibration and
  capture), try selecting **Refine** for that camera — this lets the
  solver adjust that camera's focal length within the bundle adjustment
  instead of trusting the stored intrinsics exactly.
- The solver is incremental — it optimizes from whatever's already
  solved rather than starting fresh each time. It often works best to
  start with a small number of control points, solve once, then add more
  and re-solve, rather than adding everything before the first solve.

### 7. Save markers for reuse in later captures

Once something is anchored and/or solved, **Save markers…** (Markers
section) opens a checklist of everything currently eligible — a
file-sourced rig's own anchor, any sized ArUco/ChArUco marker with a
solved pose — default all-checked, plus a required name.

> 📷 **Screenshot 8:** the "Save markers…" dialog with its checklist and
> name field.

Saved marker locations can be reloaded in a **different capture** via
**Load markers…** (step 2), letting that capture re-anchor from the same
physical points. This is especially useful if you do many captures in
the same room: attach ArUco markers to the walls or other fixed
structures, save their positions once from an initial extrinsics
calibration, then for every future capture just load those markers and
calibrate from them — even if the cameras themselves have moved in
between.

### 8. Housekeeping

**Manage rigs…** and **Manage markers…** (sidebar) each list what this
session has stored — imported rig configs, and saved scene markers
respectively — with a Delete button for pruning stale entries (a rig
that's been physically moved, a tag that's no longer where it was saved).

### 9. One camera was turned

If one camera was turned on its mount after the calibration (someone touched
it), the others need nothing. Pick a frame of that camera's video from the time
of the calibration and one from after the touch, and run
`posetrak extrinsics turned-camera --capture ID --camera LABEL
--reference-frame N --frame M`. It reads the turn from the static things in the
two frames and prints it; `--write` stores a calibration with that camera
turned and makes the capture use it. It refuses when no single rotation
explains the two frames, which is what a moved camera gives.

A capture uses one calibration for all its trials: the new one is wrong for
footage from before the turn. A calibration solved from footage after the touch,
or one that was already corrected for it, needs no re-anchoring; check how far
off the camera is before and after.

### 10. Refining the cameras from a tracking run

A wand calibration fits the wand where it was held. Where the subject stood, few
or no stops may have been, and each camera can be a few pixels off there: the
tracker then sees a steady per-camera offset between a camera's dots and where
the other cameras put them. A dots-only tracking run observes the same dots in
several cameras at thousands of steps, and the cameras can be refined from it:

    posetrak extrinsics refine --capture ID --run RUN [--check-run RUN2]

It fits each camera's rotation, centre and focal length to the points the run's
inliers observed in three or more cameras, with a prior on each change (by
default 2 degrees, 5 cm and 2 %; `--rotation-prior`, `--centre-prior`,
`--focal-prior`, 0 holds a parameter fixed), so a camera that sees little stays
where it was. The centre priors also keep the world frame and its scale: the
dots alone do not fix them. `--wand-corners FILE` adds wand corners (raw image
pixels per camera, `{"groups": [{"LABEL": [u, v], ...}, ...]}`) to tie the
result to the wand's metric scale. `--marker PATTERN` selects markers by name.

It prints each camera's change and its leave-one-camera-out residuals before
and after: each point triangulated from the other cameras and projected into
this one, observed minus projected. The mean is the camera's shift against the
others, which the refinement takes out; the rms stays dominated by the dots'
own noise. `--check-run` gives the same for a run held out of the fit, another
trial for example, and is the check that matters.

The result is a new calibration (method `dot-refinement`) and, for each camera
whose focal length changed, a new lens calibration (the old one with fx and fy
scaled). Nothing existing changes. What the fit used and the residuals are
stored with it. `--use` makes the capture use both at once and asks for the
usual confirmations; the calibration is provisional because a refined lens is
not verified. Otherwise the command prints the commands that assign them. Track
again with the new cameras.

The run's pixels were undistorted with the lens calibrations of the calibration
it was tracked with. The command takes them from what that calibration records
(a wand result or an earlier refinement), else from the capture; give them with
`--lens LABEL=ID` where the capture's lenses have changed since.

The refinement is fitted on the capture's own dots, so its residuals show
self-consistency rather than accuracy. Body keypoints are not a substitute for
the dots: their own per-camera bias bends the cameras by a few pixels.

## Calibrating from a box video

A calibration box (a [rig definition](#calibration-rig-definition-format)
with markers on several faces) can be calibrated from, instead of placing
points by hand. Film the box with every camera running: carry it through
the scene so that each camera sees it, pause now and then, and finally set it
down where it stays for a moment. Pauses can be short, and a phone-held box
need not be held still on purpose; any moment when the box is at rest in the
reference camera counts.

Posetrak scans one **reference camera** for such *stationary windows* in the
time range you give, and looks up the same instant in every other camera
through the capture's sync table. Each window shows the box in one pose to
all cameras at once, as a stationary board would.

- The window seen by the most cameras fixes the world frame (the box's own
  frame, shifted by **World Z offset** if you want Z=0 at the floor below the
  box's reference marker). Every other window adds the box's corners as
  unknown points. All of it is solved together.
- When the box ended at rest in view of fewer cameras than that, the solved
  scene is moved afterwards so that the world frame is the box at its final
  resting position.
- Windows with too few detected corners, or seen by fewer than two cameras,
  are dropped and listed.

**The result is judged per camera.** A table lists, for every camera, the
windows it sees the box in, the number of observed box corners and the median,
90th-percentile, mean and maximum reprojection error. If a camera is unsolved,
never sees the box, has a median error above the threshold (5 px by default), or
a 90th-percentile error above four times the threshold, the calibration
**fails: nothing is saved**. Typical causes: a camera that sees
the box in no window (move the box in front of it), a wrong camera label (see
*Reassign cameras* in [Synchronizing videos](synchronizing-videos.md)), or a
window where the box moved (exclude it and run again).

In the dialog, choose the box, the reference camera and the scanned time
range (set down the box *inside* the range), click **Run**, read the table
and click **Save calibration** if it passed.

From the command line:

```
posetrak --session session.db extrinsics box-video \
    --capture <capture-id> --marker-body <box-id> --reference-camera gopro13_02 \
    --time-start 6 --time-end 33
```

This is a dry run: the table is printed and the exit status is non-zero on
failure. Add `--write` to store the result as a new calibration and link it
to the capture; if the capture already has one, add `--replace` too. Other options: `--world-z-offset METRES`,
`--exclude-window-ts S,S,...` (times from a previous run's window list),
`--min-window-corners N`, `--max-median-error PX`, `--rig-dict` (ArUco
dictionary for box markers whose definition names none) and
`--residuals FILE.csv` (every box-corner observation's error, to find the
window or corner that drags a camera's error up).

## Calibrating from a wand video

Open the dialog from the capture page's Camera positions step and choose
**Calibrate from wand video…**. The dialog uses the capture's selected synchronization config and
an immutable wand body revision. A revision with measured join-to-floor
metadata is labelled; without it, the result stays in the camera-origin
frame. Add optional tape-measured camera baselines as
`camera-a/camera-b=distance` in metres, separated by semicolons.

Run analysis to review per-camera reprojection, pair baselines and tape
differences, rigid-shape error, stop support/exclusions, camera heights and
tilts when a ground frame is available, and the provisional intrinsics and
timing-guard flags. Floor-stop proposals are listed earliest first, with their
time range, camera coverage and frame thumbnails. Confirm one only if the wand was flat
on the floor; video cannot reveal a rigid whole-wand tilt relative to gravity.
After the confirmation, the review names the stops that the floor check could not
judge. A raised floor stop is only noticed if a judged stop lies below it.
Excluding a stop requires a reason and runs the analysis again. That clears
the previous floor-stop confirmation, so confirm a proposal again afterward.

Analysis is read-only. **Store detached candidate** writes a reviewable
candidate without changing the capture's active extrinsics. **Apply stored
candidate** is a separate action and repeats the provisional-input warning;
provisional intrinsics require explicit acceptance. Closing the dialog before
storing or applying leaves the database unchanged.

## Calibration rig definition format

A calibration rig is described by a YAML file: a flat list of markers,
each with its dictionary, marker ID, and real-world corner positions.
This is the only format currently supported — there's no shortcut for
generating one from just a shape (e.g. box dimensions), only from actual
measured or detected corner positions. Two practical ways to produce one:

- **Hand-measure** each marker's corners relative to a chosen reference
  point/orientation and write them into the YAML directly.
- **`python/tools/characterize_rig_from_video.py`** — solves marker
  geometry from an orbit video of the rig (treating sampled frames as
  unknown-pose cameras), useful when hand-measuring isn't practical. Note
  from experience: sample count needs to roughly match the physical
  baseline the orbit actually covers — oversampling a short clip *hurts*
  accuracy (shrinks the baseline between adjacent samples) rather than
  helping, so more samples is not a safe default to reach for.

Import a rig YAML into a session's registry via **Manage rigs… → From
file…**, or `posetrak marker-body import` (below).

## Command-line interface

Everything above except the interactive placement/review steps is also
available from the command line, useful for scripting or batch
processing:

- `posetrak marker-body import` / `list` / `show` / `export` — manage rig
  definitions in the session's registry.
- `posetrak extrinsics anchor-rig` — detect a named rig across given
  cameras/frames, anchor, solve, and write the result.
- `posetrak extrinsics reanchor` — re-anchor from previously-saved scene
  markers, no physical rig needed.
- `posetrak extrinsics turned-camera` — re-anchor one camera that was turned
  after the calibration (see "One camera was turned").
- `posetrak extrinsics refine` — refine the cameras from a tracking run's
  observations (see "Refining the cameras from a tracking run").
- `posetrak extrinsics box-video` — calibrate all cameras from a video of a
  handheld calibration box; fails with an error table when a camera does not
  fit (see above).
- `posetrak extrinsics import` / `list` — import a TOML calibration, or
  list what's stored for a session.
- `posetrak extrinsics scene-marker list` / `groups` / `delete` — inspect
  or prune saved scene markers.

Run any of these with `--help` for the full option list.

---

## Screenshots to capture

A consolidated list of every screenshot referenced above, in the order
they appear:

1. A physical calibration rig or ChArUco board as seen in a real capture
   (Prerequisites — illustrates "non-planar").
2. The Extrinsics status dialog with a mix of solved/not-solved cameras.
3. The full calibration dialog on first open (camera grid + sidebar +
   empty Data table) — the main orientation shot.
4. The "Calib rig…" dialog, Physical Rig tab, with a rig selected.
5. The "Load markers…" picker with a couple of named configurations.
6. The Data table with a mix of row types and one row selected
   (highlighted in a camera view + detail pane both visible).
7. The Cameras tab after a solve (position + CP-error columns
   populated).
8. The "Save markers…" dialog (checklist + name field).

Two more worth considering, not tied to a specific numbered step above:

9. A "before/after" pair of the Cameras tab — a bad solve (e.g. a mixed-
   sign-Z or high-error case) next to a fixed one — for the
   troubleshooting section.
10. The per-camera thumbnail's Detect ArUco/ChArUco/Rig buttons close up,
    since the guide references them without showing where they live.
