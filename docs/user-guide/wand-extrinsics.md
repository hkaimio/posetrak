# Camera positions from the wand video — user guide

Wand extrinsics estimates camera positions and orientations from stops of the wand during
a capture whose videos already share a sync configuration. It is an alternative to the
box-video calibration in [Extrinsics calibration](extrinsics-calibration.md).

## Steps

1. Record as the [capture protocol](wand-capture-protocol.md) says: the wand flat on the floor first, then held
   still at 15–25 places in view of all cameras.
2. Bring the videos in and find the timing: **Find timing…** on the capture page. At least
   three cameras must be timed *fine*, and every camera needs its lens calibration. If the window ends with **Use this
   timing…**, press it, read the notes and press **Select** there; camera positions need a selected timing.
3. Press **Set camera positions…** (with a calibration in use: **Details**, **Change…**), then **Wand video…**. The wand the capture was timed with is chosen. If the window
   says that it is not in the list, add it with **Open wand file…**; the file is its marker body (`.yaml`).
4. Press **Run wand analysis**. The videos are read once, which takes minutes. Cameras marked *wand code only* are left
   out.
5. Under *Floor-reference proposals* choose the moment when the wand lay flat on the floor, compare it with the
   pictures, and press **Confirm this floor stop and re-solve**. This does not read the videos again.
6. Read the line above the status text:
   - *Good* — go on.
   - *Not good enough* or *Quality unknown* — it names the camera with the largest error and says what to do.
7. Press **Use for this capture…**. **Save result** only keeps the result, and the capture page then offers it with
   **Review result…**.

If the wand only rests in a few places, give their range in **From** and **To** and press **Solve from a few wand
positions…** in step 4.

## What the verdict means

The solve leaves some wand positions out and predicts them. The result is *Good* when 95 % of the marker corners
there are within 5 px of the prediction in every camera, and the wand keeps its shape within 10 mm. The numbers are those
of `posetrak extrinsics wand-video`, which prints the same line. They show that the cameras agree with each other,
not how accurate the positions are; compare with a tape measure for that.

## What the solve does

*Short description of stop detection, the stop selection rules, the bundle adjustment, and what
counts as a usable stop (visible to at least three cameras, long enough after the timing guard).*

## Solve range and cameras

**Calibrate from wand video…** solves the whole capture unless **From** and **To** are given, in
seconds on the shared clock of the capture's selected sync configuration (the time shown by the
capture page). Give both or neither; the end is excluded. Use a range when the take continues into
motion capture and only its first part shows the wand stops. The table and timeline above the run
button show how many frames of each camera in the range have which kind of timing (*wand seen*,
*estimated*, *estimated, long gap*). These labels do not remove frames from the range, but the solve refuses a range in which a
camera has no *wand seen* or *estimated* frame, and a range outside the take.

**Cameras** starts with every camera timed *fine*. Untick a camera to
leave it out. Every ticked camera needs usable timing and intrinsics, and at least three cameras
are needed. A stop is used only if all ticked cameras see it, so a camera that rarely sees the
wand reduces the stops of all. Changing the range or the cameras renumbers the stops and drops
earlier stop exclusions.

## Reviewing a result

- Baselines between camera pairs against optional tape distances.
- Held-out reprojection per camera and rigid-shape error of the wand.
- Per-stop residuals; excluding a stop requires a reason.
- Provisional flags (intrinsics, timing guard) and what they mean.
- Ground frame: how the floor-reference stop is proposed and why you must confirm it. Video
  cannot tell whether the wand lay level; the level photo is your independent check.
- If no ground frame can be built, the result stays in the gauge of one camera and says why.

## Applying

Saving a result changes nothing in the capture's calibration. Using it is a separate,
explicit step with a confirmation that lists the provisional flags. If the capture already
has a calibration, the confirmation also names the tracking runs made with it, which keep it.
A stored result can also be used by other captures of the session, see
[Using one calibration for several captures](extrinsics-calibration.md#using-one-calibration-for-several-captures).

## Command line

`posetrak extrinsics wand-video`, `posetrak extrinsics apply`, `posetrak extrinsics use`,
`posetrak extrinsics set-floor-offset`.
*Reference to be generated from the command help.*
