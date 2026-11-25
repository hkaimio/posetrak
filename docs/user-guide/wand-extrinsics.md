# Camera positions from the wand video — user guide

> **Status: outline.** Written against the review screen as it exists; the walk-through is
> completed after the screen has been used on real captures.

Wand extrinsics estimates camera positions and orientations from stops of the wand during
a capture whose videos already share a sync configuration. It is an alternative to the
box-video calibration in [Extrinsics calibration](extrinsics-calibration.md).

## Requirements

- A sync configuration selected for the capture.
- A wand marker-body revision (with measured floor offset if you want a ground-aligned result).
- Camera intrinsics for every camera, preferably per unit.

## What the solve does

*Short description of stop detection, the stop selection rules, the bundle adjustment, and what
counts as a usable stop (visible to at least three cameras, long enough after the timing guard).*

## Reviewing a candidate

- Baselines between camera pairs against optional tape distances.
- Held-out reprojection per camera and rigid-shape error of the wand.
- Per-stop residuals; excluding a stop requires a reason.
- Provisional flags (intrinsics, timing guard) and what they mean.
- Ground frame: how the floor-reference stop is proposed and why you must confirm it. Video
  cannot tell whether the wand lay level; the level photo is your independent check.
- If no ground frame can be built, the result stays in the gauge of one camera and says why.

## Applying

Storing a candidate writes nothing to the capture's calibration. Applying is a separate,
explicit step with a confirmation that lists the provisional flags.

## Command line

`posetrak extrinsics wand-video`, `posetrak extrinsics apply`, `posetrak extrinsics set-floor-offset`.
*Reference to be generated from the command help.*
