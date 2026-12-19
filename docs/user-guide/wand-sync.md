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

- **Support classes** (to be filled in with the labels shown in the screens):
  *observed* (the wand's LEDs were decoded nearby in time), *predicted* (the clock model is
  extrapolated across a gap within tested limits), *coarse* (the camera's clock comes from the
  wand's code alone, to about ±5–10 ms), *unqualified* (outside every tested limit;
  shown, never hidden).
- **Timing level per camera:** *fine* (the wand's LED phases give the clock, within 1 ms where
  observed), *coarse* (only the wand's code was read: about ±5 ms near the code readings,
  growing with the clock drift towards the ends of a long take), *none* (no timing; the camera
  is left out). Coarse is enough for most movement; fast movement, where the rolling shutter
  counts, needs fine. A timing can be selected when at least three cameras have one at some
  level; the dialog and the timing list name each camera's level. Camera positions from the
  wand use fine cameras only.
- **Configuration states:** ready, partial, needs attention, and what each one allows.
- **Selecting a configuration:** nothing is selected automatically; acknowledgements are
  required for partial or unqualified stretches.
- **Per-trial history:** a trial may switch to a better configuration later; earlier tracking
  runs stay tied to the configuration they were run with.
- **What the numbers mean and do not mean:** offsets and residuals are internal consistency;
  physical timing uncertainty is reported as unknown unless it was measured.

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

For automation and scripts the same functions are available as `posetrak wand ...`,
`posetrak trial sync set|show|history`, and the `--sync-config` option of the trackers.
*Reference to be generated from the command help.*

See also: [troubleshooting](wand-troubleshooting.md).
