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
  extrapolated across a gap within tested limits), *unqualified* (outside every tested limit;
  shown, never hidden).
- **Configuration states:** ready, partial, needs attention, and what each one allows.
- **Selecting a configuration:** nothing is selected automatically; acknowledgements are
  required for partial or unqualified stretches.
- **Per-trial history:** a trial may switch to a better configuration later; earlier tracking
  runs stay tied to the configuration they were run with.
- **What the numbers mean and do not mean:** offsets and residuals are internal consistency;
  physical timing uncertainty is reported as unknown unless it was measured.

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
