# Capturing with the wand — protocol

> **Status: outline.** The order of takes and the checks are settled; wording and the
> list of recommended durations will be adjusted after real use.

## Before the session

- Same camera mode on all cameras (resolution, frame rate, lens mode, stabilization and
  HDR off). Write down serial numbers and any change.
- Wand assembled in its final form. After any mechanical change repeat the **model
  recalibration** below; do not touch the wand mechanically afterwards.
- Check that the LEDs blink before every take.

## Wand model recalibration

- *Orbit take:* one camera, all LEDs on, walk around the wand so every marker is seen together
  with at least one already-linked marker, and every LED row is seen.
- *Identity take:* the wand's identity sequence once, camera facing each LED row in turn.
- *Machine check before dismantling:* all marker IDs detected and linked, each detected with
  default detector settings, and all LED rows decoded.
- *Measurements:* marker side length, join-to-floor distance (three times, with spread).

## Per-camera intrinsics

A flat ChArUco board per camera and mode: tens of well-spread views that reach every image
corner. *Details to be written.*

## Extrinsics take

- Wand flat and still on the floor for at least 5 s, in view of at least three cameras; level
  and photograph it.
- Then 15-25 stops of about 1 s, rotating the wand, each stop visible to at least three cameras.
- Cameras must not move between this take and the motion capture that uses it.

## Motion capture trial

- Wand visible to all cameras for some seconds at the start and the end.
- Occlusions of the wand in between are allowed; how long a gap can be bridged is
  described in [Optical synchronization](wand-sync.md).

## Records to keep

Camera serials and settings, wand ID map and measurements, level photo, take list with
times, and any bump or refocus.
