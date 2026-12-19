# Wand synchronization — troubleshooting

> **Status: outline.** Entries are added as real failures are met; each entry states the
> symptom, the likely cause and what to do.

| Symptom | Likely cause | What to do |
|---|---|---|
| Most or all cameras fail to decode | Wand model out of date after a mechanical change | Repeat the model recalibration |
| A marker is missing from the calibrated body | It was never seen together with a linked marker | Repeat the orbit take; the check must show all markers linked |
| A marker is only found with special detector settings | Marker too small, oblique or blurred in the orbit | Re-record with larger views; do not use special settings in production |
| One camera gets no accepted clock | Wand seen edge-on or too small from that camera | Move the camera or the wand; see the capture protocol |
| A camera's timing is "coarse" | Only the wand's code was read from it, not its LED phases (wand moving, edge-on, or one LED hidden) | Usable for most movement; for fast movement record a take with the wand held still and face-on to that camera for a few seconds |
| Result marked "partial" or "needs attention" | Gaps in decoded stretches, or an excluded camera | Review the stretches; select with acknowledgements or re-capture |
| Predicted stretches shown for a long gap | Gap is beyond tested evidence | Treat the labelled stretch as unqualified |
| Extrinsics solve refused | Too few usable stops or poor geometry | See the refusal text; record more stops |
| Ground frame not built | No floor-reference stop, or no measured floor offset | Record the reference stop; store the floor offset |
| Video file refuses to open | Incomplete copy (`.part`) | Copy the whole file again |
| Static target: a camera is skipped with "camera mode … has no readout" | A static target cannot fit the camera's readout, and its camera mode has none stored | Keep it from a moving-wand analysis (`posetrak wand readout keep`) or enter it (`posetrak wand readout set`); see [Static timing targets](wand-sync.md#static-timing-targets-and-the-camera-readout) |
| Static target: clocks differ by about a millisecond from an earlier result, yet the held-out check passes | The readout was fitted, or a wrong readout is stored for the mode | Check the target file says `"static": true` and the mode's readout with `posetrak wand readout show` |
| Readout of a phone or action camera looks implausible | Software processing (stabilization, lens correction) changes what an image row means | Turn stabilization off; treat the value as diagnostic only |

See also: [Optical synchronization](wand-sync.md).
