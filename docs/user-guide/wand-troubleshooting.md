# Wand synchronization — troubleshooting

> **Status: outline.** Entries are added as real failures are met; each entry states the
> symptom, the likely cause and what to do.

| Symptom | Likely cause | What to do |
|---|---|---|
| Most or all cameras fail to decode | Wand model out of date after a mechanical change | Repeat the model recalibration |
| A marker is missing from the calibrated body | It was never seen together with a linked marker | Repeat the orbit take; the check must show all markers linked |
| A marker is only found with special detector settings | Marker too small, oblique or blurred in the orbit | Re-record with larger views; do not use special settings in production |
| One camera gets no accepted clock | Wand seen edge-on or too small from that camera | Move the camera or the wand; see the capture protocol |
| A camera's timing is "wand code only" | Only the wand's code was read from it, not its LED phases (wand moving, edge-on, or one LED hidden) | Usable for most movement; for fast movement record a capture with the wand held still and face-on to that camera for a few seconds |
| Result marked "partial" or "needs attention" | Gaps in decoded stretches, or an excluded camera | Review the stretches; select with acknowledgements or re-capture |
| Frames shown as "estimated, long gap" | The wand was hidden longer than the clock is tested for | Their times are less certain; keep the wand in view more often in the next take |
| Extrinsics solve refused | Too few usable stops or poor geometry | See the refusal text; record more stops |
| Ground frame not built | No floor-reference stop, or no measured floor offset | Record the reference stop; store the floor offset |
| Video file refuses to open | Incomplete copy (`.part`) | Copy the whole file again |
| Static target: a camera is skipped with "camera mode … has no readout" | A static target cannot fit the camera's readout, and its camera mode has none stored | Keep it from a moving-wand analysis (`posetrak sync readout keep`) or enter it (`posetrak sync readout set`); see [Static timing targets](wand-sync.md#static-timing-targets-and-the-camera-readout) |
| Static target: clocks differ by about a millisecond from an earlier result, yet the held-out check passes | The readout was fitted, or a wrong readout is stored for the mode | Check the target file says `"static": true` and the mode's readout with `posetrak sync readout show` |
| Beacon survey refused: "LEDs found by 1 camera(s), 2 needed" | Fewer than two cameras see that face, or a camera's LED row was not found near its marker (another light changing nearby, LEDs hidden) | Survey only the banks two cameras see, or record a still moment in which nothing else moves near the beacon; see [Setting up a static beacon](wand-sync.md#setting-up-a-static-beacon) |
| Beacon survey refused: "LED reprojection error … of the pitch" | The cameras disagree about where the LEDs are: the marker body moved during the moment, a wrong marker size, or one camera's intrinsics | Choose a moment in which the body rests in every camera; check the fitted marker sizes in the report against the printed size |
| Walkaround survey refused: "marker … is not linked to marker …" | The video never shows that face's marker together with the first bank's marker or an anchor that leads to it (faces back to back) | Place extra markers near the beacon, name them with `--anchor-markers`, and walk again; see [Setting up a static beacon](wand-sync.md#setting-up-a-static-beacon) |
| Walkaround survey refused: "LEDs found in … frame(s)" | Beacon not in all-on mode, LEDs out of the picture, frames blurred, or the bank bound to the wrong marker | Check the mode and `--bank`; walk slower or shorten the exposure if the report shows many blurred frames |
| Walkaround survey refused: "seen from … direction(s)" | The walk covered too small an arc of that face | Walk at least 40° to either side of straight on |
| An analysis without a target used the T-wand although a beacon is surveyed | None of the beacon's markers were seen in the five frames per video searched, or the target is stored with another session | Give the target with `--target` or the dialog's **Wand target** field |
| Readout of a phone or action camera looks implausible | Software processing (stabilization, lens correction) changes what an image row means | Turn stabilization off; treat the value as diagnostic only |

See also: [Optical synchronization](wand-sync.md).
