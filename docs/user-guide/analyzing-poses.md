# Analyzing poses (detection & segmentation)

*Draft — outline only.*

Before the tracker can run, Posetrak needs 2D body keypoints detected in
every camera's video, for the trial's frame range. There are two ways to
get there, and picking the right one for a given capture matters more
than almost any other single decision in the pipeline.

## Direct detection

- Runs YOLO (person detection) + RTMPose (keypoint estimation) directly
  on the video, then you assign the detected tracks to persons.
- Simple, fast, no extra setup step.
- The underlying tracker isn't identity-aware: per frame, it finds
  candidate person regions and only carries a track forward if the next
  frame's region roughly overlaps the last one — it never actually
  *recognizes* a person the way a human would. This is why even a
  simple, single-performer capture can show more than one detection row
  for that one person (a brief occlusion or a fast pose change is
  enough to start a new track) — assign every row for the same person
  to them before pressing "Confirm persons."
- Works well when performers don't cross paths in frame — the same
  overlap-based tracking can lose or swap identities across an
  occlusion or a crossing, which direct detection has no way to correct
  after the fact.

## Segmentation-assisted detection

- For scenes where performers do cross paths (multi-person, close
  interaction, one occluding another), run a **segmentation** pass
  first: an interactive, mask-propagation-based tool (Cutie) that tracks
  exactly which pixels belong to which performer frame-to-frame, with
  your correction where it drifts.
- Requires manually initializing a mask for each performer near the
  start of the range you want segmented, then queuing forward/backward
  propagation from that initialization frame.
- More setup work, but immune to the identity-swap problem direct
  detection has — the mask, not a re-detected bounding box, is what's
  being tracked frame to frame.
- *(TBD: step-by-step walkthrough of the segmentation UI — mask
  initialization, Queue Forward/Backward, reviewing and correcting a
  propagated mask, and when a redetect is needed.)*

## Keeping several candidates per keypoint (SOMA-77)

A heatmap model such as SOMA-77 has more than one maximum per keypoint, and in crowded footage the
strongest one is the wrong one for about one keypoint in twenty. A detection run made with
**Keypoint candidates** keeps up to six maxima per keypoint, linked into short tracks (tracklets) per
camera, next to the ordinary strongest-maximum keypoints. Nothing that reads the ordinary keypoints
changes. A tracking run can then choose among the candidates with its own prediction, the other cameras
and the person masks (see [Tracking & troubleshooting](tracking-troubleshooting.md)).

- Switch it on with `posetrak detect run ... --candidates`, or the **Keypoint candidates** box of the pose
  extraction panel before queuing. It is off by default and available for SOMA-77 runs only; a run holds
  candidates for all its cameras or for none, so start a new run to change it.
- **Cost.** On a five-camera, three-person range the keypoint data of the run grows by about a quarter (91
  maxima, 2.4 kB per person, camera and frame, against 0.9 kB for the ordinary keypoints; the same amount again in
  each person's sequence once the run is finalised) and detection took about 16% longer.
- Finalise the run as usual; the candidates travel with each person's sequence.

## Which to use

*(TBD: concrete guidance — "start with direct detection, only reach for
segmentation if X".)*

## See also

- [Your first capture](first-capture.md)
- [Tracking & troubleshooting](tracking-troubleshooting.md) — once poses
  are analyzed and the tracker has run.
