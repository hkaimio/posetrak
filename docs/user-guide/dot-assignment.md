# Dot assignment: checking which dot is which

With reflective dots worn on a person or fixed to a prop, the cameras see bright spots that
carry no name. Posetrak has to decide which spot in each camera is which **slot**: the
position on the body or prop where a dot is supposed to sit (for example *left wrist,
outer*). This page describes the steps for a fresh capture, and explains the **learn** and
**score** ranges, which are the part that most often confuses.

## The steps in order

1. **Segment and track the person without markers.** Run segmentation and the ordinary
   (markerless) pose tracking over the capture. The body pose they give is what the dot
   assignment starts from: it says roughly where each slot is in each frame.
2. **Set the dot model.** Say which shots (videos) the dots are taken from and which
   dot set the subject wears. Detection only looks for dots in the shots you chose.
3. **Let Posetrak make the first fit.** From the body pose it works out where each slot
   sits on the body, finds the dots in the video, joins them over time into *tracklets*
   (one dot followed through a stretch of frames) and proposes a slot for every tracklet.
   Proposals are not decisions: they are what you check.
4. **Open the person view and switch to "Dots".** Every camera is shown with its dots, and
   under them a timeline (the *dope sheet*) with one row per slot. A bar is one tracklet
   with the slot proposed for it.
5. **Mark the ranges** you will review (next section): at least one learn range and one
   score range.
6. **Check and accept assignments in the ranges.** Walk through the bars with the keys
   listed in the view (`N` for the next undecided one, `A` to accept it, `Delete` for "not
   a marker", `Space` to choose another slot, `S` to split a tracklet where it changes from
   one dot to another). As you decide, Posetrak refits the slot positions in the
   background, so the proposals for the rest get better.
7. **Save the placements** when the fit is good. Tracking with markers then uses them.
8. **Later, correct more.** You can come back at any time, open the same view and
   change assignments that turn out to be wrong, in a range or outside one. Run the
   tracking again to use the changes.

## Why there are learn ranges and score ranges

A **range** is a stretch of time, drawn on the timeline with Shift+drag in the time ruler.
When you make one you say whether it is a *learn* or a *score* range.

**Learn range.** Footage you check by hand so that Posetrak can learn from it. Every
assignment you accept there is taken as true, and the positions of the slots on the body are
fitted to those dots. A learn range should show the body doing the kinds of movement the
capture contains, so that every slot is seen from several sides. Time outside any range
counts as learning footage as well, but it is only checked if you check it.

**Score range.** Footage you check by hand and which the fit **never learns from**. It exists
to answer the question "how good is the fit on footage it has not seen?". Posetrak takes
the assignments the finished fit makes in the score range and counts how many agree with
your decisions there. Inside a score range nothing is refitted from your decisions, and
"accept all high-confidence" is switched off, so that every decision is yours.

The two kinds of footage must be **different** because a fit always looks good on what it was
fitted to: it has been adjusted until those dots fit. A score measured there says
nothing about a new take of the same movement. Only footage that played no part in the
fit tells you whether the slot positions are right, or are merely well adapted to the
few seconds you happened to check.

If you check a stretch first and make it a score range afterwards, the result is still
stored, but it is marked as *not independent*, because the fit had already learnt from it.
Make the score range before you check it.

**If there is no score range.** Nothing stops you, and the assignments are just as usable.
What is missing is the honest number: everything you checked was used for learning, so there
is no figure for how well the result will hold on footage you did not check. Mistakes you
accepted can also reinforce each other through the fit, and nothing in the data would
reveal it. A capture used for anything important should have one.

## Detecting the dots in the detection dialog

The detection dialog (**Run detection** on a trial) has the type **Reflective dots**. It runs the same detection as
`posetrak detect run --type dots`, and for equal settings the two store the same rows.

* **Settings for all cameras:** threshold, smallest blob, background (*none*: raw brightness against the threshold;
  *blacklist*: raw brightness, and a dot on a background that is bright without the subject is vetoed; *subtract*:
  the difference from the background against the threshold), the veto fraction and radius, the highest colour
  saturation, the number of background samples, and optionally a segmentation whose subjects are kept out of the
  background so that a subject who stands still keeps their dots.
* **Per camera:** tick the cameras to use and type a camera's own threshold, smallest blob, veto fraction or highest
  saturation in its row; an empty cell uses the value for all cameras. Cameras differ: an under-exposed one needs a
  lower threshold, one that shows a small dot as a pixel or two needs a smaller smallest blob.
* **Progress and cancelling:** each camera has its own progress bar and the dialog gives the estimated time. The time is
  from the speeds measured on 4K footage with the cameras detected at once and is a guide only. **Stop** ends the
  run after the frame each camera is on; the unfinished run stays in the session marked as failed, and nothing is
  attached.
* **Attach:** when the run ends it is attached to the ticked person sequences of the capture, as
  `posetrak sequence add-dots` does. A sequence that already has dots for a camera is left as it is unless
  *Replace* is ticked; a sequence with tracking results or manual edits is never replaced.
* **Check frame…** runs the detector on one frame of each camera at a time you choose, with the settings in the dialog, and
  stores nothing. Accepted candidates are solid green rings; blobs the detector rejected are dashed rings in the
  colour of the test they failed (too small, too large, not round, too saturated, vetoed by the background). The wheel zooms
  and a drag pans, as in the dot view. The first check builds the background of each camera, which takes
  a while; the backgrounds are kept beside the session.
* **Why not detected?** Click a point in a checked picture, or right-click a point in a camera view of the dot view
  (on a dashed amber outline, the question is about that slot). The answer names the test that rejected the blob,
  or says that no pixel there is above the threshold, and names the one setting that would let the dot pass, if any.
  In the dot view the settings are those the run recorded, and the answer also says what the run has at the place:
  its tracklet, how long it is, and whether it is on the mask.
* **Carry decisions:** after a run for a trial that has an earlier dot run with decisions, the dialog offers to carry
  the decisions over to the new run. **Show what would be carried** lists, per camera, how many decisions are
  carried, joined, divided or lost, and the decisions that are lost or joined; **Carry decisions** stores them. Nothing is
  stored before that. The new run's candidates are matched to the decided ones by position (within 3 px, same camera and frame).

## The View row of the dot view

* **Layout** puts the dope sheet to the left of the cameras (the default), below them, or in a window of its
  own; the choice is remembered.
* **show unassigned** shows or hides the dots that have no slot: unassigned ones, those decided "not a
  marker" and those given to another subject. Off, they disappear both from the dope sheet's rows and as rings
  in the camera views; the dots that have a slot stay.
* **Subjects** (when several are reviewed) show or hide a subject's slots: its rows in the dope sheet, its
  rings and labels in the camera views and its predicted places. A dot belongs to the subject of its slot.
* **predicted places** shows or hides the dashed amber outlines. An outline is the place where a slot that has
  no tracklet there is expected to be. Clicking one in the dope sheet moves the playhead into the gap and
  centres the camera view on the expected place. They are informational and cannot assign anything.

**On mask share.** Next to the mask filter, the percentage sets how much of a tracklet must lie on the mask for it to count as on it: the share of its frames that have a mask. The whole tracklet is then on or off. A thin prop such as a bokken has a mask that is right in only part of the frames; about 33 % keeps its dots. The tracker applies the same rule when its configuration has a mask share (`track run --strict-mask --mask-tracklet-share 0.33`).

## Calibrate markers and masks from the tracked pose

Both are long jobs. They run in the background with a progress bar and **Cancel** (a cancelled job
stores nothing), and are opened from the **Tools** row of the dot view, from the right-click menu of a
person or object in the session tree, and from the buttons below the detection runs of a trial. Dragging
a range in the dope sheet adds both to the menu that offers new ranges; the dialog then starts with that
range. Times are in seconds on the detection run's timing and are shown to the microsecond.

* **Calibrate markers** finds where the subject's markers sit on its skeleton, the same as
  `posetrak markers calibrate`; the same inputs give the same set. Choose the subject, a parent set (or
  "catalog only"; locked rows of the parent are kept), the catalog modules, the dot run, the mask run
  (runs made from the tracked pose are listed as "mask from tracked pose"; none: every dot counts), the
  pose run and the range. "refit locked slots too" lets the fit move locked rows. When it ends the new set
  becomes the subject's default and the dialog lists it: slot, bone, source, state, samples, windows,
  cameras, rms, and how far the slot moved against the parent set (mm). A calibration records no camera
  count or rms, so those columns show "-".
* **Make a mask from the tracked pose** is `posetrak seg from-pose`: one or more subjects, each with the
  tracking run that poses it, the range, the seed interval (each camera is seeded afresh in every window of
  that length; 0 seeds once) and cameras to leave out. The capture must be timed by a policy time map.

## What to do in which order

1. Pick a learn range of some tens of seconds where the movement is varied and the dots
   are well seen. Pick a score range of similar kind from a **different part of the
   recording**, not next to the learn range if the movement repeats there; a take
   with another movement is better still. Make both ranges before reviewing either.
2. Review the learn range first. Accept what is right, correct what is wrong, mark
   false detections as "not a marker". The proposals improve as you go.
3. When the learn range is done, look at the progress table under the timeline: for each
   range and camera it shows how many tracklets are decided and how many are left.
4. Review the score range, deciding every tracklet there by yourself, without relying
   on the proposals more than you would for any other footage.
5. Save the placements, track, and compare the result in the score range with your
   decisions. If it is poor there but good in the learn range, the learn range
   did not show enough of the movement: add a learn range that does, and repeat.

Ranges can be deleted from the right-click menu of the range in the ruler, and the
learn-range menu also offers to mark everything left over in it as "not a marker" after
the real dots are accepted.

For the command-line side of the same workflow, including how scores are stored, see
[Marker-based capture](marker-based-capture.md).
