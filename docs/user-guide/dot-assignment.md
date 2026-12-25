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

**Learn range.** Footage you check manually so that Posetrak can learn from it. Every
assignment you accept there is taken as true, and the positions of the slots on the body are
fitted to those dots. A learn range should show the body doing the kinds of movement the
capture contains, so that every slot is seen from several sides. Time outside any range
counts as learning footage as well, but it is only checked if you check it.

**Score range.** Footage you check manually and which the fit **never learns from**. It exists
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

## Detecting the dots in the Detect dots window

**Detect dots…** (on a trial, and in the **Tools** row of the dot view) opens a window that runs the same detection as
`posetrak detect run --type dots`; for equal settings the two store the same rows. From the dot view the window opens
on the dragged range (else the run's), the playhead and the large camera; from a trial it opens on the trial's range.

* **Settings** are on the left. They are set for all cameras; **Edit** chooses one camera, which shows its own value of
  a setting in bold with a reset button (↺), and its thumbnail carries `*`. Threshold, smallest blob, veto fraction and
  highest saturation may differ per camera: an under-exposed camera needs a lower threshold, one that shows a small
  dot as a pixel or two a smaller smallest blob. Background *none* is raw brightness against the threshold,
  *blacklist* vetoes a dot on a background that is bright without the subject, *subtract* tests the difference from the
  background. A mask keeps a subject who stands still out of the background, so that they keep their dots.
* **The picture** is the frame under the playhead (scrub the strip below the pictures, or step with the arrow keys),
  checked with the settings 300 ms after the last change. The large camera comes first; pictures that are not yet checked
  again are dimmed. Layouts: one camera, one with the others as thumbnails, or all cameras in a grid. Wheel zooms, a drag
  pans, a double click fits. The first check of a camera builds its background, which takes a while; backgrounds are
  kept beside the session, and *none* needs no background.
* **The legend** above the pictures counts the dots and the blobs rejected by each test in the large camera's frame (too
  small, too large, not round, too coloured, background). Dots are solid green rings, rejected blobs dashed rings in the
  colour of their chip. A click on a chip shows or hides that class; *too small* starts hidden.
* **Range:** drag the two yellow lines of the strip, or type the times exactly.
* **Why not detected?** Move the pointer over a picture: the circle under it is the area asked about (12 screen pixels,
  so zooming in asks about a smaller part of the picture). Rest the pointer for a moment and a tooltip appears at it; it
  names the test that rejected the nearest blob, or says that no pixel there is above the threshold, and names the one
  setting that lets the dot pass, if any. Moving the pointer removes it. The dot view answers the same way, with the
  settings its run recorded; the answer then also says what the run has at the place: its tracklet, how long it is,
  and whether it is on the mask. In the dot view the question is only for places without a dot: over a dot's ring
  there is no circle and no answer.
* **Busy pictures.** A picture that is being redone is dimmed and says what is awaited: *Loading frame…*,
  *Checking…* or *Background 40 %*. A picture shown before its background is ready says *No background yet*; the
  dots it shows are those of a detection without the background veto, and it is replaced when the background is made
  (the first time takes about twenty seconds per camera, then it is kept beside the session).
* **Keyboard.** The arrow keys step a frame whenever no field is being edited. **Enter** or **Esc** in a
  field, or a click on a picture or the strip, returns the keyboard to the pictures.
* **Timing** is shown, not chosen: the trial's timing.
* **Where the dots go.** A line above **Run** says what happens to the person's sequence that meets the range:
  `Dots go to: Person`; `Person has dots from Dots 3` with a *replace* box; `Person has dots in use; this run stays
  separate` for a sequence with tracking results or manual edits (never changed); or `No tracked person here; dots stay
  with the trial`. After the run one line says what was done.
* **Time.** Before the run the status line says `about 3 min`, from the speeds this computer measured in its earlier
  runs (an estimate from fixed speeds before the first run). While it runs the strip below shows
  `1:42 elapsed · about 1:10 left` and each camera has a thin progress bar. **Stop** ends the run after the frame each camera
  is on; the unfinished run stays in the session marked as failed and nothing is attached.
* **Keep your edits:** after a run for a trial that has an earlier dot run with decisions on the same videos, a small
  window asks **Keep your edits of a previous dot detection?** The dropdown names the earlier detection, with the
  number of its decisions in the new run's range (`Dots 4 (11 decisions)`); the one with most decisions is chosen
  first. The line under it counts what would happen, for example `kept 11 · not in this run's range 5`; it is counted
  again for each choice, and only the count of the detection chosen now is shown. **Show** lists the decisions to
  check (merged or split tracklets). While the new run has no dot proposals the list is plain text, because the dot view
  cannot open the run yet; once it has proposals each line is a link that opens the dot view there. **Keep** stores the
  decisions on the new run and the status line says `Kept N of M decisions from Dots 4`; **Skip**, or closing the
  window, stores nothing. The new run's dots are matched to the decided ones by position (within 3 px, same camera and
  frame).
* **Proposals after the run:** after **Keep**, and after a run with no earlier decisions to keep, the window makes the
  new run's dot proposals by itself, for the persons the run's dots went to (the lines above **Run**), with each
  person's newest marker placements and the tracking run that covers most of the dots' time, as **Make dot
  proposals** does. The status line shows `making dot proposals…` and then how many were made. Where a person has no
  calibrated markers or no tracking run over the dots, it says so and makes none. After **Skip** nothing is made; the
  **Make dot proposals** button in the person view does it.

## The bar above the dot view

The bar above the dot view has the switch **Person tracks | Dots**, the dot run, and **Showing**.

* **The dot run** lists the capture's dot runs by the names the tree uses, with their range and proposals:
  `Dots 6 · 1862–1872 s · 120 proposals`. Runs without proposals come last as `Dots 7 · no proposals yet`; choosing one
  shows **Make dot proposals**, which makes them and opens the dot view on the run. The list is hidden while the
  capture has one dot run.
* **Showing** (next section) is hidden while it has only one choice.
* When the dot view opens, the large camera has the keyboard, and it takes it again when the pointer moves onto it, so
  **Z** and the other keys work without a click first. Where the dope sheet has the keyboard it keeps it; the keys
  work from there too.

## Showing: one source for every view

**Showing**, in the bar above the dot view, chooses what the camera views, the dope sheet, the box under the view and
the hover texts say. It is the only such choice:

* **Proposals and decisions** (the default): your decisions, and the proposals where you have made none.
* **Calibration** (on a calibration trial whose markers have been fitted in the Subject calibration window): the
  slots the newest marker calibration proposes, fitted on the calibration pose, with your decisions over them. Opened
  from the window's Markers step, the view starts on it; each decision you make there is picked up by the window,
  which refits the markers in the background and shows the new score and unsure slots.
* **Tracking run …**: what that run did with each dot. A tracklet the run never assigned has no slot here, even where
  there is a proposal for it, and so has one the run assigned on fewer than 10 % of its steps (the box and the hover
  text give the share). A run made without dot explanations is *not recorded by this run*.
* **Truth set …**: the labels frozen in that set. Outside what it covers a tracklet is *not in this truth set*.

Every slot is written with a letter saying where it comes from: **D** detection only (no slot), **P** proposal,
**C** calibration fit, **H** your decision, **R** tracking run, **T** frozen truth. Bars of **H**, **R** and **T** are filled (blue, purple,
pink); a **P**, **C** or **D** bar is an outline in the colour of its confidence. Where the chosen run or truth set and your
decision differ, the bar has a magenta stripe, the dot has a second, dashed ring labelled **H** with your slot, and
the box names both, for example `R: elbow_med_L · H: shoulder_L`. Hovering a dot or a bar shows the lines of the box.

With a run or truth set chosen you can still decide; the predicted places and the marks of the review (check letters,
changed proposals, duplicate slots on a run) are shown for proposals and decisions only.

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

Both are long jobs. Each has its own window, opened from the **Tools** row of the dot view, from the
right-click menu of a person or object in the session tree, and from the buttons below the detection runs of
a trial. Dragging a range in the dope sheet adds both to the menu that offers new ranges; the window then
starts with that range. Times are in seconds on the trial's timing.

Every run a job reads is chosen from the range: the one covering most of it, the newest on a tie. A line shows
its name, the stretch it covers and its date; **change** appears where there is a choice and lists the runs
with a bar for how much of the range each covers. The run's id is in the tooltip and in the right-click
menu ("Copy id"). Coloured bands under the range show where the chosen dot run (at least two cameras with
dots) and pose run have data. Run stays off while a 6 s window of the range lacks either; the line under it
says what is covered and **Use** shortens the range to the covered part. A job shows `elapsed · about … left`,
and **Stop** ends it after the window it is on without storing anything.

* **Calibrate markers** finds where the subject's markers sit on its skeleton, the same as
  `posetrak markers calibrate`; the same inputs give the same set. Choose the subject, the set to start
  from ("model only", or a set by name; its locked rows are kept), the parts (the catalog modules that fit
  the subject's skeleton; a subject with one shows its name without a box), the mask (none: every dot
  counts) and the range. "Refit locked slots" lets the fit move locked rows. When it ends the new set
  becomes the subject's default (`Saved as <name> · now in use`) and the window lists it: slot, bone, source,
  state, samples, windows, cameras, rms, and how far the slot moved against the parent set (mm). A
  calibration records no camera count or rms, so those columns show "-".
* **Make a mask from the tracked pose** is `posetrak seg from-pose`: one or more subjects, each with the
  tracking run that poses it, the range, the seed interval (each camera is seeded afresh in every window of
  that length; 0 seeds once) and the cameras to use. The capture must be timed by a policy time map.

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

Dots on a calibration trial are fitted in the Subject calibration window: see
[Calibrating a subject](calibrating-a-subject.md).

For the command-line side of the same workflow, including how scores are stored, see
[Marker-based capture](marker-based-capture.md).
